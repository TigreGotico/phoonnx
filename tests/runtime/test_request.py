"""``phoonnx.request``: the parameter merge, speakers, languages, side streams, speed keys and
pitch keys, with expected values written by hand. No model runs."""
import pytest

from phoonnx.config import SynthesisConfig, VoiceConfig
from phoonnx.request import build_request, language_id, native_pitch, speaker_id
from phoonnx.ssml.pieces import Piece


class Adapter:
    """An engine with a speed key of its own, ``speed``, and pitch hooks that record their params."""

    SPEAKER_NAMES = False

    def __init__(self, speaker_names=False):
        self.SPEAKER_NAMES = speaker_names
        self.calls = []

    def length_scale_params(self, length_scale):
        return {"speed": 1.0 / length_scale}

    def pitch_range_params(self, pitch_range, params, session, speaker=None):
        self.calls.append(("range", pitch_range, dict(params), speaker))
        return {"range": pitch_range}

    def pitch_shift_params(self, semitones, params, session, speaker=None):
        self.calls.append(("shift", semitones, dict(params), speaker))
        return {"shift": semitones}


def voice_config(speakers=1, default_speaker=None, languages=False, engine_params=None, **inference):
    data = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode", "alphabet": "unicode",
            "lang_code": "en-US", "audio": {"sample_rate": 16000}, "num_symbols": 8,
            "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3]}, "num_speakers": speakers,
            "inference": inference}
    if speakers > 1:
        data["speaker_id_map"] = {"ana": 0, "rui": 2}
    if default_speaker is not None:
        data["default_speaker_id"] = default_speaker
    if languages:
        data.update(num_langs=2, lang_id_map={"pt": 0, "en": 1})
    config = VoiceConfig.from_dict(data)
    config.noise_scale, config.length_scale, config.noise_w_scale = (
        inference.get("noise_scale"), inference.get("length_scale"), inference.get("noise_w"))
    config.engine_params = engine_params or {}
    return config


def request(config, syn_config=None, defaults=None, adapter=None, streams=None, model_path=None):
    return build_request(config, adapter or Adapter(), [1, 3, 2], syn_config or SynthesisConfig(), streams,
                         defaults=defaults or {}, model_path=model_path)


def test_each_later_layer_of_the_parameters_wins():
    defaults = {key: "default" for key in "abcde"}
    config = voice_config(engine_params={"b": "engine", "c": "engine", "noise_scale": 0.3, "d": "engine"},
                          noise_scale=0.2, noise_w=0.4)
    call = SynthesisConfig(noise_scale=0.5, noise_w_scale=0.6, extra={"d": "extra", "noise_scale": 0.7})
    assert request(config, call, defaults).params == {
        "a": "default", "b": "engine", "c": "engine", "d": "extra", "e": "default",
        "noise_scale": 0.7, "noise_w_scale": 0.6}


@pytest.mark.parametrize("engine_params, call, expected", [
    ({}, SynthesisConfig(), 0.2),
    ({"noise_scale": 0.3}, SynthesisConfig(), 0.3),
    ({"noise_scale": None}, SynthesisConfig(), 0.2),
    ({"noise_scale": 0.3}, SynthesisConfig(noise_scale=0.5), 0.5),
    ({}, SynthesisConfig(extra={"noise_scale": None}), 0.2),
])
def test_a_none_is_not_set_at_any_level_above_the_defaults(engine_params, call, expected):
    config = voice_config(engine_params=engine_params, noise_scale=0.2)
    assert request(config, call, {"noise_scale": 0.1}).params["noise_scale"] == expected


def test_the_sampling_fields_of_the_call_are_parameters():
    call = SynthesisConfig(temperature=0.9, top_p=0.8, exaggeration=0.4, extra={"temperature": 0.1})
    assert request(voice_config(), call).params == {"temperature": 0.9, "top_p": 0.8, "exaggeration": 0.4}


def test_a_speaker_name_goes_through_the_map_and_a_digit_string_passes():
    config = voice_config(speakers=3)
    assert request(config, SynthesisConfig(speaker="rui")).speaker_id == 2
    assert request(config, SynthesisConfig(speaker="1")).speaker_id == "1"
    assert speaker_id(config, Adapter(), 1) == 1


def test_an_unknown_speaker_name_is_an_error_that_names_the_voice():
    with pytest.raises(ValueError) as error:
        request(voice_config(speakers=3), SynthesisConfig(speaker="leo"), model_path="/a/tdt-TL_joao.onnx")
    assert str(error.value) == "voice tdt-TL_joao has no speaker 'leo'. Its speakers are: ['ana', 'rui']"


def test_an_engine_with_speaker_names_reads_a_name_that_the_map_lacks():
    assert speaker_id(voice_config(speakers=3), Adapter(speaker_names=True), "leo") == "leo"


def test_the_default_speaker_is_for_a_multi_speaker_voice():
    assert request(voice_config(speakers=3, default_speaker=2)).speaker_id == 2
    assert request(voice_config(speakers=3, default_speaker=2), SynthesisConfig(speaker=0)).speaker_id == 0
    assert request(voice_config(default_speaker=2)).speaker_id is None


def test_a_language_code_goes_through_lang_id_map():
    assert request(voice_config(languages=True), SynthesisConfig(language="en-GB")).language_id == 1
    assert language_id(voice_config(), "en") is None
    assert language_id(voice_config(languages=True), 1) == 1


def test_an_unknown_language_code_is_an_error():
    with pytest.raises(ValueError) as error:
        request(voice_config(languages=True), SynthesisConfig(language="xx"))
    assert str(error.value) == "voice <voice> has no language 'xx'. Its languages are: ['en', 'pt']"


def test_a_side_stream_has_one_value_for_each_id():
    assert request(voice_config(), streams={"stress": [0, 1, 0]}).stress.tolist() == [[0, 1, 0]]
    with pytest.raises(ValueError) as error:
        request(voice_config(), streams={"stress": [0, 1]})
    assert str(error.value) == "side stream 'stress' has 2 values for 3 phoneme ids"


def test_the_engine_speed_key_comes_from_the_length_scale():
    assert request(voice_config(length_scale=2.0)).params["speed"] == 0.5
    assert request(voice_config(), SynthesisConfig(length_scale=4.0)).params["speed"] == 0.25


@pytest.mark.parametrize("configured, call, expected", [
    (3.0, SynthesisConfig(), 3.0),
    # the voice speaks at length scale 2, the call asks for 4: half the configured speed
    (3.0, SynthesisConfig(length_scale=4.0), 1.5),
    (3.0, SynthesisConfig(length_scale=4.0, extra={"speed": 7.0}), 7.0),
    (True, SynthesisConfig(length_scale=4.0), True),
    ("3", SynthesisConfig(length_scale=4.0), "3"),
])
def test_a_configured_speed_is_scaled_by_a_call_that_changes_the_length(configured, call, expected):
    config = voice_config(engine_params={"speed": configured}, length_scale=2.0)
    speed = request(config, call).params["speed"]
    assert speed == expected and type(speed) is type(expected)


def test_a_piece_with_no_pitch_gives_no_keys():
    adapter = Adapter()
    piece = Piece(text="a", pitch=3.0, tract=3.0)
    assert native_pitch(voice_config(), adapter, None, piece, SynthesisConfig(), {}) == ({}, False)
    assert adapter.calls == []


def test_the_range_is_applied_before_the_shift():
    adapter = Adapter()
    config = voice_config(speakers=3, default_speaker=2, engine_params={"e": 2}, noise_scale=0.2)
    base = SynthesisConfig(noise_scale=0.5, extra={"x": 3})
    keys = native_pitch(config, adapter, None, Piece(text="a", pitch=2.0, pitch_range=1.5), base, {"d": 1})
    assert keys == ({"range": 1.5, "shift": 2.0}, True)
    assert adapter.calls == [("range", 1.5, {"d": 1, "noise_scale": 0.5, "e": 2, "x": 3}, 2),
                             ("shift", 2.0, {"d": 1, "noise_scale": 0.5, "e": 2, "x": 3, "range": 1.5}, 2)]


@pytest.mark.parametrize("pitch, tract, semitones", [(12.0, -12.0, 12.0), (-12.0, 12.0, -12.0)])
def test_the_shift_stays_within_an_octave(pitch, tract, semitones):
    keys = native_pitch(voice_config(), Adapter(), None, Piece(text="a", pitch=pitch, tract=tract),
                        SynthesisConfig(), {})
    assert keys == ({"shift": semitones}, True)
