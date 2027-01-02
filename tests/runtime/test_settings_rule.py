"""The order of the engine settings, lowest first: the engine defaults (D), the config's ``inference``
scales (I), its ``engine_params`` (E), the scales of the call (S), its ``extra`` (X). A ``None`` above
the defaults is "not set". No model runs."""
import numpy as np
import pytest

from phoonnx.config import AudioPost, SynthesisConfig, VoiceConfig
from phoonnx.engines.base import AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.postprocess import pace_stretch
from phoonnx.request import build_request
from phoonnx.settings import call_settings, voice_settings
from phoonnx.voice import TTSVoice, Utterance
from tests.differential import voices

ABSENT = object()
CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode",
          "alphabet": "unicode", "lang_code": "en-US", "audio": {"sample_rate": 16000},
          "num_symbols": 8, "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3]}}
# the config's attribute for each scale of the ``inference`` block
SCALE_NAMES = ("noise_scale", "length_scale", "noise_w_scale")


def _config(inference=None, engine_params=None):
    config = VoiceConfig.from_dict(dict(CONFIG))
    for name in SCALE_NAMES:
        setattr(config, name, (inference or {}).get(name))
    config.engine_params = dict(engine_params or {})
    return config


def _check(result, key, expected):
    if expected is ABSENT:
        assert key not in result
    else:
        assert key in result
        assert result[key] == expected


def _length(value):
    return {"length_scale": value}


VOICE_ROWS = [
    pytest.param(_length(1.0), {}, {}, "length_scale", 1.0, id="1-default"),
    pytest.param(_length(1.0), _length(1.2), {}, "length_scale", 1.2, id="2-inference"),
    pytest.param(_length(1.0), _length(1.2), _length(1.4), "length_scale", 1.4, id="3-engine-params"),
    pytest.param(_length(1.0), _length(None), _length(1.4), "length_scale", 1.4, id="4-inference-none"),
    pytest.param(_length(1.0), _length(1.2), _length(None), "length_scale", 1.2, id="5-engine-params-none"),
    pytest.param(_length(1.0), {}, _length(None), "length_scale", 1.0, id="6-none-over-default"),
    pytest.param({}, _length(None), {}, "length_scale", ABSENT, id="7-no-key"),
    pytest.param({"style": None}, {}, {}, "style", None, id="8-none-default-stays"),
    pytest.param({"style": None}, {}, {"style": "a"}, "style", "a", id="9-over-none-default"),
    pytest.param({}, {}, {"other": None}, "other", ABSENT, id="10-none-adds-no-key"),
    pytest.param({"noise_scale": 0.1}, {"noise_scale": 0.2}, {"noise_scale": None}, "noise_scale", 0.2,
                 id="11-noise-scale"),
    pytest.param({"noise_w_scale": 0.5}, {"noise_w_scale": None}, {"noise_w_scale": 0.7}, "noise_w_scale", 0.7,
                 id="11-noise-w-scale"),
]


@pytest.mark.parametrize("defaults, inference, engine_params, key, expected", VOICE_ROWS)
def test_voice_settings(defaults, inference, engine_params, key, expected):
    _check(voice_settings(_config(inference, engine_params), defaults), key, expected)


# on top of D 1.0, I 1.2, E 1.4
CALL_ROWS = [
    pytest.param({}, None, {}, {"length_scale": 1.4}, id="12-voice"),
    pytest.param({}, 1.6, {}, {"length_scale": 1.6}, id="13-call-scale"),
    pytest.param({}, 1.6, _length(1.8), {"length_scale": 1.8}, id="14-extra"),
    pytest.param({}, 1.6, _length(None), {"length_scale": 1.6}, id="15-extra-none-over-scale"),
    pytest.param({}, None, _length(None), {"length_scale": 1.4}, id="16-extra-none"),
    pytest.param({}, None, {"speed": 2.0}, {"speed": 2.0, "length_scale": 1.4}, id="17-extra-key"),
    pytest.param({"speed": 1.1}, None, {"speed": None}, {"speed": 1.1}, id="18-extra-none-engine-params"),
]


@pytest.mark.parametrize("engine_params, scale, extra, expected", CALL_ROWS)
def test_call_settings(engine_params, scale, extra, expected):
    config = _config(_length(1.2), {**_length(1.4), **engine_params})
    result = call_settings(config, _length(1.0), SynthesisConfig(length_scale=scale, extra=extra))
    for key, value in expected.items():
        _check(result, key, value)


def test_the_result_is_a_new_dict():  # row 19
    config = _config(engine_params={"speed": 1.1})
    syn_config = SynthesisConfig(extra={"style": "a"})
    defaults = {"length_scale": 1.0}
    for result in (voice_settings(config, defaults), call_settings(config, defaults, syn_config)):
        result.update(speed=9, style="b", length_scale=9)
    assert config.engine_params == {"speed": 1.1}
    assert syn_config.extra == {"style": "a"}
    assert defaults == {"length_scale": 1.0}


class _Engine(VitsAdapter):
    """Records the params of each call; its default length scale is 1.0."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def default_params(self):
        return {"length_scale": 1.0}

    def synthesize(self, request, session):
        self.seen.append(dict(request.params))
        return AdapterSynthesisResult(audio=np.zeros(1600, dtype=np.float32))


class _NoPace(_Engine):
    PACE_CONTROL = False


class _Voice(TTSVoice):
    frontend = None  # no phonemizer: the SSML document here holds no say-as


def _voice(adapter):
    voice = _Voice.__new__(_Voice)  # no session or phonemizer: the engine call is faked
    voice.config, voice.adapter, voice.session, voice.model_path = _config(), adapter, None, None
    return voice


def test_a_none_in_engine_params_keeps_the_length_scale_of_the_request():  # row 20
    request = build_request(_config(engine_params=_length(None)), _Engine(), [3], SynthesisConfig(),
                            defaults=_length(1.0))
    assert request.params["length_scale"] == 1.0


def test_a_none_in_extra_leaves_the_stretch_to_the_scale_of_the_call():  # row 21
    call = SynthesisConfig(length_scale=1.5, extra=_length(None), audio=AudioPost(stretch_pace=True))
    assert pace_stretch(_voice(_NoPace()), call) == 1.5


def _sent(call, rate):
    """The params of each engine call for one word at *rate*."""
    voice = _voice(_Engine())
    voice.prepare = lambda text, config: iter([Utterance(text="a", symbols=("a",), ids=(3,))])
    list(voice.synthesize_ssml(f'<speak><prosody rate="{rate}">a</prosody></speak>', call))
    return voice.adapter.seen


def test_a_rate_of_ssml_is_relative_to_the_length_scale_in_extra():  # row 22
    sent = _sent(SynthesisConfig(extra=_length(2.0)), "200%")
    assert [params["length_scale"] for params in sent] == [1.0]


@pytest.mark.parametrize("call, rate, expected", [
    # on dev: 2.0
    pytest.param(SynthesisConfig(extra=_length(2.0)), "100%", {"length_scale": 2.0}, id="22b-no-rate"),
    # on dev: None
    pytest.param(SynthesisConfig(length_scale=1.5, extra=_length(None)), "200%", {"length_scale": 0.75},
                 id="22c-extra-none"),
    # on dev: length_scale 2.0, other 7
    pytest.param(SynthesisConfig(extra={**_length(2.0), "other": 7}), "200%", {"length_scale": 1.0, "other": 7},
                 id="22d-other-keys-stay"),
])
def test_the_pieces_of_ssml_carry_the_length_of_the_call(call, rate, expected):
    sent = _sent(call, rate)
    assert len(sent) == 1
    for key, value in expected.items():
        assert sent[0][key] == value


class _Speed(_Engine):
    """An engine with a speed key of its own."""

    def length_scale_params(self, length_scale):
        return {"speed": 1.0 / length_scale}


@pytest.mark.parametrize("engine_params, extra", [
    # on dev, both rows: a speed of None
    pytest.param({"speed": None}, {}, id="23-none-in-engine-params"),
    pytest.param({}, {"speed": None}, id="24-none-in-extra"),
])
def test_a_none_names_no_speed_key(engine_params, extra):
    call = SynthesisConfig(length_scale=2.0, extra=extra)
    request = build_request(_config(engine_params=engine_params), _Speed(), [3], call, defaults=_length(1.0))
    assert request.params["speed"] == 0.5


class _Stretched(_Speed):
    PACE_BY_STRETCH = True


def test_a_none_speed_in_extra_leaves_the_stretch_on():  # row 24, the stretch; on dev: 1.0
    call = SynthesisConfig(length_scale=1.5, extra={"speed": None}, audio=AudioPost(stretch_pace=True))
    assert pace_stretch(_voice(_Stretched()), call) == 1.5


def test_a_loaded_voice_drops_a_none_of_engine_params(tmp_path):
    model, config = voices.vits_unset(tmp_path)
    voice = TTSVoice.load(model, config)
    assert "length_scale" not in voice.config.engine_params


class _Configured(_Engine):
    """Records the ``engine_params`` that ``configure`` reads."""

    def configure(self, voice_config):
        self.configured = dict(voice_config.engine_params)


def test_configure_does_not_see_a_none_of_engine_params():
    config = _config(engine_params={"speed": None, "steps": 4})
    voice = TTSVoice(config=config, session=None, adapter=_Configured())
    assert "steps" in voice.adapter.configured
    assert "speed" not in voice.adapter.configured


class _NoLength(_Engine):
    def default_params(self):
        return {}


def test_a_none_in_extra_gives_ssml_no_length_scale():
    voice = _voice(_NoLength())
    voice.prepare = lambda text, config: iter([Utterance(text="a", symbols=("a",), ids=(3,))])
    list(voice.synthesize_ssml("<speak>a</speak>", SynthesisConfig(extra=_length(None))))
    assert len(voice.adapter.seen) == 1
    assert "length_scale" not in voice.adapter.seen[0]


class _Levelled(_Engine):
    """Records the params that ``output_gain`` gets; ``level`` is set by its defaults only."""

    def __init__(self):
        super().__init__()
        self.levelled = []

    def default_params(self):
        return {"level": 3}

    def output_gain(self, params):
        self.levelled.append(dict(params))
        return 1.0


def test_render_gives_the_engine_defaults_to_the_output_gain():
    voice = _voice(_Levelled())
    voice.render(Utterance(text="a", symbols=("a",), ids=(3,)), SynthesisConfig())
    assert [params["level"] for params in voice.adapter.levelled] == [3]


def test_stream_gives_the_engine_defaults_to_the_output_gain():
    voice = _voice(_Levelled())
    voice.prepare = lambda text, config: iter([Utterance(text="a", symbols=("a",), ids=(3,))])
    assert len(list(voice.stream("a", SynthesisConfig(audio=AudioPost(normalize=False))))) == 1
    assert [params["level"] for params in voice.adapter.levelled] == [3]


# The ``inference`` block and the fields of a call hold the scales only; ``engine_params`` and
# ``extra`` hold any key. Each level sets its value over 1.5 of the level below.
FALSY_ROWS = [
    pytest.param(level, key, value, id=f"{level}-{value!r}")
    for level, scale_only in (("inference", True), ("engine_params", False), ("call", True), ("extra", False))
    for value in (0, 0.0, False, "")
    for key in ["style" if not scale_only and (value is False or value == "") else "length_scale"]
]


@pytest.mark.parametrize("level, key, value", FALSY_ROWS)
def test_a_falsy_value_replaces_the_level_below(level, key, value):
    below = {key: 1.5}
    defaults, inference, engine_params, call = below, {}, {}, {}
    if level == "inference":
        inference = {key: value}
    elif level == "engine_params":
        engine_params = {key: value}
    elif level == "call":
        engine_params, call = below, {key: value}
    else:
        engine_params, call = below, {"extra": {key: value}}
    result = call_settings(_config(inference, engine_params), defaults, SynthesisConfig(**call))
    assert result[key] == value
    assert type(result[key]) is type(value)
