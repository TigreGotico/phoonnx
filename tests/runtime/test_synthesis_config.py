"""``SynthesisConfig`` groups its settings in ``stages``, ``audio`` and ``reference``."""
import dataclasses
from unittest.mock import patch

import numpy as np
import pytest
from scriptconv.frontend import Chunk, Stages

import phoonnx.version
from phoonnx.config import Alphabet, AudioPost, SpeakerReference, SynthesisConfig, VoiceConfig
from phoonnx.encoders import stages_of
from phoonnx.engines.magpie import MagpieAdapter
from phoonnx.request import build_request
from phoonnx.voice import TTSVoice


def test_the_groups_take_their_fields():
    config = SynthesisConfig(
        stages=Stages(diacritize=True, chunk="clause"), speaker="p225", language="pt",
        length_scale=1.1, reference=SpeakerReference(audio="me.wav", text="olá", lang="pt"),
        extra={"seed": 1}, audio=AudioPost(normalize=False, volume=0.5),
        phonetic_spellings=False, input_alphabet=Alphabet.IPA)
    assert config.stages.chunk == Chunk.CLAUSE
    assert config.reference.text == "olá"


def test_an_unknown_keyword_is_a_type_error():
    with pytest.raises(TypeError, match="'speed'"):
        SynthesisConfig(speed=2)


def test_a_positional_argument_is_a_type_error():
    with pytest.raises(TypeError, match="positional"):
        SynthesisConfig(Stages())


def test_the_config_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        SynthesisConfig().speaker = 1


def test_to_dict_and_from_dict_round_trip():
    config = SynthesisConfig(
        stages=Stages(diacritize=False, diacritizer_model="rawi", chunk="paragraph", lang="pt-PT"),
        speaker=2, language="pt", noise_scale=0.5, temperature=0.7,
        reference=SpeakerReference(audio="me.wav", text="olá", lang="pt"), extra={"seed": 3},
        audio=AudioPost(target_loudness=-16.0, voice_conversion=SpeakerReference(audio="t.wav"),
                        voice_conversion_engine="knnvc"),
        phonetic_spellings=False, input_alphabet=Alphabet.IPA)
    data = config.to_dict()
    assert data["stages"]["chunk"] == "paragraph" and data["input_alphabet"] == "ipa"
    assert data["audio"]["voice_conversion"] == {"audio": "t.wav", "text": None, "lang": None}
    assert SynthesisConfig.from_dict(data) == config


def test_a_language_code_sets_the_stage_language():
    assert stages_of(SynthesisConfig(language="pt-PT")).lang == "pt-PT"
    assert stages_of(SynthesisConfig(language="pt-PT", stages=Stages(lang="en"))).lang == "en"
    assert stages_of(SynthesisConfig(language=1)).lang is None


def _build(voice, syn_config):
    return build_request(voice.config, voice.adapter, [3], syn_config, defaults=voice._engine_defaults)


def _voice(speaker_names=False):
    """A voice whose engine has speaker names of its own when *speaker_names* is set, as Magpie has."""
    config = VoiceConfig.from_dict({
        "phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode", "alphabet": "unicode",
        "lang_code": "pt-PT", "audio": {"sample_rate": 16000}, "num_symbols": 8, "num_speakers": 3,
        "speaker_id_map": {"ana": 0, "rui": 2}, "num_langs": 2, "lang_id_map": {"pt": 0, "en": 1},
        "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3]}})
    voice = TTSVoice.__new__(TTSVoice)
    voice.config, voice.adapter, voice.session = config, None, None
    voice.adapter = type("Adapter", (), {"default_params": lambda self: {},
                                         "length_scale_params": lambda self, scale: {},
                                         "SPEAKER_NAMES": speaker_names})()
    return voice


def test_a_speaker_name_and_a_language_code_reach_the_engine_as_ids():
    request = _build(_voice(), SynthesisConfig(speaker="rui", language="en"))
    assert (request.speaker_id, request.language_id) == (2, 1)
    np.testing.assert_array_equal(request.phoneme_ids, [[3]])


def test_an_unknown_speaker_name_fails_before_the_engine_request():
    with pytest.raises(ValueError, match=r"no speaker 'Leo'.*\['ana', 'rui'\]"):
        _build(_voice(), SynthesisConfig(speaker="Leo"))


def test_an_unknown_language_code_fails_before_the_text_is_read():
    with patch("phoonnx.reading.inline_blocks") as read:
        with pytest.raises(ValueError, match=r"no language 'Jason'.*\['en', 'pt'\]"):
            list(_voice().prepare("a", SynthesisConfig(language="Jason")))
    read.assert_not_called()


def test_a_speaker_id_and_a_language_id_pass_through():
    request = _build(_voice(), SynthesisConfig(speaker=1, language=0))
    assert (request.speaker_id, request.language_id) == (1, 0)


def _digit_named_voice():
    voice = _voice()
    voice.config = dataclasses.replace(voice.config, speaker_id_map={"40": 6, "5": 0, "ana": 1})
    return voice


def _magpie_speaker(request):
    from phoonnx.engines.base import AdapterSynthesisRequest
    from tests.engines.test_magpie import _adapter  # speakers {"Aria": 0, "Leo": 1}
    return _adapter()._resolve_speaker(AdapterSynthesisRequest(
        phoneme_ids=np.zeros((1, 1), np.int64), phoneme_lengths=np.array([1]), speaker_id=request.speaker_id))


def test_a_speaker_name_that_the_voice_map_lacks_reaches_the_engine():
    request = _build(_voice(speaker_names=MagpieAdapter.SPEAKER_NAMES), SynthesisConfig(speaker="Leo"))
    assert request.speaker_id == "Leo"
    assert _magpie_speaker(request) == 1


def test_the_engine_refuses_a_name_it_does_not_have():
    with pytest.raises(ValueError, match="no voice"):
        _magpie_speaker(_build(_voice(speaker_names=MagpieAdapter.SPEAKER_NAMES), SynthesisConfig(speaker="zé")))


def test_the_speaker_field_reads_a_name_in_the_voice_map():
    assert _build(_digit_named_voice(), SynthesisConfig(speaker="40")).speaker_id == 6


def _full_config():
    return SynthesisConfig(
        stages=Stages(diacritize=False, diacritizer_model="rawi", chunk="paragraph", lang="pt-PT", normalize=True),
        speaker="ana", language="pt", length_scale=1.2, noise_scale=0.5, noise_w_scale=0.4, temperature=0.7,
        top_p=0.9, exaggeration=0.5, reference=SpeakerReference(audio="me.wav", text="olá", lang="pt"),
        extra={"seed": 3}, audio=AudioPost(normalize=False, target_loudness=-16.0, volume=0.8,
                                          super_resolution=True, super_resolution_model="novasr",
                                          voice_conversion=SpeakerReference(audio="t.wav"),
                                          voice_conversion_engine="knnvc"),
        phonetic_spellings=False, input_alphabet=Alphabet.IPA, hooks=["my-hook"])


def test_the_asdict_of_a_config_builds_the_same_config():
    config = _full_config()
    assert SynthesisConfig(**dataclasses.asdict(config)) == config


def test_to_dict_of_a_full_config_fits_the_schema():
    import json
    from pathlib import Path

    import jsonschema

    schema = json.loads((Path(phoonnx.version.__file__).parent / "synthesis_config.schema.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    data = _full_config().to_dict()
    jsonschema.validate(json.loads(json.dumps(data)), schema)
    assert set(data) == set(schema["properties"])
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"speaker_id": 1}, schema)


@pytest.mark.parametrize("field", ["speaker", "language"])
def test_the_schema_and_the_constructor_agree_on_an_id_or_a_name(field):
    import json
    from pathlib import Path

    import jsonschema

    schema = json.loads((Path(phoonnx.version.__file__).parent / "synthesis_config.schema.json").read_text())
    for value in (1, "name"):
        jsonschema.validate({field: value}, schema)
        assert getattr(SynthesisConfig(**{field: value}), field) == value
    # 1.0 is not here: JSON Schema counts it as an integer, and the constructor refuses it.
    for value in (1.5, True):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({field: value}, schema)
        with pytest.raises(TypeError, match=field):
            SynthesisConfig(**{field: value})


def test_a_reference_with_samples_has_no_plain_data_form():
    config = SynthesisConfig(reference=SpeakerReference(audio=(np.zeros(4), 16000)))
    with pytest.raises(ValueError, match="path or URL"):
        config.to_dict()
