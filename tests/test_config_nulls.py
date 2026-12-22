import json

import pytest

from phoonnx.config import VoiceConfig
from phoonnx.model_manager import TTSModelInfo

NATIVE = {
    "phoonnx_version": "x", "engine": "vits", "phoneme_type": "graphemes", "alphabet": "unicode",
    "lang_code": "en", "audio": {"sample_rate": 22050}, "num_symbols": 40,
    "phoneme_id_map": {c: [i] for i, c in enumerate(" abc", 1)},
}
CANONICAL = {k: v for k, v in NATIVE.items() if k != "phoonnx_version"}
RAW_TEXT = {"engine": "neutts", "lang_code": "en"}
BUG = pytest.mark.xfail(strict=True, reason="TigreGotico/phoonnx#1479")


def _without(key):
    return {k: v for k, v in NATIVE.items() if k != key}


@pytest.mark.parametrize("config, field", [
    ({**NATIVE, "audio": None}, "audio"),
    ({**CANONICAL, "audio": None}, "audio"),
    pytest.param({**RAW_TEXT, "audio": None}, "audio", marks=BUG),
    ({**NATIVE, "audio": {"sample_rate": None}}, "audio.sample_rate"),
    ({**NATIVE, "num_speakers": None}, "num_speakers"),
    ({**NATIVE, "phoneme_type": None}, "phoneme_type"),
    ({**NATIVE, "blank_between": None}, "blank_between"),
    ({**NATIVE, "alphabet": None}, "alphabet"),
])
def test_a_null_required_field_raises_a_named_error(config, field):
    with pytest.raises(ValueError, match=f"config field {field} is null"):
        VoiceConfig.from_dict(config)


@BUG
@pytest.mark.parametrize("config", [_without("audio"), {**NATIVE, "audio": {}}])
def test_a_missing_sample_rate_raises_a_named_error(config):
    with pytest.raises(ValueError, match="config has no audio.sample_rate"):
        VoiceConfig.from_dict(config)


def test_a_raw_text_engine_gives_its_own_sample_rate():
    assert VoiceConfig.from_dict(dict(RAW_TEXT)).sample_rate == 24000


@pytest.mark.parametrize("config, rate", [pytest.param({"sampling_rate": 22050}, 22050, marks=BUG), ({}, 16000)])
def test_a_transformers_config_gives_its_sampling_rate(config, rate):
    # 16000 is the default of sampling_rate in transformers.VitsConfig
    assert VoiceConfig.from_dict(config, vocab={"_": 0, "a": 1}, phoneme_type="graphemes").sample_rate == rate


@pytest.mark.parametrize("config", [NATIVE, pytest.param(CANONICAL, marks=BUG)])
def test_a_null_inference_block_is_an_empty_block(config):
    assert VoiceConfig.from_dict({**config, "inference": None}).length_scale is None


@pytest.mark.parametrize("key, default", [("num_symbols", 256), ("num_langs", 1)])
def test_a_null_count_takes_the_absent_key_default(key, default):
    config = VoiceConfig.from_dict({**_without("num_symbols"), key: None})
    assert getattr(config, key) == default


@BUG
def test_the_error_of_an_index_voice_names_the_voice(monkeypatch):
    info = TTSModelInfo(voice_id="org/voice", model_url="https://example.org/model.onnx",
                        config_url="https://example.org/config.json", lang="en")
    monkeypatch.setattr(info, "download_config", lambda: json.loads(json.dumps(_without("audio"))))
    with pytest.raises(ValueError, match="org/voice: config has no audio.sample_rate"):
        info.config
