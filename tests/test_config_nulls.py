import pytest

from phoonnx.config import VoiceConfig

BASE = {
    "phoonnx_version": "x", "engine": "vits", "phoneme_type": "graphemes", "alphabet": "unicode",
    "lang_code": "en", "audio": {"sample_rate": 22050}, "num_symbols": 40,
    "phoneme_id_map": {c: [i] for i, c in enumerate(" abc", 1)},
}


def _without(key):
    return {k: v for k, v in BASE.items() if k != key}


@pytest.mark.parametrize("config, field", [
    ({**BASE, "audio": None}, "audio"),
    ({**BASE, "audio": {"sample_rate": None}}, "audio.sample_rate"),
    ({**BASE, "num_speakers": None}, "num_speakers"),
    ({**BASE, "phoneme_type": None}, "phoneme_type"),
    ({**BASE, "blank_between": None}, "blank_between"),
    ({**BASE, "alphabet": None}, "alphabet"),
])
def test_a_null_or_missing_required_field_raises_a_named_error(config, field):
    with pytest.raises(ValueError, match=field):
        VoiceConfig.from_dict(config)


def test_a_null_inference_block_is_an_empty_block():
    config = VoiceConfig.from_dict({**BASE, "inference": None})
    assert config.length_scale is None


@pytest.mark.parametrize("key, attr, default", [("num_symbols", "num_symbols", 256), ("num_langs", "num_langs", 1)])
def test_a_null_count_takes_the_absent_key_default(key, attr, default):
    config = VoiceConfig.from_dict({**_without("num_symbols"), key: None})
    assert getattr(config, attr) == default


@pytest.mark.parametrize("config", [_without("audio"), {**BASE, "audio": {}}])
def test_a_missing_sample_rate_keeps_the_default(config):
    assert VoiceConfig.from_dict(config).sample_rate == 16000
