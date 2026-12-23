import json

import pytest

import phoonnx.voice
from phoonnx.config import VoiceConfig
from phoonnx.model_manager import TTSModelInfo

NATIVE = {
    "phoonnx_version": "x", "engine": "vits", "phoneme_type": "graphemes", "alphabet": "unicode",
    "lang_code": "en", "audio": {"sample_rate": 22050}, "num_symbols": 40,
    "phoneme_id_map": {c: [i] for i, c in enumerate(" abc", 1)},
}
CANONICAL = {k: v for k, v in NATIVE.items() if k != "phoonnx_version"}
RAW_TEXT = {"engine": "neutts", "lang_code": "en"}
VOCAB = {"_": 0, "a": 1}


def _without(key):
    return {k: v for k, v in NATIVE.items() if k != key}


@pytest.mark.parametrize("config, field", [
    ({**NATIVE, "audio": None}, "audio"),
    ({**CANONICAL, "audio": None}, "audio"),
    ({**RAW_TEXT, "audio": None}, "audio"),
    ({**NATIVE, "audio": {"sample_rate": None}}, "audio.sample_rate"),
    ({**NATIVE, "audio": {}, "sampling_rate": None}, "sampling_rate"),
    ({**NATIVE, "num_speakers": None}, "num_speakers"),
    ({**NATIVE, "phoneme_type": None}, "phoneme_type"),
    ({**NATIVE, "blank_between": None}, "blank_between"),
    ({**NATIVE, "alphabet": None}, "alphabet"),
])
def test_a_null_required_field_raises_a_named_error(config, field):
    with pytest.raises(ValueError, match=f"config field {field} is null"):
        VoiceConfig.from_dict(config)


@pytest.mark.parametrize("config", [_without("audio"), {**NATIVE, "audio": {}}])
def test_a_missing_sample_rate_raises_a_named_error(config):
    with pytest.raises(ValueError, match="config has no audio.sample_rate"):
        VoiceConfig.from_dict(config)


def test_a_raw_text_engine_gives_its_own_sample_rate():
    assert VoiceConfig.from_dict(dict(RAW_TEXT)).sample_rate == 24000


@pytest.mark.parametrize("config, rate", [
    ({"model_type": "vits", "sampling_rate": 22050}, 22050),
    ({"model_type": "vits"}, 16000),  # the default of sampling_rate in transformers.VitsConfig
    ({"engine": "transformers"}, 16000),
    ({"engine": "matcha", "sampling_rate": 44100}, 44100),
    ({"engine": "matcha", "audio": {"sample_rate": 22050}, "sampling_rate": 44100}, 22050),
    ({"model_type": "vits", "audio": {"sample_rate": 22050}}, 22050),
])
def test_a_config_with_a_vocab_gives_its_sample_rate(config, rate):
    assert VoiceConfig.from_dict(config, vocab=VOCAB, phoneme_type="graphemes").sample_rate == rate


@pytest.mark.parametrize("config", [{}, {"num_symbols": 2}, {"model_type": "matcha"}, {"engine": "matcha"},
                                    {"engine": "matcha", "model_type": "vits"}, {"engine": "vits"}])
def test_a_vocab_alone_gives_no_sample_rate(config):
    with pytest.raises(ValueError, match="config has no audio.sample_rate"):
        VoiceConfig.from_dict(config, vocab=VOCAB, phoneme_type="graphemes")


def test_a_tokens_file_alone_gives_no_sample_rate(tmp_path):
    tokens = tmp_path / "tokens.txt"
    tokens.write_text("_ 0\na 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="config has no audio.sample_rate"):
        VoiceConfig.from_dict({}, tokens_txt=str(tokens))
    config = {"model_type": "vits", "sampling_rate": 22050}
    assert VoiceConfig.from_dict(config, tokens_txt=str(tokens)).sample_rate == 22050


@pytest.mark.parametrize("config", [NATIVE, CANONICAL])
def test_a_null_inference_block_is_an_empty_block(config):
    assert VoiceConfig.from_dict({**config, "inference": None}).length_scale is None


@pytest.mark.parametrize("key, default", [("num_symbols", 256), ("num_langs", 1)])
def test_a_null_count_takes_the_absent_key_default(key, default):
    config = VoiceConfig.from_dict({**_without("num_symbols"), key: None})
    assert getattr(config, key) == default


def test_the_error_of_an_index_voice_names_the_voice(monkeypatch):
    info = TTSModelInfo(voice_id="org/voice", model_url="https://example.org/model.onnx",
                        config_url="https://example.org/config.json", lang="en")
    monkeypatch.setattr(info, "download_config", lambda: json.loads(json.dumps(_without("audio"))))
    with pytest.raises(ValueError, match="org/voice: config has no audio.sample_rate"):
        info.config


@pytest.mark.parametrize("engine", ["matcha", "vits", "piper", "phoonnx", "styletts2"])
@pytest.mark.parametrize("vocab", [None, VOCAB])
def test_an_index_voice_with_no_config_needs_a_sample_rate(engine, vocab):
    info = TTSModelInfo(voice_id="org/voice", model_url="https://example.org/model.onnx", lang="en",
                        engine=engine, vocab_override=vocab)
    with pytest.raises(ValueError, match="org/voice: config has no audio.sample_rate"):
        info.config


@pytest.fixture
def no_graph(monkeypatch):
    monkeypatch.setattr(phoonnx.voice, "make_session", lambda *args, **kwargs: None)
    monkeypatch.setattr(phoonnx.voice, "detect_engine", lambda **kwargs: None)


@pytest.mark.parametrize("name, content, error", [
    ("tokens.txt", b"\xff 0\n", UnicodeDecodeError),
    ("tokens.json", b"{", json.JSONDecodeError),
])
def test_an_unreadable_tokens_file_keeps_its_own_error(no_graph, tmp_path, name, content, error):
    (tmp_path / "voice.onnx.json").write_text(json.dumps({"pad": "_", "audio": {"sample_rate": 22050}}))
    (tmp_path / name).write_bytes(content)
    with pytest.raises(error):
        phoonnx.voice.TTSVoice.load(tmp_path / "voice.onnx", phonemes_txt=str(tmp_path / name))

    info = TTSModelInfo(voice_id="org/voice", model_url="https://example.org/model.onnx", lang="en",
                        config_url="https://example.org/config.json", tokens_url=f"https://example.org/{name}")
    info.download_config = lambda: {"pad": "_", "audio": {"sample_rate": 22050}}
    info.download_tokens_txt = lambda: None
    info.hub_path = lambda url: tmp_path / name
    with pytest.raises(error):
        info.config


def test_the_error_of_a_voice_file_names_the_config(no_graph, tmp_path):
    (tmp_path / "voice.onnx.json").write_text(json.dumps(_without("audio")))
    with pytest.raises(ValueError, match="voice.onnx.json: config has no audio.sample_rate"):
        phoonnx.voice.TTSVoice.load(tmp_path / "voice.onnx")
