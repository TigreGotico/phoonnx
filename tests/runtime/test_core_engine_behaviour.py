"""The engine a loaded voice gets, and the files the model manager reads, for an engine
with a need of its own and for one with the default."""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from phoonnx.config import Engine, VoiceConfig
from phoonnx.engines.vits import VitsAdapter
from phoonnx.engines.xvits import XVitsAdapter
from phoonnx.model_manager import TTSModelInfo
from phoonnx.voice import TTSVoice

CONFIG = {"phoneme_type": "unicode", "alphabet": "unicode", "audio": {"sample_rate": 22050},
          "phoneme_id_map": {"_": [0], "a": [1]}}
URL = "https://example.org/org/voice"


@pytest.mark.parametrize("adapter_cls", [XVitsAdapter, VitsAdapter])
def test_the_engine_of_a_loaded_voice(tmp_path, adapter_cls):
    (tmp_path / "model.onnx.json").write_text(json.dumps(CONFIG))
    with patch("phoonnx.loading.make_session", return_value=MagicMock()), \
            patch("phoonnx.loading.detect_engine", return_value=adapter_cls()), \
            patch.object(adapter_cls, "configure"):
        voice = TTSVoice.load(tmp_path / "model.onnx")
    if adapter_cls is XVitsAdapter:
        assert voice.config.engine is Engine.XVITS
    else:
        own = VoiceConfig.from_dict(dict(CONFIG)).engine
        assert own is not Engine.XVITS
        assert voice.config.engine is own


class _Stop(Exception):
    pass


def _info(index_engine, config_engine):
    """An index entry whose file reads are mocks that record their calls."""
    info = TTSModelInfo(voice_id="org/voice", lang="en", model_url=f"{URL}/model.onnx",
                        config_url=f"{URL}/config.json", tokenizer_config_url=f"{URL}/tokenizer.json",
                        vocab_url=f"{URL}/vocab.json", engine=index_engine, lang_tokens={"en": "x"})
    config = dict(CONFIG)
    if config_engine:
        config["engine"] = config_engine
    info.download_config = lambda: config
    info.hub_path = MagicMock(return_value=Path("/cache/tokenizer.json"))
    info.download_vocab = MagicMock(return_value={"a": 1})
    info.download_tokenizer_config = MagicMock(return_value={})
    return info


# (engine of the index entry, engine of the config.json, reads tokenizer.json)
CASES = [("chatterbox", None, True), (None, "chatterbox", True),
         ("chatterbox", "chatterbox", True), ("vits", "vits", False),
         (None, "piper", False), (None, None, False)]


@pytest.mark.parametrize("index_engine, config_engine, tokenizer_json", CASES)
def test_the_tokenizer_files_of_a_voice_config(index_engine, config_engine, tokenizer_json):
    info = _info(index_engine, config_engine)
    with patch("phoonnx.model_manager.VoiceConfig.from_dict", side_effect=_Stop) as from_dict, \
            pytest.raises(_Stop):
        info.config
    options = from_dict.call_args.kwargs
    if tokenizer_json:
        assert options["bpe_tokenizer_json"] == "/cache/tokenizer.json"
        assert options["lang_tokens"] == {"en": "x"}
        assert "vocab" not in options
        info.download_vocab.assert_not_called()
    else:
        assert options["vocab"] == {"a": 1}
        assert "bpe_tokenizer_json" not in options
        assert "lang_tokens" not in options
        info.hub_path.assert_not_called()


@pytest.mark.parametrize("index_engine, config_engine, tokenizer_json", CASES)
def test_the_files_download_all_reads(index_engine, config_engine, tokenizer_json):
    info = _info(index_engine, config_engine)
    info.download_model = MagicMock(return_value=Path("/cache/model.onnx"))
    info.download_dictionary = MagicMock(return_value=None)
    info.engine_params = MagicMock(return_value={})
    info.download_all()
    if tokenizer_json:
        info.hub_path.assert_called_once_with(f"{URL}/tokenizer.json")
        info.download_vocab.assert_not_called()
        info.download_tokenizer_config.assert_not_called()
    else:
        info.hub_path.assert_not_called()
        info.download_vocab.assert_called_once_with()
        info.download_tokenizer_config.assert_called_once_with()
