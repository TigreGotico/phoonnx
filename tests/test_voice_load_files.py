"""TTSVoice.load reads the files that the caller names."""
import json
from unittest.mock import MagicMock, patch

from phoonnx.voice import TTSVoice

CONFIG = {"phoneme_type": "unicode", "alphabet": "unicode", "audio": {"sample_rate": 22050},
          "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3]}}


def test_the_vocab_file_gives_the_vocabulary(tmp_path):
    (tmp_path / "model.onnx.json").write_text(json.dumps(CONFIG))
    (tmp_path / "vocab.json").write_text(json.dumps({"_": 0, "z": 1}))
    with patch("phoonnx.loading.make_session", return_value=MagicMock()):
        voice = TTSVoice.load(tmp_path / "model.onnx", vocab_path=tmp_path / "vocab.json")
    assert voice.tokenizer.vocabulary.char2idx == {"_": 0, "z": 1}
