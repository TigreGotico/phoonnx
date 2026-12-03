"""An index engine reaches the adapter choice when config.json names none; training-only engines are refused."""
import logging
import types
import unittest
from pathlib import Path
from unittest import mock

import phoonnx.model_manager as mm
from phoonnx.engines.styletts2 import StyleTTS2Adapter
from phoonnx.model_manager import TTSModelInfo

CONFIG = {"phoneme_type": "graphemes", "alphabet": "unicode", "audio": {"sample_rate": 24000},
          "num_symbols": 40, "phoneme_id_map": {c: [i] for i, c in enumerate(" abc", 1)}}


def _session():
    return types.SimpleNamespace(get_inputs=lambda: [], get_outputs=lambda: [], get_providers=lambda: [])


def _load(index_engine, config_engine=None):
    """Load an index entry with a fake session, and return the voice."""
    config = dict(CONFIG)
    if config_engine:
        config["engine"] = config_engine
    info = TTSModelInfo(voice_id="x/voice", lang="en", model_url="http://h/m.onnx",
                        config_url="http://h/config.json", engine=index_engine,
                        phoneme_type="graphemes", alphabet="unicode")
    info.download_config = lambda: dict(config)
    info.download_model = lambda: "m.onnx"
    info.hub_path = lambda url: Path("/hub/config.json")
    with mock.patch.object(mm, "make_session", return_value=_session()), \
            mock.patch.object(mm, "check_num_symbols"), \
            mock.patch.object(StyleTTS2Adapter, "configure"):
        return info.load()


class TestIndexEngine(unittest.TestCase):
    def test_index_engine_is_used_when_config_names_none(self):
        voice = _load("styletts2")
        self.assertIsInstance(voice.adapter, StyleTTS2Adapter)
        self.assertEqual(voice.config.engine.value, "styletts2")

    def test_training_only_index_engine_raises_the_load_refusal(self):
        with self.assertRaisesRegex(ValueError, "The 'phonevits' engine has no inference adapter"):
            _load("phonevits")

    def test_vits_family_labels_log_no_warning(self):
        with self.assertNoLogs(mm.LOG.name, level=logging.WARNING):
            _load("piper", config_engine="vits")

    def test_a_real_mismatch_logs_one_warning_naming_both(self):
        with self.assertLogs(mm.LOG.name, level=logging.WARNING) as logs:
            _load("styletts2", config_engine="vits")
        engine_lines = [m for m in logs.output if "lists engine" in m]
        self.assertEqual(len(engine_lines), 1)
        self.assertIn("styletts2", engine_lines[0])
        self.assertIn("config.json gives vits", engine_lines[0])


if __name__ == "__main__":
    unittest.main()
