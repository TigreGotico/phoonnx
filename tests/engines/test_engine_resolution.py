"""An index engine reaches the adapter choice when config.json names none; training-only engines are refused."""
import types
import unittest
from pathlib import Path
from unittest import mock

import phoonnx.model_manager as mm
from phoonnx.engines.styletts2 import StyleTTS2Adapter
from phoonnx.model_manager import TTSModelInfo
from phoonnx.config import VoiceConfig
from phoonnx.engines.vits import VitsAdapter
from phoonnx.voice import TTSVoice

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
        with mock.patch.object(mm.LOG, "warning") as warning:
            _load("piper", config_engine="vits")
        warning.assert_not_called()

    def test_piper_label_with_a_vits_streaming_config_logs_no_warning(self):
        with mock.patch.object(mm.LOG, "warning") as warning:
            _load("piper", config_engine="vits_streaming")
        warning.assert_not_called()

    def test_vosk_label_with_a_vits_config_logs_no_warning(self):
        with mock.patch.object(mm.LOG, "warning") as warning:
            _load("vosk", config_engine="vits")
        warning.assert_not_called()

    def test_only_two_engines_that_split_to_stream_differ_silently(self):
        for listed, given, warnings in (("vosk", "vits_streaming", 0), ("vits", "vits_prior_split", 1),
                                        ("vits_streaming", "shami", 1)):
            info = TTSModelInfo(voice_id="x/voice", lang="en", model_url="http://h/m.onnx",
                                config_url="http://h/config.json", engine=listed,
                                phoneme_type="graphemes", alphabet="unicode")
            info.download_config = lambda: {**CONFIG, "engine": given}
            with self.subTest(listed=listed, given=given), mock.patch.object(mm.LOG, "warning") as warning:
                info.config
                self.assertEqual(warning.call_count, warnings)

    def test_an_unset_engine_gets_the_vits_adapter(self):
        config = VoiceConfig.from_dict(dict(CONFIG))
        config.engine = None
        voice = TTSVoice(config=config, session=_session())
        self.assertIs(type(voice.adapter), VitsAdapter)

    def test_a_real_mismatch_logs_one_warning_naming_both(self):
        with mock.patch.object(mm.LOG, "warning") as warning:
            _load("styletts2", config_engine="vits")
        self.assertEqual(warning.call_count, 1)
        self.assertEqual(warning.call_args.args[0],
                         "x/voice: the voice index lists engine styletts2, config.json gives vits; config.json wins")


if __name__ == "__main__":
    unittest.main()
