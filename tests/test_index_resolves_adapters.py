"""Every voice-index entry must resolve to an adapter class, with no download.

The test runs the real ``TTSVoice.__post_init__`` engine rule on each entry. The
lookup stays real; only the adapter instance is a mock, so no ONNX session loads.
"""
import json
import unittest
from types import SimpleNamespace
from typing import Dict, List, Tuple
from unittest.mock import MagicMock, patch

from phoonnx import voice
from phoonnx.config import Engine
from phoonnx.engines import get_adapter
from phoonnx.engines.base import BaseOnnxAdapter
from phoonnx.engines.vits import VitsAdapter
from phoonnx.model_manager import TTSModelManager


def _resolve(index: Dict[str, dict]) -> Tuple[int, List[str]]:
    """Return the count of entries that resolve, and one line per entry that does not."""
    def adapter_mock(name):
        return MagicMock(spec=type(get_adapter(name)))

    def no_detection(**kwargs):
        raise LookupError(f"no adapter for engine {kwargs['config']['engine']!r}")

    resolved, failures = 0, []
    with patch.object(voice, "get_adapter", side_effect=adapter_mock), \
            patch.object(voice, "detect_engine", side_effect=no_detection), \
            patch.object(voice.PhoneticSpellings, "from_lang", side_effect=FileNotFoundError), \
            patch.object(voice.TTSVoice, "_start_provenance_check", return_value=None), \
            patch.object(voice.TTSVoice, "_check_revision_packages", return_value=None):
        for voice_id, entry in index.items():
            try:
                config = SimpleNamespace(lang_code=entry["lang"], engine=Engine(entry["engine"]))
                tts = voice.TTSVoice(session=None, config=config, phonemizer=MagicMock())
            except (ValueError, LookupError) as e:
                failures.append(f"{voice_id}: {e}")
                continue
            if isinstance(tts.adapter, BaseOnnxAdapter):
                resolved += 1
            else:
                failures.append(f"{voice_id}: adapter {type(tts.adapter).__name__}")
    return resolved, failures


class TestIndexResolvesAdapters(unittest.TestCase):

    def test_every_index_entry_resolves_to_an_adapter_class(self):
        index = {}
        for path in TTSModelManager.voice_index_files():
            with open(path, encoding="utf-8") as f:
                index.update({f"{path.name}:{k}": v for k, v in json.load(f).items()})
        resolved, failures = _resolve(index)
        print(f"entries in {len(index)}, resolved {resolved}")
        self.assertEqual(failures, [], "\n".join(failures))
        self.assertEqual(resolved, len(index))

    def test_an_unknown_engine_fails(self):
        index = {
            "good": {"lang": "en-US", "engine": "piper"},
            "bad": {"lang": "en-US", "engine": "nonexistent"},
        }
        resolved, failures = _resolve(index)
        self.assertEqual(resolved, 1)
        self.assertEqual(len(failures), 1)
        self.assertTrue(failures[0].startswith("bad: "))

    def test_vosk_resolves_through_the_registry(self):
        with patch.object(voice, "get_adapter", wraps=get_adapter) as lookup, \
                patch.object(voice.PhoneticSpellings, "from_lang", side_effect=FileNotFoundError), \
                patch.object(voice.TTSVoice, "_start_provenance_check", return_value=None), \
                patch.object(voice.TTSVoice, "_check_revision_packages", return_value=None), \
                patch.object(VitsAdapter, "configure"):
            config = SimpleNamespace(lang_code="en-US", engine=Engine("vosk"))
            tts = voice.TTSVoice(session=None, config=config, phonemizer=MagicMock())
        lookup.assert_called_once_with("vosk")
        self.assertIs(type(tts.adapter), VitsAdapter)


if __name__ == "__main__":
    unittest.main()
