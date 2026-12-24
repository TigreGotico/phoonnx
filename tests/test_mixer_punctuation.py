"""The LJSpeech Mixer-TTS models were trained with punctuation, and the Arabic models without it."""
import pytest

from phoonnx.engines.mixertts_config import voice_config_from_mixer
from phoonnx.model_manager import TTSModelManager
from tests.conftest import retry_download


@pytest.mark.parametrize("size", ["80", "128", "384"])
def test_the_ljspeech_voices_keep_punctuation(tmp_path, size):
    """The test reads config.json from the network."""
    manager = TTSModelManager(cache_path=str(tmp_path / "voices.json"))
    manager.merge_default_voices()
    voice = manager.voices[f"nipponjo/mixer-tts-ljspeech-{size}"]
    assert retry_download(lambda: voice.config.keep_punctuation) is True


@pytest.mark.parametrize("symbols, kept", [
    (["$", ";", ":", ",", ".", "!", "?", " ", "a", "ɪ"], True),
    (["_pad_", "_eos_", "_sil_", "_dbl_", "_+_", "<", "b"], False),
])
def test_a_config_keeps_punctuation_when_the_symbol_table_has_it(symbols, kept):
    assert voice_config_from_mixer(symbols).keep_punctuation is kept
