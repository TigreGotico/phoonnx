"""The LJSpeech Mixer-TTS models were trained with punctuation."""
import pytest

from phoonnx.config import PhonemeType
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


@pytest.mark.parametrize("arguments, kept", [
    ({}, True),
    ({"keep_punctuation": False}, False),
    ({"phoneme_type": PhonemeType.MANTOQ}, False),
    ({"phoneme_type": PhonemeType.MANTOQ, "keep_punctuation": True}, True),
])
def test_a_built_config_keeps_punctuation_by_language(arguments, kept):
    symbols = ["$", ";", ":", ",", ".", "!", "?", " ", "a", "ɪ"]
    assert voice_config_from_mixer(symbols, **arguments).keep_punctuation is kept
