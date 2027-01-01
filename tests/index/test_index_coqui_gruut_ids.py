"""The published configs of the Coqui gruut voices give the ids of Coqui TTS. The test reads the network."""
import pytest

from phoonnx.model_manager import TTSModelManager
from tests.conftest import retry_download


@pytest.mark.parametrize("voice_id", [
    "coqui/en-ljspeech-speedy-speech", "coqui/en-ljspeech-fast_pitch", "coqui/en-vctk-fast_pitch",
    "coqui-en-ljspeech-glow-tts", "coqui/de-thorsten-vits"])
def test_a_coqui_gruut_voice_keeps_punctuation_and_no_stress(tmp_path, voice_id):
    manager = TTSModelManager(cache_path=str(tmp_path / "voices.json"))
    manager.merge_default_voices()
    config = retry_download(lambda: manager.voices[voice_id].download_config())
    ids = config["phoneme_id_map"]
    assert config["keep_punctuation"]
    assert ids["ˈ"] == ids["ˌ"] == []
    assert ids[";"] == ids[","]
