"""The published configs of the Larynx voices give the ids of Larynx. The test reads the network."""
import pytest

from phoonnx.model_manager import TTSModelManager
from tests.conftest import retry_download


@pytest.mark.parametrize("voice_id", [
    "larynx/en-us-ljspeech-glow_tts", "larynx/de-de-thorsten-glow_tts", "larynx/nl-rdh-glow_tts"])
def test_a_larynx_voice_has_the_word_separator_and_the_pauses(tmp_path, voice_id):
    manager = TTSModelManager(cache_path=str(tmp_path / "voices.json"))
    manager.merge_default_voices()
    config = retry_download(lambda: manager.voices[voice_id].download_config())
    ids = config["phoneme_id_map"]
    assert config["blank_word"] == "#" and config["add_blank_word"] and config["keep_punctuation"]
    assert ids[","] == [ids["#"], ids["|"]]
    assert ids["."] == [ids["#"], ids["‖"]]
