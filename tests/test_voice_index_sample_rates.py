"""A voice of the index has the sample rate that its source model states. The test reads the network."""
import pytest

from phoonnx.model_manager import TTSModelManager
from tests.conftest import retry_download

# sampling_rate in config.json of the source model on Hugging Face
SOURCE_RATES = {
    "hf_community/kakao-enterprise/vits-ljs": 22050,
    "hf_community/kakao-enterprise/vits-ljs-eng": 22050,
    "hf_community/ylacombe/vits_ljs_welsh_female_monospeaker": 22050,
}


@pytest.mark.parametrize("voice_id,rate", SOURCE_RATES.items())
def test_a_voice_has_the_sample_rate_of_its_source_model(tmp_path, voice_id, rate):
    manager = TTSModelManager(cache_path=str(tmp_path / "voices.json"))
    manager.merge_default_voices()
    assert retry_download(lambda: manager.voices[voice_id].config.sample_rate) == rate
