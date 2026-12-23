"""A voice of the index has the sample rate that its source model states. The test reads the network."""
import huggingface_hub
import pytest

from phoonnx import model_manager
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


def test_a_cached_file_of_the_deleted_mirror_does_not_bring_back_the_old_rate(tmp_path, monkeypatch):
    folder = (tmp_path / "hub/models--Phoonnx--phoonnx-vits/snapshots"
              / "c0d756d3ddf45220865bdfbd1e0a29d08b0fbdfa/hf_community__kakao-enterprise__vits-ljs-eng")
    folder.mkdir(parents=True)
    (folder / "model.onnx").write_bytes(b"")
    (folder / "config.json").write_text('{"audio": {"sample_rate": 16000}}')
    monkeypatch.setattr(model_manager, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    manager = TTSModelManager(cache_path=str(tmp_path / "voices.json"))
    manager.merge_default_voices()
    voice = manager.voices["hf_community/kakao-enterprise/vits-ljs-eng"]
    assert retry_download(lambda: voice.config.sample_rate) == 22050
