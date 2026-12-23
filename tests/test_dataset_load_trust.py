"""A tensor file of a preprocessed dataset cannot run code while an engine trains.

``train.py`` runs ``trainer.fit`` inside ``trusting_torch_load``, because the
checkpoint of a resumed run holds pickled objects. The datasets read their
tensor files inside that same context.
"""
import json
import pickle

import pytest
import torch

from phoonnx_train.fastpitch.lightning import ForwardTTSDataset
from phoonnx_train.matcha.dataset import MatchaDataset
from phoonnx_train.mixertts.lightning import MixerTTSDataset
from phoonnx_train.rapido.dataset import RapidoDataset, latent_cache_path
from phoonnx_train.torch_compat import trusting_torch_load
from phoonnx_train.vits.dataset import PhoonnxDataset
from phoonnx_train.zipvoice.lightning import ZipVoiceDataset

SPECTROGRAM = {"mel_channels": 80, "filter_length": 1024, "sample_rate": 22050,
               "mel_fmin": 0.0, "mel_fmax": None}

# case: (the file that holds code, the dataset of a dataset.jsonl)
DATASETS = {
    "vits-audio": ("audio_norm_path", lambda jsonl, row: PhoonnxDataset([jsonl])),
    "vits-spectrogram": ("audio_spec_path", lambda jsonl, row: PhoonnxDataset([jsonl])),
    "yourtts-d-vector": ("d_vector_path", lambda jsonl, row: PhoonnxDataset([jsonl])),
    "fastpitch": ("audio_spec_path", lambda jsonl, row: ForwardTTSDataset([jsonl], **SPECTROGRAM)),
    "mixertts": ("audio_spec_path", lambda jsonl, row: MixerTTSDataset([jsonl], **SPECTROGRAM)),
    "matcha": ("audio_norm_path", lambda jsonl, row: MatchaDataset([jsonl])),
    "zipvoice": ("audio_norm_path", lambda jsonl, row: ZipVoiceDataset([jsonl], sample_rate=22050)),
    "rapido": ("latents", lambda jsonl, row: RapidoDataset([row], blank=None)),
}


class RunsCode:
    """Its pickle creates ``path`` when it is loaded."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return open, (self.path, "w")


def _dataset(folder, case, payload=None):
    """The dataset of ``case`` over one utterance; ``payload`` replaces the file the case names."""
    field, build = DATASETS[case]
    files = {
        "audio_norm_path": (folder / "a.pt", torch.rand(1, 22050) - 0.5),
        "audio_spec_path": (folder / "a.spec.pt", torch.rand(513, 86)),
        "d_vector_path": (folder / "a.dvec.pt", torch.rand(512)),
        "latents": (latent_cache_path(folder / "a.pt"), torch.rand(12, 64)),
    }
    for name, (path, tensor) in files.items():
        torch.save(payload if payload is not None and name == field else tensor, path)
    row = {"phoneme_ids": [1, 2, 3], **{name: str(path) for name, (path, _) in files.items() if name != "latents"}}
    jsonl = folder / "dataset.jsonl"
    jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return build(jsonl, row)


@pytest.mark.parametrize("case", DATASETS)
def test_training_reads_the_tensors_of_a_dataset(tmp_path, case):
    dataset = _dataset(tmp_path, case)

    with trusting_torch_load():
        dataset[0]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="TigreGotico/phoonnx#1524")
@pytest.mark.parametrize("case", DATASETS)
def test_training_does_not_run_the_code_in_a_dataset_file(tmp_path, case):
    ran = tmp_path / "ran"
    dataset = _dataset(tmp_path, case, payload=RunsCode(ran))

    with trusting_torch_load():
        try:
            dataset[0]
        except (pickle.UnpicklingError, AttributeError, TypeError):
            pass  # the loader refuses the file, or the dataset cannot use what the code returned

    assert not ran.exists()


def test_a_trusted_checkpoint_still_loads_its_objects(tmp_path):
    torch.save({"hyper_parameters": RunsCode(tmp_path / "ran")}, tmp_path / "own.ckpt")

    with trusting_torch_load():
        torch.load(tmp_path / "own.ckpt")
        torch.load(tmp_path / "own.ckpt", weights_only=None)  # what Lightning passes on a resume

    assert (tmp_path / "ran").exists()
