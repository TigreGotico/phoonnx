"""The VITS exports read a checkpoint whose hyperparameters hold a ``Path``.

Piper before 1.5 wrote the dataset folder as a ``PosixPath``. ``torch.load`` refuses
such a file from torch 2.6 on, unless the caller trusts it. The models are tiny and run on the CPU.
"""
import json
import pickle
from pathlib import Path

import onnx
import pytest
import pytorch_lightning as pl
import torch

from phoonnx_train.engines import get_engine
from phoonnx_train.vits.lightning import VitsModel
from tests.phonevits_support import build_model as build_phonevits

TINY = dict(
    num_symbols=11, num_speakers=1, inter_channels=16, hidden_channels=16, filter_channels=32, n_heads=2,
    n_layers=1, resblock="2", resblock_kernel_sizes=(3,), resblock_dilation_sizes=((1, 3),),
    upsample_initial_channel=16, segment_size=2048, num_test_examples=0,
)
CONFIG = {
    "phoonnx_version": "1.0", "phoneme_type": "unicode", "alphabet": "unicode", "lang_code": "nl",
    "audio": {"sample_rate": 22050}, "num_symbols": 11, "num_speakers": 1,
    "phoneme_id_map": {"_": [0], "^": [1], "$": [2], **{c: [i + 3] for i, c in enumerate("abcdefgh")}},
}


def _checkpoint(model, path):
    model.hparams.dataset_dir = Path("/data/nl/mls/medium")
    trainer = pl.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
    trainer.strategy.connect(model)
    trainer.save_checkpoint(path)
    return path


@pytest.mark.xfail(strict=True, raises=pickle.UnpicklingError, reason="TigreGotico/phoonnx#1486")
@pytest.mark.parametrize("engine, conditioning", [
    ("vits", {}),
    ("yourtts", dict(external_speaker_embedding=True, speaker_embedding_dim=8, gin_channels=8, n_langs=2)),
])
def test_export_reads_a_checkpoint_with_a_path_in_its_hyperparameters(tmp_path, engine, conditioning):
    checkpoint = _checkpoint(VitsModel(dataset=None, **TINY, **conditioning), tmp_path / "piper.ckpt")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CONFIG), encoding="utf-8")
    out = tmp_path / "voice"
    out.mkdir()

    exported = get_engine(engine).export_onnx(checkpoint, config, out)

    onnx.checker.check_model(onnx.load(str(exported)))


@pytest.mark.xfail(strict=True, raises=pickle.UnpicklingError, reason="TigreGotico/phoonnx#1486")
def test_the_phonevits_export_loads_a_checkpoint_with_a_path_in_its_hyperparameters(tmp_path):
    model = build_phonevits()
    checkpoint = _checkpoint(model, tmp_path / "phonevits.ckpt")

    loaded = get_engine("phonevits")._load_for_export(checkpoint)

    saved = model.state_dict()
    assert all(torch.equal(value, saved[name]) for name, value in loaded.state_dict().items())
