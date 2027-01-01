"""The VITS exports read a checkpoint whose hyperparameters hold a ``Path``.

The ``piper_train`` package of rhasspy/piper wrote the dataset folder as a ``PosixPath``.
Lightning leaves the ``weights_only`` default of ``torch.load`` on, and it refuses that class.
The models are tiny and run on the CPU.
"""
import json
import pathlib
import pickle
import sys
import tempfile
from pathlib import Path, PosixPath

import onnx
import pytest
import pytorch_lightning as pl
import torch

from phoonnx_train.engines import get_engine
from phoonnx_train.torch_compat import allowing_saved_paths
from phoonnx_train.vits.lightning import VitsModel
from tests.train.phonevits_support import build_model as build_phonevits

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


ENGINES = pytest.mark.parametrize("engine, conditioning", [
    ("vits", {}),
    ("yourtts", dict(external_speaker_embedding=True, speaker_embedding_dim=8, gin_channels=8, n_langs=2)),
])


class _MakesFolder:
    """Its pickle calls ``tempfile.mkdtemp``, as a hostile checkpoint calls a command.

    torch refuses the functions of ``os`` even when they are on the allow-list,
    so a call to one of them does not test the list."""

    def __init__(self, parent):
        self.parent = str(parent)

    def __reduce__(self):
        return tempfile.mkdtemp, ("", "made_by_the_checkpoint", self.parent)


def _checkpoint(model, path, dataset_dir=Path("/data/nl/mls/medium")):
    model.hparams.dataset_dir = dataset_dir
    trainer = pl.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
    trainer.strategy.connect(model)
    trainer.save_checkpoint(path)
    return path


@ENGINES
def test_export_reads_a_checkpoint_with_a_path_in_its_hyperparameters(tmp_path, engine, conditioning):
    checkpoint = _checkpoint(VitsModel(dataset=None, **TINY, **conditioning), tmp_path / "piper.ckpt")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CONFIG), encoding="utf-8")
    out = tmp_path / "voice"
    out.mkdir()

    exported = get_engine(engine).export_onnx(checkpoint, config, out)

    onnx.checker.check_model(onnx.load(str(exported)))


@ENGINES
def test_export_refuses_a_checkpoint_that_calls_a_function(tmp_path, engine, conditioning):
    model = VitsModel(dataset=None, **TINY, **conditioning)
    checkpoint = _checkpoint(model, tmp_path / "hostile.ckpt", _MakesFolder(tmp_path))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CONFIG), encoding="utf-8")

    with pytest.raises(pickle.UnpicklingError):
        get_engine(engine).export_onnx(checkpoint, config, tmp_path)

    assert not list(tmp_path.glob("made_by_the_checkpoint*"))


@pytest.mark.parametrize("module", ["pathlib", "pathlib._local"])
def test_a_saved_path_loads_under_each_module_name_that_python_pickles(tmp_path, monkeypatch, module):
    monkeypatch.setattr(PosixPath, "__module__", module)
    monkeypatch.setitem(sys.modules, module, pathlib)
    torch.save({"dataset_dir": PosixPath("/data")}, tmp_path / "path.ckpt")
    monkeypatch.undo()

    with allowing_saved_paths():
        assert torch.load(tmp_path / "path.ckpt", weights_only=True) == {"dataset_dir": PosixPath("/data")}


def test_the_phonevits_export_loads_a_checkpoint_with_a_path_in_its_hyperparameters(tmp_path):
    model = build_phonevits()
    checkpoint = _checkpoint(model, tmp_path / "phonevits.ckpt")

    loaded = get_engine("phonevits")._load_for_export(checkpoint)

    saved = model.state_dict()
    assert all(torch.equal(value, saved[name]) for name, value in loaded.state_dict().items())
