"""A checkpoint that Piper 1.5 or later wrote loads as a VITS model.

Such a file differs from a phoonnx checkpoint in two ways: ``_instantiator`` in its
hyperparameters, which Lightning's CLI adds, and the tensors of a second discriminator
(``model_mrd``) with their optimizer state. The models are tiny and run on the CPU.
"""
import json
from unittest.mock import MagicMock, patch

import click.testing
import numpy as np
import onnx
import pytest
import pytorch_lightning as pl
import torch

from phoonnx_train.engines import get_engine
from phoonnx_train.torch_compat import read_checkpoint
from phoonnx_train.vits.lightning import VitsModel
from tests import train_roundtrip as rt

TINY = dict(
    inter_channels=16, hidden_channels=16, filter_channels=32, n_heads=2, n_layers=1,
    resblock="2", resblock_kernel_sizes=(3,), resblock_dilation_sizes=((1, 3),),
    upsample_initial_channel=16, segment_size=2048, num_test_examples=0,
)
CONFIG = {
    "piper_version": "1.5.0", "phoneme_type": "espeak", "espeak": {"voice": "nl"},
    "audio": {"sample_rate": 22050}, "num_symbols": 11, "num_speakers": 1,
    "phoneme_id_map": {"_": [0], "^": [1], "$": [2], **{c: [i + 3] for i, c in enumerate("abcdefgh")}},
}


def _model(seed, num_symbols=11, num_speakers=1):
    torch.manual_seed(seed)
    return VitsModel(num_symbols=num_symbols, num_speakers=num_speakers, dataset=None,
                     gin_channels=8 if num_speakers > 1 else 0, **TINY)


def _piper_checkpoint(model, path):
    """The checkpoint of *model* as Piper 1.5 writes it."""
    trainer = pl.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
    trainer.strategy.connect(model)
    trainer.save_checkpoint(path)
    checkpoint = read_checkpoint(path)
    checkpoint["hyper_parameters"] = {**checkpoint["hyper_parameters"], "use_mrd": True,
                                      "_instantiator": "lightning.pytorch.cli.instantiate_module"}
    checkpoint["state_dict"] = {**checkpoint["state_dict"],
                                "model_mrd.discriminators.0.convs.0.bias": torch.zeros(4)}
    path = path.with_name("piper.ckpt")
    torch.save(checkpoint, path)
    return path


def _assert_same_weights(model, source):
    want = source.state_dict()
    got = model.state_dict()
    assert got.keys() == want.keys()
    assert [name for name in want if not torch.equal(got[name], want[name])] == []


@pytest.mark.xfail(strict=True, raises=ValueError, reason="TigreGotico/phoonnx#1485")
def test_the_export_reads_it(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CONFIG), encoding="utf-8")
    out = tmp_path / "voice"
    out.mkdir()
    checkpoint = _piper_checkpoint(_model(0), tmp_path / "source.ckpt")

    exported = get_engine("vits").export_onnx(checkpoint, config, out)

    onnx.checker.check_model(onnx.load(str(exported)))


@pytest.mark.xfail(strict=True, raises=ValueError, reason="TigreGotico/phoonnx#1485")
def test_the_evaluation_speaks_with_it(tmp_path):
    checkpoint = _piper_checkpoint(_model(0), tmp_path / "source.ckpt")

    synth = get_engine("vits").eval_synthesize(checkpoint, CONFIG)

    audio = synth([1, 0, 3, 0, 4, 0, 2], [0.0, 1.0, 0.0])
    assert audio.size and np.isfinite(audio).all()


@pytest.mark.xfail(strict=True, raises=ValueError, reason="TigreGotico/phoonnx#1485")
def test_a_warm_start_copies_every_weight(tmp_path):
    source = _model(0)
    checkpoint = _piper_checkpoint(source, tmp_path / "source.ckpt")

    model = get_engine("vits").load_checkpoint(_model(1), checkpoint)

    _assert_same_weights(model, source)


@pytest.mark.xfail(strict=True, raises=ValueError, reason="TigreGotico/phoonnx#1485")
def test_a_multi_speaker_model_starts_from_it(tmp_path):
    source = _model(0)
    checkpoint = _piper_checkpoint(source, tmp_path / "source.ckpt")

    model = get_engine("vits").load_checkpoint(_model(1, num_speakers=2), checkpoint,
                                               resume_from_single_speaker_checkpoint=True)

    _assert_same_weights(model.model_d, source.model_d)
    assert torch.equal(model.model_g.enc_p.emb.weight, source.model_g.enc_p.emb.weight)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="TigreGotico/phoonnx#1485")
def test_the_train_command_takes_its_weights_and_not_its_optimizer_state(tmp_path, caplog):
    """The optimizer state counts the parameters of the second discriminator, so it does not fit."""
    from phoonnx_train.train import main

    data = rt.preprocess(tmp_path / "toy", 22050)
    config = {**rt.dataset_config(data), "engine_params": dict(TINY)}
    (data / "config.json").write_text(json.dumps(config), encoding="utf-8")
    source = _model(0, num_symbols=config["num_symbols"])
    checkpoint = _piper_checkpoint(source, tmp_path / "source.ckpt")

    with patch("phoonnx_train.train.Trainer") as trainer_cls, caplog.at_level("WARNING", logger="phoonnx_train"):
        trainer = trainer_cls.return_value = MagicMock()
        result = click.testing.CliRunner().invoke(main, [
            "--dataset-dir", str(data), "--default-root-dir", str(tmp_path / "run"), "--num-workers", "0",
            "--resume-from-checkpoint", str(checkpoint)], catch_exceptions=False)

    assert result.exit_code == 0, result.output
    (model,), kwargs = trainer.fit.call_args
    assert kwargs["ckpt_path"] is None
    assert "loading its weights only" in caplog.text
    _assert_same_weights(model, source)


def test_a_checkpoint_without_a_tensor_of_the_model_does_not_load(tmp_path):
    path = _piper_checkpoint(_model(0), tmp_path / "source.ckpt")
    checkpoint = read_checkpoint(path)
    del checkpoint["hyper_parameters"]["_instantiator"]
    checkpoint["state_dict"] = {name: value for name, value in checkpoint["state_dict"].items()
                                if not name.startswith("model_mrd.") and name != "model_g.enc_p.emb.weight"}
    broken = tmp_path / "broken.ckpt"
    torch.save(checkpoint, broken)

    with pytest.raises(RuntimeError, match="model_g.enc_p.emb.weight"):
        get_engine("vits").load_checkpoint(_model(1), broken)
