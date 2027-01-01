"""A checkpoint of a Piper model with a second discriminator loads as a VITS model.

Such a file differs from a phoonnx checkpoint in two ways: ``_instantiator`` in its
hyperparameters, which Lightning's CLI adds, and the tensors of a second discriminator
(``model_mrd``) with their optimizer state. The models are tiny and run on the CPU.
"""
import json
import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import click.testing
import numpy as np
import onnx
import onnxruntime
import pytest
import pytorch_lightning as pl
import torch

from phoonnx_train.engines import get_engine
from phoonnx_train.torch_compat import read_checkpoint
from phoonnx_train.vits.lightning import VitsModel
from tests.train import train_roundtrip as rt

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

IDS = [1, 0, 3, 0, 4, 0, 5, 0, 2]


@pytest.fixture(autouse=True)
def small_discriminator(monkeypatch):
    """With the real one, which no test here runs, each checkpoint has 570 MB."""
    monkeypatch.setattr("phoonnx_train.vits.lightning.MultiPeriodDiscriminator",
                        lambda use_spectral_norm: torch.nn.Conv1d(1, 8, 3))


def _model(seed, num_symbols=11, num_speakers=1):
    torch.manual_seed(seed)
    return VitsModel(num_symbols=num_symbols, num_speakers=num_speakers, dataset=None,
                     gin_channels=8 if num_speakers > 1 else 0, **TINY)


def _piper_checkpoint(model, path):
    """The checkpoint of *model* as Piper writes it, after one step of each optimizer."""
    model.model_mrd = torch.nn.Conv1d(1, 4, 3)
    optimizers, _ = model.configure_optimizers()
    optimizers[1].param_groups[0]["params"] += model.model_mrd.parameters()
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    for optimizer in optimizers:
        optimizer.step()
    trainer = pl.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
    trainer.strategy.connect(model)
    trainer.strategy.optimizers = optimizers
    trainer.save_checkpoint(path)
    del model.model_mrd
    checkpoint = read_checkpoint(path)
    checkpoint["hyper_parameters"] = {**checkpoint["hyper_parameters"], "use_mrd": True,
                                      "_instantiator": "lightning.pytorch.cli.instantiate_module"}
    path = path.with_name("piper.ckpt")
    torch.save(checkpoint, path)
    return path


def _assert_same_weights(model, source):
    want = source.state_dict()
    got = model.state_dict()
    assert got.keys() == want.keys()
    assert [name for name in want if not torch.equal(got[name], want[name])] == []


def _speech(model):
    """The audio of *model* for ``IDS`` with no noise."""
    model.eval()
    with torch.no_grad():
        audio = model.model_g.infer(torch.LongTensor([IDS]), torch.LongTensor([len(IDS)]),
                                    noise_scale=0.0, length_scale=1.0, noise_scale_w=0.0)[0]
    return audio.numpy().squeeze()


def test_the_export_speaks_as_the_source(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CONFIG), encoding="utf-8")
    out = tmp_path / "voice"
    out.mkdir()
    source = _model(0)
    checkpoint = _piper_checkpoint(source, tmp_path / "source.ckpt")

    exported = get_engine("vits").export_onnx(checkpoint, config, out)

    onnx.checker.check_model(onnx.load(str(exported)))
    audio, = onnxruntime.InferenceSession(str(exported), providers=["CPUExecutionProvider"]).run(None, {
        "input": np.array([IDS], dtype=np.int64), "input_lengths": np.array([len(IDS)], dtype=np.int64),
        "scales": np.array([0.0, 1.0, 0.0], dtype=np.float32)})
    np.testing.assert_allclose(audio.squeeze(), _speech(source), atol=1e-4)


def test_the_evaluation_speaks_as_the_source(tmp_path):
    source = _model(0)
    checkpoint = _piper_checkpoint(source, tmp_path / "source.ckpt")

    synth = get_engine("vits").eval_synthesize(checkpoint, CONFIG)

    np.testing.assert_allclose(synth(IDS, [0.0, 1.0, 0.0]).squeeze(), _speech(source), atol=1e-4)


def test_a_warm_start_copies_every_weight(tmp_path):
    source = _model(0)
    checkpoint = _piper_checkpoint(source, tmp_path / "source.ckpt")

    model = get_engine("vits").load_checkpoint(_model(1), checkpoint)

    _assert_same_weights(model, source)


def test_a_multi_speaker_model_starts_from_it(tmp_path):
    source = _model(0)
    checkpoint = _piper_checkpoint(source, tmp_path / "source.ckpt")

    model = get_engine("vits").load_checkpoint(_model(1, num_speakers=2), checkpoint,
                                               resume_from_single_speaker_checkpoint=True)

    _assert_same_weights(model.model_d, source.model_d)
    want = source.model_g.state_dict()
    got = model.model_g.state_dict()
    speaker_layers = {name for name in got if "cond" in name or name.startswith("emb_g.")}
    assert got.keys() - speaker_layers == want.keys() - speaker_layers
    assert [name for name in got.keys() - speaker_layers if not torch.equal(got[name], want[name])] == []


@pytest.mark.parametrize("speakers, loads", [(3, True), (1, True), (2, False)])
def test_a_multi_speaker_checkpoint_fits_its_own_speaker_count_or_one_speaker(tmp_path, speakers, loads):
    source = _model(0, num_speakers=3)
    checkpoint = _piper_checkpoint(source, tmp_path / "source.ckpt")
    model = _model(1, num_speakers=speakers)

    if not loads:
        with pytest.raises(RuntimeError, match="size mismatch for model_g.emb_g.weight"):
            get_engine("vits").load_checkpoint(model, checkpoint)
        return
    get_engine("vits").load_checkpoint(model, checkpoint)
    want = source.state_dict()
    assert [name for name, value in model.state_dict().items() if not torch.equal(value, want[name])] == []


def test_the_train_command_takes_its_weights_and_not_its_optimizer_state(tmp_path, caplog):
    """The optimizer state counts the parameters of the second discriminator, so it does not fit."""
    from phoonnx_train.train import main

    data = rt.preprocess(tmp_path / "toy", 22050)
    config = {**rt.dataset_config(data), "engine_params": dict(TINY)}
    (data / "config.json").write_text(json.dumps(config), encoding="utf-8")
    source = _model(0, num_symbols=config["num_symbols"])
    checkpoint = _piper_checkpoint(source, tmp_path / "source.ckpt")
    with pytest.raises(ValueError, match="parameter group"):
        source.configure_optimizers()[0][1].load_state_dict(read_checkpoint(checkpoint)["optimizer_states"][1])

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


def test_a_function_that_the_checkpoint_names_is_not_called(tmp_path, monkeypatch):
    calls = []
    probe = ModuleType("instantiator_probe")
    probe.run = lambda cls, kwargs: calls.append(cls) or cls(**kwargs)
    monkeypatch.setitem(sys.modules, "instantiator_probe", probe)
    source = _model(0)
    checkpoint = read_checkpoint(_piper_checkpoint(source, tmp_path / "source.ckpt"))
    checkpoint["hyper_parameters"]["_instantiator"] = "instantiator_probe.run"
    hostile = tmp_path / "hostile.ckpt"
    torch.save(checkpoint, hostile)

    model = VitsModel.load_from_checkpoint(hostile, dataset=None)

    assert calls == []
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
