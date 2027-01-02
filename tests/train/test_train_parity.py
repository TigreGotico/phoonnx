"""What ``python -m phoonnx_train.train`` shows and builds for fixed options.

``tests/fixtures/train_help.txt`` holds the help text and ``tests/fixtures/train_parity/``
the facts of four chained CPU runs of one epoch and the output of the option errors.
To write them again, run this file with ``PHOONNX_WRITE_GOLDEN=1``.

No float result is stored, because it differs between CPUs and torch releases. The
runs have a learning rate of 0, so a run that loads a checkpoint keeps its tensors
bit for bit, and the stored count of equal tensors shows that it loaded them.
"""
import json
import logging
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import click.testing
import pytest
import torch
from pytorch_lightning import Trainer

from phoonnx_train import train
from phoonnx_train.vits import lightning, models
from tests.conftest import release_memory
from tests.train import train_roundtrip as rt

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "train_parity"
HELP = ROOT / "tests" / "fixtures" / "train_help.txt"
WRITE = os.environ.get("PHOONNX_WRITE_GOLDEN") == "1"
TINY_VITS = dict(
    inter_channels=16, hidden_channels=16, filter_channels=32, n_heads=2, n_layers=1,
    resblock="2", resblock_kernel_sizes=[3], resblock_dilation_sizes=[[1, 3]],
    upsample_initial_channel=16, segment_size=2048, num_test_examples=0, learning_rate=0.0,
)


def _check(path: Path, text: str):
    if WRITE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    assert text == path.read_text(encoding="utf-8"), path.name


def _json(data) -> str:
    return json.dumps(data, indent=1, sort_keys=True) + "\n"


def test_help_text():
    env = dict(os.environ, COLUMNS="100")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    done = subprocess.run([sys.executable, "-m", "phoonnx_train.train", "--help"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    _check(HELP, done.stdout)


def _narrow(conv, in_channels: int, out_channels: int, *args, groups: int = 1, **kwargs) -> torch.nn.Module:
    """The convolution *conv* with 1/32 of the channels, in one group."""
    return conv(max(1, in_channels // 32), max(1, out_channels // 32), *args, **kwargs)


class SmallDiscriminator(models.MultiPeriodDiscriminator):
    """The discriminator with the same layers and names, and 1/32 of the channels.

    The real one has 47 million parameters, whatever the size of the voice. With its optimizer state, it is most
    of the time and the memory of a run with a tiny voice."""

    def __init__(self, *args, **kwargs):
        with pytest.MonkeyPatch.context() as patch:
            for name in ("Conv1d", "Conv2d"):
                patch.setattr(models, name, partial(_narrow, getattr(models, name)))
            super().__init__(*args, **kwargs)


def test_the_product_discriminator():
    """test_runs trains the small one, so this builds the real one, with its channels and groups, and runs it."""
    real = models.MultiPeriodDiscriminator(use_spectral_norm=False)
    assert real.state_dict().keys() == SmallDiscriminator(use_spectral_norm=False).state_dict().keys()
    assert sum(p.numel() for p in real.parameters()) == 46_747_132  # another group count gives another number
    audio = torch.zeros(2, 1, 2048)
    with torch.no_grad():
        scores_real, scores_fake, maps_real, maps_fake = real(audio, audio)
    assert [tuple(score.shape) for score in scores_real] == [(2, 8), (2, 26), (2, 27), (2, 30), (2, 28), (2, 33)]
    assert [score.shape for score in scores_fake] == [score.shape for score in scores_real]
    # the channels of each layer: the scale discriminator, then one discriminator for each period
    assert [[layer.shape[1] for layer in maps] for maps in maps_real] == (
        [[16, 64, 256, 1024, 1024, 1024, 1]] + [[32, 128, 512, 1024, 1024, 1]] * 5)
    assert [len(maps) for maps in maps_fake] == [len(maps) for maps in maps_real]


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    data = rt.preprocess(tmp_path_factory.mktemp("train-parity"), 22050)
    config = rt.dataset_config(data)
    config["engine_params"] = TINY_VITS
    (data / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return data


def _run(monkeypatch, caplog, data: Path, root: Path, *args, start_seed=0):
    """One run of ``main`` and what it built: the trainer, the log of train.py and the checkpoint."""
    release_memory()  # the trainer and the model of the run before this one
    trainers = []

    class RecordedTrainer(Trainer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            trainers.append(self)

    # the patch ends with the run: a patch that lasts for the test keeps the trainer of each run
    with monkeypatch.context() as patch:
        patch.setattr(train, "Trainer", RecordedTrainer)
        torch.manual_seed(start_seed)
        caplog.clear()
        result = click.testing.CliRunner().invoke(train.main, [
            "--dataset-dir", str(data), "--default-root-dir", str(root), "--accelerator", "cpu",
            "--max-epochs", "1", *args], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    (trainer,) = trainers
    checkpoints = sorted(root.rglob("*.ckpt"))
    assert len(checkpoints) == 1, checkpoints
    checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False)

    def plain(value):
        return str(value).replace(str(data.parent), "<DATA>").replace(str(root.parent), "<TMP>")

    callbacks = []
    for callback in trainer.callbacks:
        facts = {}
        callbacks.append([type(callback).__name__, facts])
        for name in ("every_n_epochs", "_every_n_epochs", "save_top_k", "monitor", "mode", "patience", "path"):
            if name in vars(callback):
                facts[name] = plain(vars(callback)[name])
    facts = {
        "seed": torch.initial_seed(),
        "log": [plain(r.getMessage()) for r in caplog.records if r.name == "phoonnx_train"],
        "trainer": {"max_epochs": trainer.max_epochs, "devices": trainer.num_devices,
                    "accelerator": type(trainer.accelerator).__name__, "precision": trainer.precision,
                    "root_dir": plain(trainer.default_root_dir)},
        "callbacks": callbacks,
        "checkpoint": checkpoints[0].name,
        "epoch": checkpoint["epoch"],
        "global_step": checkpoint["global_step"],
        "hparams": {name: plain(value) for name, value in checkpoint["hyper_parameters"].items()},
        "parameters": len(checkpoint["state_dict"]),
    }
    return facts, checkpoints[0], checkpoint["state_dict"]


def test_runs(toy, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(lightning, "MultiPeriodDiscriminator", SmallDiscriminator)
    caplog.set_level(logging.INFO, logger="phoonnx_train")
    sentences = tmp_path / "sentences.txt"
    sentences.write_text("hello there.\n", encoding="utf-8")

    fresh, source, source_state = _run(
        monkeypatch, caplog, toy, tmp_path / "fresh", "--seed", "7", "--quality", "nope",
        "--keep-checkpoints", "-1", "--precision", "bf16-mixed",
        "--eval-sentences", str(sentences), "--eval-every", "5", "--early-stop-patience", "2")
    _check(FIXTURES / "fresh.json", _json(fresh))
    # the seed of the options is set before the model is built: another state of the generator gives the same tensors
    _, _, again = _run(monkeypatch, caplog, toy, tmp_path / "again", "--seed", "7", start_seed=1)
    assert sum(torch.equal(again[k], v) for k, v in source_state.items()) == len(source_state)

    for name, args in (("resume", ["--max-epochs", "2"]), ("weights_only", ["--weights-only", "--eval-sentences", str(sentences), "--eval-every", "5"])):
        facts, _, state = _run(monkeypatch, caplog, toy, tmp_path / name,
                               "--resume-from-checkpoint", str(source), *args)
        facts["tensors_equal_to_source"] = sum(torch.equal(state[k], v) for k, v in source_state.items())
        facts["parameters_not_in_source"] = sorted(set(state) - set(source_state))
        _check(FIXTURES / f"{name}.json", _json(facts))

    # the same dataset with two speakers, started from the single-speaker checkpoint
    multi = tmp_path / "multi"
    shutil.copytree(toy, multi)
    config = rt.dataset_config(multi)
    config["num_speakers"] = 2
    (multi / "config.json").write_text(json.dumps(config), encoding="utf-8")
    rows = [json.loads(line) for line in (multi / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    (multi / "dataset.jsonl").write_text(
        "".join(json.dumps(dict(row, speaker_id=i % 2)) + "\n" for i, row in enumerate(rows)), encoding="utf-8")
    facts, _, state = _run(monkeypatch, caplog, multi, tmp_path / "single_speaker",
                           "--resume-from-single-speaker-checkpoint", str(source))
    facts["tensors_equal_to_source"] = sum(k in state and state[k].shape == v.shape and torch.equal(state[k], v)
                                           for k, v in source_state.items())
    facts["parameters_not_in_source"] = sorted(set(state) - set(source_state))
    _check(FIXTURES / "single_speaker.json", _json(facts))


ERRORS = {
    "engine": ["--engine", "nope"],
    "keep_checkpoints": ["--keep-checkpoints", "0"],
    "dataset_dir": ["--dataset-dir", "missing"],
    "phonevits_flag": ["--c-cons", "0.5"],
    "input_layer_alone": ["--input-layer", "residual"],
    "input_layer_engine": ["--engine", "glowtts", "--input-layer", "residual"],
    "eval_engine": ["--engine", "glowtts", "--eval-sentences", "s.txt", "--eval-every", "1"],
    "phonevits_dataset": ["--engine", "phonevits"],
    "phonevits_input_layer": ["--engine", "phonevits", "--input-layer", "residual"],
}


def test_option_errors(toy, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # the dataset of the runs, with the default model sizes: the evaluation error comes after the model
    shutil.copytree(toy, tmp_path / "ds")
    config = rt.dataset_config(tmp_path / "ds")
    del config["engine_params"]
    (tmp_path / "ds" / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "s.txt").write_text("hello\n", encoding="utf-8")
    runner = click.testing.CliRunner()
    got = {}
    for name, args in ERRORS.items():
        result = runner.invoke(train.main, ["--dataset-dir", "ds", *args])
        got[name] = {"exit_code": result.exit_code,
                     "output": result.output.replace(str(tmp_path), "<TMP>")}
    _check(FIXTURES / "errors.json", _json(got))
