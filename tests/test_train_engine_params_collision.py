"""engine_params of a dataset config.json against the values of the dataset."""
import json
from unittest.mock import patch

import click
import click.testing
import pytest

from phoonnx_train.train import main

CONFIG = {"num_symbols": 40, "num_speakers": 1, "num_langs": 1, "audio": {"sample_rate": 22050}}


def _train(tmp_path, engine_params):
    """Run the CLI on a tiny dataset with a VITS model and no Trainer; give the result and the model."""
    (tmp_path / "config.json").write_text(json.dumps({**CONFIG, "engine_params": engine_params}), encoding="utf-8")
    row = {"phoneme_ids": [1, 2, 3], "audio_norm_path": "a.pt", "audio_spec_path": "a.spec.pt"}
    (tmp_path / "dataset.jsonl").write_text((json.dumps(row) + "\n") * 20, encoding="utf-8")
    with patch("phoonnx_train.train.Trainer") as trainer:
        result = click.testing.CliRunner().invoke(
            main, ["--dataset-dir", str(tmp_path), "--quality", "x-low", "--accelerator", "cpu",
                   "--default-root-dir", str(tmp_path / "run")])
    fit = trainer.return_value.fit
    return result, fit.call_args.args[0] if fit.called else None


@pytest.mark.parametrize("key, value", [("sample_rate", 22050), ("num_symbols", 40),
                                        ("num_speakers", 1), ("num_langs", 1)])
def test_a_value_equal_to_the_dataset_is_accepted(tmp_path, key, value):
    result, model = _train(tmp_path, {key: value})
    assert result.exit_code == 0, result.exception
    if key != "num_langs":
        assert model.hparams[key] == value


@pytest.mark.parametrize("key, value, name, stated", [
    ("sample_rate", 16000, "audio.sample_rate", 22050),
    ("num_symbols", 50, "num_symbols", 40),
    ("num_speakers", 2, "num_speakers", 1),
    ("num_langs", 3, "num_langs", 1),
])
def test_a_value_unlike_the_dataset_stops_the_run(tmp_path, key, value, name, stated):
    result, model = _train(tmp_path, {key: value})
    assert result.exit_code == click.UsageError.exit_code, result.exception
    assert (f"engine_params.{key} is {value} but {name} is {stated} in the dataset config.json: "
            f"remove engine_params.{key}") in result.output
    assert model is None


def test_another_key_reaches_the_model(tmp_path):
    result, model = _train(tmp_path, {"learning_rate": 0.0003, "sample_rate": 22050})
    assert result.exit_code == 0, result.exception
    assert model.hparams.learning_rate == 0.0003
