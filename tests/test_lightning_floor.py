"""No extra accepts a PyTorch Lightning release with CVE-2026-58659.

Lightning through 2.6.5 calls the function that the ``_instantiator`` hyperparameter
of a checkpoint names, also when ``torch.load`` reads weights only.
"""
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest
import torch
from packaging.requirements import Requirement

from phoonnx_train.engines import get_engine

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="TigreGotico/phoonnx#1521")
def test_no_extra_accepts_an_affected_lightning():
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    extras = {"dependencies": project["dependencies"], **project["optional-dependencies"]}
    floors = {extra: req.specifier for extra, lines in extras.items() for req in map(Requirement, lines)
              if req.name == "pytorch-lightning"}

    assert floors
    assert [extra for extra, floor in floors.items() if floor.contains("2.6.5")] == []


# vits reads weights only, and matcha trusts the pickle: Lightning refuses the name in both
@pytest.mark.parametrize("engine", ["vits", "matcha"])
def test_an_export_does_not_call_the_instantiator_that_a_checkpoint_names(tmp_path, monkeypatch, engine):
    calls = []
    probe = ModuleType("instantiator_probe")
    probe.run = lambda cls, kwargs: calls.append(cls)
    monkeypatch.setitem(sys.modules, "instantiator_probe", probe)
    checkpoint = tmp_path / "hostile.ckpt"
    torch.save({"pytorch-lightning_version": "2.6.0", "state_dict": {},
                "hyper_parameters": {"_instantiator": "instantiator_probe.run"}}, checkpoint)
    config = tmp_path / "config.json"
    config.write_text('{"audio": {"sample_rate": 22050}, "num_symbols": 1, "phoneme_id_map": {"a": [0]}}')

    with pytest.raises(ValueError, match="instantiator_probe.run"):
        get_engine(engine).export_onnx(checkpoint, config, tmp_path)

    assert calls == []
