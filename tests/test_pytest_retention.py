"""Pytest removes the large temporary folders of tests that pass."""
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _project():
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]


@pytest.mark.xfail(strict=True, raises=KeyError, reason="TigreGotico/phoonnx#1614")
def test_pytest_retains_only_failed_test_temp_folders():
    options = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"]
    assert options["tmp_path_retention_policy"] == "failed"
    assert options["tmp_path_retention_count"] == 1

    requirements = map(Requirement, _project()["optional-dependencies"]["test"])
    floors = [req.specifier for req in requirements if req.name == "pytest" and req.marker is None]
    assert floors
    assert not any(specifier.contains("7.2.0") for specifier in floors)


def test_existing_pytest_addopts_are_unchanged():
    options = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"]
    assert options["addopts"] == "-rs"
