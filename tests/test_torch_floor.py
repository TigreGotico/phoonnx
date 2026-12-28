"""The extras that install the training code refuse a torch with CVE-2026-24747.

In torch before 2.10 a crafted file gets past ``torch.load(weights_only=True)``.
That is the default of ``torch.load``, and phoonnx_train relies on it for each
file that it does not load as trusted.
"""
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


@pytest.mark.parametrize("extra", ["train", "test"])
def test_training_does_not_accept_a_torch_with_cve_2026_24747(extra):
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    requirements = map(Requirement, project["optional-dependencies"][extra])
    torch = [req.specifier for req in requirements if req.name == "torch" and req.marker is None]

    assert torch
    assert not any(specifier.contains(version) for specifier in torch for version in ("2.6.0", "2.9.1"))
