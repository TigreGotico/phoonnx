"""The extras that name torch refuse the releases that load a crafted file unsafely.

Both defects get past ``torch.load(weights_only=True)``, which is the default of
``torch.load``. phoonnx_train relies on it for each file that it does not load
as trusted, and the ``all`` extra installs deep-phonemizer, which loads the file
that a voice config names.
"""
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
EXTRAS = ["train", "test", "en", "vi", "all"]


def accepts(extra, version):
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    requirements = map(Requirement, project["optional-dependencies"][extra])
    torch = [req.specifier for req in requirements if req.name == "torch" and req.marker is None]
    assert torch
    return all(specifier.contains(version) for specifier in torch)


def xfail(extra, issue):
    return pytest.param(extra, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=issue))


@pytest.mark.parametrize("version", ["2.6.0", "2.9.1"])
@pytest.mark.parametrize("extra", ["train", "test", *(xfail(e, "phoonnx#1539") for e in ("en", "vi", "all"))])
def test_an_extra_refuses_a_torch_with_cve_2026_24747(extra, version):
    assert not accepts(extra, version)


@pytest.mark.parametrize("version", ["2.14.0", "2.14.1", "2.14.1+cu126"])
@pytest.mark.parametrize("extra", [xfail(e, "phoonnx#1540") for e in EXTRAS])
def test_an_extra_refuses_a_torch_with_ghsa_v32g_mr63_3j83(extra, version):
    assert not accepts(extra, version)


@pytest.mark.parametrize("version", ["2.13.0+rocm7.1", "2.13.0+cu126", "2.15.0"])
@pytest.mark.parametrize("extra", EXTRAS)
def test_an_extra_accepts_the_safe_releases_of_the_pytorch_indexes(extra, version):
    assert accepts(extra, version)
