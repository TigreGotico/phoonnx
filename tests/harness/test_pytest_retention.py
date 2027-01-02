"""Pytest deletes the temp folder of each test that passes: the training tests write gigabytes of checkpoints."""
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"

PROBE = """
def test_passes(tmp_path):
    (tmp_path / "last.ckpt").write_text("weights")

def test_fails(tmp_path):
    (tmp_path / "last.ckpt").write_text("weights")
    assert False
"""


def _run_probe(project, temp_root):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "test_probe.py"], cwd=project,
                         env=env | {"PYTEST_DEBUG_TEMPROOT": str(temp_root)}, capture_output=True, text=True)
    assert "1 failed, 1 passed" in run.stdout, run.stdout + run.stderr


def test_only_the_last_run_and_its_failed_tests_keep_a_temp_folder(tmp_path):
    project, temp_root = tmp_path / "project", tmp_path / "temp"
    project.mkdir()
    temp_root.mkdir()
    shutil.copy(PYPROJECT, project)
    (project / "test_probe.py").write_text(PROBE)

    _run_probe(project, temp_root)
    _run_probe(project, temp_root)

    kept = [str(p.parent.relative_to(next(temp_root.iterdir())))
            for p in temp_root.glob("pytest-of-*/pytest-[0-9]*/test_*[0-9]/last.ckpt")]
    assert kept == ["pytest-1/test_fails0"]


def test_the_test_extra_needs_a_pytest_with_the_retention_options():
    """pytest before 7.3 ignores the options with only a warning."""
    extra = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["optional-dependencies"]["test"]
    [pytest] = [req for req in map(Requirement, extra) if req.name == "pytest"]
    assert not pytest.specifier.contains("7.2.2")
