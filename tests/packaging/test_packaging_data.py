"""The built distribution carries the data files the training code loads by path.

Every other test here runs against the source checkout, where a data file is on
disk whether or not packaging ships it, so a missing ``package-data`` entry is
invisible to all of them and only shows up once someone installs a wheel.
"""
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Files the training code opens by filesystem path at runtime, as they appear
# inside the distribution.
RUNTIME_DATA_FILES = ["phoonnx_train/norm_audio/models/silero_vad.onnx"]

_IGNORED = shutil.ignore_patterns(".git", "build", "dist", "*.egg-info",
                                  "__pycache__", ".venv", ".pytest_cache")


def copy_checkout(root: Path, dest: Path) -> None:
    """Copy ``root`` to ``dest``, leaving out scratch trees.

    The temporary folder and ``dest`` are left out too. A ``TMPDIR`` inside the
    checkout puts both inside ``root``, and the copy would then copy itself
    until the path is too long.
    """
    skip = {dest.resolve(), Path(tempfile.gettempdir()).resolve()}

    def ignore(folder: str, names: list[str]) -> set[str]:
        own = {name for name in names if Path(folder, name).resolve() in skip}
        return set(_IGNORED(folder, names)) | own

    shutil.copytree(root, dest, ignore=ignore)


@pytest.fixture(scope="module")
def wheel_contents(tmp_path_factory):
    """Names inside a wheel built from a pristine copy of the checkout.

    The copy keeps setuptools' ``build/`` scratch tree out of the working
    checkout, where a later build would sweep it up as a second copy of the
    package.
    """
    tmp = tmp_path_factory.mktemp("packaging")
    src = tmp / "src"
    copy_checkout(REPO_ROOT, src)
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation",
         "--outdir", str(tmp / "dist")],
        cwd=src, check=True, capture_output=True,
    )
    wheels = list((tmp / "dist").glob("*.whl"))
    assert len(wheels) == 1, f"expected exactly one wheel, built {wheels}"
    return set(zipfile.ZipFile(wheels[0]).namelist())


@pytest.mark.parametrize("relpath", RUNTIME_DATA_FILES)
def test_wheel_carries_runtime_data_file(wheel_contents, relpath):
    assert relpath in wheel_contents


def test_wheel_has_only_the_two_packages(wheel_contents):
    top_level = {
        name.split("/")[0] for name in wheel_contents
        if not name.split("/")[0].endswith(".dist-info")
    }
    assert top_level == {"phoonnx", "phoonnx_train"}


def test_wheel_has_no_audiodec_code(wheel_contents):
    """AudioDec is CC-BY-NC 4.0, and phoonnx is Apache-2.0."""
    assert [name for name in wheel_contents if "/streaming_hifigan/" in name] == []


@pytest.mark.parametrize("line", [
    "Copyright (c) 2022 Michael Hansen",  # Piper
    "Copyright (c) 2021 Jaehyeon Kim",  # VITS
    "Copyright (c) 2019 Conor Durkan, Artur Bekasov, Iain Murray, George Papamakarios",  # Neural Spline Flows
    "Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.",  # SciPy
    "Copyright (c) 2020-present Silero Team",  # Silero VAD
    "The above copyright notice and this permission notice shall be included in all",
])
def test_wheel_carries_the_notices_of_the_copied_training_code(wheel_contents, line):
    assert line in (REPO_ROOT / "NOTICE").read_text(encoding="utf-8").splitlines()
    assert [name for name in wheel_contents if ".dist-info/" in name and name.endswith("/NOTICE")]


def test_runtime_data_files_exist_in_checkout():
    """Guards the list above against naming a file that has moved or gone."""
    for relpath in RUNTIME_DATA_FILES:
        assert (REPO_ROOT / relpath).is_file(), relpath


def checkout(tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    (root / "phoonnx").mkdir(parents=True)
    (root / "phoonnx" / "voice.py").write_text("")
    return root


def copied(dest: Path) -> list[str]:
    return sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*"))


def test_the_checkout_copy_leaves_out_a_tmpdir_inside_the_checkout(tmp_path, monkeypatch):
    root = checkout(tmp_path)
    (root / ".tmp" / "other-test").mkdir(parents=True)
    monkeypatch.setattr(tempfile, "tempdir", str(root / ".tmp"))
    dest = root / ".tmp" / "pytest" / "src"
    dest.parent.mkdir()

    copy_checkout(root, dest)

    assert copied(dest) == ["phoonnx", "phoonnx/voice.py"]


def test_the_checkout_copy_leaves_out_its_own_destination(tmp_path):
    root = checkout(tmp_path)
    dest = root / "scratch" / "src"
    dest.parent.mkdir()

    copy_checkout(root, dest)

    assert copied(dest) == ["phoonnx", "phoonnx/voice.py", "scratch"]


def test_notice_names_each_file_that_comes_from_omnivoice():
    notice = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    entry = notice[notice.index("\nOmniVoice\n"):]
    copied = sorted(str(path.relative_to(REPO_ROOT)) for path in (REPO_ROOT / "phoonnx/engines/omnivoice").glob("*.py")
                    if "Xiaomi Corp." in path.read_text(encoding="utf-8"))
    assert copied == [line for line in entry.splitlines() if line.startswith("phoonnx/")]
    assert len(copied) == 4
    assert "Copyright 2026 Xiaomi Corp. (authors: Han Zhu)" in entry.splitlines()
