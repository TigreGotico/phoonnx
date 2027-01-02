"""The built distribution carries the data files the training code loads by path.

Every other test here runs against the source checkout, where a data file is on
disk whether or not packaging ships it, so a missing ``package-data`` entry is
invisible to all of them and only shows up once someone installs a wheel.
"""
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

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
def wheel(tmp_path_factory):
    """A wheel built from a pristine copy of the checkout.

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
    return wheels[0]


@pytest.fixture(scope="module")
def wheel_contents(wheel):
    """Names inside the wheel."""
    return set(zipfile.ZipFile(wheel).namelist())


@pytest.mark.parametrize("relpath", RUNTIME_DATA_FILES)
def test_wheel_carries_runtime_data_file(wheel_contents, relpath):
    assert relpath in wheel_contents


def test_wheel_has_no_spelling_table(wheel_contents):
    assert [name for name in wheel_contents if name.endswith("phonetic_spellings.txt")] == []


def test_wheel_has_only_the_two_packages(wheel_contents):
    top_level = {
        name.split("/")[0] for name in wheel_contents
        if not name.split("/")[0].endswith(".dist-info")
    }
    assert top_level == {"phoonnx", "phoonnx_train"}


def test_wheel_has_no_audiodec_code(wheel_contents):
    """AudioDec is CC-BY-NC 4.0, and phoonnx is Apache-2.0."""
    assert [name for name in wheel_contents if "/streaming_hifigan/" in name] == []


MIT = [
    "Permission is hereby granted, free of charge, to any person obtaining a copy",
    "The above copyright notice and this permission notice shall be included in all",
    'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND',
    "OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.",
]
BSD = [
    "Redistributions of source code must retain the above copyright notice",
    "Redistributions in binary form must reproduce the above copyright notice",
    "Neither the name of the copyright holder nor the names of its contributors",
    '"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES',
    "EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.",
]
APACHE = [
    'Licensed under the Apache License, Version 2.0 (the "License");',
    "http://www.apache.org/licenses/LICENSE-2.0",
    'on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND',
    "See the License for the specific language governing permissions and limitations under the License.",
]
MPL = [
    "Each of these files is, as a whole, under the Mozilla Public License 2.0.",
    "Their source code is in the phoonnx package and at https://github.com/TigreGotico/phoonnx.",
    "The text of the licence is at https://mozilla.org/MPL/2.0/",
]

VITS = "phoonnx_train/vits/"
NORM_AUDIO = "phoonnx_train/norm_audio/"
OPTISPEECH_EXTRACTORS = "phoonnx_train/optispeech/dataset/feature_extractors/__init__.py"
ALIGNMENT = "phoonnx_train/alignment_search.py"
FASTPITCH = "phoonnx_train/fastpitch/"

# Project: copyright line, parts of the licence text, files with its code.
NOTICE_ENTRIES = {
    "Piper": ("Copyright (c) 2022 Michael Hansen", MIT, {
        *(VITS + name for name in (
            "attentions.py", "commons.py", "dataset.py", "lightning.py", "losses.py", "mel_processing.py",
            "models.py", "modules.py", "monotonic_align/__init__.py", "transforms.py", "wavfile.py")),
        *(NORM_AUDIO + name for name in ("__init__.py", "trim.py", "vad.py")),
        OPTISPEECH_EXTRACTORS, ALIGNMENT,
        "phoonnx_train/dataset_loaders.py", "phoonnx_train/engines/vits.py", "phoonnx_train/engines/yourtts.py",
        "phoonnx_train/fastpitch/lightning.py", "phoonnx_train/preprocess/"}),
    "VITS": ("Copyright (c) 2021 Jaehyeon Kim", MIT, {
        ALIGNMENT, *(VITS + name for name in (
            "attentions.py", "commons.py", "lightning.py", "losses.py", "mel_processing.py", "models.py",
            "modules.py", "monotonic_align/__init__.py", "transforms.py"))}),
    "Glow-TTS": ("Copyright (c) 2020 Jaehyeon Kim", MIT, {
        ALIGNMENT, *(VITS + name for name in ("attentions.py", "commons.py", "models.py", "modules.py"))}),
    "HiFi-GAN": ("Copyright (c) 2020 Jungil Kong", MIT, {
        VITS + name for name in ("commons.py", "losses.py", "mel_processing.py", "models.py", "modules.py")}),
    "WaveGlow": ("Copyright (c) 2018, NVIDIA Corporation", BSD, {VITS + "commons.py", VITS + "modules.py"}),
    "Tacotron 2": ("Copyright (c) 2018, NVIDIA Corporation", BSD, {VITS + "mel_processing.py"}),
    "Tensor2Tensor": ("Copyright 2023 The Tensor2Tensor Authors.", APACHE,
                      {VITS + "attentions.py", VITS + "commons.py"}),
    "Neural Spline Flows": (
        "Copyright (c) 2019 Conor Durkan, Artur Bekasov, Iain Murray, George Papamakarios",
        MIT, {VITS + "transforms.py"}),
    "SciPy": ("Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.", BSD, {VITS + "wavfile.py"}),
    "Silero VAD": ("Copyright (c) 2020-present Silero Team", MIT, {
        NORM_AUDIO + "models/silero_vad.onnx", NORM_AUDIO + "vad.py"}),
    "Coqui TTS": ("Copyright 2021 Coqui GmbH, 2020 TTS authors", MPL, {
        VITS + "speaker_encoder.py", ALIGNMENT,
        *(FASTPITCH + name for name in (
            "__init__.py", "aligner.py", "helpers.py", "layers.py", "losses.py", "model.py"))}),
    "voxceleb_trainer": ("Copyright (c) 2020-present NAVER Corp.", MIT, {VITS + "speaker_encoder.py"}),
    "pytorch/vision": ("Copyright (c) Soumith Chintala 2016,", BSD, {VITS + "speaker_encoder.py"}),
    "x-vits": ("Copyright (c) 2026 The x-vits authors", MIT, {
        "phoonnx/engines/xvits.py", "phoonnx_train/xvits/", "phoonnx_train/engines/xvits.py", VITS + "models.py"}),
    "NVIDIA NeMo": ("Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.", APACHE + BSD, {
        FASTPITCH + name for name in ("aligner.py", "helpers.py", "losses.py")}),
    "OmniVoice": ("Copyright 2026 Xiaomi Corp. (authors: Han Zhu)",
                  ["Licensed under the Apache License, Version 2.0. The text of the licence is in LICENSE."], {
        f"phoonnx/engines/omnivoice/{name}.py" for name in ("audio", "duration", "lang_map", "text")}),
}


def notice_entries() -> dict[str, tuple[str, str]]:
    """Header and licence text of each project in ``NOTICE``, by project name."""
    _, *parts = re.split(r"^-{78}\n", (REPO_ROOT / "NOTICE").read_text(encoding="utf-8"), flags=re.M)
    return {header.splitlines()[0]: (header, text) for header, text in zip(parts[::2], parts[1::2], strict=True)}


def test_notice_names_each_project():
    assert set(notice_entries()) == set(NOTICE_ENTRIES)


@pytest.mark.parametrize("project", NOTICE_ENTRIES)
def test_notice_entry_has_the_files_and_the_licence_of_the_project(project):
    copyright_line, licence, files = NOTICE_ENTRIES[project]
    header, text = notice_entries()[project]

    assert set(re.findall(r"phoonnx(?:_train)?/[\w/]+(?:\.\w+)?", header)) == files
    assert copyright_line in [line.strip() for line in text.splitlines()]
    words = " ".join(text.split())
    assert [part for part in licence if part not in words] == []


def test_the_alignment_file_is_named_as_parts_of_each_project():
    """The file holds code of four projects, so no entry may claim all of it."""
    lines = [line for header, _ in notice_entries().values() for line in header.splitlines() if line.endswith(ALIGNMENT)]
    assert lines == [f"parts of {ALIGNMENT}"] * 4


def test_the_files_of_the_notice_exist():
    files = set().union(*(files for _, _, files in NOTICE_ENTRIES.values()))
    def exists(name: str) -> bool:
        path = REPO_ROOT / name
        return path.is_dir() if name.endswith("/") else path.is_file()

    assert [name for name in sorted(files) if not exists(name)] == []


@pytest.mark.parametrize("name", ["LICENSE", "NOTICE"])
def test_wheel_carries_the_licence_files_of_the_repository(wheel, wheel_contents, name):
    [shipped] = [path for path in wheel_contents if re.fullmatch(rf"phoonnx-[^/]+\.dist-info/(licenses/)?{name}", path)]
    assert zipfile.ZipFile(wheel).read(shipped) == (REPO_ROOT / name).read_bytes()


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
