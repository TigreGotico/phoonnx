"""The output files of ``python -m phoonnx_train.preprocess`` for fixed inputs.

The dataset is generated here from a seed, the phonemes are graphemes, so no
network and no espeak binary is used. One worker keeps the row order stable.

``tests/fixtures/preprocess_parity/<run>/`` holds the files of each run. To write them
again, run this file with ``PHOONNX_WRITE_GOLDEN=1``. The numbers in the sentences are
small, so that their reading does not depend on the release of text2spoken.
The silence detector decides which clips are too short to keep, so the stored rows also
follow its scores: ``clip04`` is dropped with a score of 0.22 against the limit 0.2, and
no kept clip scores above 0.14 where it is cut.

Three kinds of value differ between machines and are not in the stored files:

- absolute paths: the temporary folder in ``audio_path``, ``audio_norm_path``,
  ``audio_spec_path`` and ``row_id``, and the cache file names, which are the
  sha256 of the absolute audio path;
- ``phoonnx_version`` in config.json: the release number of this package;
- ``phonemizer_registry_version`` and the ``version`` and ``revision`` of
  ``phonemizer_identity`` in config.json: the release of the installed
  scriptconv. A later release can also add a field to that block.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "preprocess_parity"
SAMPLE_RATE = 22050
SENTENCES = [
    "The train leaves at 7, not later.",
    "I bought 3 red apples!",
    "Is room 12 free?",
    "Wait; the meeting starts in 5 minutes, so hurry up.",
    "She counted 6 birds: all of them black.",
    "No.",
    "We walked 2 miles before noon, and then we rested.",
    "Call me at 9 tonight.",
    "Ten is 10, obviously!",
    "Where did the 4 cats go?",
    "Good morning.",
    "The book has 8 pages, and I read 2 of them yesterday.",
]
SPEAKERS = ["ana"] * 6 + ["rui"] * 4 + ["eva"] * 2
BASE_ARGS = ["--language", "en-US", "--phoneme-type", "graphemes", "--max-workers", "1"]
# The fields of phonemizer_identity that do not follow the scriptconv release.
IDENTITY_NAMES = ("backend", "distribution", "lang", "frontend")


def _clip_name(index: int) -> str:
    return f"clip{index:02d}"


def _write_dataset(folder: Path, speakers: bool) -> Path:
    rng = np.random.default_rng(1234)
    (folder / "wavs").mkdir(parents=True)
    lines = []
    for index, sentence in enumerate(SENTENCES):
        seconds = rng.uniform(0.6, 1.5)
        time = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
        low, high = rng.uniform(120, 260), rng.uniform(600, 1800)
        envelope = np.sin(np.pi * time / time[-1]) ** 2
        tone = envelope * (0.4 * np.sin(2 * np.pi * low * time) + 0.2 * np.sin(2 * np.pi * high * time))
        sf.write(folder / "wavs" / f"{_clip_name(index)}.wav", tone.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
        columns = [_clip_name(index), SPEAKERS[index], sentence] if speakers else [_clip_name(index), sentence]
        lines.append("|".join(columns))
    (folder / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def _environment() -> dict:
    env = dict(os.environ, COLUMNS="120")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    return env


def _preprocess(tmp: Path, *args: str) -> None:
    command = [sys.executable, "-m", "phoonnx_train.preprocess", "--input-dir", str(tmp / "data"),
               "--output-dir", str(tmp / "out"), *BASE_ARGS, *args]
    done = subprocess.run(command, cwd=ROOT, env=_environment(), capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr


def _without_paths(text: str, tmp: Path) -> str:
    for index in range(len(SENTENCES)):
        wav = tmp / "data" / "wavs" / f"{_clip_name(index)}.wav"
        text = text.replace(hashlib.sha256(str(wav).encode()).hexdigest(), f"<sha of {_clip_name(index)}>")
    return text.replace(str(tmp), "<TMP>")


def _outputs(tmp: Path) -> dict:
    """The output files of one run as text, by the name of their stored copy."""
    out = tmp / "out"
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    del config["phoonnx_version"]
    del config["phonemizer_registry_version"]
    # the order of the recorded keys stays in the comparison
    config["phonemizer_identity"] = {name: value for name, value in config["phonemizer_identity"].items()
                                     if name in IDENTITY_NAMES}
    files = sorted(_without_paths(str(p.relative_to(out)), tmp) for p in out.rglob("*") if p.is_file())
    return {
        "dataset.jsonl": _without_paths((out / "dataset.jsonl").read_text(encoding="utf-8"), tmp),
        # key order is part of the file
        "config.json": _without_paths(json.dumps(config, ensure_ascii=False, indent=2), tmp) + "\n",
        "files.txt": "\n".join(files) + "\n",
    }


def _single(tmp: Path) -> None:
    _write_dataset(tmp / "data", speakers=False)
    _preprocess(tmp)


def _multi(tmp: Path) -> None:
    _write_dataset(tmp / "data", speakers=True)
    _preprocess(tmp)


def _resume(tmp: Path) -> None:
    """A manifest cut at half: three whole rows and a part of the fourth. Resume keys on row_id."""
    _single(tmp)
    dataset = tmp / "out" / "dataset.jsonl"
    lines = dataset.read_text(encoding="utf-8").splitlines(keepends=True)
    dataset.write_text("".join(lines[:3]) + lines[3][:40], encoding="utf-8")
    # config.json of the first run says punctuation is kept, and the resume keeps that
    _preprocess(tmp, "--resume", "--no-keep-punctuation")


def _filtered(tmp: Path) -> None:
    _write_dataset(tmp / "data", speakers=False)
    _preprocess(tmp, "--filter", "wpm:100:400")


def _finetune(tmp: Path) -> None:
    """A previous phoneme map, rewritten paths, a language map and a leak check that drops a row."""
    _single(tmp)
    previous = tmp / "previous.json"
    (tmp / "out" / "config.json").rename(previous)
    (tmp / "out" / "dataset.jsonl").unlink()
    hashes = tmp / "hashes.tsv"
    leaked = hashlib.sha256("good morning".encode("utf-8")).hexdigest()
    hashes.write_text(f"sha256\tn_words\tsplit\tlect\tid\n{leaked}\t2\ttest\ten-US\tg1\n", encoding="utf-8")
    _preprocess(tmp, "--prev-config", str(previous), "--jsonl-audio-path", "/data/audio",
                "--jsonl-audio-spec-path", "/data/cache", "--lang-id-map", "en-US=0,pt-PT=2", "--num-langs", "4",
                "--speaker-id", "0", "--leak-hashes", str(hashes), "--drop-leaks",
                "--dataset-name", "toy", "--audio-quality", "low", "--text-casing", "lower")


@pytest.mark.parametrize("run", [_single, _multi, _resume, _filtered, _finetune], ids=lambda f: f.__name__[1:])
def test_output_files(tmp_path, run):
    # config.json takes its dataset name from the parent folder of the output
    folder = tmp_path / "toy"
    run(folder)
    stored = FIXTURES / run.__name__[1:]
    got = _outputs(folder)
    if os.environ.get("PHOONNX_WRITE_GOLDEN") == "1":
        stored.mkdir(parents=True, exist_ok=True)
        for name, text in got.items():
            (stored / name).write_text(text, encoding="utf-8")
    for name, text in got.items():
        assert text == (stored / name).read_text(encoding="utf-8"), name


def test_a_resume_of_a_complete_manifest_writes_no_file(tmp_path):
    folder = tmp_path / "toy"
    _single(folder)
    out = folder / "out"
    # A clip that the first run dropped is new to a resume: the manifest is complete without it.
    written = (out / "dataset.jsonl").read_text(encoding="utf-8")
    metadata = folder / "data" / "metadata.csv"
    kept = [line for line in metadata.read_text(encoding="utf-8").splitlines() if line.split("|")[0] in written]
    assert 0 < len(kept) < len(SENTENCES)
    metadata.write_text("\n".join(kept) + "\n", encoding="utf-8")

    def state():
        return {p.relative_to(out): (p.stat().st_mtime_ns, p.read_bytes()) for p in out.rglob("*") if p.is_file()}

    before = state()
    _preprocess(folder, "--resume")
    assert state() == before


def test_help_text():
    done = subprocess.run([sys.executable, "-m", "phoonnx_train.preprocess", "--help"], cwd=ROOT,
                          env=_environment(), capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    assert done.stdout == (ROOT / "tests" / "fixtures" / "preprocess_help.txt").read_text(encoding="utf-8")
