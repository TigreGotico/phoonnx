"""The output files of ``python -m phoonnx_train.preprocess`` for fixed inputs.

The dataset is generated here from a seed, the phonemes are graphemes, so no
network and no espeak binary is used. One worker keeps the row order stable.

Three kinds of value differ between machines and are taken out before hashing:

- absolute paths: the temporary folder in ``audio_path``, ``audio_norm_path``,
  ``audio_spec_path`` and ``row_id``, and the cache file names, which are the
  sha256 of the absolute audio path;
- ``phoonnx_version`` in config.json: the release number of this package;
- ``phonemizer_registry_version`` and the ``version`` and ``revision`` of
  ``phonemizer_identity`` in config.json: the release of the installed
  scriptconv.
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

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 22050
SENTENCES = [
    "The train leaves at 7, not later.",
    "I bought 3 red apples!",
    "Is room 12 free?",
    "Wait; the meeting starts in 5 minutes, so hurry up.",
    "She counted 100 birds: all of them black.",
    "No.",
    "We walked 2 miles before noon, and then we rested.",
    "Call me at 9 tonight.",
    "Twenty one is 21, obviously!",
    "Where did the 4 cats go?",
    "Good morning.",
    "The book has 250 pages, and I read 30 of them yesterday.",
]
SPEAKERS = ["ana"] * 6 + ["rui"] * 4 + ["eva"] * 2
BASE_ARGS = ["--language", "en-US", "--phoneme-type", "graphemes", "--max-workers", "1"]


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


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _snapshot(tmp: Path) -> dict:
    out = tmp / "out"
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    del config["phoonnx_version"]
    del config["phonemizer_registry_version"]
    del config["phonemizer_identity"]["version"]
    del config["phonemizer_identity"]["revision"]
    dataset = (out / "dataset.jsonl").read_text(encoding="utf-8")
    return {
        "dataset.jsonl": _digest(_without_paths(dataset, tmp)),
        # key order is part of the file
        "config.json": _digest(_without_paths(json.dumps(config, ensure_ascii=False, indent=2), tmp)),
        "rows": len(dataset.splitlines()),
        "files": sorted(_without_paths(str(p.relative_to(out)), tmp) for p in out.rglob("*") if p.is_file()),
    }


def _files(*clips: int) -> list:
    cache = [f"cache/22050/<sha of {_clip_name(i)}>{suffix}" for i in clips for suffix in (".pt", ".spec.pt")]
    return sorted([*cache, "config.json", "dataset.jsonl"])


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


EXPECTED = {
    "single": {"dataset.jsonl": "9fa650a5b475d2667c7e8b8b4b72f73b412dba6eb6af95628f1c20835a0b1eda",
        "config.json": "4395cfcdbd9f0860163fbc8c4a57d01af874af8404245f2684549a577cc2a87b",
        "rows": 7, "files": _files(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)},
    "multi": {"dataset.jsonl": "ad22a6c0938f3b5ff790be83d6e3fce65104d258e76ee59ac64d84dce6a8c004",
        "config.json": "73f69cd262b8d950c4c6e719585297a50b75ae9f89e27395612ad7fa2d045473",
        "rows": 7, "files": _files(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)},
    "resume": {"dataset.jsonl": "9fa650a5b475d2667c7e8b8b4b72f73b412dba6eb6af95628f1c20835a0b1eda",
        "config.json": "dc5ac6152bdb09adbd5564149669fa966edc56d2e9f76b371dc549e91c83e1c7",
        "rows": 7, "files": _files(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)},
    "filtered": {"dataset.jsonl": "42826246e0bb2d7b7513b5973f994ead842739b31de222705028887b0cadd651",
        "config.json": "14a6c995382629e7f769cda890c4df5c9f3a64865963099cd962df8482068f8e",
        "rows": 5, "files": _files(0, 1, 2, 4, 7, 9)},
    "finetune": {"dataset.jsonl": "e086f8344ead8c319e72277caba4e4d63ee8c8ef32583b5226250fdb4e1bf428",
        "config.json": "e4f0d8fa83e3b985b89d5cfb3cfafc2a20c56ea55f2a64a5050986821ea1dc9a",
        "rows": 6, "files": _files(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)},
}


@pytest.mark.parametrize("run", [_single, _multi, _resume, _filtered, _finetune], ids=lambda f: f.__name__[1:])
def test_output_files(tmp_path, run):
    # config.json takes its dataset name from the parent folder of the output
    folder = tmp_path / "toy"
    run(folder)
    assert _snapshot(folder) == EXPECTED[run.__name__[1:]]


def test_help_text():
    done = subprocess.run([sys.executable, "-m", "phoonnx_train.preprocess", "--help"], cwd=ROOT,
                          env=_environment(), capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    assert done.stdout == (ROOT / "tests" / "fixtures" / "preprocess_help.txt").read_text(encoding="utf-8")
