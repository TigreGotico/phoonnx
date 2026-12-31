"""--resume keeps the phoneme ids of the rows that dataset.jsonl already holds."""
import json
import subprocess
import sys

import pytest

from tests.test_preprocess_parity import BASE_ARGS, ROOT, SENTENCES, _environment, _preprocess, _write_dataset

# the unicode alphabet seeds no table: the map holds only the symbols of the corpus
ARGS = ("--alphabet", "unicode")
NEW_TEXT = "José zigzags, señor."


def _first_run(folder, *args):
    _write_dataset(folder / "data", speakers=False)
    _preprocess(folder, *ARGS, *args)
    return _read(folder)


def _read(folder):
    config = json.loads((folder / "out" / "config.json").read_text(encoding="utf-8"))
    lines = (folder / "out" / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    return config, lines


def _metadata(folder, keep_clips, new_text=NEW_TEXT):
    """A metadata file with the first *keep_clips* rows and one new row, which has the audio of clip00."""
    data = folder / "data"
    lines = (data / "metadata.csv").read_text(encoding="utf-8").splitlines()[:keep_clips]
    (data / "wavs" / "extra.wav").write_bytes((data / "wavs" / "clip00.wav").read_bytes())
    (data / "metadata.csv").write_text("\n".join(lines + [f"extra|{new_text}"]) + "\n", encoding="utf-8")


def _assert_map_covers_rows(config, lines):
    ids = set(config["phoneme_id_map"].values())
    row_ids = [i for line in lines for i in json.loads(line)["phoneme_ids"]]
    assert set(row_ids) <= ids
    assert config["num_symbols"] > max(row_ids)


@pytest.mark.parametrize("keep_clips", [len(SENTENCES), 2], ids=["one_more_row", "fewer_rows"])
def test_a_resume_adds_symbols_after_the_ids_of_the_kept_rows(tmp_path, keep_clips):
    folder = tmp_path / "toy"
    first, first_lines = _first_run(folder)
    assert "é" not in first["phoneme_id_map"] and "ñ" not in first["phoneme_id_map"]
    _metadata(folder, keep_clips)

    _preprocess(folder, *ARGS, "--resume")

    config, lines = _read(folder)
    assert lines[:len(first_lines)] == first_lines
    assert len(lines) == len(first_lines) + 1
    old = first["phoneme_id_map"]
    assert {s: config["phoneme_id_map"].get(s) for s in old} == old
    added = sorted(set(config["phoneme_id_map"]) - set(old))
    assert {"é", "ñ"} <= set(added)
    assert [config["phoneme_id_map"][s] for s in added] == list(range(len(old), len(old) + len(added)))
    assert config["num_symbols"] == len(old) + len(added)
    _assert_map_covers_rows(config, lines)


def test_a_resume_keeps_the_symbol_count_of_a_fine_tune(tmp_path):
    folder = tmp_path / "toy"
    first, _ = _first_run(folder)
    base = tmp_path / "base.json"
    base.write_text(json.dumps({**first, "num_symbols": 200}), encoding="utf-8")
    (folder / "out" / "dataset.jsonl").unlink()
    _preprocess(folder, *ARGS, "--prev-config", str(base))
    _metadata(folder, 2, new_text="Good night.")

    _preprocess(folder, *ARGS, "--resume", "--prev-config", str(base))
    config, lines = _read(folder)
    assert config["num_symbols"] == 200 and config["phoneme_id_map"] == first["phoneme_id_map"]

    lines_before = len(lines)
    (folder / "data" / "metadata.csv").write_text(f"extra2|{NEW_TEXT}\n", encoding="utf-8")
    (folder / "data" / "wavs" / "extra2.wav").write_bytes((folder / "data" / "wavs" / "clip00.wav").read_bytes())
    _preprocess(folder, *ARGS, "--resume")
    config, lines = _read(folder)
    assert len(lines) == lines_before + 1
    assert config["num_symbols"] == 200
    _assert_map_covers_rows(config, lines)


def _other_prev_config(folder):
    config, _ = _read(folder)
    config["phoneme_id_map"]["a"], config["phoneme_id_map"]["e"] = (config["phoneme_id_map"]["e"],
                                                                    config["phoneme_id_map"]["a"])
    path = folder / "other.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return ["--prev-config", str(path)]


def _edit_config(folder, **changes):
    path = folder / "out" / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config.update(changes)
    path.write_text(json.dumps(config), encoding="utf-8")
    return []


@pytest.mark.parametrize("change, message", [
    (lambda folder: ["--language", "pt-PT"], "has --language 'en-US', and this run has 'pt-PT'"),
    (lambda folder: ["--phoneme-type", "unicode"], "has --phoneme-type 'graphemes', and this run has 'unicode'"),
    (lambda folder: _edit_config(folder, alphabet="ipa"), "has --alphabet 'ipa', and this run has 'unicode'"),
    (_other_prev_config, "does not give the ids of"),
    (lambda folder: _edit_config(folder, phoneme_id_map={}), "there is no phoneme_id_map in"),
    (lambda folder: _edit_config(folder, phoneme_id_map={"_": 0}), "does not have. Run again without --resume."),
], ids=["language", "phoneme_type", "alphabet", "prev_config", "no_map", "ids_not_in_map"])
def test_a_resume_that_cannot_keep_the_ids_stops_and_writes_nothing(tmp_path, change, message):
    folder = tmp_path / "toy"
    _first_run(folder)
    _metadata(folder, len(SENTENCES))
    args = change(folder)
    out = folder / "out"
    before = [(out / name).read_bytes() for name in ("config.json", "dataset.jsonl")]

    done = subprocess.run(
        [sys.executable, "-m", "phoonnx_train.preprocess", "--input-dir", str(folder / "data"),
         "--output-dir", str(out), *BASE_ARGS, *ARGS, "--resume", *args],
        cwd=ROOT, env=_environment(), capture_output=True, text=True, timeout=600)

    assert done.returncode == 2, done.stdout + done.stderr
    assert "--resume cannot keep the phoneme ids" in done.stderr
    assert message in done.stderr
    assert [(out / name).read_bytes() for name in ("config.json", "dataset.jsonl")] == before
