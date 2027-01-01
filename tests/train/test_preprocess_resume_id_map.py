"""--resume keeps the phoneme ids of the rows that dataset.jsonl already holds."""
import hashlib
import json
import subprocess
import sys

import pytest

from tests.train.test_preprocess_parity import BASE_ARGS, ROOT, SENTENCES, _environment, _preprocess, _write_dataset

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


def _resume(folder, *args):
    return subprocess.run(
        [sys.executable, "-m", "phoonnx_train.preprocess", "--input-dir", str(folder / "data"),
         "--output-dir", str(folder / "out"), *BASE_ARGS, *ARGS, "--resume", *args],
        cwd=ROOT, env=_environment(), capture_output=True, text=True, timeout=600)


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


def test_a_resume_numbers_new_symbols_after_a_gap_and_counts_the_symbols_of_the_kept_rows(tmp_path):
    folder = tmp_path / "toy"
    first, _ = _first_run(folder)
    old = {**first["phoneme_id_map"], "§": 60}
    _edit_config(folder, phoneme_id_map=old)
    _metadata(folder, 2)

    done = _resume(folder)

    assert done.returncode == 0, done.stdout + done.stderr
    config, lines = _read(folder)
    added = sorted(set(config["phoneme_id_map"]) - set(old))
    assert [config["phoneme_id_map"][s] for s in added] == list(range(61, 61 + len(added)))
    assert config["num_symbols"] == 61 + len(added)
    row_ids = {i for line in lines for i in json.loads(line)["phoneme_ids"]}
    unused = [s for s, i in config["phoneme_id_map"].items() if i not in row_ids and s not in ("_", "^", "$", " ")]
    assert "§" in unused
    assert f"{len(unused)} phoneme map symbols never occur in the corpus" in done.stderr


@pytest.mark.parametrize("first_language, resume_language", [("en-US", "en_us"), ("pt-PT", "pt_PT")])
def test_a_resume_reads_another_spelling_of_the_language(tmp_path, first_language, resume_language):
    folder = tmp_path / "toy"
    _, first_lines = _first_run(folder, "--language", first_language)
    _metadata(folder, len(SENTENCES))

    done = _resume(folder, "--language", resume_language)

    assert done.returncode == 0, done.stdout + done.stderr
    assert len(_read(folder)[1]) == len(first_lines) + 1


def test_a_resume_reads_a_prev_config_of_one_id_lists(tmp_path):
    folder = tmp_path / "toy"
    first, first_lines = _first_run(folder)
    base = folder / "base.json"
    base.write_text(json.dumps({**first, "phoneme_id_map": {s: [i] for s, i in first["phoneme_id_map"].items()}}),
                    encoding="utf-8")
    _metadata(folder, 2, new_text="Good night.")

    done = _resume(folder, "--prev-config", str(base))

    assert done.returncode == 0, done.stdout + done.stderr
    config, lines = _read(folder)
    assert config["phoneme_id_map"] == first["phoneme_id_map"]
    assert len(lines) == len(first_lines) + 1


def test_a_resume_of_a_corpus_only_map_seeds_no_table(tmp_path):
    folder = tmp_path / "toy"
    # the ipa alphabet seeds its table into a map that is not corpus-only
    first, _ = _first_run(folder, "--alphabet", "ipa", "--corpus-only-map")
    assert "ʃ" not in first["phoneme_id_map"]
    _metadata(folder, 2)

    done = _resume(folder, "--alphabet", "ipa")

    assert done.returncode == 0, done.stdout + done.stderr
    config, _ = _read(folder)
    added = set(config["phoneme_id_map"]) - set(first["phoneme_id_map"])
    assert added == set(NEW_TEXT.lower()) - set(first["phoneme_id_map"])


def _other_prev_config(folder):
    config, _ = _read(folder)
    config["phoneme_id_map"]["a"], config["phoneme_id_map"]["e"] = (config["phoneme_id_map"]["e"],
                                                                    config["phoneme_id_map"]["a"])
    path = folder / "other.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return ["--prev-config", str(path)]


def _short_prev_config(folder):
    config, _ = _read(folder)
    del config["phoneme_id_map"]["a"]
    path = folder / "short.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return ["--prev-config", str(path)]


def _remove_config(folder):
    (folder / "out" / "config.json").unlink()
    return []


def _list_values(folder):
    config, _ = _read(folder)
    return _edit_config(folder, phoneme_id_map={s: [i] for s, i in config["phoneme_id_map"].items()})


def _files(out):
    return {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in out.rglob("*") if p.is_file()}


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
    (_short_prev_config, "does not give the ids of"),
    (_remove_config, "config.json is missing"),
    (_list_values, "gives '_' the value [0], not one id"),
    (lambda folder: _edit_config(folder, phoneme_id_map={}), "there is no phoneme_id_map in"),
    (lambda folder: _edit_config(folder, phoneme_id_map={"_": 0}), "does not have. Run again without --resume."),
], ids=["language", "phoneme_type", "alphabet", "prev_config", "prev_config_lacks_a_symbol", "no_config",
        "list_values", "no_map", "ids_not_in_map"])
def test_a_resume_that_cannot_keep_the_ids_stops_and_writes_nothing(tmp_path, change, message):
    folder = tmp_path / "toy"
    _first_run(folder)
    _metadata(folder, len(SENTENCES))
    args = change(folder)
    before = _files(folder / "out")

    done = _resume(folder, *args)

    assert done.returncode == 2, done.stdout + done.stderr
    assert "--resume cannot keep the phoneme ids" in done.stderr
    assert message in done.stderr
    # every file, the audio cache included
    assert _files(folder / "out") == before
