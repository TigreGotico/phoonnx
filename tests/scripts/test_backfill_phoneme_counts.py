"""scripts/backfill_phoneme_counts.py: the key that preprocess writes, for a config that lacks it."""
import json
import subprocess
import sys

import pytest

from tests.train.test_preprocess_parity import ROOT, _environment
from tests.train.test_preprocess_phoneme_counts import ALL, ALL_COUNTS, _preprocess


def _backfill(config, dataset, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "backfill_phoneme_counts.py"), str(config), str(dataset), *args],
        cwd=ROOT, env=_environment(), capture_output=True, text=True, timeout=600)


def _write(folder, id_map, rows, **extra):
    config = folder / "config.json"
    config.write_text(json.dumps({"phoneme_id_map": id_map, **extra}), encoding="utf-8")
    dataset = folder / "dataset.jsonl"
    dataset.write_text("".join(json.dumps({"phoneme_ids": ids}) + "\n" for ids in rows), encoding="utf-8")
    return config, dataset


def test_the_key_is_the_one_that_preprocess_writes(tmp_path):
    written = _preprocess(tmp_path, ALL)
    config = tmp_path / "voice.json"
    config.write_text(json.dumps({k: v for k, v in written.items() if k != "phoneme_counts"}), encoding="utf-8")

    done = _backfill(config, tmp_path / "out" / "dataset.jsonl")

    assert done.returncode == 0, done.stderr
    got = json.loads(config.read_text(encoding="utf-8"))
    assert got == written
    assert got["phoneme_counts"] == ALL_COUNTS


def test_a_piper_map_of_id_lists_with_its_own_special_tokens_and_a_shared_id(tmp_path):
    id_map = {"#": [0], "^": [1], "$": [2], "a": [3], ".": [4], "。": [4], "b": [5]}
    config, dataset = _write(tmp_path, id_map, [[1, 0, 3, 0, 4, 0, 2], [1, 0, 3, 0, 2]], pad="#", blank="#")

    done = _backfill(config, dataset)

    assert done.returncode == 0, done.stderr
    assert json.loads(config.read_text(encoding="utf-8"))["phoneme_counts"] == {".": 1, "a": 2, "。": 1}


@pytest.mark.parametrize("counts, code", [({"a": 2}, 0), ({"a": 3}, 1), ({"a": 2, "b": 0}, 1), (None, 1)],
                         ids=["right", "wrong_count", "zero_count_symbol", "missing"])
def test_check_writes_nothing(tmp_path, counts, code):
    extra = {} if counts is None else {"phoneme_counts": counts}
    config, dataset = _write(tmp_path, {"_": 0, "^": 1, "$": 2, "a": 3, "b": 4}, [[1, 0, 3, 0, 3, 0, 2]], **extra)
    before = config.read_bytes()

    done = _backfill(config, dataset, "--check")

    assert done.returncode == code, done.stderr
    assert ("phoneme_counts" in done.stderr) == bool(code)
    assert config.read_bytes() == before


def test_an_id_without_a_symbol_stops_and_writes_nothing(tmp_path):
    config, dataset = _write(tmp_path, {"_": 0, "^": 1, "$": 2, "a": 3}, [[1, 0, 3, 0, 9, 0, 2]])
    before = config.read_bytes()

    done = _backfill(config, dataset)

    assert done.returncode == 1
    assert "no symbol for the ids [9]" in done.stderr
    assert config.read_bytes() == before


MAP = {"_": 0, "^": 1, "$": 2, "a": 3, "b": 4}


@pytest.mark.parametrize("record", [{}, {"prev_phoneme_counts": None}], ids=["older_config", "fine_tune_record"])
def test_prev_config_adds_the_counts_of_the_earlier_voice(tmp_path, record):
    config, dataset = _write(tmp_path, MAP, [[1, 0, 3, 0, 3, 0, 2]], **record)
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"phoneme_counts": {"a": 5, "b": 7}}), encoding="utf-8")

    done = _backfill(config, dataset, "--prev-config", str(base))

    assert done.returncode == 0, done.stderr
    got = json.loads(config.read_text(encoding="utf-8"))
    assert got["phoneme_counts"] == {"a": 7, "b": 7}
    assert got.get("prev_phoneme_counts") == ({"a": 5, "b": 7} if record else None)
    # the recorded counts serve a later check
    assert _backfill(config, dataset, "--check", *([] if record else ["--prev-config", str(base)])).returncode == 0


@pytest.mark.parametrize("base_config, record, args, message", [
    ({}, {}, True, "has no phoneme_counts"),
    ({"phoneme_counts": {}}, {}, True, "has no phoneme_counts"),
    ({}, {"prev_phoneme_counts": None}, False, "give its config.json as --prev-config"),
    ({"phoneme_counts": {"z": 1}}, {}, True, "does not hold: ['z']"),
], ids=["earlier_without_counts", "earlier_with_an_empty_object", "no_prev_config_given", "symbol_outside_the_map"])
def test_a_fine_tune_without_usable_earlier_counts_writes_nothing(tmp_path, base_config, record, args, message):
    config, dataset = _write(tmp_path, MAP, [[1, 0, 3, 0, 2]], **record)
    base = tmp_path / "base.json"
    base.write_text(json.dumps(base_config), encoding="utf-8")
    before = config.read_bytes()

    done = _backfill(config, dataset, *(["--prev-config", str(base)] if args else []))

    assert done.returncode == 1
    assert message in done.stderr
    assert config.read_bytes() == before


@pytest.mark.parametrize("missing", ["config", "dataset", "prev_config"])
def test_a_missing_file_gives_one_line(tmp_path, missing):
    config, dataset = _write(tmp_path, MAP, [[1, 0, 3, 0, 2]])
    paths = {"config": config, "dataset": dataset, "prev_config": config}
    paths[missing] = tmp_path / "absent"

    done = _backfill(paths["config"], paths["dataset"], "--prev-config", str(paths["prev_config"]))

    assert done.returncode == 1
    # onnxruntime can write device warnings to stderr when it is imported
    own = [line for line in done.stderr.splitlines() if "[W:onnxruntime:" not in line]
    assert own == [f"[Errno 2] No such file or directory: '{tmp_path / 'absent'}'"]


def test_a_cut_last_row_is_left_out_with_a_warning(tmp_path):
    config, dataset = _write(tmp_path, MAP, [[1, 0, 3, 0, 2]])
    with open(dataset, "a", encoding="utf-8") as handle:
        handle.write('{"phoneme_ids": [1, 0, 4')

    done = _backfill(config, dataset)

    assert done.returncode == 0, done.stderr
    assert "Ignoring truncated/malformed row" in done.stderr and "Traceback" not in done.stderr
    assert json.loads(config.read_text(encoding="utf-8"))["phoneme_counts"] == {"a": 1}


def test_the_joined_folder_of_the_language_recipe(tmp_path):
    """"A voice with a language input" of docs/training/training.md, on two toy languages."""
    languages = ("--lang-id-map", "pt=0,pt-PT=0,pt-BR=1")
    first = _preprocess(tmp_path, ["aba.", "bola"], "--language", "pt-PT", *languages, out="pt-PT")
    _preprocess(tmp_path, ["cabo!", "ali"], "--language", "pt-BR", *languages,
                "--prev-config", str(tmp_path / "pt-PT" / "config.json"), out="pt-BR")
    joined = tmp_path / "all"
    joined.mkdir()
    config, dataset = joined / "config.json", joined / "dataset.jsonl"
    config.write_bytes((tmp_path / "pt-PT" / "config.json").read_bytes())
    dataset.write_bytes(b"".join((tmp_path / name / "dataset.jsonl").read_bytes() for name in ("pt-PT", "pt-BR")))
    assert "prev_phoneme_counts" not in first
    recipe = (ROOT / "docs" / "training" / "training.md").read_text(encoding="utf-8")
    assert "\npython scripts/backfill_phoneme_counts.py prep/all/config.json prep/all/dataset.jsonl\n" in recipe

    assert _backfill(config, dataset, "--check").returncode == 1
    assert _backfill(config, dataset).returncode == 0
    assert _backfill(config, dataset, "--check").returncode == 0

    # "aba." "bola" "cabo!" "ali"
    assert json.loads(config.read_text(encoding="utf-8"))["phoneme_counts"] == {
        "!": 1, ".": 1, "a": 5, "b": 3, "c": 1, "i": 1, "l": 2, "o": 2}
