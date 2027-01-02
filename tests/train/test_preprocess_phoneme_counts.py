"""``phoneme_counts`` in the config.json that preprocess writes.

The phonemes are graphemes, so each expected count is read off the sentences by hand.
"""
import json
import logging
import multiprocessing
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from click.testing import CliRunner

from phoonnx.closest_symbol import ClosestSymbols
from phoonnx.config import VoiceConfig
from phoonnx_train import preprocess
from phoonnx_train.preprocess.phoneme_counts import phoneme_counts
from tests.train.test_preprocess_parity import BASE_ARGS, IDENTITY_NAMES, ROOT, _environment

FIRST = ["abba.", "ab ab"]
ALL = FIRST + ["cab!"]
# "abba." + "ab ab" + "cab!"
ALL_COUNTS = {" ": 1, "!": 1, ".": 1, "a": 5, "b": 5, "c": 1}
# ALL_COUNTS, plus "cab!" of a fine-tune
TUNED_COUNTS = {" ": 1, "!": 2, ".": 1, "a": 6, "b": 6, "c": 2}


def _write_data(folder: Path, sentences):
    (folder / "wavs").mkdir(parents=True, exist_ok=True)
    lines = []
    for index, sentence in enumerate(sentences):
        (folder / "wavs" / f"clip{index}.wav").write_bytes(b"not read with --skip-audio")
        lines.append(f"clip{index}|{sentence}")
    (folder / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _preprocess(folder: Path, sentences, *args, out="out") -> dict:
    """The config.json of one run over *sentences*."""
    _write_data(folder / f"data-{out}", sentences)
    done = subprocess.run(
        [sys.executable, "-m", "phoonnx_train.preprocess", "--input-dir", str(folder / f"data-{out}"),
         "--output-dir", str(folder / out), "--skip-audio", *BASE_ARGS, *args],
        cwd=ROOT, env=_environment(), capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads((folder / out / "config.json").read_text(encoding="utf-8"))


def test_the_counts_of_the_symbols_of_the_written_rows(tmp_path):
    config = _preprocess(tmp_path, ALL)

    counts = config["phoneme_counts"]
    assert counts == ALL_COUNTS
    assert list(counts) == [" ", "!", ".", "a", "b", "c"]
    # the map has the pad, BOS, EOS and symbols that no row holds
    assert {"_", "^", "$", "ʃ"} <= set(config["phoneme_id_map"])
    symbol = {i: s for s, i in config["phoneme_id_map"].items()}
    rows = (tmp_path / "out" / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    ids = [i for row in rows for i in json.loads(row)["phoneme_ids"]]
    decoded = Counter(symbol[i] for i in ids if symbol[i] not in ("_", "^", "$"))
    assert counts == decoded
    assert sum(counts.values()) == sum(decoded.values()) == 14


def test_the_other_keys_of_the_config_stay_as_they_are(tmp_path):
    config = _preprocess(tmp_path, ALL, "--corpus-only-map", "--dataset-name", "toy", "--audio-quality", "low")

    assert config.pop("phoneme_counts") == ALL_COUNTS
    # these follow the installed releases
    del config["phoonnx_version"], config["phonemizer_registry_version"]
    config["phonemizer_identity"] = {name: config["phonemizer_identity"][name] for name in IDENTITY_NAMES}
    assert config == {
        "dataset": "toy",
        "audio": {"sample_rate": 22050, "quality": "low"},
        "lang_code": "en-US",
        "inference": {"noise_scale": 0.667, "length_scale": 1, "noise_w": 0.8, "add_diacritics": False},
        "alphabet": "ipa",
        "phoneme_type": "graphemes",
        "phonemizer_model": "",
        "keep_punctuation": True,
        "text_casing": "ignore",
        "phoneme_id_map": {"_": 0, "^": 1, "$": 2, " ": 3, "!": 4, ".": 5, "a": 6, "b": 7, "c": 8},
        "num_symbols": 9,
        "num_speakers": 1,
        "speaker_id_map": {},
        "phonemizer_registry": "scriptconv",
        "phonemizer_identity": {"backend": "graphemes", "distribution": "scriptconv", "lang": "en-US",
                                "frontend": None},
        "phonemes_phonemized": 3,
        "phonemes_from_column": 0,
    }


def test_a_resume_counts_the_kept_rows_and_the_new_rows(tmp_path):
    assert _preprocess(tmp_path, FIRST)["phoneme_counts"] == {" ": 1, ".": 1, "a": 4, "b": 4}

    resumed = _preprocess(tmp_path, ALL, "--resume")

    assert len((tmp_path / "out" / "dataset.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert resumed["phoneme_counts"] == ALL_COUNTS


def _base(folder: Path, **changes) -> str:
    """The config.json of a run over ALL, with *changes*; a None value removes the key."""
    config = {**_preprocess(folder, ALL), **changes}
    path = folder / "base.json"
    path.write_text(json.dumps({k: v for k, v in config.items() if v is not None}), encoding="utf-8")
    return str(path)


def _preprocess_here(folder: Path, sentences, monkeypatch, caplog, *args, out="out"):
    """The config.json of a run in this process, and the warnings about the counts."""
    _write_data(folder / f"data-{out}", sentences)
    monkeypatch.setattr(preprocess.workers, "Process", multiprocessing.get_context("fork").Process)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="preprocess"):
        result = CliRunner().invoke(preprocess.cli, [
            "--input-dir", str(folder / f"data-{out}"), "--output-dir", str(folder / out), "--skip-audio",
            *BASE_ARGS, *args])
    assert result.exit_code == 0, result.output
    config = json.loads((folder / out / "config.json").read_text(encoding="utf-8"))
    return config, [r.getMessage() for r in caplog.records if "phoneme_counts" in r.getMessage()]


def test_a_fine_tune_adds_its_rows_to_the_counts_of_the_earlier_voice(tmp_path):
    config = _preprocess(tmp_path, ["cab!"], "--prev-config", _base(tmp_path), out="tuned")

    assert config["phoneme_counts"] == TUNED_COUNTS
    assert list(config["phoneme_counts"]) == [" ", "!", ".", "a", "b", "c"]
    assert config["prev_phoneme_counts"] == ALL_COUNTS


@pytest.mark.parametrize("earlier", [None, {}], ids=["no_key", "empty_object"])
def test_a_fine_tune_of_a_voice_without_counts_writes_none_and_warns(tmp_path, monkeypatch, caplog, earlier):
    base = _base(tmp_path, phoneme_counts=earlier)

    config, warnings = _preprocess_here(tmp_path, ["cab!"], monkeypatch, caplog, "--prev-config", base, out="tuned")

    assert "phoneme_counts" not in config
    assert config["prev_phoneme_counts"] is None
    assert warnings == [
        "No phoneme_counts: the earlier voice has none, so what it learned is unknown. Add the key to its "
        "config.json with scripts/backfill_phoneme_counts.py and its dataset.jsonl, then to this one with "
        "--prev-config."]


def test_a_resume_reads_the_counts_that_the_earlier_voice_got_later(tmp_path):
    base = _base(tmp_path, phoneme_counts=None)
    assert _preprocess(tmp_path, ["cab!"], "--prev-config", base, out="tuned")["prev_phoneme_counts"] is None
    earlier = json.loads(Path(base).read_text(encoding="utf-8"))
    Path(base).write_text(json.dumps({**earlier, "phoneme_counts": ALL_COUNTS}), encoding="utf-8")

    resumed = _preprocess(tmp_path, ["cab!", "abba."], "--resume", "--prev-config", base, out="tuned")

    assert resumed["prev_phoneme_counts"] == ALL_COUNTS
    assert resumed["phoneme_counts"] == {" ": 1, "!": 2, ".": 2, "a": 8, "b": 8, "c": 2}


def _without_counts(folder: Path) -> Path:
    """The config.json of a run over FIRST, without the key, as an older preprocess wrote it."""
    config = _preprocess(folder, FIRST)
    del config["phoneme_counts"]
    path = folder / "out" / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_a_resume_of_a_config_without_counts_writes_none_and_warns(tmp_path, monkeypatch, caplog):
    _without_counts(tmp_path)

    config, warnings = _preprocess_here(tmp_path, ALL, monkeypatch, caplog, "--resume")

    assert len((tmp_path / "out" / "dataset.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert "phoneme_counts" not in config and "prev_phoneme_counts" not in config
    assert warnings == [
        "No phoneme_counts: the resumed config.json has none, so the dataset may be a fine-tune and what its "
        "voice learned is unknown. For a fine-tune, resume with --prev-config. For another dataset, add the "
        "key with scripts/backfill_phoneme_counts.py."]


def test_a_resume_of_a_config_without_counts_takes_those_of_prev_config(tmp_path):
    config = json.loads(_without_counts(tmp_path).read_text(encoding="utf-8"))
    base = tmp_path / "base.json"
    base.write_text(json.dumps({**config, "phoneme_counts": {"a": 2}}), encoding="utf-8")

    resumed = _preprocess(tmp_path, ALL, "--resume", "--prev-config", str(base))

    assert resumed["prev_phoneme_counts"] == {"a": 2}
    assert resumed["phoneme_counts"] == {" ": 1, "!": 1, ".": 1, "a": 7, "b": 5, "c": 1}


def test_a_phonevits_config_has_neither_key(tmp_path):
    base = _base(tmp_path)

    for name, args in (("plain", []), ("tuned", ["--prev-config", base])):
        config = _preprocess(tmp_path, ALL, "--phonevits", *args, out=name)

        assert "phoneme_counts" not in config and "prev_phoneme_counts" not in config


def test_a_blank_that_is_not_the_pad_is_not_counted():
    config = {"phoneme_id_map": {"_": 0, "^": 1, "$": 2, "a": 3, "#": 4}, "blank": "#"}

    assert phoneme_counts({0: 1, 1: 1, 2: 1, 3: 2, 4: 3}, config) == {"a": 2}


@pytest.mark.parametrize("again", [True, False], ids=["with_prev_config", "without_prev_config"])
def test_a_resumed_fine_tune_adds_the_earlier_counts_once(tmp_path, again):
    base = _base(tmp_path)
    _preprocess(tmp_path, ["cab!"], "--prev-config", base, out="tuned")

    resumed = _preprocess(tmp_path, ["cab!", "abba."], "--resume", *(["--prev-config", base] if again else []),
                          out="tuned")

    # TUNED_COUNTS plus "abba."
    expected = {" ": 1, "!": 2, ".": 2, "a": 8, "b": 8, "c": 2}
    assert resumed["phoneme_counts"] == expected
    assert resumed["prev_phoneme_counts"] == ALL_COUNTS
    full = _preprocess(tmp_path, ["cab!", "abba."], "--prev-config", base, out="full")
    assert full["phoneme_counts"] == expected


def test_an_earlier_count_of_a_symbol_outside_the_map_stops_the_run(tmp_path):
    base = _base(tmp_path, phoneme_counts={"§": 1})
    _write_data(tmp_path / "data", ["cab!"])

    done = subprocess.run(
        [sys.executable, "-m", "phoonnx_train.preprocess", "--input-dir", str(tmp_path / "data"),
         "--output-dir", str(tmp_path / "tuned"), "--skip-audio", *BASE_ARGS, "--prev-config", base],
        cwd=ROOT, env=_environment(), capture_output=True, text=True, timeout=600)

    assert done.returncode != 0
    assert "does not hold: ['§']" in done.stderr
    assert not (tmp_path / "tuned" / "dataset.jsonl").exists()


def test_two_workers_count_as_one_worker_does(tmp_path):
    config = _preprocess(tmp_path, ALL, "--max-workers", "2")

    assert config["phoneme_counts"] == ALL_COUNTS


def test_synthesis_reads_the_counts_of_a_written_config(tmp_path):
    config = _preprocess(tmp_path, ALL)

    vocabulary = VoiceConfig.from_dict(config).tokenizer.vocabulary

    assert vocabulary.counts == ALL_COUNTS
    untrained = ClosestSymbols(vocabulary).untrained
    assert "ʃ" in untrained
    assert not {"a", "b", "c"} & untrained
