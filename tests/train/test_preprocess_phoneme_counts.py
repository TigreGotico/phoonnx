"""``phoneme_counts`` in the config.json that preprocess writes.

The phonemes are graphemes, so each expected count is read off the sentences by hand.
"""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from phoonnx.closest_symbol import ClosestSymbols
from phoonnx.config import VoiceConfig
from tests.train.test_preprocess_parity import BASE_ARGS, ROOT, _environment

FIRST = ["abba.", "ab ab"]
ALL = FIRST + ["cab!"]
# "abba." + "ab ab" + "cab!"
ALL_COUNTS = {" ": 1, "!": 1, ".": 1, "a": 5, "b": 5, "c": 1}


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
    del config["phonemizer_identity"]["version"], config["phonemizer_identity"]["revision"]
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


def test_a_prev_config_run_counts_its_own_rows(tmp_path):
    _preprocess(tmp_path, ALL)

    config = _preprocess(tmp_path, ["cab!"], "--prev-config", str(tmp_path / "out" / "config.json"), out="tuned")

    assert config["phoneme_counts"] == {"!": 1, "a": 1, "b": 1, "c": 1}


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
