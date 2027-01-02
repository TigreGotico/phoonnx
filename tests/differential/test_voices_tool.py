"""The voice differential: its records repeat, each voice speaks, and ``--diff`` counts what differs."""
import json
import subprocess
import sys

from tests.differential import voices

RECORD = {"chunks": [[64, 22050, 0.5, 1.0]], "runs": [], "marks": [], "warnings": []}


def run_diff(tmp_path, first, second):
    paths = []
    for name, records in (("a.json", first), ("b.json", second)):
        path = tmp_path / name
        path.write_text(json.dumps(records), encoding="utf-8")
        paths.append(str(path))
    return subprocess.run([sys.executable, "-I", voices.__file__, "--diff", *paths],
                          capture_output=True, text=True)


def test_diff_of_a_file_with_itself(tmp_path):
    records = {"v / plain": RECORD}
    result = run_diff(tmp_path, records, records)
    assert result.stdout == "0 different records\n"
    assert result.returncode == 0


def test_diff_names_the_case_that_differs(tmp_path):
    changed = {**RECORD, "chunks": [[128, 22050, 0.5, 1.0]]}
    result = run_diff(tmp_path, {"v / plain": RECORD, "v / slow": RECORD},
                      {"v / plain": RECORD, "v / slow": changed})
    assert result.stdout.splitlines() == [
        "v / slow",
        "  chunks A: [[64, 22050, 0.5, 1.0]]",
        "  chunks B: [[128, 22050, 0.5, 1.0]]",
        "1 different records",
    ]
    assert result.returncode == 1


def test_diff_counts_a_case_that_one_file_lacks(tmp_path):
    result = run_diff(tmp_path, {"v / plain": RECORD}, {"v / plain": RECORD, "v / slow": RECORD})
    assert result.stdout.splitlines()[0] == "v / slow"
    assert result.stdout.splitlines()[-1] == "1 different records"
    assert result.returncode == 1


def test_two_runs_give_equal_records():
    first = voices.make_records("vits-native")
    assert first
    assert voices.make_records("vits-native") == first


def test_every_voice_speaks_plain_text():
    records = voices.make_records("/ plain")
    assert sorted(records) == sorted(f"{name} / plain" for name in (
        "vits-native", "vits-speakers", "vits-piper", "vits-streaming", "vits-espeak"))
    for name, record in records.items():
        if "skipped" not in record:
            assert "error" not in record, (name, record["error"])
            assert record["runs"] and record["chunks"], name


def test_the_streaming_voice_streams_a_sentence_in_parts():
    record = voices.make_records("vits-streaming / stream parts")["vits-streaming / stream parts"]
    # four sentences, each longer than one decoder part
    assert len(record["chunks"]) > 4
