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
    assert result.stdout == "compared 1 cases (0 skipped, 0 with an error)\n0 different records\n"
    assert result.returncode == 0


def test_diff_counts_the_skipped_cases_and_the_errors(tmp_path):
    records = {"v / plain": RECORD, "w / plain": {"skipped": "no phonemizer"},
               "v / slow": {**RECORD, "error": "ValueError: no"}}
    result = run_diff(tmp_path, records, records)
    assert result.stdout.splitlines() == ["compared 3 cases (1 skipped, 1 with an error)", "0 different records"]
    assert result.returncode == 0


def test_diff_of_no_case_is_not_a_pass(tmp_path):
    result = run_diff(tmp_path, {}, {})
    assert result.stdout == "no cases to compare\n"
    assert result.returncode == 2


def test_diff_names_the_case_that_differs(tmp_path):
    changed = {**RECORD, "chunks": [[128, 22050, 0.5, 1.0]]}
    result = run_diff(tmp_path, {"v / plain": RECORD, "v / slow": RECORD},
                      {"v / plain": RECORD, "v / slow": changed})
    assert result.stdout.splitlines() == [
        "v / slow",
        "  chunks A: [[64, 22050, 0.5, 1.0]]",
        "  chunks B: [[128, 22050, 0.5, 1.0]]",
        "compared 2 cases (0 skipped, 0 with an error)",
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
        "vits-native", "vits-speakers", "vits-piper", "vits-streaming", "vits-espeak",
        "tinyvoca-vanya", "vits-unset"))
    for name, record in records.items():
        if "skipped" not in record:
            assert "error" not in record, (name, record["error"])
            assert record["runs"], name
            assert record["chunks"], name


def test_the_runs_are_recorded_when_the_session_class_has_a_run_of_its_own(monkeypatch):
    # a helper that assigns to InferenceSession.run leaves such an attribute behind
    import onnxruntime
    monkeypatch.setattr(onnxruntime.InferenceSession, "run", onnxruntime.InferenceSession.run)
    assert voices.make_records("vits-native / plain")["vits-native / plain"]["runs"]


def test_the_spellings_of_the_machine_do_not_reach_the_records(tmp_path, monkeypatch):
    plain = voices.make_records("vits-native / spelled")
    (tmp_path / "en.txt").write_text("OpenVoiceOS: something else\nevery: each\n", encoding="utf-8")
    monkeypatch.setenv("PHOONNX_PHONETIC_SPELLINGS_DIR", str(tmp_path))
    assert voices.make_records("vits-native / spelled") == plain


def test_the_streaming_voice_streams_a_sentence_in_parts():
    record = voices.make_records("vits-streaming / stream parts")["vits-streaming / stream parts"]
    # four sentences, each longer than one decoder part
    assert len(record["chunks"]) > 4
