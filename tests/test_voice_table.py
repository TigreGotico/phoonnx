"""docs/voices.md is what tools/build_voice_table.py writes from the three voice sweep results."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_voice_table as table  # noqa: E402
import pytest  # noqa: E402


def test_voice_table_is_the_result_files():
    assert table.PAGE.read_text(encoding="utf-8") == table.render(table.read_results())


def test_every_path_has_a_record_for_every_leader_language():
    results = table.read_results()
    assert {path: sorted(by_lang) for path, by_lang in results.items()} == {
        path: sorted(table.LANGS) for path in table.PATHS}
    for path, by_lang in results.items():
        assert {r["path"] for r in by_lang.values()} == {path}


def test_the_pt_pt_floor_names_its_set():
    asr = table.read_results()["index"]["pt-PT"]["asr"]
    assert asr["set"] == "fsicoli/common_voice_22_0@ae911de250fe9375d08e2daa2105b671d659d446"
    assert round(asr["floor"], 3) == 0.115


def record(lang="de-DE", status="ok", wer=None, floor=0.1, verified=True):
    found = {"requested_lang": lang, "status": status, "asr": {"verified": verified, "floor": floor}}
    return found if wer is None else {**found, "wer": wer}


@pytest.mark.parametrize("found, text", [
    (record(wer=0.2), "PASS 0.20"),
    (record(wer=0.4), "FAIL 0.40"),
    (record(lang="hi-IN", wer=0.4), "PASS 0.40"),
    (record(status="unintelligible", wer=0.6), "FAIL 0.60"),
    (record(wer=0.1, floor=0.3), "ASR-UNVERIFIED"),
    (record(wer=None, floor=None, verified=False), "ASR-UNVERIFIED"),
    (record(status="load_failed"), "FAIL (load_failed)"),
    (record(status="partial", wer=0.1), "FAIL 0.10"),
    (record(lang="kab", status="no_sentences", verified=False), "no_sentences"),
    (record(lang="da-DK", status="load_failed"),
     "[FAIL (load_failed)](https://github.com/TigreGotico/phoonnx/issues/1329)"),
    (record(lang="mwr", status="no_sentences", verified=False),
     "[no_sentences](https://github.com/TigreGotico/phoonnx/issues/1410)"),
    (record(lang="da-DK", wer=0.0), "PASS 0.00"),
])
def test_a_cell_gives_the_class_and_links_the_issue_of_its_language(found, text):
    assert table.cell(found) == text
