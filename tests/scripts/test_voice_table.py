"""docs/voice_qa.md is what scripts/build_voice_table.py writes from the three voice sweep results."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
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


def test_the_commands_of_the_page_give_every_sentence_id_and_the_floor_files():
    voice = {"voice": "v", "engine": "piper", "requested_lang": "de-DE", "status": "ok", "wer": 0.1,
             "seed": 0, "versions": {"phoonnx": "1.0.0"}, "asr": {"verified": True, "floor": 0.1}}
    page = table.render({path: {"de-DE": voice} for path in table.PATHS})
    block = page.split("```bash\n")[1].split("```")[0]
    shown = subprocess.run(["bash", "-c", block.replace("python ", "echo ")], capture_output=True, text=True,
                           check=True).stdout.splitlines()
    first_run = shown[0].split()
    assert [first_run[i + 1] for i, a in enumerate(first_run) if a == "--asr-floor"] == [
        "docs/data/voice_qa_floor.json", "docs/data/asr_floor_pt-PT.json"]
    ids = first_run[first_run.index("--sentence-ids") + 1:first_run.index("--asr-floor")]
    assert ids == [f"w{n:02d}" for n in range(1, 21)]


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


def test_the_figure_leaves_out_a_voice_with_an_unverified_floor():
    plugin = {"de-DE": record(wer=0.1), "hi-IN": record(lang="hi-IN", wer=0.3, floor=0.29)}
    assert [r["lang"] for r in table.figure_data(plugin)] == ["de-DE"]


def test_the_rerun_command_of_the_page_reads_only_files_of_the_repository():
    block = table.render(table.read_results()).split("```bash\n")[1].split("```")[0]
    inputs = [word for word in block.split() if word.endswith((".py", ".tsv", ".json"))]
    assert inputs
    assert [path for path in inputs if not (ROOT / path).is_file()] == []


def test_the_page_names_the_engine_that_gave_the_espeak_phonemes():
    voice = record(wer=0.1)
    voice.update(voice="v", engine="piper", seed=0, versions={"phoonnx": "1.0.0"},
                 resolved={"phonemizer": {"backend": "espeak", "distribution": "espyak", "version": "9.9"}})
    page = table.render({path: {"de-DE": voice} for path in table.PATHS})
    assert "eSpeak phonemes came from espyak 9.9." in page
