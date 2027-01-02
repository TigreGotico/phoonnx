"""docs/voice_qa.md is what scripts/build_voice_table.py writes from the three voice sweep results."""
import json
import os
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
    measured = json.loads((ROOT / "docs/data/asr_floor_pt-PT.json").read_text(encoding="utf-8"))
    assert asr["set"] == f"{measured['dataset']}@{measured['revision']}, {measured['selection']}"
    assert asr["floor"] == measured["corpus_wer"]


def test_the_commands_of_the_page_give_every_sentence_id_and_the_floor_files(tmp_path):
    voice = {"voice": "v", "engine": "piper", "requested_lang": "de-DE", "status": "ok", "wer": 0.1,
             "seed": 0, "versions": {"phoonnx": "1.0.0"}, "asr": {"verified": True, "floor": 0.1}}
    page = table.render({path: {"de-DE": voice} for path in table.PATHS})
    block = page.split("```bash\n")[1].split("```")[0]
    (tmp_path / "docs/data").mkdir(parents=True)
    shown = subprocess.run(["bash", "-c", block.replace("python ", "echo ")], capture_output=True, text=True,
                           cwd=tmp_path).stdout.splitlines()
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


#: Stands for `python` in the page command. `run` writes one line per language and skips the
#: voices that --out holds, as the sweep does; `merge` concatenates.
FAKE_PYTHON = """#!{python}
import os, sys
args = sys.argv[1:]
if args[0] != "scripts/voice_sweep.py":
    sys.exit(0)
out = args[args.index("--out") + 1]
if args[1] == "merge":
    with open(out, "w") as sink:
        for name in args[-2:]:
            sink.write(open(name).read())
    sys.exit(0)
start = args.index("--default-voices") + 1
end = next(i for i in range(start, len(args)) if args[i].startswith("--"))
held = open(out).read() if os.path.exists(out) else ""
langs = args[start:end]
if os.environ.get("BREAK") and "plugin" in args:
    langs = langs[:3]
with open(out, "a") as sink:
    sink.writelines(f"new {{lang}}\\n" for lang in langs if lang not in held)
"""


def run_page_command(tmp_path, **env):
    """Run the command of the page in a folder that holds result files with every voice."""
    block = table.render(table.read_results()).split("```bash\n")[1].split("```")[0]
    data = tmp_path / "docs/data"
    data.mkdir(parents=True)
    held = "".join(f"old {lang}\n" for lang in table.LANGS)
    for path in table.PATHS:
        (data / f"voice_qa_{path}.jsonl").write_text(held)
    fake = tmp_path / "bin/python"
    fake.parent.mkdir()
    fake.write_text(FAKE_PYTHON.format(python=sys.executable))
    fake.chmod(0o755)
    subprocess.run(["bash", "-c", block], cwd=tmp_path, capture_output=True,
                   env={**os.environ, **env, "PATH": f"{fake.parent}{os.pathsep}{os.environ['PATH']}"})
    return held, {path: (data / f"voice_qa_{path}.jsonl").read_text() for path in table.PATHS}


def test_the_page_command_measures_again_over_the_committed_files(tmp_path):
    _, written = run_page_command(tmp_path)
    assert {path: sorted(text.splitlines()) for path, text in written.items()} == {
        path: sorted(f"new {lang}" for lang in table.LANGS) for path in table.PATHS}


def test_an_incomplete_run_of_the_page_command_leaves_the_committed_files(tmp_path):
    held, written = run_page_command(tmp_path, BREAK="1")
    assert set(written.values()) == {held}


def test_the_page_says_what_the_espeak_rows_hold_for():
    page = table.render(table.read_results())
    assert "A machine with the `espeak-ng` binary uses the binary" in page
    assert "49 of 130 sentences give equal symbol sequences" in page
    assert "rows of pt-BR, es-CO, fr-FR, it-IT, de-DE, nl-NL hold for `espyak` only" in page
    assert "https://github.com/TigreGotico/espyak/issues/31" in page


def test_the_page_says_which_voices_speak_the_floor_sentences():
    page = table.render(table.read_results())
    assert "A voice of a language with a verified ASR model also speaks the FLEURS sentences" in page


def test_each_source_of_a_sentence_file_that_names_a_file_exists():
    for sentences in (ROOT / "docs/data").rglob("*sentences*.tsv"):
        for line in sentences.read_text(encoding="utf-8").splitlines()[1:]:
            source = line.split("\t")[-1]
            if source.startswith("docs/"):
                assert (ROOT / source.split()[0]).is_file(), source


def test_the_floor_and_pass_limits_are_inclusive():
    assert table.page_class(record(wer=0.1, floor=0.25)) == "PASS"
    assert table.page_class(record(wer=0.1, floor=0.2501)) == "ASR-UNVERIFIED"
    assert table.page_class(record(wer=0.35)) == "PASS"
    assert table.page_class(record(wer=0.3501)) == "FAIL"
    assert table.page_class(record(lang="hi-IN", wer=0.5)) == "PASS"
    assert table.page_class(record(lang="hi-IN", wer=0.5001)) == "FAIL"


def test_the_figure_data_is_the_plugin_result_file():
    stored = json.loads((ROOT / "docs/img/voice-qa-wer.json").read_text(encoding="utf-8"))
    assert stored == table.figure_data(table.read_results()["plugin"])


def test_the_wer_of_each_record_is_the_pooled_wer_of_its_sentences():
    scored = 0
    for by_lang in table.read_results().values():
        for found in by_lang.values():
            if "wer" not in found:
                continue
            sentences = [s for s in found["sentences"] if "wer" in s]
            words = [len(s["reference"].split()) for s in sentences]
            errors = sum(s["wer"] * n for s, n in zip(sentences, words))
            assert found["wer"] == round(errors / sum(words), 4), found["voice"]
            scored += 1
    assert scored == 27
