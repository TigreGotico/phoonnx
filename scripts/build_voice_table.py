#!/usr/bin/env python3
"""Write docs/voice_qa.md from the three voice sweep results in docs/data.

``scripts/voice_sweep.py run --default-voices <LANGS> --path <path>`` writes one result
file per load path: docs/data/voice_qa_index.jsonl, voice_qa_manual.jsonl and
voice_qa_plugin.jsonl (docs/voice_qa.md gives the command). Run
``python scripts/build_voice_table.py`` after them. With ``--check`` it exits 1 while
docs/voice_qa.md differs from ``render()``, and ``tests/scripts/test_voice_table.py`` fails then.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs/data"
PAGE = ROOT / "docs/voice_qa.md"
#: How many sentences `espyak` and the `espeak-ng` binary give the same symbols for.
PARITY = DATA / "voice_qa_espeak_parity.json"
PATHS = ("manual", "index", "plugin")
#: The leader languages, in the order of the page.
LANGS = ["pt-PT", "pt-BR", "es-CO", "fr-FR", "it-IT", "de-DE", "nl-NL", "da-DK",
         "kab", "hi-IN", "bn-IN", "mwr"]
#: The ASR languages that `voice_sweep.py floor` measures for the page. pt is not one: the floor
#: file of pt-PT gives it, and two floor files may not give one language.
FLOOR_LANGS = ("es", "fr", "it", "de", "nl", "da", "hi", "bn")
PASS_WER = 0.35
LOW_RESOURCE_PASS_WER = 0.5
LOW_RESOURCE = ("kab", "hi-IN", "bn-IN")
#: An ASR floor above this makes the WER of a voice meaningless.
MAX_FLOOR = 0.25
#: Sweep statuses where the audio of every sentence passed its checks.
SPOKE = ("ok", "unintelligible")
#: Sweep statuses where the run did not test the voice; the page prints them as they are.
UNTESTED = ("no_sentences", "needs_reference")
ISSUES = {"da-DK": "https://github.com/TigreGotico/phoonnx/issues/1329",
          "mwr": "https://github.com/TigreGotico/phoonnx/issues/1410"}
NOTES = {"pt-BR": "the floor is from the pt-PT set: both tags have the ASR language pt",
         "kab": "no sentence set: kab is not in FLEURS",
         "mwr": "no sentence set and no ASR model; the voice language is mtr (Mewari)"}


def result_file(path: str) -> Path:
    return DATA / f"voice_qa_{path}.jsonl"


def read_results() -> dict:
    """{path: {requested language: record}} from the three result files."""
    results = {}
    for path in PATHS:
        records = [json.loads(line) for line in result_file(path).read_text(encoding="utf-8").splitlines()]
        results[path] = {r["requested_lang"]: r for r in records}
    return results


def threshold(lang: str) -> float:
    return LOW_RESOURCE_PASS_WER if lang in LOW_RESOURCE else PASS_WER


def page_class(record: dict) -> str:
    """PASS, FAIL or ASR-UNVERIFIED for one path, or the sweep status of an untested voice."""
    status = record["status"]
    if status in UNTESTED:
        return status
    if status not in SPOKE:
        return "FAIL"
    asr = record.get("asr") or {}
    if not asr.get("verified") or asr.get("floor") is None or asr["floor"] > MAX_FLOOR or "wer" not in record:
        return "ASR-UNVERIFIED"
    return "PASS" if record["wer"] <= threshold(record["requested_lang"]) else "FAIL"


def cell(record: dict) -> str:
    """The class of one path; a WER where it decided, the sweep status of a FAIL without one,
    and the issue of the language when the class is not PASS."""
    label = page_class(record)
    if label in ("PASS", "FAIL") and "wer" in record:
        label += f" {record['wer']:.2f}"
    elif label == "FAIL":
        label += f" ({record['status']})"
    lang = record["requested_lang"]
    return f"[{label}]({ISSUES[lang]})" if not label.startswith("PASS") and lang in ISSUES else label


def figure_data(plugin: dict) -> list:
    """One row per language whose plugin path passes or fails: the WER and the pass limit."""
    return [{"lang": lang, "wer": plugin[lang]["wer"], "limit": threshold(lang)}
            for lang in LANGS if lang in plugin and "wer" in plugin[lang]
            and page_class(plugin[lang]) in ("PASS", "FAIL")]


def alt_text(rows: list) -> str:
    worst = max(rows, key=lambda r: r["wer"])
    zero = sum(1 for r in rows if r["wer"] == 0)
    under = sum(1 for r in rows if r["wer"] <= r["limit"])
    return (f"WER of the plugin path for {len(rows)} voices, {under} at or under the pass limit. "
            f"{zero} voices score 0.00. The highest is {worst['lang']} at {worst['wer']:.2f}, "
            f"against a limit of {worst['limit']}.")


def espeak_note(results: dict) -> list:
    """What gave the eSpeak phonemes, from the resolved phonemizers, and for which engine the rows hold."""
    engines, langs = set(), set()
    for by_lang in results.values():
        for lang, record in by_lang.items():
            found = record.get("resolved", {}).get("phonemizer", {})
            if found.get("backend") == "espeak":
                engines.add(f"{found['distribution']} {found['version']}")
                langs.add(lang)
    if not engines:
        return []
    text = (f"The eSpeak phonemes came from {' and '.join(sorted(engines))}. "
            "`espyak` is the Python port of eSpeak, and `espeak-ng` is the binary.")
    parity = json.loads(PARITY.read_text(encoding="utf-8"))
    if parity["port"] not in engines:
        return [text, ""]
    counts = [parity["languages"][lang] for lang in LANGS if lang in langs and lang in parity["languages"]]
    equal, total = sum(c["equal"] for c in counts), sum(c["sentences"] for c in counts)
    return [text, "",
            "A machine with the `espeak-ng` binary uses the binary, not `espyak`. For most of these sentences the "
            f"binary ({parity['binary']}) gives other phonemes: {equal} of {total} sentences give equal symbol "
            f"sequences ([espyak#31]({parity['issue']})). The count is from {parity['method']}. Thus the rows of "
            f"{', '.join(lang for lang in LANGS if lang in langs)} hold for `espyak` only.", ""]


def row(lang: str, results: dict) -> str:
    index = results["index"][lang]
    resolved = index.get("resolved") or {}
    asr = index.get("asr") or {}
    floor = "ASR-UNVERIFIED" if asr.get("floor") is None else f"{asr['floor']:.2f}"
    cells = [lang, f"`{index['voice']}`", index["engine"],
             f"{resolved.get('phoneme_type')} / {resolved.get('alphabet')}",
             f"`{asr['model']}`" if asr.get("model") else "ASR-UNVERIFIED", floor,
             *(cell(results[path][lang]) for path in PATHS),
             "; ".join(filter(None, [asr.get("set"), NOTES.get(lang)]))]
    return "| " + " | ".join(cells) + " |"


def render(results: dict) -> str:
    records = [r for by_lang in results.values() for r in by_lang.values()]
    versions = sorted({r["versions"]["phoonnx"] for r in records})
    seeds = sorted({r["seed"] for r in records})
    langs = [lang for lang in LANGS if lang in results["index"]]
    lines = [
        "# Voice QA",
        "",
        "<!-- agent-hint",
        "covers: the ASR round trip of the default voice of each leader language, through the manual, index and plugin load paths",
        "source: scripts/voice_sweep.py, docs/data/voice_qa_index.jsonl, docs/data/voice_qa_manual.jsonl, "
        "docs/data/voice_qa_plugin.jsonl, scripts/build_voice_table.py",
        "generated: yes, by scripts/build_voice_table.py from the three docs/data/voice_qa_<path>.jsonl files",
        "verify: .venv/bin/python -I scripts/build_voice_table.py --check",
        "see: voice_sweep.md, voice_manager.md",
        "-->",
        "",
        "This table shows how well the default voice of each leader language speaks. "
        f"`scripts/voice_sweep.py` measured it with phoonnx {', '.join(versions)} and seed "
        f"{', '.join(map(str, seeds))}, once for each load path, and wrote one result file per path, "
        "`docs/data/voice_qa_<path>.jsonl`. "
        "The plugin picks each voice from the language tag alone (`--default-voices`). "
        "Each voice speaks the 20-sentence set of its language. A voice of a language with a verified ASR model "
        "also speaks the FLEURS sentences that the floor file holds for that language. "
        "A language with no sentences shows `no_sentences`. "
        "A path cell gives the class and the WER of all the sentences together. "
        "The result files hold the transcript, the WER and the audio hash of each sentence.",
        "",
        "The ASR model of a language and its floor come from the `--asr-floor` files of the run. "
        "The floor is the WER of that model on human speech, on the set that the Note cell names. "
        f"A WER of {PASS_WER} or less passes, and {LOW_RESOURCE_PASS_WER} or less for "
        f"{', '.join(LOW_RESOURCE[:-1])} and {LOW_RESOURCE[-1]}. "
        f"When the floor is above {MAX_FLOOR}, or the language has no verified ASR model, the cell is "
        "ASR-UNVERIFIED and gives no WER. A FAIL with no WER names the sweep status, such as `load_failed` "
        "(see [voice_sweep.md](voice_sweep.md)).",
        "",
        *espeak_note(results),
        "<picture>",
        '  <source media="(prefers-color-scheme: dark)" srcset="img/voice-qa-wer-dark.svg">',
        f'  <img alt="{alt_text(figure_data(results["plugin"]))}" src="img/voice-qa-wer.svg">',
        "</picture>",
        "",
        "`img/plot_voice_qa.py` makes this figure from `docs/data/voice_qa_plugin.jsonl`. "
        "The WER of a voice says how well the ASR model recognizes the audio. It does not rate the voice.",
        "",
        "| Language | Voice | Engine | Phonemes / alphabet | ASR model | ASR floor | Manual | Index | Plugin | Note |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- |",
        *(row(lang, results) for lang in langs),
        "",
        "To measure again, run these commands from the repository root. `mwr` runs on its own, because its "
        "model is large. The runs write to a new folder under `docs/data`. The result files there change only "
        "when the new files hold every voice. The raw output of the runs stays in the folder.",
        "",
        "```bash",
        "out=$(mktemp -d docs/data/rerun.XXXXXX)",
        "floors='--asr-floor docs/data/voice_qa_floor.json --asr-floor docs/data/asr_floor_pt-PT.json'",
        "for path in index manual plugin; do",
        *(line for name, langs in (("most", [lang for lang in LANGS if lang != "mwr"]), ("mwr", ["mwr"]))
          for line in (
              f"  python scripts/voice_sweep.py run --path $path --default-voices {' '.join(langs)} \\",
              "      --sentences docs/data/voice_qa_sentences.tsv --sentence-ids $(seq -f 'w%02.0f' 1 20) \\",
              f"      $floors --seed 0 --out $out/{name}_$path.jsonl")),
        "  python scripts/voice_sweep.py merge $floors --out $out/voice_qa_$path.jsonl \\",
        "      $out/most_$path.jsonl $out/mwr_$path.jsonl",
        "done",
        f'if [ "$(cat $out/voice_qa_*.jsonl | wc -l)" -eq {len(PATHS) * len(LANGS)} ]; then',
        "  mv $out/voice_qa_*.jsonl docs/data/ && python scripts/build_voice_table.py",
        "fi",
        "```",
        "",
        "`docs/data/voice_qa_floor.json` holds the ASR floors of " + ", ".join(FLOOR_LANGS) + ". "
        "To measure them again, run `python scripts/voice_sweep.py floor --out floor.json " 
        + " ".join(f"--lang {code}" for code in FLOOR_LANGS) + "`.",
        "",
        "---",
        "",
        "[← Voice sweep](voice_sweep.md) · [Home](index.md) · [Training quickstart →](training/quickstart.md)",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    text = render(read_results())
    if "--check" in sys.argv:
        current = PAGE.read_text(encoding="utf-8") == text
        print("docs/voice_qa.md is current" if current else "docs/voice_qa.md differs from the result files")
        return 0 if current else 1
    PAGE.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
