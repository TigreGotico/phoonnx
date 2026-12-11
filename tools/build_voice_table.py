#!/usr/bin/env python3
"""Write docs/voices.md from docs/data/voice_qa.json.

Run ``python tools/build_voice_table.py`` after ``tools/voice_qa.py``.
``tests/test_voice_table.py`` fails while docs/voices.md differs from ``render()``.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT = ROOT / "docs/data/voice_qa.json"

PASS_WER = 0.35
LOW_RESOURCE_PASS_WER = 0.5
LOW_RESOURCE = ("kab", "hi-IN", "bn-IN")
#: An ASR floor above this makes the WER of a voice meaningless.
MAX_FLOOR = 0.25
PAGE = ROOT / "docs/voices.md"
PATHS = ("manual", "index", "plugin")
ISSUES = {"bn-IN": "https://github.com/TigreGotico/phoonnx/issues/1182",
          "da-DK": "https://github.com/TigreGotico/phoonnx/issues/1329",
          "mwr": "https://github.com/TigreGotico/phoonnx/issues/1410"}


def figure_data(records: list) -> list:
    """One row per language with a voice: the mean WER of the plugin path and the pass limit."""
    return [{"lang": r["lang"], "wer": r["plugin"]["mean"],
             "limit": LOW_RESOURCE_PASS_WER if r["lang"] in LOW_RESOURCE else PASS_WER}
            for r in records if "mean" in r.get("plugin", {})]


def alt_text(rows: list) -> str:
    worst = max(rows, key=lambda r: r["wer"])
    zero = sum(1 for r in rows if r["wer"] == 0)
    under = sum(1 for r in rows if r["wer"] <= r["limit"])
    return (f"Mean WER of the plugin path for {len(rows)} voices, {under} at or under the pass limit. "
            f"{zero} voices score 0.00. The highest is {worst['lang']} at {worst['wer']:.2f}, "
            f"against a limit of {worst['limit']}.")


def cell(result: dict, lang: str) -> str:
    label = result["class"]
    if "wer" in result:
        label += f" {result['mean']:.2f}"
    elif "error" in result:
        label += " (load error)"
    return f"[{label}]({ISSUES[lang]})" if result["class"] != "PASS" and lang in ISSUES else label


def row(record: dict) -> str:
    if record.get("class") == "NO-VOICE":
        cells = [record["lang"], *["NO-VOICE"] * 8, ""]
    else:
        floor = "ASR-UNVERIFIED" if record["asr_floor"] is None else f"{record['asr_floor']:.2f}"
        cells = [record["lang"], f"`{record['voice_id']}`", record["engine"],
                 f"{record['phoneme_type']} / {record['alphabet']}",
                 f"`{record['asr_model']}`" if record["asr_model"] else "ASR-UNVERIFIED", floor,
                 *(cell(record[name], record["lang"]) for name in PATHS),
                 "; ".join(filter(None, [record.get("asr_floor_set"), record["note"]]))]
    return "| " + " | ".join(cells) + " |"


def render(records: list) -> str:
    versions = sorted({r["phoonnx"] for r in records})
    lines = [
        "# Voice QA",
        "",
        "<!-- agent-hint",
        "covers: the ASR round trip of the default voice of each leader language, through the manual, index and plugin load paths",
        "source: tools/voice_qa.py, docs/data/voice_qa.json, tools/build_voice_table.py",
        "generated: yes, by tools/build_voice_table.py from docs/data/voice_qa.json",
        "verify: .venv/bin/python -I tools/build_voice_table.py --check",
        "see: voice_sweep.md, choose_voice.md",
        "-->",
        "",
        f"This table shows how well the default voice of each leader language speaks. "
        f"`tools/voice_qa.py` measured it with phoonnx {', '.join(versions)} and wrote "
        f"`docs/data/voice_qa.json`. The plugin picks each voice from the language tag alone. "
        f"Each voice speaks two fixed sentences with a digit and punctuation through three load paths. "
        "A path cell gives the class and the mean WER of the two sentences. "
        "The result file holds the WER of each sentence.",
        "",
        "The WER of each language comes from its own onnx-asr model, the one that the "
        "ovos-stt-plugin-onnx-asr registry names. The ASR floor is the WER of that model on real speech: "
        f"two clips, or the set that the Note cell names. A WER of {PASS_WER} or less passes, and {LOW_RESOURCE_PASS_WER} or less for "
        f"{', '.join(LOW_RESOURCE[:-1])} and {LOW_RESOURCE[-1]}. "
        f"When the floor is above {MAX_FLOOR}, the cell is ASR-UNVERIFIED and gives no WER.",
        "",
        "<picture>",
        '  <source media="(prefers-color-scheme: dark)" srcset="img/voice-qa-wer-dark.svg">',
        f'  <img alt="{alt_text(figure_data(records))}" src="img/voice-qa-wer.svg">',
        "</picture>",
        "",
        "`img/plot_voice_qa.py` makes this figure from `docs/data/voice_qa.json`. "
        "The WER of a voice says how well the ASR model recognizes the audio. It does not rate the voice. "
        "The ASR floor of pt-BR comes from FLEURS pt_br clips. "
        "The ASR floor of pt-PT is the corpus WER on the pt-PT set that its Note cell names.",
        "",
        "| Language | Voice | Engine | Phonemes / alphabet | ASR model | ASR floor | Manual | Index | Plugin | Note |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- |",
        *(row(r) for r in records),
        "",
        "---",
        "",
        "[← Voice sweep](voice_sweep.md) · [Home](index.md) · [Training quickstart →](training/quickstart.md)",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    text = render(json.loads(RESULT.read_text(encoding="utf-8")))
    if "--check" in sys.argv:
        current = PAGE.read_text(encoding="utf-8") == text
        print("docs/voices.md is current" if current else "docs/voices.md differs from the result file")
        return 0 if current else 1
    PAGE.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
