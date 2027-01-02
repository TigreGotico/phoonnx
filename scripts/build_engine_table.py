#!/usr/bin/env python3
"""Write docs/engine_check.md from docs/data/voice_sweep/engine_check.jsonl.

``python scripts/build_engine_table.py --check`` fails while the page differs from ``render()``.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT = ROOT / "docs/data/voice_sweep/engine_check.jsonl"
FLOOR = ROOT / "docs/data/voice_sweep/engine_check_floor.json"
PAGE = ROOT / "docs/engine_check.md"
#: Engines of the voice index with no record here and no spoken voice in voice_qa.md.
NOT_CHECKED = ("omnivoice", "xvits")


def issue(number: int) -> str:
    return f"[#{number}](https://github.com/TigreGotico/phoonnx/issues/{number})"


NOTES = {
    "silma/v1-en": f"Needs a reference clip and its text. The index does not say so: {issue(1422)}.",
    "mosstts/nano/en": f"Needs a reference clip. The index does not say so: {issue(1422)}.",
    "larynx/en-us-judy_bieber-glow_tts": f"The words run together: {issue(1582)}.",
    "coqui/en-ljspeech-speedy-speech": f"Wrong words, from stress marks that were not in its training and from missing punctuation: {issue(1583)}.",
    "nipponjo/mixer-tts-ljspeech-80": f"An added sound at the end of a sentence: {issue(1584)}.",
    "indic_parler/mary/en": f"Two of the four sentences stop too early: {issue(1585)}.",
    "chatterbox/base/en": "Needs a reference clip, and had one.",
    "hitz/gl_brais-vits": "Many errors are one letter in a word.",
    "tiny-vanya/F1/ru": "Most errors are in foreign words.",
    "vosk/tamara": "Most errors are in foreign words.",
    "OpenVoiceOS/matxa-cat-multispeaker-wavenext": "Most errors come from the written form `1920s` in one sentence.",
    "Tushe/shami-tts": "A Levantine voice that reads Modern Standard Arabic sentences.",
    "neutts/akiti/twi/abena": "No ASR model for Twi was checked, so nothing shows that the words are correct.",
}


def read_records() -> list:
    return [json.loads(line) for line in RESULT.read_text(encoding="utf-8").splitlines()]


def number(value, digits: int) -> str:
    return "not measured" if value is None else f"{value:.{digits}f}"


def row(record: dict, floors: dict) -> str:
    floor = floors.get(record["asr"]["lang"], {}).get("wer")
    cells = [f"`{record['engine']}`", f"`{record['voice']}`", record["lang"], f"`{record['status']}`",
             number(record.get("wer"), 2), number(record.get("cer"), 2), number(floor, 2),
             number(record.get("rtf"), 2), NOTES.get(record["voice"], "")]
    return "| " + " | ".join(cells) + " |"


def render(records: list, floors: dict) -> str:
    spoke = sum(1 for r in records if r["status"] == "ok")
    versions = sorted({r["versions"]["phoonnx"] for r in records})
    lines = [
        "# Engine check",
        "",
        "<!-- agent-hint",
        "covers: one voice per engine that voice_qa.md does not test, with its status, WER and open issue",
        "source: docs/data/voice_sweep/engine_check.jsonl, scripts/build_engine_table.py, scripts/voice_sweep.py",
        "generated: yes, by scripts/build_engine_table.py from docs/data/voice_sweep/engine_check.jsonl",
        "verify: .venv/bin/python -I scripts/build_engine_table.py --check",
        "see: voice_qa.md, voice_sweep.md, voice_manager.md",
        "-->",
        "",
        "This page shows if an engine speaks the right words. An engine is the program part that runs one type of "
        "voice model. Use the page to rule out an engine or to find its open fault, not to rank engines. "
        "The engines of the default voices are not here: see [Voice QA](voice_qa.md). "
        f"No voice of {' or '.join(f'`{engine}`' for engine in NOT_CHECKED)} was spoken on either page.",
        "",
        f"The check asked one voice of each of {len(records)} engines to speak, and {spoke} voices spoke. "
        "A speech recognition (ASR) model then wrote down what it heard. The columns of the table:",
        "",
        "- **Status**: `ok` when each sentence gives audio with no signal fault, such as silence or clipping. Where "
        "the check has an ASR model for the language, the WER is also at most 0.5. An `ok` voice can still say some "
        "wrong words. `synth_failed` when no sentence gives audio.",
        "- **WER**: the word error rate, the part of the words that the ASR model heard wrong. 0 is best, and 0.10 is "
        "about 10 wrong words in 100. **CER** is the same for characters.",
        "- **ASR floor**: the WER of the same ASR model on 15 clips of human speech. A voice near or below this value "
        "is as clear to the ASR model as a person. When the WER is far above it, read the note and listen to the "
        "voice before you use it.",
        "- **RTF**: the synthesis time divided by the audio time, on a GitHub runner with 4 CPUs. A value above 1 is "
        "slower than real time. A smaller CPU gives a higher value.",
        "- **Note**: a known fault with its issue, or the reason for a high WER. A reference clip is a short recording "
        "of the voice to copy. The index is the list of voices in phoonnx.",
        "",
        "| Engine | Voice | Language | Status | WER | CER | ASR floor | RTF | Note |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
        *(row(r, floors) for r in records),
        "",
        "## Limits",
        "",
        "Each voice speaks one to four sentences. That is enough to find a voice that says wrong words. It does not "
        "rate how natural a voice sounds, and one voice does not prove the other voices of its engine.",
        "",
        "## Data",
        "",
        f"`scripts/voice_sweep.py` measured the voices with phoonnx {' and '.join(versions)}, seed 0, through the "
        "voice index. [Voice sweep](voice_sweep.md) shows how to run it.",
        "",
        "- `docs/data/voice_sweep/engine_check.jsonl` holds the text, the transcript and the package versions of each "
        "voice. The sentences with an id `fleurs_*` are from "
        "[FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0).",
        "- `docs/data/voice_sweep/engine_check_floor.json` holds the ASR models and their floors.",
        "",
        "To update a voice, replace its line in `engine_check.jsonl` with the line that the sweep writes for it, "
        "without the `wav` fields. Correct its text in `NOTES` of `scripts/build_engine_table.py`, then run that "
        "script.",
        "",
        "---",
        "",
        "[← Benchmarking](benchmarking.md) · [Home](index.md) · [Voice sweep →](voice_sweep.md)",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    text = render(read_records(), json.loads(FLOOR.read_text(encoding="utf-8")))
    if "--check" in sys.argv:
        current = PAGE.read_text(encoding="utf-8") == text
        print("docs/engine_check.md is current" if current else "docs/engine_check.md differs from the result file")
        return 0 if current else 1
    PAGE.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
