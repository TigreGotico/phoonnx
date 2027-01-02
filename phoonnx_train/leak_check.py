"""Keep the rows of a test set out of the training data.

A hash list holds one leak key for each test row and no text. The format is
the ``test_hashes.tsv`` of the shared Portuguese test set (pt-gold) of
TigreGotico/agent-workspace: a TSV with the columns ``sha256``, ``n_words``,
``split``, ``lect`` and ``id``. This module follows the rules and the key of
its ``tools/bench/pt_gold_leak_check.py`` (commit 68657330), so the two give
the same verdict on the same texts.

Leak key: sha256 of the text after NFC, casefold, and a change of each
character that is not a letter, digit or mark to a space (spaces collapsed).
The key uses only the text, so the same text in another language also matches.

Rules:
  1. A training text with the key of a test row is a leak.
  2. A training text that holds a test sentence (``sentence-tts``,
     ``sentence-asr``) as a run of whole words is a leak.
  3. A test word or phrase inside a longer training text is counted. It is a
     leak only with ``fail_on_contained``: use that when the phone labels come
     from a lexicon that holds the gold IPA.
"""
import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

SENTENCE_SPLITS = frozenset({"sentence-tts", "sentence-asr"})


def normalize(text: str) -> str:
    """NFC, casefold, every character that is not a letter, digit or mark becomes a space."""
    text = unicodedata.normalize("NFC", text).casefold()
    text = "".join(ch if unicodedata.category(ch)[0] in "LNM" else " " for ch in text)
    return " ".join(text.split())


def _sha(words: List[str]) -> str:
    return hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()


def leak_key(text: str) -> str:
    return _sha(normalize(text).split())


@dataclass
class Leak:
    index: int  # position of the row in the checked sequence
    row_id: str
    test_id: str
    split: str
    lect: str
    kind: str  # "equal" or "contained"


@dataclass
class LeakReport:
    texts: int = 0
    leaks: List[Leak] = field(default_factory=list)
    equal: Counter = field(default_factory=Counter)
    contained: Counter = field(default_factory=Counter)

    @property
    def leaking_rows(self) -> Set[int]:
        return {leak.index for leak in self.leaks}

    def summary(self) -> str:
        return (f"{self.texts} texts; equal to a test row: {dict(sorted(self.equal.items())) or 0}; "
                f"test row inside a longer text: {dict(sorted(self.contained.items())) or 0}; "
                f"leaks: {len(self.leaks)} in {len(self.leaking_rows)} rows")


class HashList:
    """The leak keys of a test set, read from one or more hash lists."""

    def __init__(self, paths: Iterable[Path]):
        self.paths = [Path(p) for p in paths]
        self.table: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
        lengths: Set[int] = set()
        for path in self.paths:
            with path.open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f, delimiter="\t")
                missing = {"sha256", "n_words", "split", "lect", "id"} - set(reader.fieldnames or ())
                if missing:
                    raise ValueError(f"{path}: hash list has no column {sorted(missing)}")
                for row in reader:
                    self.table[row["sha256"]].append((row["split"], row["lect"], row["id"]))
                    lengths.add(int(row["n_words"]))
        if not self.table:
            raise ValueError(f"no hashes in {', '.join(map(str, self.paths))}")
        self.lengths = sorted(lengths)

    def provenance(self) -> List[Dict[str, object]]:
        return [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in self.paths]

    def check(self, rows: Iterable[Tuple[str, str]], fail_on_contained: bool = False) -> LeakReport:
        """Check (row id, text) pairs. The report lists each leak with the row that holds it."""
        report = LeakReport()
        for index, (row_id, text) in enumerate(rows):
            report.texts += 1
            words = normalize(text).split()
            whole = _sha(words)
            for split, lect, test_id in self.table.get(whole, ()):
                report.equal[split] += 1
                report.leaks.append(Leak(index, row_id, test_id, split, lect, "equal"))
            seen = {whole}
            for n in (n for n in self.lengths if n < len(words)):
                for i in range(len(words) - n + 1):
                    h = _sha(words[i:i + n])
                    if h in seen or h not in self.table:
                        continue
                    seen.add(h)
                    for split, lect, test_id in self.table[h]:
                        report.contained[split] += 1
                        if split in SENTENCE_SPLITS or fail_on_contained:
                            report.leaks.append(Leak(index, row_id, test_id, split, lect, "contained"))
        return report

    def check_jsonl(self, path: Path, fail_on_contained: bool = False) -> LeakReport:
        """Check the ``text`` field of each row of a dataset.jsonl."""
        def rows():
            with path.open(encoding="utf-8") as f:
                for n, line in enumerate(f, 1):
                    if line.strip():
                        row = json.loads(line)
                        yield str(row.get("row_id") or row.get("audio_path") or f"line {n}"), row["text"]
        return self.check(rows(), fail_on_contained)


def describe(report: LeakReport, show: int = 20) -> str:
    """The leaks of a report, one per line, at most ``show`` of them."""
    lines = [f"LEAK\t{x.row_id}\t{x.test_id}\t{x.split}\t{x.lect}\t{x.kind}" for x in report.leaks[:show]]
    if len(report.leaks) > show:
        lines.append(f"... {len(report.leaks) - show} more")
    return "\n".join(lines)
