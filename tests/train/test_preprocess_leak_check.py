"""The preprocess keeps the rows of a test set (--leak-hashes) out of dataset.jsonl."""
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from phoonnx_train.leak_check import HashList, leak_key, normalize
from tests.train.test_preprocess_pipeline import _invoke, _jsonl, _wav_bytes

# The key of the test word "nada" in the pt-gold test_hashes.tsv (agent-workspace 68657330)
NADA = "41a698236b03374cdbd35a09c76cdea4caef37d4d202f18d3855250424ce98d0"


def _hashes(path: Path, rows) -> Path:
    """rows: (text, split, id) of the test rows."""
    lines = ["sha256\tn_words\tsplit\tlect\tid"]
    lines += [f"{leak_key(t)}\t{len(normalize(t).split())}\t{s}\tpt-PT\t{i}" for t, s, i in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestLeakKey(unittest.TestCase):
    def test_key_is_the_pt_gold_key(self):
        self.assertEqual(normalize("¡ Nada !"), "nada")
        self.assertEqual(leak_key("¡ Nada !"), NADA)
        self.assertEqual(leak_key("MAL ."), leak_key("mal"))

    def test_rules(self):
        with TemporaryDirectory() as tmp:
            hashes = HashList([_hashes(Path(tmp) / "h.tsv", [
                ("nada", "word", "w1"), ("bom dia", "phrase", "p1"),
                ("o gato dorme", "sentence-tts", "s1")])])
        rows = [("a", "Nada!"), ("b", "não tenho nada"), ("c", "bom dia a todos"),
                ("d", "hoje o gato dorme muito"), ("e", "outra coisa")]
        report = hashes.check(rows)
        self.assertEqual({(x.row_id, x.kind) for x in report.leaks}, {("a", "equal"), ("d", "contained")})
        self.assertEqual(report.contained, {"word": 1, "phrase": 1, "sentence-tts": 1})
        strict = hashes.check(rows, fail_on_contained=True)
        self.assertEqual(strict.leaking_rows, {0, 1, 2, 3})

    def test_a_hash_list_without_the_columns_is_refused(self):
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "h.tsv"
            bad.write_text("hash\tid\nabc\t1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                HashList([bad])


class TestPreprocessLeakCheck(unittest.TestCase):
    def _source(self, tmp: Path) -> Path:
        wav = tmp / "a.wav"
        wav.write_bytes(_wav_bytes())
        src = tmp / "a.jsonl"
        _jsonl(src, [{"text": "¡ Nada !", "audio": str(wav), "phon": "n a d a"},
                     {"text": "não tenho nada", "audio": str(wav), "phon": "n a w"},
                     {"text": "olá mundo", "audio": str(wav), "phon": "o l a"}])
        return src

    def _run(self, tmp: Path, *extra):
        hashes = _hashes(tmp / "h.tsv", [("nada", "word", "w1")])
        out = tmp / "out"
        result = _invoke(["-i", str(self._source(tmp)), "-o", str(out), "-l", "pt",
                          "--phonemes-column", "phon", "--leak-hashes", str(hashes), *extra])
        return result, out

    def test_a_leak_stops_the_run_with_exit_1(self):
        with TemporaryDirectory() as tmp:
            result, out = self._run(Path(tmp))
            self.assertEqual(result.exit_code, 1, result.output)
            self.assertIn("LEAK\t", result.output)
            self.assertFalse((out / "dataset.jsonl").exists())

    def test_drop_leaks_writes_a_clean_manifest_and_records_the_check(self):
        with TemporaryDirectory() as tmp:
            result, out = self._run(Path(tmp), "--drop-leaks")
            self.assertEqual(result.exit_code, 0, result.output)
            texts = [json.loads(x)["text"] for x in (out / "dataset.jsonl").read_text().splitlines() if x]
            self.assertEqual(sorted(texts), ["não tenho nada", "olá mundo"])
            record = json.loads((out / "config.json").read_text())["leak_check"]
            self.assertEqual((record["rows_dropped"], record["rows_checked"], record["leaks"]), (1, 2, 0))
            self.assertEqual(record["contained"], {"word": 1})
            self.assertEqual(record["hash_lists"][0]["sha256"],
                             hashlib.sha256((Path(tmp) / "h.tsv").read_bytes()).hexdigest())

    def test_fail_on_contained_drops_the_longer_text_too(self):
        with TemporaryDirectory() as tmp:
            result, out = self._run(Path(tmp), "--drop-leaks", "--fail-on-contained")
            self.assertEqual(result.exit_code, 0, result.output)
            texts = [json.loads(x)["text"] for x in (out / "dataset.jsonl").read_text().splitlines() if x]
            self.assertEqual(texts, ["olá mundo"])

    def test_resume_of_a_manifest_with_a_leak_stops(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = self._source(tmp)
            out = tmp / "out"
            argv = ["-i", str(src), "-o", str(out), "-l", "pt", "--phonemes-column", "phon"]
            self.assertEqual(_invoke(argv).exit_code, 0)
            hashes = _hashes(tmp / "h.tsv", [("nada", "word", "w1")])
            result = _invoke([*argv, "--resume", "--leak-hashes", str(hashes), "--drop-leaks"])
            self.assertEqual(result.exit_code, 1, result.output)
            self.assertIn("Run again without --resume", result.output)

    def test_leak_options_need_a_hash_list(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            result = _invoke(["-i", str(self._source(tmp)), "-o", str(tmp / "out"), "-l", "pt",
                              "--phonemes-column", "phon", "--drop-leaks"])
            self.assertEqual(result.exit_code, 2, result.output)
