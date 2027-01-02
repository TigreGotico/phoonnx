"""End-to-end CLI tests for phoonnx_train.preprocess, focused on the
manifest-writing / quality-filter / finetune wiring not already exercised by
tests/train/test_dataset_loaders.py (multi-source namespacing, --resume,
--corpus-only-map, precomputed-phoneme mismatch). See that file first to
avoid duplicating coverage.

Uses ``--phonemes-column`` with a stub phonemizer (like test_dataset_loaders)
so no real phonemizer backend is needed, and real tiny WAV files on disk so
the multiprocessing worker's audio path and the quality-filter scorers run
for real, in seconds.
"""
import importlib.metadata
import io
import json
import os
import queue
import signal
import sys
import unittest
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from phoonnx.config import Alphabet, PhonemeType, _voice_phonemizer, voice_frontend
from phoonnx_train import preprocess
from phoonnx_train.dataset_loaders import PreprocessorConfig, Utterance
import scriptconv.frontend as scriptconv_frontend
from scriptconv.phonemizers.base import GraphemePhonemizer

# This module runs real torch ops in-process (via direct phonemize_worker()
# calls), and some of its tests pin the `fork` start method so that a worker
# inherits a patch. A forked worker has the thread pools of this process
# without their threads, and can wait for them without end. One torch thread
# keeps such a pool from starting.
torch.set_num_threads(1)


def _wav_bytes(seconds: float = 0.5, sr: int = 16000) -> bytes:
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, seconds, int(sr * seconds), endpoint=False))
    buf = io.BytesIO()
    sf.write(buf, tone.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


class _DummyPhonemizer(GraphemePhonemizer):
    """Mirrors test_dataset_loaders' stub: no real phonemizer backend needed
    since every row supplies precomputed phonemes via --phonemes-column."""

    def __init__(self):
        super().__init__(Alphabet.IPA)

    def identity(self, lang):
        from scriptconv.phonemizers.base import PhonemizerIdentity
        return PhonemizerIdentity("dummy", "dummy", "0", lang)


def _jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _invoke(args, catch_exceptions=True):
    import click.testing
    # -w 1: these fixtures are 1-2 rows; the CLI's os.cpu_count() worker
    # default would start a full pool of processes per test for no benefit.
    args = [*args, "--max-workers", "1"]
    with patch.object(preprocess.identity, "_voice_phonemizer", return_value=_DummyPhonemizer()):
        return click.testing.CliRunner().invoke(preprocess.cli, args, catch_exceptions=catch_exceptions)


class TestMalformedAndMissingAudio(unittest.TestCase):
    def test_missing_audio_file_is_dropped_not_fatal(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hi", "audio": str(tmp / "does_not_exist.wav"), "phon": "h i"}])
            out = tmp / "out"
            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en", "--phonemes-column", "phon",
            ])
            # the row loads fine (text + a path string); only the audio
            # caching inside the worker fails, so this is NOT the load-time
            # "No valid utterances found" early-return -- it reaches the
            # writer with zero surviving rows.
            self.assertEqual(result.exit_code, 1, result.output)
            self.assertIn("No utterance was written", result.output)
            self.assertFalse((out / "dataset.jsonl").exists())

    def test_malformed_audio_bytes_dropped_others_kept(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            good_wav = tmp / "good.wav"
            good_wav.write_bytes(_wav_bytes())
            bad_wav = tmp / "bad.wav"
            bad_wav.write_bytes(b"not a real wav file at all")

            src = tmp / "a.jsonl"
            _jsonl(src, [
                {"text": "hello there", "audio": str(good_wav), "phon": "h e l l o"},
                {"text": "garbled clip", "audio": str(bad_wav), "phon": "g a r"},
            ])
            out = tmp / "out"
            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en", "--phonemes-column", "phon",
            ])
            self.assertEqual(result.exit_code, 0, result.output)
            lines = [json.loads(x) for x in (out / "dataset.jsonl").read_text().splitlines() if x]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["text"], "hello there")

    def test_a_resume_whose_new_row_fails_in_the_worker_keeps_the_manifest(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            good_wav = tmp / "good.wav"
            good_wav.write_bytes(_wav_bytes())
            src = tmp / "a.jsonl"
            out = tmp / "out"
            argv = ["-i", str(src), "-o", str(out), "-l", "en", "--phonemes-column", "phon"]
            _jsonl(src, [{"text": "hello there", "audio": str(good_wav), "phon": "h e l l o"}])
            self.assertEqual(_invoke(argv).exit_code, 0)
            manifest = (out / "dataset.jsonl").read_text()

            _jsonl(src, [
                {"text": "hello there", "audio": str(good_wav), "phon": "h e l l o"},
                {"text": "gone", "audio": str(tmp / "missing.wav"), "phon": "g o n"},
            ])
            resumed = _invoke([*argv, "--resume"])
            self.assertEqual(resumed.exit_code, 0, resumed.output)
            self.assertEqual((out / "dataset.jsonl").read_text(), manifest)
            self.assertEqual(json.loads((out / "config.json").read_text())["phonemes_from_column"], 1)


class TestEmptyTranscript(unittest.TestCase):
    def test_empty_precomputed_phonemes_dropped(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "", "audio": "a.wav", "phon": ""}])
            out = tmp / "out"
            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                "--phonemes-column", "phon",
            ])
            self.assertEqual(result.exit_code, 1, result.output)
            self.assertIn("No valid utterances found", result.output)

    def test_empty_transcript_without_precomputed_phonemes_dropped(self):
        # no phonemes-column -> normalize()+phonemizer runs; an empty
        # normalized transcript yields no phonemes and must be dropped, not
        # crash the worker.
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "   ", "audio": "a.wav"}])
            out = tmp / "out"
            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
            ])
            # loads fine (non-empty raw text field); only phonemization of
            # the normalized (blank) text fails inside the worker.
            self.assertEqual(result.exit_code, 1, result.output)
            self.assertIn("No utterance was written", result.output)
            self.assertFalse((out / "dataset.jsonl").exists())
            self.assertFalse((out / "dataset.jsonl.tmp").exists())
            self.assertFalse((out / "config.json").exists())


class TestQualityFilterWiring(unittest.TestCase):
    """Covers the --filter CLI wiring block in preprocess.cli (configure_*
    model setters, FilterSpec parsing, metrics sidecar, empty-result handling)."""

    def _dataset(self, tmp: Path):
        wav = tmp / "clip.wav"
        wav.write_bytes(_wav_bytes(seconds=1.0))
        src = tmp / "a.jsonl"
        _jsonl(src, [{"text": "hello world this is a test", "audio": str(wav), "phon": "h e l l o"}])
        return src

    def test_filter_dropping_every_utterance_exits_with_an_error(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = self._dataset(tmp)
            out = tmp / "out"
            # wpm (words per minute) of a real clip is nowhere near 1e6
            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en", "--phonemes-column", "phon",
                "--filter", "wpm:1000000:",
            ])
            self.assertEqual(result.exit_code, 1, result.output)
            self.assertIn("No utterances left after quality filtering", result.output)
            self.assertFalse((out / "dataset.jsonl").exists())

    def test_a_filtered_resume_that_adds_no_row_succeeds(self):
        # A row the filter dropped never reaches dataset.jsonl, so every
        # resume sees it as new and drops it again.
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            slow, fast = tmp / "slow.wav", tmp / "fast.wav"
            slow.write_bytes(_wav_bytes(seconds=1.0))
            fast.write_bytes(_wav_bytes(seconds=1.0))
            src = tmp / "a.jsonl"
            _jsonl(src, [
                {"text": "hello", "audio": str(slow), "phon": "h e l l o"},
                {"text": " ".join(["word"] * 20), "audio": str(fast), "phon": "w o r d"},
            ])
            out = tmp / "out"
            argv = ["-i", str(src), "-o", str(out), "-l", "en", "--phonemes-column", "phon",
                    "--filter", "wpm::600"]
            first = _invoke(argv)
            self.assertEqual(first.exit_code, 0, first.output)
            manifest = (out / "dataset.jsonl").read_bytes()
            config = (out / "config.json").read_bytes()
            self.assertEqual(len(manifest.splitlines()), 1)

            resumed = _invoke([*argv, "--resume"])
            self.assertEqual(resumed.exit_code, 0, resumed.output)
            self.assertEqual((out / "dataset.jsonl").read_bytes(), manifest)
            self.assertEqual((out / "config.json").read_bytes(), config)

    def test_a_metrics_sidecar_without_pandas_stops_before_any_work(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = self._dataset(tmp)
            out = tmp / "out"
            with patch.dict(sys.modules, {"pandas": None}):
                result = _invoke([
                    "-i", str(src), "-o", str(out), "-l", "en", "--phonemes-column", "phon",
                    "--filter", "wpm:0:", "--metrics-out", str(tmp / "metrics.parquet"),
                ])
            self.assertEqual(result.exit_code, 2, result.output)
            self.assertIn("phoonnx[train-data]", result.output)
            self.assertIn("pandas is missing", result.output)
            self.assertFalse(out.exists())

    def test_filter_keeping_utterances_writes_metrics_sidecar(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = self._dataset(tmp)
            out = tmp / "out"
            metrics_out = tmp / "metrics.parquet"
            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en", "--phonemes-column", "phon",
                "--filter", "wpm:0:", "--metrics-out", str(metrics_out),
            ])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertTrue((out / "dataset.jsonl").exists())
            self.assertTrue(metrics_out.exists())

            from phoonnx_train.preprocess import _read_metrics_sidecar
            sidecar = _read_metrics_sidecar(metrics_out)
            self.assertEqual(len(sidecar), 1)
            self.assertIn("wpm", next(iter(sidecar.values())))

    def test_unknown_filter_column_warns_and_keeps_everything(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = self._dataset(tmp)
            out = tmp / "out"
            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en", "--phonemes-column", "phon",
                "--filter", "not_a_real_metric:0:1",
            ])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertTrue((out / "dataset.jsonl").exists())

    def test_invalid_filter_spec_syntax_rejected(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = self._dataset(tmp)
            out = tmp / "out"
            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en", "--phonemes-column", "phon",
                "--filter", "wpm:only-one-colon",
            ], catch_exceptions=True)
            self.assertNotEqual(result.exit_code, 0)


class TestFinetunePhonemeMap(unittest.TestCase):
    """--prev-config/--drop-extra-phonemes only applies to *phonemized* text
    (real phonemizer, no --phonemes-column): a mismatched precomputed-column
    phoneme always fails loudly regardless of --drop-extra-phonemes, by
    design (see the docstring above the check in preprocess.cli)."""

    def _prev_config(self, tmp: Path) -> Path:
        # graphemes/unicode: only the letters actually in this prev map are
        # "known"; anything else the real phonemizer emits for new text
        # counts as a new/extra phoneme.
        cfg = {
            "phoneme_id_map": {"h": 4, "i": 5, "<pad>": 0, "<bos>": 1, "<eos>": 2, "<blank>": 3},
            "num_symbols": 6,
        }
        p = tmp / "prev_config.json"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        return p

    def _invoke_real_phonemizer(self, args):
        import click.testing
        # no get_phonemizer patch here: graphemes/unicode needs no backend
        args = [*args, "--max-workers", "1"]
        return click.testing.CliRunner().invoke(preprocess.cli, args, catch_exceptions=False)

    def _diacritics_args(self, tmp: Path, lang: str) -> list:
        src = tmp / "a.jsonl"
        _jsonl(src, [{"text": "hi", "audio": "a.wav"}])
        return ["-i", str(src), "-o", str(tmp / "out"), "-l", lang, "--skip-audio",
                "--phoneme-type", "graphemes", "--alphabet", "unicode", "--add-diacritics"]

    def test_missing_diacritizer_stops_the_run(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with patch.object(preprocess.identity, "diacritize", side_effect=ImportError("install the extra")):
                with self.assertRaisesRegex(ImportError, "install the extra"):
                    self._invoke_real_phonemizer(self._diacritics_args(tmp, "ar"))
            self.assertFalse((tmp / "out" / "config.json").exists())

    def test_a_frontend_that_cannot_be_built_stops_the_run(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with patch.object(preprocess.identity, "build_frontend", side_effect=ValueError("unsupported language xx")):
                with self.assertRaisesRegex(ValueError, "unsupported language xx"):
                    self._invoke_real_phonemizer(self._diacritics_args(tmp, "en"))
            self.assertFalse((tmp / "out" / "config.json").exists())

    def test_precomputed_phonemes_need_no_frontend(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hi", "audio": "a.wav", "phonemes": "h i"}])
            args = ["-i", str(src), "-o", str(tmp / "out"), "-l", "zz", "--skip-audio",
                    "--phoneme-type", "espeak", "--phonemes-column", "phonemes"]
            # espeak has no voice "zz", so a worker that built its frontend at start would die
            result = self._invoke_real_phonemizer(args)
            self.assertEqual(result.exit_code, 0, result.output)
            config = json.loads((tmp / "out" / "config.json").read_text())
            self.assertEqual(config["phonemes_from_column"], 1)

    def test_precomputed_phonemes_need_no_diacritizer(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hi", "audio": "a.wav", "phonemes": "h i"}])
            args = ["-i", str(src), "-o", str(tmp / "out"), "-l", "ar", "--skip-audio",
                    "--add-diacritics", "--phonemes-column", "phonemes"]
            with patch.object(preprocess.identity, "diacritize", side_effect=ImportError("install the extra")):
                result = _invoke(args)
            self.assertEqual(result.exit_code, 0, result.output)
            config = json.loads((tmp / "out" / "config.json").read_text())
            self.assertEqual(config["phonemes_from_column"], 1)

    def test_add_diacritics_keeps_rows_when_the_language_needs_no_backend(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            result = self._invoke_real_phonemizer(self._diacritics_args(tmp, "en"))
            self.assertEqual(result.exit_code, 0, result.output)
            config = json.loads((tmp / "out" / "config.json").read_text())
            self.assertEqual(config["phonemes_phonemized"], 1)

    def test_drop_extra_phonemes_true_discards_and_succeeds(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            prev = self._prev_config(tmp)
            src = tmp / "a.jsonl"
            # 'z' graphemizes to itself, which is not in the prev map
            _jsonl(src, [{"text": "hiz", "audio": "a.wav"}])
            out = tmp / "out"
            result = self._invoke_real_phonemizer([
                "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                "--phoneme-type", "graphemes", "--alphabet", "unicode",
                "--prev-config", str(prev), "--drop-extra-phonemes", "true",
            ])
            self.assertEqual(result.exit_code, 0, result.output)
            config = json.loads((out / "config.json").read_text())
            self.assertEqual(config["num_symbols"], 6)  # unchanged from prev
            self.assertNotIn("z", config["phoneme_id_map"])

    def test_drop_extra_phonemes_false_raises(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            prev = self._prev_config(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hiz", "audio": "a.wav"}])
            out = tmp / "out"
            with self.assertRaises(ValueError):
                self._invoke_real_phonemizer([
                    "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                    "--phoneme-type", "graphemes", "--alphabet", "unicode",
                    "--prev-config", str(prev), "--drop-extra-phonemes", "false",
                ])

    def test_precomputed_phonemes_mismatch_ignores_drop_extra_phonemes(self):
        # a --phonemes-column mismatch always raises, even with
        # --drop-extra-phonemes true, since it is never re-derivable by
        # re-phonemizing (the whole point of supplying it precomputed).
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            prev = self._prev_config(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hiz", "audio": "a.wav", "phon": "h i z"}])
            out = tmp / "out"
            with self.assertRaises(ValueError) as ctx:
                _invoke([
                    "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                    "--phonemes-column", "phon", "--prev-config", str(prev),
                    "--drop-extra-phonemes", "true",
                ], catch_exceptions=False)
            self.assertIn("absent from the final phoneme map", str(ctx.exception))


class TestTextCasingIsRecorded(unittest.TestCase):
    """config.json says which casing the training text went through."""

    def _written_config(self, *extra):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "Hi", "audio": "a.wav"}])
            args = ["-i", str(src), "-o", str(tmp / "out"), "-l", "en", "--skip-audio", *extra]
            result = _invoke(args, catch_exceptions=False)
            self.assertEqual(result.exit_code, 0, result.output)
            return json.loads((tmp / "out" / "config.json").read_text())

    def test_the_chosen_casing_is_written(self):
        self.assertEqual(self._written_config("--text-casing", "lower")["text_casing"], "lower")

    def test_no_casing_is_written_as_ignore(self):
        self.assertEqual(self._written_config()["text_casing"], "ignore")

    def test_a_resume_keeps_the_recorded_casing(self):
        import click.testing

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, out = tmp / "a.jsonl", tmp / "out"

            def run(rows, *extra):
                _jsonl(src, rows)
                result = click.testing.CliRunner().invoke(preprocess.cli, [
                    "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                    "--phoneme-type", "graphemes", "--alphabet", "ipa", "--max-workers", "1", *extra,
                ], catch_exceptions=False)
                self.assertEqual(result.exit_code, 0, result.output)

            run([{"text": "Hi", "audio": "a.wav"}], "--text-casing", "lower")
            run([{"text": "Hi", "audio": "a.wav"}, {"text": "Ho", "audio": "b.wav"}],
                "--text-casing", "upper", "--resume")
            self.assertEqual(json.loads((out / "config.json").read_text())["text_casing"], "lower")
            rows = [json.loads(line) for line in (out / "dataset.jsonl").open()]
            self.assertEqual([row["phonemes"] for row in rows], [["h", "i"], ["h", "o"]])


class TestPhonemizerProvenance(unittest.TestCase):
    """config.json must say whether these phonemes were produced here at all.

    A phoneme string is decided by the phonemizer and the lect it was called
    with, so a corpus recording neither cannot be compared against a fresh run.
    Claiming a producer for phonemes read out of a dataset column is worse than
    recording none: a reader concludes the column is reproducible from a version
    that never touched it.
    """

    def test_phonemized_run_names_the_registry_and_its_version(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hi", "audio": "a.wav"}])
            out = tmp / "out"
            import click.testing
            result = click.testing.CliRunner().invoke(preprocess.cli, [
                "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                "--phoneme-type", "graphemes", "--alphabet", "unicode",
                "--max-workers", "1",
            ], catch_exceptions=False)
            self.assertEqual(result.exit_code, 0, result.output)
            config = json.loads((out / "config.json").read_text())
            # The registry that resolved the phonemizer, not the g2p backend:
            # phoonnx.config delegates the whole registry to scriptconv.
            self.assertEqual(config["phonemizer_registry"], "scriptconv")
            self.assertEqual(config["phonemizer_registry_version"],
                             importlib.metadata.version("scriptconv"))
            self.assertEqual(config["phonemes_phonemized"], 1)
            self.assertEqual(config["phonemes_from_column"], 0)
            # The engine itself: scriptconv's grapheme backend reading English.
            # preprocess calls the backend directly, not through TextFrontend,
            # so scriptconv gives no frontend version.
            # scriptconv can add a field after these six
            self.assertLessEqual({
                "backend": "graphemes", "distribution": "scriptconv",
                "version": importlib.metadata.version("scriptconv"),
                "lang": "en", "frontend": None,
                # preprocess keeps punctuation by default, and the revision covers that setting.
                "revision": _voice_phonemizer(PhonemeType.GRAPHEMES, Alphabet.UNICODE, None,
                                                 keep_punctuation=True).identity("en").revision}.items(),
                config["phonemizer_identity"].items())

    def test_column_run_claims_no_producer(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hi", "audio": "a.wav", "phon": "\u0294 \u0295"}])
            out = tmp / "out"
            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                "--phonemes-column", "phon",
            ], catch_exceptions=False)
            self.assertEqual(result.exit_code, 0, result.output)
            config = json.loads((out / "config.json").read_text())
            self.assertEqual(config["phonemizer_registry"], "")
            self.assertEqual(config["phonemizer_registry_version"], "")
            self.assertEqual(config["phonemizer_identity"], {})
            self.assertEqual(config["phonemes_phonemized"], 0)
            self.assertEqual(config["phonemes_from_column"], 1)

    def test_resumed_run_describes_the_whole_manifest(self):
        """A resume re-emits rows it never processed; the counts must cover them.

        Otherwise the config describes a strict subset of the manifest beside it
        and overwrites the correct one -- naming a producer over rows the tool
        never touched, which is the failure this whole change exists to avoid.
        """
        import click.testing

        def run(src, out, rows, extra):
            _jsonl(src, rows)
            return click.testing.CliRunner().invoke(preprocess.cli, [
                "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                "--phoneme-type", "graphemes", "--alphabet", "ipa",
                "--phonemes-column", "phon", "--max-workers", "1",
            ] + extra, catch_exceptions=False)

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, out = tmp / "a.jsonl", tmp / "out"
            column_rows = [
                {"text": "hi", "audio": "a.wav", "phon": "\u0294 \u0295"},
                {"text": "ho", "audio": "b.wav", "phon": "\u0294 \u0295"},
            ]
            self.assertEqual(run(src, out, column_rows, []).exit_code, 0)
            first = json.loads((out / "config.json").read_text())
            self.assertEqual(first["phonemes_from_column"], 2)
            self.assertEqual(first["phonemes_phonemized"], 0)
            self.assertEqual(first["phonemizer_registry"], "")

            self.assertEqual(
                run(src, out, column_rows + [{"text": "hue", "audio": "c.wav"}],
                    ["--resume"]).exit_code, 0)
            second = json.loads((out / "config.json").read_text())
            manifest_rows = sum(1 for _ in (out / "dataset.jsonl").open())
            self.assertEqual(manifest_rows, 3)
            self.assertEqual(second["phonemes_from_column"], 2)
            self.assertEqual(second["phonemes_phonemized"], 1)
            self.assertEqual(
                second["phonemes_from_column"] + second["phonemes_phonemized"],
                manifest_rows)

    def test_resume_onto_a_config_without_the_counts_records_nothing(self):
        """The split cannot be recovered from the manifest, so nothing is claimed."""
        import click.testing

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, out = tmp / "a.jsonl", tmp / "out"
            _jsonl(src, [{"text": "hi", "audio": "a.wav"}])
            argv = ["-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                    "--phoneme-type", "graphemes", "--alphabet", "ipa",
                    "--max-workers", "1"]
            self.assertEqual(
                click.testing.CliRunner().invoke(
                    preprocess.cli, argv, catch_exceptions=False).exit_code, 0)

            # a config from before these keys existed
            stale = json.loads((out / "config.json").read_text())
            for key in ("phonemizer_registry", "phonemizer_registry_version",
                        "phonemizer_identity", "phonemes_phonemized", "phonemes_from_column"):
                stale.pop(key, None)
            (out / "config.json").write_text(json.dumps(stale))

            _jsonl(src, [{"text": "hi", "audio": "a.wav"},
                         {"text": "hue", "audio": "c.wav"}])
            self.assertEqual(
                click.testing.CliRunner().invoke(
                    preprocess.cli, argv + ["--resume"],
                    catch_exceptions=False).exit_code, 0)
            resumed = json.loads((out / "config.json").read_text())
            for key in ("phonemizer_registry", "phonemizer_registry_version",
                        "phonemizer_identity", "phonemes_phonemized", "phonemes_from_column"):
                self.assertNotIn(key, resumed)

    def test_counts_describe_the_manifest_when_a_row_is_dropped(self):
        """Three paths drop a collected utterance after it has been counted.

        They all live between the result queue and the manifest, and every
        other test here runs --skip-audio, where the audio-too-short guard is
        never reached and the drop is invisible. A count taken off the queue
        therefore names a producer over a row that is not in the file.
        """
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            short_wav, ok_wav = tmp / "short.wav", tmp / "ok.wav"
            short_wav.write_bytes(_wav_bytes(seconds=0.1))
            ok_wav.write_bytes(_wav_bytes(seconds=1.0))
            src, out = tmp / "a.jsonl", tmp / "out"
            # far more phonemes than a 0.1 s clip has spectrogram frames, so
            # this row is dropped at the monotonic-alignment guard
            _jsonl(src, [
                {"text": "x" * 400, "audio": str(short_wav),
                 "phon": " ".join("\u0294" * 400)},
                {"text": "hi", "audio": str(ok_wav), "phon": "\u0294 \u0295"},
            ])
            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en",
                "--phonemes-column", "phon", "--max-workers", "1",
            ], catch_exceptions=False)
            self.assertEqual(result.exit_code, 0, result.output)

            config = json.loads((out / "config.json").read_text())
            manifest_rows = sum(1 for _ in (out / "dataset.jsonl").open())
            self.assertEqual(manifest_rows, 1, "expected the short clip to be dropped")
            self.assertEqual(
                config["phonemes_from_column"] + config["phonemes_phonemized"],
                manifest_rows,
                "counts describe rows that are not in the manifest")

    def test_resume_under_a_different_registry_version_records_nothing(self):
        """Folding across versions would name this run's version over rows it
        never produced, which is the failure the whole change exists to avoid.
        """
        import click.testing

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, out = tmp / "a.jsonl", tmp / "out"
            _jsonl(src, [{"text": "hi", "audio": "a.wav"}])
            argv = ["-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                    "--phoneme-type", "graphemes", "--alphabet", "ipa",
                    "--max-workers", "1"]
            self.assertEqual(
                click.testing.CliRunner().invoke(
                    preprocess.cli, argv, catch_exceptions=False).exit_code, 0)

            first = json.loads((out / "config.json").read_text())
            self.assertEqual(first["phonemes_phonemized"], 1)
            # mark the existing rows as the work of an older release
            first["phonemizer_registry_version"] = "0.0.1-ancient"
            (out / "config.json").write_text(json.dumps(first))

            _jsonl(src, [{"text": "hi", "audio": "a.wav"},
                         {"text": "hue", "audio": "c.wav"}])
            self.assertEqual(
                click.testing.CliRunner().invoke(
                    preprocess.cli, argv + ["--resume"],
                    catch_exceptions=False).exit_code, 0)

            resumed = json.loads((out / "config.json").read_text())
            for key in ("phonemizer_registry", "phonemizer_registry_version",
                        "phonemizer_identity", "phonemes_phonemized", "phonemes_from_column"):
                self.assertNotIn(key, resumed)

    def test_resume_under_a_different_engine_version_records_nothing(self):
        """Same scriptconv, different engine build: the earlier rows are not this run's."""
        import click.testing

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, out = tmp / "a.jsonl", tmp / "out"
            _jsonl(src, [{"text": "hi", "audio": "a.wav"}])
            argv = ["-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                    "--phoneme-type", "graphemes", "--alphabet", "ipa",
                    "--max-workers", "1"]
            self.assertEqual(
                click.testing.CliRunner().invoke(
                    preprocess.cli, argv, catch_exceptions=False).exit_code, 0)

            first = json.loads((out / "config.json").read_text())
            first["phonemizer_identity"]["version"] = "0.0.1-ancient"
            (out / "config.json").write_text(json.dumps(first))

            _jsonl(src, [{"text": "hi", "audio": "a.wav"},
                         {"text": "hue", "audio": "c.wav"}])
            self.assertEqual(
                click.testing.CliRunner().invoke(
                    preprocess.cli, argv + ["--resume"],
                    catch_exceptions=False).exit_code, 0)

            resumed = json.loads((out / "config.json").read_text())
            for key in ("phonemizer_registry", "phonemizer_registry_version",
                        "phonemizer_identity", "phonemes_phonemized", "phonemes_from_column"):
                self.assertNotIn(key, resumed)

    def test_resume_onto_an_identity_without_the_frontend_field_records_nothing(self):
        """An identity written before scriptconv had the ``frontend`` field is not this run's.

        scriptconv 0.0.4a103 and older wrote no ``frontend`` key. Only that
        key differs here, so the identity comparison alone must refuse the fold.
        """
        import click.testing

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, out = tmp / "a.jsonl", tmp / "out"
            _jsonl(src, [{"text": "hi", "audio": "a.wav"}])
            argv = ["-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                    "--phoneme-type", "graphemes", "--alphabet", "ipa",
                    "--max-workers", "1"]
            self.assertEqual(
                click.testing.CliRunner().invoke(
                    preprocess.cli, argv, catch_exceptions=False).exit_code, 0)

            first = json.loads((out / "config.json").read_text())
            self.assertEqual(first["phonemes_phonemized"], 1)
            first["phonemizer_identity"].pop("frontend", None)
            (out / "config.json").write_text(json.dumps(first))

            _jsonl(src, [{"text": "hi", "audio": "a.wav"},
                         {"text": "hue", "audio": "c.wav"}])
            self.assertEqual(
                click.testing.CliRunner().invoke(
                    preprocess.cli, argv + ["--resume"],
                    catch_exceptions=False).exit_code, 0)

            resumed = json.loads((out / "config.json").read_text())
            for key in ("phonemizer_registry", "phonemizer_registry_version",
                        "phonemizer_identity", "phonemes_phonemized", "phonemes_from_column"):
                self.assertNotIn(key, resumed)

    def _column_only_resume(self, strip_identity):
        """Phonemize one row, then resume adding one row from a phonemes column."""
        import click.testing

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, out = tmp / "a.jsonl", tmp / "out"
            argv = ["-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                    "--phoneme-type", "graphemes", "--alphabet", "ipa",
                    "--max-workers", "1"]
            _jsonl(src, [{"text": "hi", "audio": "a.wav"}])
            self.assertEqual(click.testing.CliRunner().invoke(
                preprocess.cli, argv, catch_exceptions=False).exit_code, 0)
            first = json.loads((out / "config.json").read_text())
            self.assertEqual(first["phonemes_phonemized"], 1)
            if strip_identity:
                first.pop("phonemizer_identity")
                (out / "config.json").write_text(json.dumps(first))

            # "phon" is null on the row the first run phonemized: the resume skips it
            _jsonl(src, [{"text": "hi", "audio": "a.wav", "phon": None},
                         {"text": "ho", "audio": "b.wav", "phon": "\u0294 \u0295"}])
            self.assertEqual(click.testing.CliRunner().invoke(
                preprocess.cli, argv + ["--phonemes-column", "phon", "--resume"],
                catch_exceptions=False).exit_code, 0)
            return json.loads((out / "config.json").read_text())

    def test_a_column_only_resume_keeps_the_engine_of_the_earlier_rows(self):
        resumed = self._column_only_resume(strip_identity=False)
        self.assertLessEqual({
            "backend": "graphemes", "distribution": "scriptconv",
            "version": importlib.metadata.version("scriptconv"),
            "lang": "en", "frontend": None,
            "revision": _voice_phonemizer(PhonemeType.GRAPHEMES, Alphabet.IPA, None,
                                          keep_punctuation=True).identity("en").revision}.items(),
            resumed["phonemizer_identity"].items())
        self.assertEqual((resumed["phonemes_phonemized"], resumed["phonemes_from_column"]), (1, 1))

    def test_a_column_only_resume_onto_a_config_without_an_engine_names_none(self):
        resumed = self._column_only_resume(strip_identity=True)
        self.assertNotIn("phonemizer_identity", resumed)
        self.assertEqual(resumed["phonemizer_registry"], "scriptconv")
        self.assertEqual((resumed["phonemes_phonemized"], resumed["phonemes_from_column"]), (1, 1))

    def test_a_phonemizer_outside_any_distribution_names_its_module(self):
        stub = type("StubPhonemizer", (), {"__module__": "not_a_distribution"})()
        self.assertEqual(preprocess.phonemizer_registry(stub),
                         ("not_a_distribution", ""))


class TestJsonlPathOverrides(unittest.TestCase):
    def test_jsonl_audio_path_override_rewrites_wav_path(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            wav_dir = tmp / "orig" / "wav"
            wav_dir.mkdir(parents=True)
            wav_path = wav_dir / "clip1.wav"
            wav_path.write_bytes(_wav_bytes())

            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hi", "audio": str(wav_path), "phon": "h i"}])
            out = tmp / "out"
            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en", "--phonemes-column", "phon",
                "--jsonl-audio-path", "/override/base",
            ])
            self.assertEqual(result.exit_code, 0, result.output)
            lines = [json.loads(x) for x in (out / "dataset.jsonl").read_text().splitlines() if x]
            self.assertEqual(lines[0]["audio_path"], "/override/base/wav/clip1.wav")


class TestEngineExtraPreprocessWiring(unittest.TestCase):
    def test_engine_flag_invokes_extra_preprocess_and_merges_fields(self):
        calls = []

        class _FakeEngine:
            def extra_preprocess(self, audio_path, cache_dir, sample_rate, **kwargs):
                calls.append((str(audio_path), kwargs))
                return {"language_id": 7}

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            wav = tmp / "clip.wav"
            wav.write_bytes(_wav_bytes())
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hi", "audio": str(wav), "phon": "h i"}])
            out = tmp / "out"
            with patch("phoonnx_train.engines.get_engine", return_value=_FakeEngine()):
                result = _invoke([
                    "-i", str(src), "-o", str(out), "-l", "en", "--phonemes-column", "phon",
                    "--engine", "vits", "--language-id", "7",
                ])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(len(calls), 1)
            lines = [json.loads(x) for x in (out / "dataset.jsonl").read_text().splitlines() if x]
            self.assertEqual(lines[0]["language_id"], 7)


class TestLanguageId(unittest.TestCase):
    """``--language-id`` and ``--lang-id-map`` need no ``--engine``."""

    LANG_ID_MAP = "pt=0,pt-PT=1,pt-BR=2"

    def _run(self, tmp, *args):
        wav = tmp / "clip.wav"
        wav.write_bytes(_wav_bytes())
        src = tmp / "a.jsonl"
        _jsonl(src, [{"text": "hi", "audio": str(wav), "phon": "h i"},
                     {"text": "ih", "audio": str(wav), "phon": "i h"}])
        out = tmp / "out"
        result = _invoke(["-i", str(src), "-o", str(out), "--phonemes-column", "phon", *args])
        if result.exit_code:
            return result, None, None
        rows = [json.loads(x) for x in (out / "dataset.jsonl").read_text().splitlines() if x]
        return result, [row["language_id"] for row in rows], json.loads((out / "config.json").read_text())

    def test_map_gives_each_row_the_id_of_the_language_and_the_config_its_keys(self):
        with TemporaryDirectory() as tmp:
            result, ids, config = self._run(Path(tmp), "-l", "pt-BR", "--lang-id-map", self.LANG_ID_MAP)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(ids, [2, 2])
        self.assertEqual(config["num_langs"], 3)
        self.assertEqual(config["lang_id_map"], {"pt": 0, "pt-PT": 1, "pt-BR": 2})
        self.assertEqual(config["lang_code"], "pt-BR")

    def test_language_id_wins_over_the_id_of_the_language(self):
        with TemporaryDirectory() as tmp:
            result, ids, config = self._run(Path(tmp), "-l", "pt-AO", "--lang-id-map", self.LANG_ID_MAP,
                                            "--language-id", "1")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(ids, [1, 1])
        self.assertEqual(config["num_langs"], 3)

    def test_two_codes_can_share_an_id(self):
        with TemporaryDirectory() as tmp:
            result, ids, config = self._run(Path(tmp), "-l", "pt", "--lang-id-map", "pt=0, pt-PT=0, pt-BR=1")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(ids, [0, 0])
        self.assertEqual((config["num_langs"], config["lang_id_map"]), (2, {"pt": 0, "pt-PT": 0, "pt-BR": 1}))

    def test_language_id_alone_is_on_every_row_and_adds_no_config_key(self):
        with TemporaryDirectory() as tmp:
            result, ids, config = self._run(Path(tmp), "-l", "pt-BR", "--language-id", "4")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(ids, [4, 4])
        self.assertNotIn("num_langs", config)
        self.assertNotIn("lang_id_map", config)

    def test_no_language_flag_writes_no_id_and_no_config_key(self):
        with TemporaryDirectory() as tmp:
            result, ids, config = self._run(Path(tmp), "-l", "pt-BR")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(ids, [None, None])
        self.assertNotIn("num_langs", config)
        self.assertNotIn("lang_id_map", config)

    def test_map_finds_the_language_as_the_runtime_finds_it(self):
        # without its case, with "_" as "-", and then by its primary subtag
        for language, language_id in (("pt_PT", 1), ("pt-pt", 1), ("PT_br", 2), ("pt-AO", 0), ("PT", 0)):
            with self.subTest(language=language), TemporaryDirectory() as tmp:
                result, ids, config = self._run(Path(tmp), "-l", language, "--lang-id-map", self.LANG_ID_MAP)
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(ids, [language_id, language_id])
                self.assertEqual(config["lang_code"], language)

    def test_map_without_the_language_is_a_usage_error(self):
        for language, lang_id_map in (("gl", self.LANG_ID_MAP), ("pt", "pt-PT=0,pt-BR=1")):
            with self.subTest(language=language), TemporaryDirectory() as tmp:
                result, _, _ = self._run(Path(tmp), "-l", language, "--lang-id-map", lang_id_map)
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn(f"--lang-id-map has no id for --language {language}", result.output)

    def test_language_id_outside_the_map_is_a_usage_error(self):
        with TemporaryDirectory() as tmp:
            result, _, _ = self._run(Path(tmp), "-l", "pt", "--lang-id-map", self.LANG_ID_MAP, "--language-id", "3")
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("--language-id 3 is not an id of --lang-id-map: its ids are 0 to 2", result.output)

    def test_malformed_map_is_a_usage_error(self):
        for text in ("pt", "pt=one", "pt=0=1", "=0", "pt=-1", ","):
            with self.subTest(text=text), TemporaryDirectory() as tmp:
                result, _, _ = self._run(Path(tmp), "-l", "pt", "--lang-id-map", text)
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn("needs LANGUAGE=ID pairs separated by commas", result.output)

    def test_map_with_one_language_twice_is_a_usage_error(self):
        # the runtime finds a language without its case, and with "_" as "-"
        for text, named in (("pt=0,pt=1", "pt, pt"), ("pt=0,PT=1", "pt, PT"), ("pt=0,pt=0", "pt, pt"),
                            ("pt=0,pt-PT=1,pt_PT=2", "pt-PT, pt_PT"), ("pt=0,pt-PT=1,PT_pt=1", "pt-PT, PT_pt")):
            with self.subTest(text=text), TemporaryDirectory() as tmp:
                result, _, _ = self._run(Path(tmp), "-l", "pt", "--lang-id-map", text)
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn(f"Invalid value for --lang-id-map: has one language more than once: {named}",
                              result.output)


class TestSpectrogramTooShortSkip(unittest.TestCase):
    def test_utterance_shorter_than_its_phonemes_is_skipped(self):
        # forge an audio_spec_path whose spectrogram has fewer frames than
        # phoneme ids, bypassing real audio caching to hit the guard directly
        import torch as _torch

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            wav = tmp / "clip.wav"
            wav.write_bytes(_wav_bytes(seconds=0.05))  # very short clip
            spec_path = tmp / "clip.spec.pt"
            _torch.save(_torch.zeros(80, 1), spec_path)  # 1 frame only
            norm_path = tmp / "clip.norm.pt"
            _torch.save(_torch.zeros(1, 800), norm_path)

            src = tmp / "a.jsonl"
            # many phonemes -> more than the single spectrogram frame
            _jsonl(src, [{"text": "hi", "audio": str(wav), "phon": "h i h i h i h i h i h i"}])
            out = tmp / "out"

            def _fake_cache_norm_audio(audio_path, cache_dir, detector, sample_rate):
                return norm_path, spec_path, 1

            # Pinned to fork so the worker inherits the patch. A spawned
            # child re-imports, the real function runs, and this
            # clip trips the guard on its own -- the assertion would hold while
            # testing nothing the fake set up.
            import multiprocessing
            with patch.object(preprocess.workers, "Process",
                              multiprocessing.get_context("fork").Process), \
                    patch.object(preprocess.workers, "cache_norm_audio", _fake_cache_norm_audio):
                with self.assertLogs("preprocess", level="WARNING") as logs:
                    result = _invoke([
                        "-i", str(src), "-o", str(out), "-l", "en", "--phonemes-column", "phon",
                    ])
            self.assertEqual(result.exit_code, 1, result.output)
            self.assertTrue(any("Skipping utterance with more phonemes" in m for m in logs.output))
            self.assertFalse((out / "dataset.jsonl").exists())


class _FakeSilenceDetector:
    """A make_silence_detector() stand-in for in-process phonemize_worker
    calls. The real detector opens a real onnxruntime session; creating one
    in the pytest process (production creates it inside a spawned worker)
    leaves live OS threads behind. A later test that pins the ``fork`` start
    method can then deadlock in its worker (the "process is multi-threaded,
    use of fork()" warning). Since none of these tests assert on real VAD
    trimming, a trivial "always speech" stand-in keeps them fast, safe to
    fork after, and no less meaningful."""

    def reset(self):
        # Mirrors the real detector's per-utterance state reset (a no-op here).
        pass

    def __call__(self, audio_array, sample_rate=16000):
        return 1.0


class TestPhonemizeWorkerDirect(unittest.TestCase):
    """Drives phonemize_worker() directly in-process (a plain queue.Queue
    instead of multiprocessing's) so both its control flow AND test coverage
    see every branch -- running it in a separate Process, as the CLI does,
    hides its body from coverage.py entirely."""

    def _config(self, tmp: Path, **overrides) -> PreprocessorConfig:
        base = dict(
            input_dir=tmp, output_dir=tmp, language="en", sample_rate=16000,
            cache_dir=tmp / "cache", max_workers=1, single_speaker=False,
            speaker_id=None, phoneme_type=PhonemeType.ESPEAK, alphabet=Alphabet.IPA,
            phonemizer_model="", text_casing="ignore", dataset_name=None,
            audio_quality=None, skip_audio=True, debug=False, add_diacritics=False,
        )
        base.update(overrides)
        return PreprocessorConfig(**base)

    def _run_worker(self, config, utterances):
        task_q = queue.Queue()
        result_q = queue.Queue()
        task_q.put(list(utterances))
        task_q.put(None)

        with patch.object(preprocess.workers, "make_silence_detector",
                           return_value=_FakeSilenceDetector()):
            preprocess.phonemize_worker(config, task_q, result_q, partial(
                voice_frontend, GraphemePhonemizer(), config.language))
        results = []
        while not result_q.empty():
            results.append(result_q.get())
        return results

    def test_successful_phonemization_and_skip_audio(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = self._config(tmp, skip_audio=True)
            utt = Utterance(text="hello", audio_path=tmp / "a.wav")
            results = self._run_worker(config, [utt])
        self.assertEqual(len(results), 1)
        processed, phonemes = results[0]
        self.assertIsNotNone(processed)
        self.assertEqual(processed.phonemes, list("hello"))
        self.assertEqual(phonemes, set("hello"))

    def test_add_diacritics_applied_before_phonemizing(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = self._config(tmp, skip_audio=True, add_diacritics=True, language="ar")
            utt = Utterance(text="hi", audio_path=tmp / "a.wav")
            with patch.object(scriptconv_frontend, "diacritize",
                              side_effect=lambda text, lang, **_: f"D{lang}{text}"):
                results = self._run_worker(config, [utt])
        processed, _ = results[0]
        self.assertEqual(processed.phonemes, list("darhi"))

    def test_add_diacritics_runs_on_a_real_phonemizer(self):
        """A real backend has no diacritics method: scriptconv owns that stage."""
        task_q, result_q = queue.Queue(), queue.Queue()
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = self._config(tmp, skip_audio=True, add_diacritics=True, language="ar")
            task_q.put([Utterance(text="hi", audio_path=tmp / "a.wav")])
            task_q.put(None)
            with patch.object(preprocess.workers, "make_silence_detector", return_value=_FakeSilenceDetector()), \
                    patch.object(scriptconv_frontend, "diacritize",
                                 side_effect=lambda text, lang, **_: text + "a"):
                preprocess.phonemize_worker(config, task_q, result_q, partial(
                    voice_frontend, GraphemePhonemizer(), config.language))
        processed, _ = result_q.get()
        self.assertIsNotNone(processed)
        self.assertEqual("".join(processed.phonemes), "hia")

    def test_empty_precomputed_phonemes_raises_and_is_dropped(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = self._config(tmp, skip_audio=True)
            utt = Utterance(text="x", audio_path=tmp / "a.wav",
                            phonemes=[], phonemes_precomputed=True)
            results = self._run_worker(config, [utt])
        processed, phonemes = results[0]
        self.assertIsNone(processed)
        self.assertEqual(phonemes, set())

    def test_precomputed_phonemes_used_verbatim_never_renormalized(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = self._config(tmp, skip_audio=True, text_casing="upper")
            utt = Utterance(text="ignored", audio_path=tmp / "a.wav",
                            phonemes=["h", "i"], phonemes_precomputed=True)
            results = self._run_worker(config, [utt])
        processed, phonemes = results[0]
        self.assertEqual(processed.phonemes, ["h", "i"])  # casing never touched precomputed
        self.assertEqual(phonemes, {"h", "i"})

    def test_phonemization_yields_nothing_is_dropped(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = self._config(tmp, skip_audio=True)
            # whitespace-only normalizes to empty text -> empty phoneme list
            utt = Utterance(text="   ", audio_path=tmp / "a.wav")
            results = self._run_worker(config, [utt])
        processed, phonemes = results[0]
        self.assertIsNone(processed)
        self.assertEqual(phonemes, set())

    def test_missing_audio_file_dropped_with_audio_enabled(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = self._config(tmp, skip_audio=False)
            utt = Utterance(text="hello", audio_path=tmp / "does_not_exist.wav")
            results = self._run_worker(config, [utt])
        processed, phonemes = results[0]
        self.assertIsNone(processed)
        self.assertEqual(phonemes, set())

    def test_real_short_wav_is_normalized_and_cached(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            wav = tmp / "clip.wav"
            wav.write_bytes(_wav_bytes())
            config = self._config(tmp, skip_audio=False)
            config.cache_dir.mkdir(parents=True, exist_ok=True)
            utt = Utterance(text="hello", audio_path=wav)
            results = self._run_worker(config, [utt])
            processed, phonemes = results[0]
            self.assertIsNotNone(processed)
            self.assertTrue(Path(processed.audio_norm_path).is_file())
            self.assertTrue(Path(processed.audio_spec_path).is_file())

    def test_worker_setup_failure_is_logged_and_exits_non_zero(self):
        # A failure setting up the worker (e.g. the VAD model) is logged, and
        # the worker exits with code 1 so the parent stops instead of waiting.
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = self._config(tmp, skip_audio=True)
            task_q = queue.Queue()
            result_q = queue.Queue()
            task_q.put([Utterance(text="hi", audio_path=tmp / "a.wav")])
            task_q.put(None)

            with patch.object(preprocess.workers, "make_silence_detector",
                               side_effect=RuntimeError("boom")):
                with self.assertLogs("preprocess", level="ERROR") as logs, \
                        self.assertRaises(SystemExit) as exit_:
                    preprocess.phonemize_worker(config, task_q, result_q, object)
            self.assertEqual(exit_.exception.code, 1)
            self.assertTrue(any("Worker process failed" in m for m in logs.output))
            self.assertTrue(result_q.empty())  # nothing was ever processed


if __name__ == "__main__":
    unittest.main()


class TestFrameCountComesFromTheWorker(unittest.TestCase):
    """The too-short guard stays; the serial re-read of every cached
    spectrogram to obtain its length is what goes.

    Two of these drive the real audio path rather than a fake, because the
    workers are separate processes and only inherit a patch under the `fork`
    start method. Preprocess spawns them, so a child
    re-imports the module and sees the unpatched function; a test that patches
    across that boundary passes or fails for reasons that have nothing to do
    with the change.
    """

    def _one_row(self, tmp, phonemes="h i h i h i h i h i h i", seconds=0.05):
        wav = tmp / "clip.wav"
        wav.write_bytes(_wav_bytes(seconds=seconds))
        spec_path = tmp / "clip.spec.pt"
        torch.save(torch.zeros(80, 1), spec_path)
        norm_path = tmp / "clip.norm.pt"
        torch.save(torch.zeros(1, 800), norm_path)
        src = tmp / "a.jsonl"
        _jsonl(src, [{"text": "hi", "audio": str(wav), "phon": phonemes}])
        return src, norm_path, spec_path

    def test_the_carried_count_is_used_without_reading_the_spectrogram(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, norm_path, spec_path = self._one_row(tmp)

            def _fake(audio_path, cache_dir, detector, sample_rate):
                return norm_path, spec_path, 1

            def _refuse(*args, **kwargs):
                raise AssertionError("the spectrogram was read back off disk")

            with patch.object(preprocess.workers, "cache_norm_audio", _fake), \
                    patch.object(torch, "load", _refuse):
                with self.assertLogs("preprocess", level="WARNING") as logs:
                    result = _invoke([
                        "-i", str(src), "-o", str(tmp / "out"), "-l", "en",
                        "--phonemes-column", "phon",
                    ])
            self.assertEqual(result.exit_code, 1, result.output)
            self.assertTrue(any("too short for its text" in m for m in logs.output))

    def test_a_row_without_a_count_still_falls_back_to_the_file(self):
        # A run resumed from an earlier dataset.jsonl carries no count, and the
        # guard must still fire rather than pass the utterance through.
        #
        # This one does need the worker to see the fake, so it pins the fork
        # start method for the duration. A spawned child re-imports
        # and the real function runs, which would leave the fallback branch
        # untested while the assertion still passed.
        import multiprocessing

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, norm_path, spec_path = self._one_row(tmp)

            def _fake(audio_path, cache_dir, detector, sample_rate):
                return norm_path, spec_path, None

            with patch.object(preprocess.workers, "Process",
                              multiprocessing.get_context("fork").Process), \
                    patch.object(preprocess.workers, "cache_norm_audio", _fake):
                with self.assertLogs("preprocess", level="WARNING") as logs:
                    result = _invoke([
                        "-i", str(src), "-o", str(tmp / "out"), "-l", "en",
                        "--phonemes-column", "phon",
                    ])
            self.assertEqual(result.exit_code, 1, result.output)
            self.assertTrue(any("too short for its text" in m for m in logs.output))

    def test_a_long_enough_utterance_is_still_written(self):
        # The guard must not start rejecting what it used to accept. Real audio
        # and no fake: a second of speech against two phonemes clears the guard
        # whichever process computed the count.
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, _norm, _spec = self._one_row(tmp, phonemes="h i", seconds=1.0)
            out = tmp / "out"

            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en",
                "--phonemes-column", "phon",
            ])
            self.assertEqual(result.exit_code, 0, result.output)
            lines = [x for x in (out / "dataset.jsonl").read_text().splitlines() if x]
            self.assertEqual(len(lines), 1)
            # The count is a preprocessing-time detail and does not reach the manifest.
            self.assertNotIn("spec_frames", json.loads(lines[0]))


class TestTheWorkerStartsAsPreprocessStartsIt(unittest.TestCase):
    """The pickling question, asked by the suite rather than by a reader.

    Preprocess spawns its workers, so the `args` of `phonemize_worker` are
    pickled. Other classes in this file pin `fork` so a
    patch applied in the parent reaches the child; that pin is what makes those
    tests mean anything, and it is also what would stop the suite noticing if
    `proc.start()` began failing. These do not pin anything.

    See TigreGotico/phoonnx#467 for what to do about the transfer itself. This
    only ensures the suite finds out.
    """

    def test_the_phonemizer_handed_to_a_worker_can_survive_the_transfer(self):
        # The property that breaks: under a non-fork start method the object in
        # `args` is pickled. Checked directly, so it costs nothing and does not
        # depend on which start method this interpreter happens to default to.
        import multiprocessing
        import pickle

        from phoonnx.config import Alphabet, PhonemeType
        from phoonnx_train.preprocess import _voice_phonemizer

        phonemizer = _voice_phonemizer(PhonemeType.GRAPHEMES, Alphabet.UNICODE, "")
        restored = pickle.loads(pickle.dumps(phonemizer))
        self.assertEqual(type(restored), type(phonemizer))
        self.assertIn(multiprocessing.get_start_method(),
                      multiprocessing.get_all_start_methods())

    def test_a_real_run_completes(self):
        # End to end with no patching of `Process` and no fake phonemizer: a
        # failure here is the transfer to the spawned workers failing.
        import click.testing

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hi", "audio": "a.wav"},
                         {"text": "there", "audio": "b.wav"}])
            out = tmp / "out"
            result = click.testing.CliRunner().invoke(preprocess.cli, [
                "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                "--phoneme-type", "graphemes", "--alphabet", "unicode",
                "--max-workers", "2",
            ], catch_exceptions=False)

            self.assertEqual(result.exit_code, 0, result.output)
            lines = [x for x in (out / "dataset.jsonl").read_text().splitlines() if x]
            self.assertEqual(len(lines), 2)


class TestWorkersBuildTheirOwnPhonemizer(unittest.TestCase):
    """TigreGotico/phoonnx#467 and #28: a worker never receives the parent's phonemizer.

    A used phonemizer can hold a native handle (an onnxruntime session) that
    does not pickle. Under ``spawn`` and ``forkserver`` every ``Process``
    argument is pickled, so passing that object fails the whole run.
    """

    def test_a_parent_phonemizer_that_does_not_pickle_does_not_reach_forkserver_workers(self):
        import multiprocessing
        import threading
        import click.testing

        real = preprocess._voice_phonemizer

        def with_native_handle(*args, **kwargs):
            phonemizer = real(*args, **kwargs)
            phonemizer.native_handle = threading.Lock()  # does not pickle, like a session
            return phonemizer

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hi", "audio": "a.wav"},
                         {"text": "there", "audio": "b.wav"}])
            out = tmp / "out"
            # The queues must come from the same context as the processes.
            forkserver = multiprocessing.get_context("forkserver")
            with patch.object(preprocess.identity, "_voice_phonemizer", side_effect=with_native_handle), \
                    patch.object(preprocess.workers, "Process", forkserver.Process), \
                    patch.object(preprocess.workers, "Queue", forkserver.Queue), \
                    patch.object(preprocess.workers, "JoinableQueue", forkserver.JoinableQueue):
                result = click.testing.CliRunner().invoke(preprocess.cli, [
                    "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                    "--phoneme-type", "graphemes", "--alphabet", "unicode",
                    "--max-workers", "2",
                ])
            self.assertEqual(result.exit_code, 0, f"{result.output}\n{result.exception!r}")
            rows = [json.loads(x) for x in (out / "dataset.jsonl").read_text().splitlines() if x]
            self.assertEqual(sorted("".join(r["phonemes"]) for r in rows), ["hi", "there"])


class TestAWorkerThatCannotStartStopsTheRun(unittest.TestCase):
    """A worker that fails before its first batch must fail the run, not hang it.

    The parent waits for one result per utterance. A worker that dies during
    setup sends none, and its stop signal stays in the task queue.
    """

    def test_a_worker_setup_failure_exits_non_zero(self):
        import multiprocessing
        import threading
        import click.testing

        def broken_detector():
            raise RuntimeError("silence detector model is missing")

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hi", "audio": "a.wav"},
                         {"text": "there", "audio": "b.wav"}])
            out = tmp / "out"
            # fork, so the patched detector reaches the workers.
            fork = multiprocessing.get_context("fork")
            outcome = {}

            def run():
                outcome["result"] = click.testing.CliRunner().invoke(preprocess.cli, [
                    "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                    "--phoneme-type", "graphemes", "--alphabet", "unicode",
                    "--max-workers", "2",
                ])

            with patch.object(preprocess.workers, "make_silence_detector", broken_detector), \
                    patch.object(preprocess.workers, "Process", fork.Process), \
                    patch.object(preprocess.workers, "Queue", fork.Queue), \
                    patch.object(preprocess.workers, "JoinableQueue", fork.JoinableQueue):
                runner = threading.Thread(target=run, daemon=True)
                runner.start()
                runner.join(timeout=60)

            self.assertFalse(runner.is_alive(), "preprocess still waits for a worker that exited")
            result = outcome["result"]
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn("exit code 1", str(result.exception))
            self.assertFalse((out / "dataset.jsonl").exists())


class TestAFailedRunExitsWithQueuedWork(unittest.TestCase):
    """The parent queues every batch before it reads a result. When all workers
    die, those batches stay in the pipe, and the queue's feeder thread must not
    hold the process open at exit."""

    def test_the_process_exits_when_the_workers_die_with_megabytes_queued(self):
        import subprocess
        import textwrap

        script = textwrap.dedent("""
            import json, multiprocessing, sys
            from pathlib import Path
            from unittest.mock import patch
            import click.testing
            from phoonnx_train import preprocess

            def broken_detector():
                raise RuntimeError("silence detector model is missing")

            src, out = Path(sys.argv[1]), Path(sys.argv[2])
            with src.open("w") as f:
                for i in range(400):
                    f.write(json.dumps({"text": "word " * 500, "audio": f"{i}.wav"}) + "\\n")
            fork = multiprocessing.get_context("fork")
            with patch.object(preprocess.workers, "make_silence_detector", broken_detector), \\
                    patch.object(preprocess.workers, "Process", fork.Process), \\
                    patch.object(preprocess.workers, "Queue", fork.Queue), \\
                    patch.object(preprocess.workers, "JoinableQueue", fork.JoinableQueue):
                result = click.testing.CliRunner().invoke(preprocess.cli, [
                    "-i", str(src), "-o", str(out), "-l", "en", "--skip-audio",
                    "--phoneme-type", "graphemes", "--alphabet", "unicode",
                    "--max-workers", "2"])
            print("EXIT", result.exit_code, result.exception)
        """)
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            try:
                done = subprocess.run([sys.executable, "-c", script, str(tmp / "a.jsonl"), str(tmp / "out")],
                                      capture_output=True, text=True, timeout=120)
            except subprocess.TimeoutExpired:
                self.fail("preprocess did not exit after its workers died")
        self.assertIn("EXIT 1", done.stdout, done.stderr[-2000:])
        self.assertIn("exit code 1", done.stdout)


class TestARunAfterTorchStartedItsThreads(unittest.TestCase):
    """A caller that already used torch in parallel can run preprocess. A forked worker
    would inherit the thread pool without its threads, and wait for them without end."""

    def test_the_run_ends_and_writes_the_row(self):
        import subprocess
        import textwrap

        script = textwrap.dedent("""
            import sys
            import torch
            import click.testing
            from phoonnx_train import preprocess

            if __name__ == "__main__":
                torch.set_num_threads(4)
                torch.rand(2000, 2000).exp().sum()
                result = click.testing.CliRunner().invoke(preprocess.cli, [
                    "-i", sys.argv[1], "-o", sys.argv[2], "-l", "en",
                    "--phoneme-type", "graphemes", "--alphabet", "unicode", "--max-workers", "1"])
                print("EXIT", result.exit_code, result.exception)
        """)
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            wav = tmp / "a.wav"
            wav.write_bytes(_wav_bytes(seconds=20.0))
            _jsonl(tmp / "a.jsonl", [{"text": "hi", "audio": str(wav)}])
            proc = subprocess.Popen([sys.executable, "-c", script, str(tmp / "a.jsonl"), str(tmp / "out")],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    start_new_session=True)
            try:
                output, _ = proc.communicate(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)  # the hung worker too
                self.fail("preprocess still waits for its worker: " + proc.communicate()[0][-2000:])
            self.assertIn("EXIT 0", output)
            rows = (tmp / "out" / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(row)["text"] for row in rows], ["hi"])


class TestTheLogOfASpawnedWorker(unittest.TestCase):
    """A spawned worker has no log setup of its parent, so it makes its own."""

    def test_debug_shows_the_lines_of_preprocess_and_none_of_numba(self):
        import subprocess
        import textwrap

        # The worker imports this file again, so the patch reaches it.
        script = textwrap.dedent("""
            import logging
            import sys
            from phoonnx_train import preprocess

            def log_from_the_worker():
                logging.getLogger("preprocess").debug("a preprocess line")
                logging.getLogger("numba.core.ssa").debug("a numba line")

            preprocess.workers.make_silence_detector = log_from_the_worker

            if __name__ == "__main__":
                preprocess.cli([
                    "-i", sys.argv[1], "-o", sys.argv[2], "-l", "en", "--debug", "--skip-audio",
                    "--phoneme-type", "graphemes", "--alphabet", "unicode", "--max-workers", "1"])
        """)
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "run.py").write_text(script, encoding="utf-8")
            _jsonl(tmp / "a.jsonl", [{"text": "hi", "audio": "a.wav"}])
            env = {**os.environ, "PYTHONPATH": str(Path(preprocess.__file__).parents[2])}
            proc = subprocess.run([sys.executable, str(tmp / "run.py"), str(tmp / "a.jsonl"), str(tmp / "out")],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  env=env, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("DEBUG:preprocess:a preprocess line", proc.stdout)
        self.assertNotIn("DEBUG:numba", proc.stdout)


class TestConfigIsWrittenAfterTheManifest(unittest.TestCase):
    """The order is the guarantee, so something has to hold it in place.

    `config.json` carries counts of what `dataset.jsonl` contains. Written
    first, it describes a file that does not exist yet, and a run that dies in
    between leaves a config claiming rows nothing ever wrote -- which a resume
    then folds forward as though they were real.
    """

    def test_a_failed_manifest_write_leaves_no_config_behind(self):
        real_rename = Path.rename

        def _fail_on_the_manifest(self, target):
            if Path(target).name == "dataset.jsonl":
                raise OSError("no space left on device")
            return real_rename(self, target)

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hi", "audio": "a.wav", "phon": "h i"}])
            out = tmp / "out"

            with patch.object(Path, "rename", _fail_on_the_manifest):
                result = _invoke([
                    "-i", str(src), "-o", str(out), "-l", "en",
                    "--phonemes-column", "phon", "--skip-audio",
                ])

            self.assertNotEqual(result.exit_code, 0, "the write was supposed to fail")
            self.assertFalse(
                (out / "dataset.jsonl").exists(), "the manifest should not exist")
            self.assertFalse(
                (out / "config.json").exists(),
                "config.json describes a manifest that was never written")

    def test_a_completed_run_writes_both_and_they_agree(self):
        # The other half: the order must not be held by never getting there.
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "a.jsonl"
            _jsonl(src, [{"text": "hi", "audio": "a.wav", "phon": "h i"},
                         {"text": "there", "audio": "b.wav", "phon": "e r"}])
            out = tmp / "out"
            result = _invoke([
                "-i", str(src), "-o", str(out), "-l", "en",
                "--phonemes-column", "phon", "--skip-audio",
            ])
            self.assertEqual(result.exit_code, 0, result.output)
            rows = [x for x in (out / "dataset.jsonl").read_text().splitlines() if x]
            config = json.loads((out / "config.json").read_text())
            self.assertEqual(len(rows), 2)
            self.assertEqual(
                config["phonemes_phonemized"] + config["phonemes_from_column"],
                len(rows))
