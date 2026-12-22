"""Tests for scripts/voice_sweep.py.

The voices are fakes that return synthetic numpy audio, and the `run` tests replace the
worker process with a stand-in. Nothing loads a model or downloads a file.
"""
import hashlib
import json
import os
import stat
import subprocess
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from phoonnx.config import Alphabet, PhonemeType

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import voice_sweep as vs  # noqa: E402

RATE = 22050
# 41 and 22 letters or digits.
SENTENCES = [{"id": "plain", "text": "The weather is nice today, and I want to go for a walk.", "native": True},
             {"id": "digits", "text": "I have 23 apples and 7 pears.", "native": True}]
ENTRY = {"model_url": "https://example.org/model.onnx", "phoneme_type": "espeak", "lang": "en-US"}


def speechlike(seconds: float) -> np.ndarray:
    """A 180 Hz tone under a 3 Hz envelope: voiced, centred, peak 0.3."""
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.3 * np.sin(2 * np.pi * 180 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def synthesise(monkeypatch, audio_for, sentences=SENTENCES, entry=ENTRY, seed=0, calls=None,
               reference_dir=None) -> dict:
    """Run synthesise_voice on a fake voice whose n-th sentence is `audio_for(n)`."""
    import phoonnx.model_manager

    class FakeVoice:
        config = SimpleNamespace(lang_code="en-US", phoneme_type=PhonemeType.ESPEAK, alphabet=Alphabet.IPA,
                                sample_rate=RATE)
        adapter = object()

        def __init__(self):
            self.calls = 0

        def synthesize(self, text, syn):
            if calls is not None:
                calls.append(syn)
            audio = audio_for(self.calls)
            self.calls += 1
            return iter([SimpleNamespace(audio_float_array=audio, sample_rate=RATE)])

    class FakeInfo:
        def __init__(self, **entry):
            pass

        def load(self):
            return FakeVoice()

    monkeypatch.setattr(phoonnx.model_manager, "TTSModelInfo", FakeInfo)
    record = {"voice": "fake"}
    vs.synthesise_voice(record, entry, sentences,
                        SimpleNamespace(reference_dir=reference_dir, audio_dir=None, seed=seed))
    return record


class TestAudioStatus:
    def test_speech_like_audio_is_ok(self, monkeypatch):
        record = synthesise(monkeypatch, lambda n: speechlike(3))
        assert record["status"] == "ok"

    def test_silence(self, monkeypatch):
        record = synthesise(monkeypatch, lambda n: np.zeros(3 * RATE, np.float32))
        assert record["status"] == "silent"
        assert [s["problems"] for s in record["sentences"]] == [["silent"], ["silent"]]

    def test_nan(self, monkeypatch):
        record = synthesise(monkeypatch, lambda n: np.full(3 * RATE, np.nan, np.float32))
        assert record["status"] == "nonfinite"

    def test_inf(self, monkeypatch):
        record = synthesise(monkeypatch, lambda n: np.full(3 * RATE, np.inf, np.float32))
        assert record["status"] == "nonfinite"

    def test_one_sample(self, monkeypatch):
        record = synthesise(monkeypatch, lambda n: np.array([0.05], np.float32))
        assert record["status"] == "too_short"

    def test_too_short_for_the_text(self, monkeypatch):
        # 10 ms for 41 characters is 0.0002 s per character.
        record = synthesise(monkeypatch, lambda n: speechlike(0.01))
        assert record["status"] == "too_short"

    def test_dc_offset(self, monkeypatch):
        record = synthesise(monkeypatch, lambda n: speechlike(3) + 0.4)
        assert record["status"] == "dc_offset"

    def test_clipped_square_wave(self, monkeypatch):
        square = np.sign(np.sin(2 * np.pi * 200 * np.arange(3 * RATE) / RATE)).astype(np.float32)
        record = synthesise(monkeypatch, lambda n: square)
        assert record["status"] == "clipped"

    def test_white_noise(self, monkeypatch):
        rng = np.random.default_rng(0)
        record = synthesise(monkeypatch, lambda n: rng.uniform(-0.5, 0.5, 3 * RATE).astype(np.float32))
        assert record["status"] == "noise"

    def test_one_silent_sentence_among_speech(self, monkeypatch):
        record = synthesise(monkeypatch, lambda n: speechlike(3) if n == 0 else np.zeros(3 * RATE, np.float32))
        assert record["status"] == "partial"
        assert record["error"] == "digits: silent"

    def test_language_with_no_sentences(self, monkeypatch):
        record = synthesise(monkeypatch, lambda n: speechlike(3), sentences=[])
        assert record["status"] == "no_sentences"
        assert "error" not in record


class TestWerLimit:
    def score(self, tmp_path, monkeypatch, transcript):
        wav = tmp_path / "plain.wav"
        sf.write(wav, speechlike(3), RATE)
        floor = tmp_path / "floor.json"
        floor.write_text(json.dumps({"en": {"verified": True, "model": "fake", "sentences": []}}))
        monkeypatch.setattr(vs, "spoken", lambda text, lang: text)
        monkeypatch.setattr(vs.Recognisers, "transcribe", lambda self, name, lang, audio, rate: transcript)
        done = {"v": {"voice": "v", "lang": "en-US", "status": "ok",
                      "sentences": [{"id": "plain", "text": "the weather is nice today", "native": True,
                                     "wav": str(wav)}]}}
        out = tmp_path / "run.jsonl"
        args = SimpleNamespace(asr_floor=str(floor), threads=1, jobs=1, out=str(out), keep_audio=True,
                               max_wer=0.5, max_cer=0.35)
        code = vs.score_run(args, {"v": ("x.json", {"lang": "en-US"})}, {"v": None}, done)
        return code, json.loads(out.read_text().splitlines()[0])

    def test_wer_over_the_limit_fails_the_voice(self, tmp_path, monkeypatch):
        code, record = self.score(tmp_path, monkeypatch, "banana helicopter purple")
        assert record["wer"] == 1.0
        assert record["status"] == "unintelligible"
        assert code == 1

    def test_wer_under_the_limit_stays_ok(self, tmp_path, monkeypatch):
        code, record = self.score(tmp_path, monkeypatch, "the weather is nice today")
        assert record["wer"] == 0.0
        assert record["status"] == "ok"
        assert code == 0


class TestPooledWer:
    def test_voice_wer_weights_sentences_by_reference_words(self, tmp_path, monkeypatch):
        wav = tmp_path / "plain.wav"
        sf.write(wav, speechlike(3), RATE)
        floor = tmp_path / "floor.json"
        floor.write_text(json.dumps({"en": {"verified": True, "model": "fake", "sentences": []}}))
        monkeypatch.setattr(vs, "spoken", lambda text, lang: text)
        heard = {"one two": "one three", "a b c d e f g h": "a b c d e f g h"}
        sentences = []
        for number, text in enumerate(heard):
            sentences.append({"id": f"s{number}", "text": text, "native": True, "wav": str(wav)})
        texts = iter(heard.values())
        monkeypatch.setattr(vs.Recognisers, "transcribe", lambda self, name, lang, audio, rate: next(texts))
        done = {"v": {"voice": "v", "lang": "en-US", "status": "ok", "sentences": sentences}}
        out = tmp_path / "run.jsonl"
        args = SimpleNamespace(asr_floor=str(floor), threads=1, jobs=1, out=str(out), keep_audio=True,
                               max_wer=0.5, max_cer=0.35)
        vs.score_run(args, {"v": ("x.json", {"lang": "en-US"})}, {"v": None}, done)
        record = json.loads(out.read_text().splitlines()[0])
        assert [s["wer"] for s in record["sentences"]] == [0.5, 0.0]
        assert record["wer"] == 0.1

    def test_pooled_cer_weights_by_reference_characters(self):
        scored = [{"reference": "ab cd", "wer": 0.5, "cer": 0.25},
                  {"reference": "abcdefgh", "wer": 0.0, "cer": 0.0}]
        assert vs.pooled(scored) == (0.5 * 2 / 3, 1 / 12)


class TestFloorPooling:
    def test_floor_wer_is_pooled_over_words(self, tmp_path, monkeypatch):
        import io
        import huggingface_hub
        wav = io.BytesIO()
        sf.write(wav, speechlike(1), RATE, format="WAV")
        rows = [{"audio": {"bytes": wav.getvalue()}, "transcription": text, "raw_transcription": text}
                for text in ("one two", "a b c d e f g h", "spare one", "spare two")]

        class FakeTable:
            def slice(self, start, length):
                return self

            def to_pylist(self):
                return rows

        class FakeFile:
            def __init__(self, path):
                pass

            def read_row_group(self, number):
                return FakeTable()

        fake = SimpleNamespace(ParquetFile=FakeFile)
        monkeypatch.setitem(sys.modules, "pyarrow", SimpleNamespace(parquet=fake))
        monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: "unused.parquet")
        monkeypatch.setattr(vs, "fleurs_codes", lambda: {"en": "en_us"})
        heard = iter(["one three", "a b c d e f g h"])
        monkeypatch.setattr(vs.Recognisers, "transcribe", lambda self, name, lang, audio, rate: next(heard))
        out = tmp_path / "floor.json"
        args = SimpleNamespace(threads=1, lang=["en"], out=str(out), clips=2, reference_dir=None,
                               max_wer=0.30, max_cer=0.20)
        vs.floor(args)
        result = json.loads(out.read_text())["en"]
        # words: 2 + 8 = 10, wrong 1, so 0.1.
        # characters: "onetwo" (6) against "onethree" is 4 edits; "abcdefgh" (8) has 0; 4 / 14.
        assert result["wer"] == 0.1
        assert result["cer"] == pytest.approx(4 / 14)

    def test_pooled_of_no_sentence_is_zero(self):
        assert vs.pooled([]) == (0.0, 0.0)

    def test_voice_with_no_native_sentence_gets_no_wer(self, tmp_path, monkeypatch):
        floor = tmp_path / "floor.json"
        floor.write_text(json.dumps({"en": {"verified": True, "model": "fake", "sentences": []}}))
        done = {"v": {"voice": "v", "lang": "en-US", "status": "ok",
                      "sentences": [{"id": "digits", "text": "123", "native": False, "wav": "x.wav"}]}}
        out = tmp_path / "run.jsonl"
        args = SimpleNamespace(asr_floor=str(floor), threads=1, jobs=1, out=str(out), keep_audio=True,
                               max_wer=0.5, max_cer=0.35)
        vs.score_run(args, {"v": ("x.json", {"lang": "en-US"})}, {"v": None}, done)
        record = json.loads(out.read_text().splitlines()[0])
        assert "wer" not in record and "cer" not in record
        assert record["status"] == "ok"


class TestEngineSeed:
    def test_seed_reaches_the_synthesis_call(self, monkeypatch):
        calls = []
        record = synthesise(monkeypatch, lambda n: speechlike(3), seed=5, calls=calls)
        assert [dict(syn.extra) for syn in calls] == [{"seed": 5}, {"seed": 5}]
        assert "seeded" not in record

    def test_seed_zero_reaches_the_synthesis_call(self, monkeypatch):
        calls = []
        synthesise(monkeypatch, lambda n: speechlike(3), seed=0, calls=calls)
        assert [dict(syn.extra) for syn in calls] == [{"seed": 0}, {"seed": 0}]

    def test_seed_reaches_the_call_of_a_voice_that_needs_a_reference(self, monkeypatch, tmp_path):
        sf.write(tmp_path / "default.wav", speechlike(1), RATE)
        calls = []
        record = synthesise(monkeypatch, lambda n: speechlike(3), entry={**ENTRY, "requires_reference": True},
                            seed=5, calls=calls, reference_dir=str(tmp_path))
        assert record["status"] == "ok"
        assert [dict(syn.extra) for syn in calls] == [{"seed": 5}, {"seed": 5}]
        assert all(syn.reference is not None for syn in calls)


class TestRunPassesTheSeed:
    def worker_command(self, tmp_path, run_files, *seed_option):
        """The arguments that `run` hands to its worker: the worker is a script that writes them out."""
        fake = tmp_path / "fake_python"
        fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > ' + str(tmp_path / "argv.txt") + '\nexit 1\n')
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        run_files["voices"].write_text(voices_with_own_repo(1)[0] + "\n")
        sweep(tmp_path, "--sentences", run_files["sentences"], "--voices", str(run_files["voices"]),
              "--out", run_files["out"], "--nice", "0", "--timeout", "30", *seed_option,
              executable=fake, timeout=60)
        return (tmp_path / "argv.txt").read_text().splitlines()

    def test_run_passes_a_given_seed_to_the_worker(self, tmp_path, run_files):
        argv = self.worker_command(tmp_path, run_files, "--seed", "7")
        assert argv[argv.index("--seed") + 1] == "7"

    def test_run_passes_seed_zero_to_the_worker(self, tmp_path, run_files):
        argv = self.worker_command(tmp_path, run_files, "--seed", "0")
        assert argv[argv.index("--seed") + 1] == "0"


class TestSeed:
    def worker(self, monkeypatch, capsys, seed):
        import io
        import onnxruntime
        events = []
        monkeypatch.setattr(onnxruntime, "set_seed", lambda value: events.append(("set_seed", value)))
        monkeypatch.setattr(vs, "cap_threads", lambda threads: None)
        monkeypatch.setattr(vs, "read_index", lambda: {"v": ("x.json", {"lang": "en-US", "engine": "vits"})})
        monkeypatch.setattr(vs, "read_sentences", lambda path, ids: {})
        monkeypatch.setattr(vs, "synthesise_voice", lambda record, entry, rows, args: events.append(("load", 0)))
        monkeypatch.setattr(sys, "stdin", io.StringIO("v\n"))
        args = SimpleNamespace(threads=1, sentences="s.tsv", sentence_ids=["plain"], asr_floor=None,
                               timeout=5, seed=seed)
        vs.worker(args)
        results = [json.loads(l) for l in capsys.readouterr().out.splitlines() if '"result"' in l]
        return events, results[0]["record"]

    def test_worker_seeds_onnxruntime_before_a_voice_loads(self, monkeypatch, capsys):
        events, _ = self.worker(monkeypatch, capsys, 5)
        assert events == [("set_seed", 5), ("load", 0)]

    def test_record_holds_the_seed(self, monkeypatch, capsys):
        assert self.worker(monkeypatch, capsys, 5)[1]["seed"] == 5

    def test_default_seed_is_zero(self, monkeypatch):
        seen = []
        monkeypatch.setattr(sys, "argv", ["voice_sweep.py", "run", "--sentences", "s.tsv", "--out", "o.jsonl"])
        monkeypatch.setattr(vs, "run", lambda args: seen.append(args.seed) or 0)
        vs.main()
        assert seen == [0]


class TestDiff:
    def diff(self, tmp_path, capsys, a, b):
        for name, rows in (("a", a), ("b", b)):
            (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        code = vs.diff(SimpleNamespace(a=str(tmp_path / "a.jsonl"), b=str(tmp_path / "b.jsonl"), wer_margin=0.15))
        return code, capsys.readouterr().out

    def test_ok_to_partial_is_a_regression(self, tmp_path, capsys):
        code, out = self.diff(tmp_path, capsys, [{"voice": "v", "status": "ok"}],
                              [{"voice": "v", "status": "partial", "error": "digits: silent"}])
        assert code == 1
        assert "regressions: 1" in out

    def test_voice_missing_from_b_is_a_regression(self, tmp_path, capsys):
        code, out = self.diff(tmp_path, capsys, [{"voice": "v", "status": "ok"}, {"voice": "w", "status": "ok"}],
                              [{"voice": "v", "status": "ok"}])
        assert code == 1
        assert "regressions: 1" in out

    def test_wer_missing_from_b_is_a_regression(self, tmp_path, capsys):
        code, out = self.diff(tmp_path, capsys, [{"voice": "v", "status": "ok", "wer": 0.05, "asr": {"lang": "en"}}],
                              [{"voice": "v", "status": "ok", "asr": {"lang": "en"}}])
        assert code == 1
        assert "regressions: 1" in out

    def test_no_sentences_in_b_is_not_a_regression(self, tmp_path, capsys):
        code, out = self.diff(tmp_path, capsys, [{"voice": "v", "status": "ok"}],
                              [{"voice": "v", "status": "no_sentences"}])
        assert code == 0
        assert "regressions: 0" in out


# ---------------------------------------------------------------- run

def voices_with_own_repo(count: int) -> list[str]:
    """Index voices that each download from one exports-org repo that no other of them uses."""
    chosen, seen = [], set()
    for voice_id, (_, entry) in sorted(vs.read_index().items()):
        repos = vs.repos(entry)
        if len(repos) == 1 and next(iter(repos)).startswith("OpenVoiceOS-Model-Exports/") and not repos & seen:
            chosen.append(voice_id)
            seen |= repos
        if len(chosen) == count:
            return chosen
    raise AssertionError("the index has too few voices with a repo of their own")


def make_repo(cache: Path, repo: str, commit: str | None = None) -> Path:
    """A cached repo in the layout huggingface_hub writes: blob, ref and snapshot link."""
    folder = cache / f"models--{repo.replace('/', '--')}"
    commit, blob = commit or hashlib.sha1(repo.encode()).hexdigest(), "1" * 64
    (folder / "blobs").mkdir(parents=True)
    (folder / "blobs" / blob).write_bytes(b"onnx")
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text(commit)
    (folder / "snapshots" / commit).mkdir(parents=True)
    (folder / "snapshots" / commit / "model.onnx").symlink_to(f"../../blobs/{blob}")
    return folder


# Hindi U+0939 U+093F U+0928 U+094D U+0926 U+0940: the virama U+094D is a nonspacing mark.
@pytest.mark.parametrize("lang", ["hi", "hi-IN"])
def test_normalise_keeps_the_hindi_virama(lang):
    assert vs.normalise("हिन्दी", lang) == "हिन्दी"


def test_normalise_keeps_the_bengali_virama():
    # U+09CD is the Bengali virama.
    assert vs.normalise("বাংলা ভাষা আন্দোলন", "bn-IN") == unicodedata.normalize("NFC", "বাংলা ভাষা আন্দোলন").lower()
    assert vs.normalise("বাংলা ভাষা আন্দোলন", "bn") == "বাংলা ভাষা আন্দোলন"


def test_normalise_composes_accents_to_nfc():
    assert vs.normalise("café", "fr") == "café"
    assert vs.normalise("cafe\u0301", "fr") == "caf\u00e9"


@pytest.mark.parametrize("tag", ["ar", "ar-EG", "AR", "ar_EG", "arb", "ary-MA"])
def test_normalise_removes_arabic_harakat(tag):
    # U+0645 U+064E U+062F U+0652 U+0631 U+064E U+0633 U+064E U+0629: the four marks are
    # U+064E fatha (3 times) and U+0652 sukun; the final U+0629 teh marbuta folds to U+0647.
    assert vs.normalise("مَدْرَسَة", tag) == "\u0645\u062f\u0631\u0633\u0647"


def test_normalise_removes_persian_marks_and_keeps_teh_marbuta():
    # U+0645 U+064E U+062F U+0631 U+0650 U+0633 U+0647 space U+06A9 U+0650 U+062A U+0627 U+0628:
    # fatha U+064E and kasra U+0650 go; U+0629 is not folded outside Arabic.
    assert vs.normalise("\u0645\u064e\u062f\u0631\u0650\u0633\u0647 \u06a9\u0650\u062a\u0627\u0628", "fa") == \
        "\u0645\u062f\u0631\u0633\u0647 \u06a9\u062a\u0627\u0628"
    # U+0645 U+062F U+0631 U+0633 U+0629
    assert vs.normalise("\u0645\u062f\u0631\u0633\u0629", "fa") == "\u0645\u062f\u0631\u0633\u0629"
    assert vs.normalise("\u0645\u062f\u0631\u0633\u0629", "ar") == "\u0645\u062f\u0631\u0633\u0647"


def test_normalise_removes_the_persian_tanwin():
    # U+062A U+0642 U+0631 U+06CC U+0628 U+0627 U+064B: the fathatan U+064B goes.
    assert vs.normalise("\u062a\u0642\u0631\u06cc\u0628\u0627\u064b", "fa") == "\u062a\u0642\u0631\u06cc\u0628\u0627"


def test_normalise_removes_urdu_marks():
    # U+0627 U+064F U+0631 U+062F U+064F U+0648 space U+0632 U+064E U+0628 U+0627 U+0646:
    # damma U+064F and fatha U+064E go.
    assert vs.normalise("\u0627\u064f\u0631\u062f\u064f\u0648 \u0632\u064e\u0628\u0627\u0646", "ur") == \
        "\u0627\u0631\u062f\u0648 \u0632\u0628\u0627\u0646"


@pytest.mark.parametrize("mark", [
    "\u0898",
    pytest.param("\U00010efd", marks=pytest.mark.skipif(
        unicodedata.category("\U00010efd") != "Mn", reason="U+10EFD needs the Unicode 15 data of Python 3.12")),
])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="phoonnx#1469")
def test_normalise_removes_marks_of_arabic_extended_b_and_c(mark):
    # U+0628 U+0627 U+0628 with the mark on the first letter.
    assert vs.normalise("\u0628" + mark + "\u0627\u0628", "fa") == "\u0628\u0627\u0628"


def test_normalise_removes_marks_of_arabic_extended_a():
    # U+08F0 is the open fathatan.
    assert vs.normalise("\u0628\u08f0\u0627\u0628", "fa") == "\u0628\u0627\u0628"


def test_normalise_keeps_the_cyrillic_stress_mark():
    # U+0437 U+0430 U+043C U+043E U+0301 U+043A: the acute U+0301 stays, so a transcript
    # without the mark differs from a reference with it.
    assert vs.normalise("замо\u0301к", "ru") == "замо\u0301к"
    assert vs.normalise("замок", "ru") != vs.normalise("замо\u0301к", "ru")


def test_evict_removes_the_named_repos_when_commits_match(tmp_path):
    # A moved repo has the same commit hashes under its new and its old id.
    commit = "0" * 40
    moved, other, old = (make_repo(tmp_path, repo, commit)
                         for repo in ("Phoonnx/x", "Phoonnx/y", "OpenVoiceOS/x"))
    vs.evict({"Phoonnx/x", "Phoonnx/y"}, str(tmp_path))
    assert not moved.exists()
    assert not other.exists()
    assert old.is_dir()


def share_blob(folder: Path, cache: Path, xet_hash: str) -> Path:
    """Move a repo's blob into the cache-wide store, as huggingface_hub does after a Xet download."""
    from huggingface_hub.utils import _shared_blobs
    blob = next((folder / "blobs").iterdir())
    assert _shared_blobs.publish_blob_to_shared_store(
        blob_path=str(blob), xet_hash=xet_hash, cache_dir=cache, expected_size=blob.stat().st_size)
    return _shared_blobs.shared_blob_path(cache, xet_hash)


def test_evict_frees_the_shared_blob_store(tmp_path):
    xet_hash = "a" * 64
    stored = share_blob(make_repo(tmp_path, "Phoonnx/x"), tmp_path, xet_hash)
    assert stored.is_file()
    vs.evict({"Phoonnx/x"}, str(tmp_path))
    assert not stored.exists()


def test_evict_keeps_a_shared_blob_the_other_id_still_uses(tmp_path):
    commit, xet_hash = "0" * 40, "b" * 64
    moved, old = (make_repo(tmp_path, repo, commit) for repo in ("Phoonnx/x", "OpenVoiceOS/x"))
    stored = share_blob(moved, tmp_path, xet_hash)
    share_blob(old, tmp_path, xet_hash)
    vs.evict({"Phoonnx/x"}, str(tmp_path))
    assert not moved.exists()
    assert (old / "snapshots" / commit / "model.onnx").read_bytes() == b"onnx"
    vs.evict({"OpenVoiceOS/x"}, str(tmp_path))
    assert not stored.exists()


# Stands in for `voice_sweep.py worker`: it "downloads" each voice's repo into the cache
# and reports the voice as ok.
FAKE_WORKER = """#!{python}
import json, sys
from pathlib import Path
sys.path.insert(0, {tests!r})
from huggingface_hub.constants import HF_HUB_CACHE
from test_voice_sweep import make_repo, vs
cache = Path(HF_HUB_CACHE)
index = vs.read_index()
for line in sys.stdin:
    voice = line.strip()
    print(json.dumps({{"event": "start", "voice": voice}}), flush=True)
    for repo in vs.repos(index[voice][1]):
        if not (cache / f"models--{{repo.replace('/', '--')}}").exists():
            make_repo(cache, repo)
    print(json.dumps({{"event": "result", "record": {{"voice": voice, "lang": index[voice][1]["lang"],
                                                     "status": "ok", "sentences": []}}}}), flush=True)
"""


def sweep(tmp_path, *argv, executable=None, timeout=120):
    """`voice_sweep.py run ...` in a child process, offline, with its own Hugging Face cache."""
    code = (f"import sys\nsys.path.insert(0, {str(SCRIPTS)!r})\nimport voice_sweep\n"
            + (f"sys.executable = {str(executable)!r}\n" if executable else "")
            + f"sys.argv = ['voice_sweep.py', 'run', *{list(argv)!r}]\nsys.exit(voice_sweep.main())\n")
    env = {**os.environ, "HF_HUB_CACHE": str(tmp_path / "hub"), "HF_HUB_OFFLINE": "1"}
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout,
                          env=env, cwd=tmp_path)


@pytest.fixture
def run_files(tmp_path):
    (tmp_path / "hub").mkdir()
    sentences = tmp_path / "sentences.tsv"
    sentences.write_text("lang\tid\tcategory\ttext\tsource\n"
                         "en-US\tplain\tplain\tThe weather is nice today.\ttest\n", encoding="utf-8")
    return {"sentences": str(sentences), "out": str(tmp_path / "run.jsonl"), "voices": tmp_path / "voices.txt"}


class TestRun:
    def test_unknown_voice_id_is_an_error(self, tmp_path, run_files):
        known = voices_with_own_repo(1)[0]
        run_files["voices"].write_text(f"{known}\nOpenVoiceOS/pipertts_en-US_mira\n")
        result = sweep(tmp_path, "--sentences", run_files["sentences"], "--voices", str(run_files["voices"]),
                       "--out", run_files["out"], "--nice", "0")
        assert result.returncode != 0
        assert "not in the index: OpenVoiceOS/pipertts_en-US_mira" in result.stderr
        assert not Path(run_files["out"] + ".worker.log").exists()

    def test_missing_sentence_file_stops_before_any_worker(self, tmp_path, run_files):
        run_files["voices"].write_text(voices_with_own_repo(1)[0] + "\n")
        missing = str(tmp_path / "missing.tsv")
        result = sweep(tmp_path, "--sentences", missing, "--voices", str(run_files["voices"]),
                       "--out", run_files["out"], "--nice", "0", timeout=60)
        assert result.returncode != 0
        assert missing in result.stderr
        assert not Path(run_files["out"] + ".worker.log").exists()

    def test_worker_that_dies_before_its_first_voice_ends_the_run(self, tmp_path, run_files):
        voices = voices_with_own_repo(2)
        run_files["voices"].write_text("\n".join(voices) + "\n")
        result = sweep(tmp_path, "--sentences", run_files["sentences"], "--voices", str(run_files["voices"]),
                       "--out", run_files["out"], "--nice", "0", "--timeout", "30",
                       executable="/bin/false", timeout=60)
        records = {r["voice"]: r for r in map(json.loads, Path(run_files["out"]).read_text().splitlines())}
        assert {v: r["status"] for v, r in records.items()} == {v: "crash" for v in voices}
        assert all("before it started" in r["error"] for r in records.values())
        assert result.returncode == 1

    def test_evict_keeps_repos_cached_before_the_run(self, tmp_path, run_files):
        hub = tmp_path / "hub"
        cached, downloaded = voices_with_own_repo(2)
        index = vs.read_index()
        repo_of = {v: next(iter(vs.repos(index[v][1]))) for v in (cached, downloaded)}
        kept = make_repo(hub, repo_of[cached])
        other_tool = make_repo(hub, "an-org/not-a-voice")
        worker = tmp_path / "fake_worker.py"
        worker.write_text(FAKE_WORKER.format(python=sys.executable, tests=str(Path(__file__).parent)))
        worker.chmod(worker.stat().st_mode | stat.S_IEXEC)
        run_files["voices"].write_text(f"{cached}\n{downloaded}\n")
        result = sweep(tmp_path, "--sentences", run_files["sentences"], "--voices", str(run_files["voices"]),
                       "--out", run_files["out"], "--nice", "0", "--evict", executable=worker)
        assert result.returncode == 0, result.stdout + result.stderr
        assert kept.is_dir()
        assert other_tool.is_dir()
        assert not (hub / f"models--{repo_of[downloaded].replace('/', '--')}").exists()
