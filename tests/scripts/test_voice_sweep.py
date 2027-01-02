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

SCRIPTS = Path(__file__).resolve().parent.parent.parent / "scripts"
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
               reference_dir=None, max_seconds_per_char=1.0, frontend=None) -> dict:
    """Run synthesise_voice on a fake voice whose n-th sentence is `audio_for(n)`."""
    import phoonnx.model_manager

    class FakeVoice:
        config = SimpleNamespace(lang_code="en-US", phoneme_type=PhonemeType.ESPEAK, alphabet=Alphabet.IPA,
                                sample_rate=RATE)
        adapter = object()

        def __init__(self):
            self.calls = 0
            self.frontend = frontend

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
                        SimpleNamespace(reference_dir=reference_dir, audio_dir=None, seed=seed, path="index",
                                        max_seconds_per_char=max_seconds_per_char))
    return record


class TestLoadPaths:
    """open_voice: the manual and plugin load paths, with fakes for phoonnx."""

    class Info:
        aux_model_urls = {"unicode_indexer_path": "https://example.org/unicode_indexer.json"}
        config_url = vocab_url = tokenizer_config_url = None

        def __init__(self, **entry):
            pass

        def download_model(self):
            return "model.onnx"

        def hub_path(self, url):
            return None

        def engine_params(self):
            return {"unicode_indexer_path": "/cache/unicode_indexer.json"}

    def manual(self, monkeypatch, lang_codes):
        """open_voice on the manual path, where the n-th load gives a config with lang_codes[n]."""
        import phoonnx.model_manager
        from phoonnx.voice import TTSVoice
        calls = []

        def load(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(config=SimpleNamespace(lang_code=kwargs["lang_code"] or lang_codes[0]))

        monkeypatch.setattr(phoonnx.model_manager, "TTSModelInfo", self.Info)
        monkeypatch.setattr(TTSVoice, "load", load)
        record = {"voice": "supertonic/F1/da"}
        voice, _ = vs.open_voice(record, {"lang": "da"}, "manual")
        return record, voice, calls

    def test_manual_path_gives_the_aux_graphs_of_the_index_entry(self, monkeypatch):
        _, _, calls = self.manual(monkeypatch, ["da"])
        assert [c["engine_params"] for c in calls] == [{"unicode_indexer_path": "/cache/unicode_indexer.json"}]
        assert calls[0]["lang_code"] is None

    def test_manual_path_gives_the_index_language_to_an_und_config(self, monkeypatch):
        record, voice, calls = self.manual(monkeypatch, ["und"])
        assert [c["lang_code"] for c in calls] == [None, "da"]
        assert voice.config.lang_code == "da"
        assert record["lang_code_given"] == "da"

    def test_manual_path_keeps_the_language_of_the_config(self, monkeypatch):
        record, voice, calls = self.manual(monkeypatch, ["da-DK"])
        assert len(calls) == 1
        assert voice.config.lang_code == "da-DK"
        assert "lang_code_given" not in record

    def plugin(self, monkeypatch, record, default="v/default"):
        import phoonnx.opm
        from phoonnx.config import SynthesisConfig
        calls = []
        model = SimpleNamespace(config=None, synthesize=lambda text, syn_config: calls.append(("extra", syn_config.extra)))

        class Plugin:
            def __init__(self, config):
                calls.append(("init", config))

            def get_default_voice(self, lang):
                return SimpleNamespace(voice_id=default)

            def get_model(self, voice_id):
                calls.append(("model", voice_id))
                return model

            def get_tts(self, text, wav, lang=None, voice=None, **kwargs):
                calls.append(("tts", lang, voice, kwargs["speaker_reference"]))
                model.synthesize(text, SynthesisConfig(extra={"x": 1}))
                sf.write(wav, speechlike(1), RATE)

        monkeypatch.setattr(phoonnx.opm, "PhoonnxTTSPlugin", Plugin)
        _, speak = vs.open_voice(record, {"lang": "da"}, "plugin", seed=7)
        audio, rate = speak("hej", SynthesisConfig())
        return calls, audio, rate

    def test_the_seed_keeps_the_config_of_the_caller(self, monkeypatch):
        import phoonnx.opm
        from phoonnx.config import SynthesisConfig
        seen = []
        model = SimpleNamespace(synthesize=lambda text, syn_config: seen.append(syn_config))

        class Plugin:
            def __init__(self, config):
                pass

            def get_model(self, voice_id):
                return model

        monkeypatch.setattr(phoonnx.opm, "PhoonnxTTSPlugin", Plugin)
        voice, _ = vs.open_voice({"voice": "v"}, {"lang": "da"}, "plugin", seed=3)
        voice.synthesize("x", SynthesisConfig(speaker=4, extra={"lang": "da"}))
        voice.synthesize("x", SynthesisConfig(extra={"seed": 5}))
        assert (seen[0].speaker, seen[0].extra) == (4, {"seed": 3, "lang": "da"})
        assert seen[1].extra == {"seed": 5}

    def test_plugin_path_names_the_voice(self, monkeypatch):
        record = {"voice": "v/one"}
        calls, audio, rate = self.plugin(monkeypatch, record)
        assert calls == [("init", {"lang": "da"}), ("model", "v/one"), ("tts", "da", "v/one", None),
                         ("extra", {"seed": 7, "x": 1})]
        assert record["plugin_voice"] == "v/one"
        assert rate == RATE and len(audio) == RATE

    def test_plugin_path_of_a_requested_language_lets_the_plugin_choose(self, monkeypatch):
        record = {"voice": "v/default", "requested_lang": "da-DK"}
        calls, _, _ = self.plugin(monkeypatch, record)
        assert calls[:3] == [("init", {"lang": "da-DK"}), ("model", "v/default"), ("tts", "da-DK", None, None)]
        assert record["plugin_voice"] == "v/default"

    def test_plugin_that_chooses_another_voice_fails_the_load(self, monkeypatch):
        record = {"voice": "v/one", "requested_lang": "da-DK"}
        with pytest.raises(ValueError, match="the plugin chose v/default for da-DK"):
            self.plugin(monkeypatch, record)
        assert record["plugin_voice"] == "v/default"

    def test_the_record_names_its_path_and_each_sentence_hash(self, monkeypatch):
        record = synthesise(monkeypatch, lambda n: speechlike(3))
        assert record["path"] == "index"
        digest = hashlib.sha256(speechlike(3).tobytes()).hexdigest()
        assert [s["sha256"] for s in record["sentences"]] == [digest, digest]


def test_a_requested_language_gives_its_sentences_to_the_voice(monkeypatch, tmp_path, capsys):
    """The worker reads `voice<TAB>lang` lines; the voice speaks the sentences of that language."""
    import io
    sentences = tmp_path / "s.tsv"
    sentences.write_text("lang\tid\ttext\tsource\nda-DK\tw01\tToget kører klokken otte.\tfleurs\n"
                         "da\tw01\tEn anden sætning.\tfleurs\n", encoding="utf-8")
    spoken = []
    monkeypatch.setattr(vs, "read_index", lambda: {"v/da": ("x.json", {"lang": "da"})})
    monkeypatch.setattr(vs, "cap_threads", lambda threads: None)
    monkeypatch.setattr(vs, "synthesise_voice", lambda record, entry, rows, args: spoken.append(
        (record.get("requested_lang"), [r["text"] for r in rows])))
    monkeypatch.setattr(sys, "stdin", io.StringIO("v/da\tda-DK\nv/da\t\n"))
    args = SimpleNamespace(seed=0, threads=1, sentences=str(sentences), sentence_ids=["w01"], asr_floor=None,
                           timeout=60)
    assert vs.worker(args) == 0
    assert spoken == [("da-DK", ["Toget kører klokken otte."]), (None, ["En anden sætning."])]


def test_default_voices_give_one_voice_per_language():
    chosen = vs.default_voices(["da-DK", "pt-PT"])
    assert chosen["supertonic/F1/da"] == "da-DK"
    assert sorted(chosen.values()) == ["da-DK", "pt-PT"]


def test_two_languages_with_one_default_voice_raise():
    with pytest.raises(ValueError, match="da-DK and da get the same default voice supertonic/F1/da"):
        vs.default_voices(["da-DK", "da"])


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

    def test_too_long_for_the_text(self, monkeypatch):
        # 50 s for 41 and for 22 characters is 1.22 and 2.27 s per character.
        record = synthesise(monkeypatch, lambda n: speechlike(50))
        assert record["status"] == "too_long"
        assert [s["problems"] for s in record["sentences"]] == [["too_long"], ["too_long"]]

    def test_too_long_limit_is_per_character(self, monkeypatch):
        # 42 s for 41 characters is over 1.0 s per character; 40 s is under it.
        record = synthesise(monkeypatch, lambda n: speechlike(42), sentences=SENTENCES[:1])
        assert record["status"] == "too_long"
        record = synthesise(monkeypatch, lambda n: speechlike(40), sentences=SENTENCES[:1])
        assert record["status"] == "ok"

    def test_too_long_limit_is_an_option(self, monkeypatch):
        # 3 s for 22 characters is 0.136 s per character: ok at 1.0, too long at 0.1.
        record = synthesise(monkeypatch, lambda n: speechlike(3), sentences=SENTENCES[1:])
        assert record["status"] == "ok"
        record = synthesise(monkeypatch, lambda n: speechlike(3), sentences=SENTENCES[1:], max_seconds_per_char=0.1)
        assert record["status"] == "too_long"
        assert record["sentences"][0]["problems"] == ["too_long"]

    def test_text_without_letters_is_not_too_long(self):
        assert vs.measure(speechlike(3), RATE, "?!")["problems"] == []

    def test_one_looping_sentence_among_speech_is_partial(self, monkeypatch):
        record = synthesise(monkeypatch, lambda n: speechlike(3) if n == 0 else speechlike(30))
        assert record["status"] == "partial"
        assert record["error"] == "digits: too_long"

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
        args = SimpleNamespace(asr_floor=[str(floor)], threads=1, jobs=1, out=str(out), keep_audio=True,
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
        args = SimpleNamespace(asr_floor=[str(floor)], threads=1, jobs=1, out=str(out), keep_audio=True,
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

        def transcribe(self, name, lang, audio, rate):
            self.loaded[name] = {"repo": "an-org/asr", "commit": "b" * 40, "precision": "full"}
            return next(heard)

        monkeypatch.setattr(vs.Recognisers, "transcribe", transcribe)
        monkeypatch.setattr(vs, "package_versions", lambda: {"onnx-asr": "0.13.0"})
        out = tmp_path / "floor.json"
        args = SimpleNamespace(threads=1, lang=["en"], out=str(out), clips=2, reference_dir=None,
                               max_wer=0.30, max_cer=0.20)
        vs.floor(args)
        result = json.loads(out.read_text())["en"]
        # words: 2 + 8 = 10, wrong 1, so 0.1.
        # characters: "onetwo" (6) against "onethree" is 4 edits; "abcdefgh" (8) has 0; 4 / 14.
        assert result["wer"] == 0.1
        assert result["cer"] == pytest.approx(4 / 14)
        assert (result["model"], result["repo"], result["commit"], result["precision"]) == \
            (vs.ASR_CANDIDATES.get("en", [vs.WHISPER])[0], "an-org/asr", "b" * 40, "full")
        assert {k: result["tried"][0][k] for k in ("repo", "commit", "precision")} == \
            {"repo": "an-org/asr", "commit": "b" * 40, "precision": "full"}
        assert result["versions"] == {"onnx-asr": "0.13.0"}

    def test_pooled_of_no_sentence_is_zero(self):
        assert vs.pooled([]) == (0.0, 0.0)

    def test_voice_with_no_native_sentence_gets_no_wer(self, tmp_path, monkeypatch):
        floor = tmp_path / "floor.json"
        floor.write_text(json.dumps({"en": {"verified": True, "model": "fake", "sentences": []}}))
        done = {"v": {"voice": "v", "lang": "en-US", "status": "ok",
                      "sentences": [{"id": "digits", "text": "123", "native": False, "wav": "x.wav"}]}}
        out = tmp_path / "run.jsonl"
        args = SimpleNamespace(asr_floor=[str(floor)], threads=1, jobs=1, out=str(out), keep_audio=True,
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

    def test_run_passes_the_too_long_limit_to_the_worker(self, tmp_path, run_files):
        argv = self.worker_command(tmp_path, run_files, "--max-seconds-per-char", "0.7")
        assert argv[argv.index("--max-seconds-per-char") + 1] == "0.7"

    def test_default_too_long_limit_is_one_second(self, tmp_path, run_files):
        argv = self.worker_command(tmp_path, run_files)
        assert argv[argv.index("--max-seconds-per-char") + 1] == "1.0"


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


class TestDiffVersions:
    def diff(self, tmp_path, capsys, a, b):
        for name, rows in (("a", a), ("b", b)):
            (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        code = vs.diff(SimpleNamespace(a=str(tmp_path / "a.jsonl"), b=str(tmp_path / "b.jsonl"), wer_margin=0.15))
        return code, capsys.readouterr().out.splitlines()

    def test_versions_that_differ_come_before_the_voices(self, tmp_path, capsys):
        same = {"onnxruntime": "1.22.0"}
        code, out = self.diff(tmp_path, capsys,
                              [{"voice": "v", "status": "ok", "versions": {"phoonnx": "14.0.0a1", **same}}],
                              [{"voice": "v", "status": "partial", "error": "digits: silent",
                                "versions": {"phoonnx": "14.0.1a1", **same}}])
        assert out[0] == "version  phoonnx: 14.0.0a1 -> 14.0.1a1"
        assert out[1].startswith("REGRESSION status v:")
        assert code == 1

    def test_same_versions(self, tmp_path, capsys):
        rows = [{"voice": "v", "status": "ok", "versions": {"phoonnx": "14.0.1a1", "scriptconv": None}}]
        code, out = self.diff(tmp_path, capsys, rows, rows)
        assert out[0] == "versions: the same"
        assert code == 0

    def test_file_without_versions_against_one_with_them(self, tmp_path, capsys):
        code, out = self.diff(tmp_path, capsys, [{"voice": "v", "status": "ok"}],
                              [{"voice": "v", "status": "ok", "versions": {"phoonnx": "14.0.1a1", "scriptconv": None}}])
        assert out[:2] == ["version  phoonnx: not recorded -> 14.0.1a1",
                           "version  scriptconv: not recorded -> None"]
        assert code == 0

    def test_resumed_run_with_two_versions(self, tmp_path, capsys):
        _, out = self.diff(tmp_path, capsys,
                              [{"voice": "v", "status": "ok", "versions": {"phoonnx": "1"}}],
                              [{"voice": "v", "status": "ok", "versions": {"phoonnx": "1"}},
                               {"voice": "w", "status": "ok", "versions": {"phoonnx": "2"}}])
        assert out[0] == "version  phoonnx: 1 -> 1, 2"


class TestVersions:
    def test_the_five_packages(self, monkeypatch):
        installed = {"phoonnx": "14.0.1a1", "onnx-asr": "0.13.0", "onnxruntime": "1.22.0", "text2spoken": "0.0.2a317"}

        def fake_version(name):
            if name not in installed:
                raise vs.PackageNotFoundError(name)
            return installed[name]

        monkeypatch.setattr(vs, "version", fake_version)
        assert vs.package_versions() == {**installed, "scriptconv": None}

    def test_worker_record_holds_the_versions(self, monkeypatch, capsys):
        monkeypatch.setattr(vs, "package_versions", lambda: {"phoonnx": "14.0.1a1"})
        _, record = TestSeed().worker(monkeypatch, capsys, 0)
        assert record["versions"] == {"phoonnx": "14.0.1a1"}


# The snapshot folder of a cached Hugging Face repo, as snapshot_download returns it.
def snapshot(repo: str, commit: str) -> str:
    return f"/cache/hub/models--{repo.replace('/', '--')}/snapshots/{commit}"


class FakeFileNotFound(Exception):
    pass


def fake_onnx_asr(monkeypatch, int8: bool, commit: str = "c" * 40):
    """onnx_asr whose load_model gets its files through huggingface_hub.snapshot_download."""
    import huggingface_hub
    loads = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda repo, **kwargs: snapshot("istupakov/parakeet-onnx", commit))

    def load_model(name, path=None, quantization=None, sess_options=None):
        from huggingface_hub import snapshot_download
        loads.append(quantization)
        snapshot_download("istupakov/parakeet-onnx")
        if quantization == "int8" and not int8:
            raise FakeFileNotFound("encoder-model.int8.onnx")
        return SimpleNamespace(name=name)

    utils = SimpleNamespace(ModelFileNotFoundError=FakeFileNotFound)
    monkeypatch.setitem(sys.modules, "onnx_asr", SimpleNamespace(load_model=load_model, utils=utils))
    monkeypatch.setitem(sys.modules, "onnx_asr.utils", utils)
    return loads


class TestAsrProvenance:
    def test_int8_graphs(self, monkeypatch):
        loads = fake_onnx_asr(monkeypatch, int8=True)
        asr = vs.Recognisers(1)
        asr.get("nemo-parakeet-tdt-0.6b-v3")
        assert loads == ["int8"]
        assert asr.provenance("nemo-parakeet-tdt-0.6b-v3") == {
            "model": "nemo-parakeet-tdt-0.6b-v3", "repo": "istupakov/parakeet-onnx", "commit": "c" * 40,
            "precision": "int8"}

    def test_fall_back_to_full_precision_is_recorded(self, monkeypatch):
        loads = fake_onnx_asr(monkeypatch, int8=False)
        asr = vs.Recognisers(1)
        asr.get("an-org/fp32-only")
        assert loads == ["int8", None]
        assert asr.provenance("an-org/fp32-only")["precision"] == "full"
        assert asr.provenance("an-org/fp32-only")["commit"] == "c" * 40

    def test_commit_is_the_one_of_the_loaded_files(self, monkeypatch):
        # The cache says that main is at another commit: the record names the snapshot that loaded.
        fake_onnx_asr(monkeypatch, int8=True, commit="a" * 40)
        asr = vs.Recognisers(1)
        asr.get("nemo-parakeet-tdt-0.6b-v3")
        assert asr.provenance("nemo-parakeet-tdt-0.6b-v3")["commit"] == "a" * 40

    def test_snapshot_download_is_restored(self, monkeypatch):
        import huggingface_hub
        fake_onnx_asr(monkeypatch, int8=True)
        before = huggingface_hub.snapshot_download
        vs.Recognisers(1).get("nemo-parakeet-tdt-0.6b-v3")
        assert huggingface_hub.snapshot_download is before

    def test_model_not_loaded_has_only_its_id(self):
        assert vs.Recognisers(1).provenance("x") == {"model": "x"}

    def test_snapshot_of_a_path_outside_the_cache(self):
        assert vs.snapshot_of("/models/parakeet") == {}


def loading_transcribe(transcript: str):
    """A Recognisers.transcribe stand-in that records a load as `get` does."""
    def transcribe(self, name, lang, audio, rate):
        self.loaded[name] = {"repo": "an-org/asr", "commit": "b" * 40, "precision": "int8"}
        return transcript
    return transcribe


class TestRecordAsrProvenance:
    def test_record_names_the_asr_commit_and_precision(self, tmp_path, monkeypatch):
        wav = tmp_path / "plain.wav"
        sf.write(wav, speechlike(3), RATE)
        floor = tmp_path / "floor.json"
        floor.write_text(json.dumps({"en": {"verified": True, "model": "fake", "sentences": []}}))
        monkeypatch.setattr(vs, "spoken", lambda text, lang: text)
        monkeypatch.setattr(vs.Recognisers, "transcribe", loading_transcribe("the weather is nice today"))
        done = {"v": {"voice": "v", "lang": "en-US", "status": "ok",
                      "sentences": [{"id": "plain", "text": "the weather is nice today", "native": True,
                                     "wav": str(wav)}]}}
        out = tmp_path / "run.jsonl"
        args = SimpleNamespace(asr_floor=[str(floor)], threads=1, jobs=1, out=str(out), keep_audio=True,
                               max_wer=0.5, max_cer=0.35)
        vs.score_run(args, {"v": ("x.json", {"lang": "en-US"})}, {"v": None}, done)
        record = json.loads(out.read_text().splitlines()[0])
        assert record["asr"] == {"lang": "en", "model": "fake", "verified": True, "floor": None, "set": None,
                                 "repo": "an-org/asr", "commit": "b" * 40, "precision": "int8"}


DATA = Path(__file__).resolve().parent.parent.parent / "docs" / "data"


class TestFloorFile:
    @pytest.mark.parametrize("path", sorted(DATA.glob("asr_floor_*.json")), ids=lambda p: p.name)
    def test_committed_floor_file_loads(self, path):
        measured = json.loads(path.read_text(encoding="utf-8"))
        lang = vs.asr_lang(path.stem[len("asr_floor_"):])
        floor = vs.read_floor(str(path))
        assert list(floor) == [lang]
        assert floor[lang]["model"] == measured["model"]
        assert floor[lang]["wer"] == measured["corpus_wer"]
        assert floor[lang]["verified"] is (measured["corpus_wer"] <= vs.FLOOR_MAX_WER)

    def test_committed_floor_files_exist(self):
        assert [p.name for p in DATA.glob("asr_floor_*.json")] == ["asr_floor_pt-PT.json"]

    def test_pt_pt_file_gives_the_pt_entry(self):
        floor = vs.read_floor(str(DATA / "asr_floor_pt-PT.json"))
        assert floor["pt"]["model"] == "OpenVoiceOS-Model-Exports/yuriyvnv-parakeet-tdt-0.6b-pt-onnx"
        assert floor["pt"]["verified"] is True
        assert floor["pt"]["sentences"] == []

    def test_file_of_floor_passes_as_it_is(self, tmp_path):
        data = {"en": {"verified": True, "model": "fake", "sentences": ["Hello."]}}
        (tmp_path / "floor.json").write_text(json.dumps(data))
        assert vs.read_floor(str(tmp_path / "floor.json")) == data

    def test_measurement_file_needs_the_language_in_its_name(self, tmp_path):
        (tmp_path / "floor.json").write_text((DATA / "asr_floor_pt-PT.json").read_text())
        with pytest.raises(ValueError, match="asr_floor_<lang>.json"):
            vs.read_floor(str(tmp_path / "floor.json"))

    def test_measurement_over_the_floor_rule_is_not_verified(self, tmp_path):
        data = json.loads((DATA / "asr_floor_pt-PT.json").read_text())
        (tmp_path / "asr_floor_pt-PT.json").write_text(json.dumps({**data, "corpus_wer": 0.31}))
        assert vs.read_floor(str(tmp_path / "asr_floor_pt-PT.json"))["pt"]["verified"] is False

    def test_run_scores_a_pt_pt_voice_with_the_committed_file(self, tmp_path, monkeypatch):
        wav = tmp_path / "plain.wav"
        sf.write(wav, speechlike(3), RATE)
        monkeypatch.setattr(vs, "spoken", lambda text, lang: text)
        heard = []
        monkeypatch.setattr(vs.Recognisers, "transcribe",
                            lambda self, name, lang, audio, rate: heard.append(name) or "o comboio parte")
        done = {"v": {"voice": "v", "lang": "pt-PT", "status": "ok",
                      "sentences": [{"id": "plain", "text": "o comboio parte", "native": True, "wav": str(wav)}]}}
        out = tmp_path / "run.jsonl"
        args = SimpleNamespace(asr_floor=[str(DATA / "asr_floor_pt-PT.json")], threads=1, jobs=1, out=str(out),
                               keep_audio=True, max_wer=0.5, max_cer=0.35)
        vs.score_run(args, {"v": ("x.json", {"lang": "pt-PT"})}, {"v": None}, done)
        record = json.loads(out.read_text().splitlines()[0])
        assert heard == ["OpenVoiceOS-Model-Exports/yuriyvnv-parakeet-tdt-0.6b-pt-onnx"]
        assert record["wer"] == 0.0
        assert record["asr"]["verified"] is True
        assert record["asr"]["floor"] == 0.1148105625717566
        assert record["asr"]["set"] == (
            "fsicoli/common_voice_22_0@ae911de250fe9375d08e2daa2105b671d659d446, "
            "pt locale, speakers with Brazilian spelling in their prompts removed")


def floor_file(folder: Path, name: str, table: dict) -> str:
    path = folder / name
    path.write_text(json.dumps(table), encoding="utf-8")
    return str(path)


def test_two_floor_files_make_one_table(tmp_path):
    first = floor_file(tmp_path, "floor.json", {"es": {"model": "a", "verified": True}})
    table = vs.read_floors([first, str(DATA / "asr_floor_pt-PT.json")])
    assert sorted(table) == ["es", "pt"]
    assert table["es"]["model"] == "a"
    assert table["pt"]["model"] == "OpenVoiceOS-Model-Exports/yuriyvnv-parakeet-tdt-0.6b-pt-onnx"


def test_two_floor_files_that_give_one_language_raise(tmp_path):
    first = floor_file(tmp_path, "floor.json", {"pt": {"model": "a", "verified": True}})
    with pytest.raises(ValueError, match="already gives the language pt"):
        vs.read_floors([first, str(DATA / "asr_floor_pt-PT.json")])


def test_no_floor_file_gives_an_empty_table():
    assert vs.read_floors(None) == {}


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


ECHO_WORKER = """#!{python}
import json, sys
for line in sys.stdin:
    voice, _, lang = line.rstrip("\\n").partition("\\t")
    print(json.dumps({{"event": "start", "voice": voice}}), flush=True)
    print(json.dumps({{"event": "result", "record": {{"voice": voice, "lang": "da", "status": "ok", "sentences": [],
                                                     "requested": lang, "argv": sys.argv[1:]}}}}), flush=True)
"""


class TestRun:
    def test_default_voices_reach_the_worker_with_their_language(self, tmp_path, run_files):
        worker = tmp_path / "echo_worker.py"
        worker.write_text(ECHO_WORKER.format(python=sys.executable))
        worker.chmod(worker.stat().st_mode | stat.S_IEXEC)
        floor = floor_file(tmp_path, "floor.json", {"es": {"model": "a", "verified": False}})
        result = sweep(tmp_path, "--sentences", run_files["sentences"], "--default-voices", "da-DK",
                       "--path", "manual", "--asr-floor", floor, "--asr-floor", str(DATA / "asr_floor_pt-PT.json"),
                       "--out", run_files["out"], "--nice", "0", executable=worker)
        assert result.returncode == 0, result.stdout + result.stderr
        [record] = map(json.loads, Path(run_files["out"]).read_text().splitlines())
        assert (record["voice"], record["requested"]) == ("supertonic/F1/da", "da-DK")
        argv = record["argv"]
        assert argv[argv.index("--path") + 1] == "manual"
        assert [argv[i + 1] for i, a in enumerate(argv) if a == "--asr-floor"] == [
            floor, str(DATA / "asr_floor_pt-PT.json")]

    def test_a_crashed_voice_keeps_the_fields_the_voices_page_reads(self, tmp_path, run_files):
        result = sweep(tmp_path, "--sentences", run_files["sentences"], "--default-voices", "da-DK",
                       "--path", "plugin", "--seed", "3", "--out", run_files["out"], "--nice", "0",
                       "--timeout", "30", executable="/bin/false", timeout=60)
        assert result.returncode == 1, result.stderr
        [record] = map(json.loads, Path(run_files["out"]).read_text().splitlines())
        assert (record["status"], record["requested_lang"], record["path"], record["seed"]) == (
            "crash", "da-DK", "plugin", 3)

    def test_two_default_languages_with_one_voice_are_an_error(self, tmp_path, run_files):
        result = sweep(tmp_path, "--sentences", run_files["sentences"], "--default-voices", "da-DK", "da",
                       "--out", run_files["out"], "--nice", "0", timeout=60)
        assert result.returncode == 2
        assert "the same default voice supertonic/F1/da" in result.stderr
        assert not Path(run_files["out"] + ".worker.log").exists()

    def test_unknown_voice_id_is_an_error(self, tmp_path, run_files):
        known = voices_with_own_repo(1)[0]
        run_files["voices"].write_text(f"{known}\nOpenVoiceOS/pipertts_en-US_mira\n")
        result = sweep(tmp_path, "--sentences", run_files["sentences"], "--voices", str(run_files["voices"]),
                       "--out", run_files["out"], "--nice", "0")
        assert result.returncode != 0
        assert "not in the index: OpenVoiceOS/pipertts_en-US_mira" in result.stderr
        assert not Path(run_files["out"] + ".worker.log").exists()

    def test_too_long_limit_under_the_too_short_one_is_an_error(self, tmp_path, run_files):
        run_files["voices"].write_text(voices_with_own_repo(1)[0] + "\n")
        result = sweep(tmp_path, "--sentences", run_files["sentences"], "--voices", str(run_files["voices"]),
                       "--out", run_files["out"], "--nice", "0", "--max-seconds-per-char", "0.01", timeout=60)
        assert result.returncode == 2
        assert "--max-seconds-per-char must be above 0.02" in result.stderr
        assert not Path(run_files["out"] + ".worker.log").exists()

    def test_misnamed_measurement_floor_file_is_an_error(self, tmp_path, run_files):
        run_files["voices"].write_text(voices_with_own_repo(1)[0] + "\n")
        floor = tmp_path / "floor.json"
        floor.write_text((DATA / "asr_floor_pt-PT.json").read_text())
        result = sweep(tmp_path, "--sentences", run_files["sentences"], "--voices", str(run_files["voices"]),
                       "--out", run_files["out"], "--nice", "0", "--asr-floor", str(floor), timeout=60)
        assert result.returncode == 2
        assert "asr_floor_<lang>.json" in result.stderr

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


def test_spanish_has_a_fleurs_locale(monkeypatch):
    import huggingface_hub
    files = ["parquet-data/es_419/test-00000-of-00001.parquet", "parquet-data/pt_br/test-00000-of-00001.parquet"]
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", lambda *a, **k: files)
    assert vs.fleurs_codes() == {"es": "es_419", "pt": "pt_br"}


def test_the_record_names_the_phonemizer_that_the_voice_resolved(monkeypatch):
    from scriptconv.phonemizers.base import PhonemizerIdentity
    identity = PhonemizerIdentity("espeak", "espyak", "9.9", "en-us", "espyak==9.9", 1)
    record = synthesise(monkeypatch, lambda n: speechlike(3.0),
                        frontend=SimpleNamespace(identity=lambda: identity))
    # scriptconv can add a field after these six
    assert record["resolved"]["phonemizer"].items() >= {
        "backend": "espeak", "distribution": "espyak", "version": "9.9", "lang": "en-us",
        "revision": "espyak==9.9", "frontend": 1}.items()


def test_the_record_and_the_load_use_the_path_of_the_run(monkeypatch):
    paths = []

    def open_voice(record, entry, path, seed=0):
        paths.append(path)
        raise RuntimeError("stop")

    monkeypatch.setattr(vs, "open_voice", open_voice)
    record = {"voice": "fake"}
    vs.synthesise_voice(record, ENTRY, SENTENCES, SimpleNamespace(path="manual", seed=0))
    assert (record["path"], paths) == ("manual", ["manual"])


def scored_run(tmp_path, monkeypatch, out_text="", resumed=frozenset(), max_wer=0.5, keep_audio=False,
               transcript="one three"):
    """score_run on one voice of two words, and (exit code, the records of --out)."""
    wav = tmp_path / "plain.wav"
    sf.write(wav, speechlike(3), RATE)
    floor = tmp_path / "floor.json"
    floor.write_text(json.dumps({"en": {"verified": True, "model": "fake", "sentences": []}}))
    monkeypatch.setattr(vs, "spoken", lambda text, lang: text)
    monkeypatch.setattr(vs.Recognisers, "transcribe", lambda self, name, lang, audio, rate: transcript)
    done = {"v": {"voice": "v", "lang": "en-US", "status": "ok",
                  "sentences": [{"id": "plain", "text": "one two", "native": True, "wav": str(wav)}]}}
    out = tmp_path / "run.jsonl"
    out.write_text(out_text)
    args = SimpleNamespace(asr_floor=[str(floor)], threads=1, jobs=1, out=str(out), keep_audio=keep_audio,
                           max_wer=max_wer, max_cer=0.35)
    code = vs.score_run(args, {"v": ("x.json", {"lang": "en-US"})}, {"v": None}, done, resumed)
    return code, [json.loads(line) for line in out.read_text().splitlines()], wav


def test_a_removed_audio_file_leaves_no_wav_key(tmp_path, monkeypatch):
    _, records, wav = scored_run(tmp_path, monkeypatch)
    assert not wav.exists()
    assert "wav" not in records[0]["sentences"][0]


def test_a_voice_synthesised_and_not_written_fails_the_run(tmp_path, monkeypatch, capsys):
    held = json.dumps({"voice": "v", "status": "ok"}) + "\n"
    code, records, _ = scored_run(tmp_path, monkeypatch, out_text=held)
    assert code == 1
    assert records == [{"voice": "v", "status": "ok"}]
    assert "voices in --out before this step: 1, of them synthesised in this run and not written: 1" in (
        capsys.readouterr().out)


def test_a_resumed_voice_that_out_holds_does_not_fail_the_run(tmp_path, monkeypatch):
    held = json.dumps({"voice": "v", "status": "ok"}) + "\n"
    code, _, _ = scored_run(tmp_path, monkeypatch, out_text=held, resumed={"v"})
    assert code == 0


def test_a_wer_at_the_limit_stays_ok(tmp_path, monkeypatch):
    _, records, _ = scored_run(tmp_path, monkeypatch, max_wer=0.5)
    assert (records[0]["wer"], records[0]["status"]) == (0.5, "ok")


def test_merge_joins_runs_drops_the_wav_key_and_names_the_floor_set(tmp_path):
    floor = tmp_path / "floor.json"
    floor.write_text(json.dumps({"en": {"model": "m", "wer": 0.1, "metric": "wer", "fleurs": "en_us"}}))
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_text(json.dumps({"voice": "a", "asr": {"lang": "en", "model": "m", "floor": 0.1, "set": None},
                                 "sentences": [{"id": "x", "wav": "/tmp/x.wav"}]}) + "\n")
    second.write_text(json.dumps({"voice": "b", "asr": {"lang": "mtr", "model": None, "floor": None, "set": None},
                                  "sentences": []}) + "\n")
    out = tmp_path / "out.jsonl"
    assert vs.merge(SimpleNamespace(out=str(out), asr_floor=[str(floor)], runs=[str(first), str(second)])) == 0
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["voice"] for r in records] == ["a", "b"]
    assert records[0]["sentences"] == [{"id": "x"}]
    assert records[0]["asr"]["set"] == "google/fleurs en_us"


@pytest.mark.parametrize("second, floor_wer", [("a", 0.1), ("b", 0.2)])
def test_merge_refuses_a_voice_twice_or_another_floor(tmp_path, second, floor_wer):
    floor = tmp_path / "floor.json"
    floor.write_text(json.dumps({"en": {"model": "m", "wer": floor_wer}}))
    runs = []
    for number, voice in enumerate(("a", second)):
        run = tmp_path / f"{number}.jsonl"
        run.write_text(json.dumps({"voice": voice, "asr": {"lang": "en", "model": "m", "floor": 0.1},
                                   "sentences": []}) + "\n")
        runs.append(str(run))
    out = tmp_path / "out.jsonl"
    with pytest.raises(ValueError):
        vs.merge(SimpleNamespace(out=str(out), asr_floor=[str(floor)], runs=runs))
    assert not out.exists()
