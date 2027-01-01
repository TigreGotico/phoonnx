"""docs/voice_qa.md is what scripts/build_voice_table.py writes from docs/data/voice_qa.json."""
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_voice_table  # noqa: E402
import pytest  # noqa: E402
import voice_qa  # noqa: E402


def test_voice_table_is_the_result_file():
    records = json.loads(build_voice_table.RESULT.read_text(encoding="utf-8"))
    assert build_voice_table.PAGE.read_text(encoding="utf-8") == build_voice_table.render(records)


def test_the_pt_pt_floor_names_its_set():
    records = json.loads(build_voice_table.RESULT.read_text(encoding="utf-8"))
    record = next(r for r in records if r["lang"] == "pt-PT")
    measured = json.loads((ROOT / "docs/data/asr_floor_pt-PT.json").read_text(encoding="utf-8"))
    assert record["asr_floor_set"] == ("fsicoli/common_voice_22_0@ae911de, "
                                       "pt locale, speakers with Brazilian spelling in their prompts removed")
    assert record["asr_floor"] == round(measured["corpus_wer"], 3) == 0.115


def _floor_file(tmp_path, model):
    fact = {"model": model, "corpus_wer": 0.12345, "dataset": "org/set",
            "revision": "abcdef0123456789", "selection": "test split"}
    (tmp_path / "asr_floor_xx-XX.json").write_text(json.dumps(fact), encoding="utf-8")


def test_the_floor_file_gives_floor_and_set(tmp_path):
    _floor_file(tmp_path, "asr-a")
    assert voice_qa.measured_floor("xx-XX", "asr-a", tmp_path) == (0.123, "org/set@abcdef0, test split")


def test_the_floor_file_of_another_model_raises_valueerror(monkeypatch, tmp_path):
    monkeypatch.setattr(voice_qa, "hub_id", lambda model: model)
    _floor_file(tmp_path, "asr-a")
    with pytest.raises(ValueError):
        voice_qa.measured_floor("xx-XX", "asr-b", tmp_path)


def test_the_floor_file_of_a_moved_repo_gives_the_floor(monkeypatch, tmp_path):
    # The Hub answers a moved repo under its old name too, with the id of the new one.
    monkeypatch.setattr(voice_qa, "hub_id", {"org-a/asr": "org-b/asr", "org-b/asr": "org-b/asr"}.get)
    _floor_file(tmp_path, "org-b/asr")
    assert voice_qa.measured_floor("xx-XX", "org-a/asr", tmp_path) == (0.123, "org/set@abcdef0, test split")


class _AuxEntry:
    aux_model_urls = {"unicode_indexer_path": "https://example.org/unicode_indexer.json"}
    config_url = vocab_url = tokenizer_config_url = None

    def download_model(self):
        return "model.onnx"

    def hub_path(self, url):
        return None

    def engine_params(self):
        return {"unicode_indexer_path": "/cache/unicode_indexer.json"}


def test_the_manual_path_gives_the_aux_graphs_of_the_index_entry(monkeypatch, tmp_path):
    from phoonnx.voice import TTSVoice
    calls = []

    def load(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(TTSVoice, "load", load)
    result = voice_qa.run_path("manual", _AuxEntry(), "da-DK", ["x"], None, None, tmp_path)
    assert result["class"] == "FAIL"
    assert calls[0]["engine_params"] == {"unicode_indexer_path": "/cache/unicode_indexer.json"}


@pytest.mark.parametrize("lang, result, text", [
    ("da-DK", {"class": "FAIL", "error": "x"},
     "[FAIL (load error)](https://github.com/TigreGotico/phoonnx/issues/1329)"),
    ("mwr", {"class": "ASR-UNVERIFIED"},
     "[ASR-UNVERIFIED](https://github.com/TigreGotico/phoonnx/issues/1410)"),
    ("da-DK", {"class": "PASS", "wer": [0.0], "mean": 0.0}, "PASS 0.00"),
    ("de-DE", {"class": "FAIL", "error": "x"}, "FAIL (load error)"),
])
def test_a_cell_that_does_not_pass_links_the_issue_of_its_language(lang, result, text):
    assert build_voice_table.cell(result, lang) == text


class _Info:
    """The index entry of a voice that every load path opens as the same fake voice."""
    voice_id = "org/voice"
    engine = SimpleNamespace(value="phoonnx")
    config = SimpleNamespace(lang_code="pt-PT", phoneme_type=None, alphabet=None)
    aux_model_urls = config_url = vocab_url = tokenizer_config_url = None

    def __init__(self, load):
        self.load = load

    def download_model(self):
        return "model.onnx"

    def hub_path(self, url):
        return None


@pytest.fixture
def run_qa(monkeypatch, tmp_path):
    """Run `voice_qa.py --lang pt-PT` on a voice that draws noise, and give (record, events).

    The voice draws from numpy with the `seed` of the call, as the SuperTonic engine does.
    """
    import onnxruntime
    from phoonnx.opm import PhoonnxTTSPlugin
    from phoonnx.voice import TTSVoice
    events = []

    def load(**kwargs):
        events.append("load")
        voice = object.__new__(TTSVoice)
        voice.config = SimpleNamespace(sample_rate=16000)
        return voice

    def synthesize(self, text, syn_config=None, include_alignments=False):
        rng = np.random.default_rng(syn_config.extra.get("seed") if syn_config else None)
        noise = rng.integers(-9999, 9999, 1600, dtype=np.int16)
        yield SimpleNamespace(sample_rate=16000, sample_width=2, sample_channels=1,
                              audio_int16_bytes=noise.tobytes())

    def get_tts(self, sentence, wav_file, lang=None):
        with wave.open(wav_file, "wb") as out:
            load().synthesize_wav(sentence, out)

    class Asr:
        model = "org/asr"

        def __init__(self, lang, scratch):
            pass

        def transcribe(self, audio, rate):
            return "comprei três livros"

    monkeypatch.setattr(TTSVoice, "load", load)
    monkeypatch.setattr(TTSVoice, "synthesize", synthesize)
    monkeypatch.setattr(PhoonnxTTSPlugin, "get_default_voice", lambda self, lang: _Info(load))
    monkeypatch.setattr(PhoonnxTTSPlugin, "get_tts", get_tts)
    monkeypatch.setattr(voice_qa, "Asr", Asr)
    monkeypatch.setattr(voice_qa, "measured_floor", lambda lang, model: (0.1, "org/set"))
    monkeypatch.setattr(onnxruntime, "set_seed", lambda seed: events.append(("set_seed", seed)))

    def run(*options):
        events.clear()
        out = tmp_path / "out.json"
        monkeypatch.setattr(sys, "argv", ["voice_qa.py", "--lang", "pt-PT", "--out", str(out), *options])
        assert voice_qa.main() == 0
        return json.loads(out.read_text(encoding="utf-8"))[0], list(events)
    return run


@pytest.mark.parametrize("path", build_voice_table.PATHS)
def test_two_runs_give_the_same_audio(run_qa, path):
    first, _ = run_qa()
    second, _ = run_qa()
    assert first[path]["audio_sha256"] == second[path]["audio_sha256"]


def test_the_record_holds_the_transcript_of_each_sentence(run_qa):
    record, _ = run_qa()
    for path in build_voice_table.PATHS:
        assert record[path]["transcript"] == ["comprei três livros"] * 2


def test_another_seed_gives_other_audio(run_qa):
    zero, _ = run_qa("--seed", "0")
    two, _ = run_qa("--seed", "2")
    for path in build_voice_table.PATHS:
        assert zero[path]["audio_sha256"] != two[path]["audio_sha256"]


@pytest.mark.parametrize("options, seed", [((), 0), (("--seed", "7"), 7)])
def test_onnxruntime_is_seeded_before_a_voice_loads_and_the_record_names_the_seed(run_qa, options, seed):
    record, events = run_qa(*options)
    assert record["seed"] == seed
    assert events == [("set_seed", seed), "load", "load", "load", "load"]


def test_the_reference_clips_give_the_floor(run_qa, monkeypatch):
    clips = [(np.zeros(1600, dtype=np.float32), 16000, text)
             for text in ("comprei três livros hoje", "comprei três livros")]
    monkeypatch.setattr(voice_qa, "measured_floor", lambda lang, model: None)
    monkeypatch.setitem(voice_qa.REFERENCE, "pt-PT", "pt_pt")
    monkeypatch.setattr(voice_qa, "reference_clips", lambda lang: clips)
    record, _ = run_qa()
    # the ASR hears three words: one of four is lost in the first clip, none in the second
    assert record["asr_floor"] == 0.125


def test_the_seed_keeps_the_config_of_the_caller(monkeypatch):
    import onnxruntime
    from phoonnx.config import SynthesisConfig
    from phoonnx.voice import TTSVoice
    seen = []
    monkeypatch.setattr(TTSVoice, "synthesize", lambda self, text, syn_config=None: seen.append(syn_config))
    monkeypatch.setattr(onnxruntime, "set_seed", lambda seed: None)
    voice_qa.seed_synthesis(3)
    voice = object.__new__(TTSVoice)
    voice.synthesize("x", SynthesisConfig(speaker=4, extra={"lang": "da"}))
    voice.synthesize("x", SynthesisConfig(extra={"seed": 5}))
    assert (seen[0].speaker, seen[0].extra) == (4, {"seed": 3, "lang": "da"})
    assert seen[1].extra == {"seed": 5}


@pytest.mark.parametrize("seed", ["-1", "4294967296"])
def test_a_seed_that_numpy_refuses_stops_the_run(run_qa, seed):
    with pytest.raises(SystemExit) as stop:
        run_qa("--seed", seed)
    assert stop.value.code == 2
