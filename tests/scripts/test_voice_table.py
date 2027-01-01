"""docs/voice_qa.md is what scripts/build_voice_table.py writes from docs/data/voice_qa.json."""
import json
import sys
from pathlib import Path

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
