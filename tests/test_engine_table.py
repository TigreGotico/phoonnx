"""The engine check has one record per engine, and each failed voice names its issue."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_engine_table  # noqa: E402


def test_each_engine_has_one_record():
    engines = [record["engine"] for record in build_engine_table.read_records()]
    assert engines and len(engines) == len(set(engines))


def test_a_voice_that_fails_names_its_issue():
    failed = [r["voice"] for r in build_engine_table.read_records() if r["status"] != "ok"]
    assert [v for v in failed if "/issues/" not in build_engine_table.NOTES.get(v, "")] == []


def test_each_note_belongs_to_a_record():
    assert set(build_engine_table.NOTES) <= {r["voice"] for r in build_engine_table.read_records()}


def test_the_page_accounts_for_each_engine_of_the_index():
    index = {entry["engine"] for path in (ROOT / "phoonnx/voice_index").glob("*.json")
             for entry in json.loads(path.read_text(encoding="utf-8")).values()}
    voice_qa = json.loads((ROOT / "docs/data/voice_qa.json").read_text(encoding="utf-8"))
    spoken = {r["engine"] for r in voice_qa if r.get("manual", {}).get("audio_sha256")
              or r.get("index", {}).get("audio_sha256")}
    checked = {record["engine"] for record in build_engine_table.read_records()}
    assert index - spoken - checked == set(build_engine_table.NOT_CHECKED)
