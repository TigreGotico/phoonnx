"""The engine check has one record per engine, and each failed voice names its issue."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import build_engine_table  # noqa: E402


def test_each_engine_has_one_record():
    engines = [record["engine"] for record in build_engine_table.read_records()]
    assert engines and len(engines) == len(set(engines))


def test_a_voice_that_fails_names_its_issue():
    failed = [r["voice"] for r in build_engine_table.read_records() if r["status"] != "ok"]
    assert [v for v in failed if "/issues/" not in build_engine_table.NOTES.get(v, "")] == []


def test_each_note_belongs_to_a_record():
    assert set(build_engine_table.NOTES) <= {r["voice"] for r in build_engine_table.read_records()}
