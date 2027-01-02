"""With ``audio.pauses`` not set, the ids, the samples, the parts and the marks are those of the code without pauses."""
import json
from pathlib import Path

import pytest

from tests.runtime.pauses_off_support import record

RECORD = json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "pauses_off.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("pauses", [None, "off"])
def test_nothing_changes_while_the_pauses_are_off(pauses):
    assert json.loads(json.dumps(record(pauses))) == RECORD


def test_the_record_shows_a_change():
    on = json.loads(json.dumps(record("natural")))
    assert {name for name in on if on[name] != RECORD[name]} == set(RECORD) - {"blank lines"}
