"""The data files that .github/workflows/voice-sweep.yml passes to scripts/voice_sweep.py."""
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import voice_sweep as vs

WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/voice-sweep.yml").read_text(encoding="utf-8"))
# YAML 1.1 reads the key `on` as true.
INPUTS = WORKFLOW[True]["workflow_dispatch"]["inputs"]
STEPS = WORKFLOW["jobs"]["sweep"]["steps"]


@pytest.fixture(scope="module")
def index():
    return vs.read_index()


@pytest.fixture(scope="module")
def voices():
    return (ROOT / INPUTS["voice_list"]["default"]).read_text(encoding="utf-8").split()


def test_the_default_list_names_index_voices_of_different_engines(index, voices):
    assert not [v for v in voices if v not in index]
    assert [n for n in Counter(index[v][1]["engine"] for v in voices).values() if n > 1] == []


def test_each_default_voice_gets_a_sentence_without_the_floor(index, voices):
    # Arabic is absent from the sentence file: its voice speaks the FLEURS sentences of the floor.
    rows = vs.read_sentences(str(ROOT / INPUTS["sentences"]["default"]), ["plain", "digits"])
    assert {vs.asr_lang(index[v][1]["lang"]) for v in voices if not rows.get(index[v][1]["lang"])} == {"ar"}


def test_the_default_sentences_are_long_enough_for_the_duration_checks():
    rows = vs.read_sentences(str(ROOT / INPUTS["sentences"]["default"]), ["plain", "digits"])
    assert min(sum(c.isalnum() for c in s["text"]) for texts in rows.values() for s in texts) >= 20


def test_no_script_holds_an_expression():
    # An input pasted into a script runs as shell code. It goes through `env`.
    assert not [step["name"] for step in STEPS if "${{" in step.get("run", "")]


def test_the_checkout_leaves_no_token_for_the_later_steps():
    [checkout] = [step for step in STEPS if step.get("uses", "").startswith("actions/checkout@")]
    assert checkout["with"]["persist-credentials"] is False


def test_the_token_can_only_read_the_repository():
    assert WORKFLOW["permissions"] == {"contents": "read"}
    assert "permissions" not in WORKFLOW["jobs"]["sweep"]
