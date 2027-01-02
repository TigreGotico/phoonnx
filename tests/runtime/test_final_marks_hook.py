"""The ``final_marks`` example of ``docs/hooks.md``: a table, given as an option, names what the model reads for the last mark."""
from importlib.metadata import EntryPoint

import pytest

from phoonnx.config import Alphabet, SynthesisConfig
from phoonnx.errors import HookError
from phoonnx.hooks import load_hook
from tests.runtime.test_hooks import LETTERS, voice


def final_marks(symbols, context, table):
    if symbols and symbols[-1] in table:
        symbols[-1:] = table[symbols[-1]]
    return symbols


final_marks.point = "symbols"


@pytest.fixture(autouse=True)
def installed(monkeypatch):
    """``final-marks`` as a package registers it."""
    entry = EntryPoint("final-marks", f"{__name__}:final_marks", "phoonnx.hooks")
    monkeypatch.setattr("phoonnx.hooks.entry_points", lambda group: [entry])
    load_hook.cache_clear()
    yield
    load_hook.cache_clear()


def config(table, **options):
    return SynthesisConfig(hooks=[{"name": "final-marks", "options": {"table": table}}], **options)


def marks(utterance):
    """The punctuation that the model gets, from the ids."""
    shown = [LETTERS[i - 3] for i in utterance.ids if i > 2]
    return "".join(c for c in shown if c in ".!")


@pytest.mark.parametrize("text, expected", [
    ("stop!", [".!"]), ("stop.", ["."]), ("stop", [""]), ("go!\n\nstop!", [".!", ".!"])])
def test_the_model_reads_the_table_for_the_last_mark(text, expected):
    assert [marks(u) for u in voice(keep_punctuation=True).prepare(text, config({"!": ".!"}))] == expected


def test_a_mark_before_the_last_symbol_stays():
    utterance, = voice().prepare("go! stop!", config({"!": ".!"}, input_alphabet=Alphabet.UNICODE))
    assert marks(utterance) == "!.!"


def test_the_symbols_of_the_utterance_show_the_marks_that_the_model_got():
    utterance, = voice(keep_punctuation=True).prepare("stop!", config({"!": ".!"}))
    assert utterance.symbols[-2:] == (".", "!")


def test_each_piece_of_a_document_has_its_last_mark():
    speaker = voice(keep_punctuation=True)
    list(speaker.synthesize_ssml("<speak>he said <emphasis>stop!</emphasis> and left.</speak>", config({"!": ".!"})))
    read = ["".join(LETTERS[i - 3] for i in request.phoneme_ids[0].tolist() if i > 2).strip()
            for request in speaker.adapter.requests]
    assert read == ["he said", "stop.!", "and left."]


def test_a_mark_that_the_voice_does_not_have_is_refused():
    with pytest.raises(HookError, match=r"hook final-marks: symbol '\?'"):
        list(voice(keep_punctuation=True).prepare("stop!", config({"!": "?!"})))
