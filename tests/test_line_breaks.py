"""A line break ends a phrase, so a voice pauses there."""
import pytest

from phoonnx.line_breaks import pause_at_line_breaks


@pytest.mark.parametrize("text, paused", [
    ("Milk\nEggs\nBread", "Milk.\nEggs.\nBread"),
    ("milk\neggs", "milk,\neggs"),
    ("The title\n\nthe text", "The title.\n\nthe text"),
    ("Le lait\nLes œufs", "Le lait.\nLes œufs"),
    ('She said "yes"\nThen she left', 'She said "yes".\nThen she left'),
    ("Première ligne \n  Deuxième ligne", "Première ligne. \n  Deuxième ligne"),
    ("One line\r\nTwo lines", "One line.\r\nTwo lines"),
])
def test_a_line_with_no_mark_gets_one(text, paused):
    assert pause_at_line_breaks(text) == paused


def test_a_line_that_ends_in_a_digit_takes_a_comma():
    """``1.`` is an ordinal in German."""
    assert pause_at_line_breaks("Zimmer 1\nZimmer 2") == "Zimmer 1,\nZimmer 2"


@pytest.mark.parametrize("text", [
    "One sentence. Another one", "It is done.\nNext!\nNow?\nYes", "One,\ntwo;\nthree:\nfour", "The last line\n",
    "你好\n世界", "<speak>\n<p>Hello</p>\n</speak>", "a [[bˈiː]]\nC",
    "This is a long line of prose that an e-mail program has\nwrapped at some width.",
])
def test_other_text_stays_as_it_is(text):
    assert pause_at_line_breaks(text) == text


def test_a_long_line_before_a_blank_line_is_a_paragraph():
    line = "This is a long line of prose that ends a paragraph with no mark"
    assert pause_at_line_breaks(f"{line}\n\nNext") == f"{line}.\n\nNext"


def test_a_second_pass_changes_nothing():
    once = pause_at_line_breaks("Milk\neggs\nBread\n\n12\nEnd")
    assert pause_at_line_breaks(once) == once


@pytest.mark.parametrize("last", ["caf\u00e9", "cafe\u0301"])
def test_an_accent_of_its_own_character_ends_a_line_as_the_whole_letter_does(last):
    assert pause_at_line_breaks(f"{last}\nNext") == f"{last}.\nNext"


@pytest.mark.parametrize("end", ["a", "a)"])
@pytest.mark.parametrize("length", [49, 50, 51])
def test_a_line_is_wrapped_from_fifty_characters_on(length, end):
    line = "a" * (length - len(end)) + end
    assert pause_at_line_breaks(f"{line}\nNext") == (f"{line}.\nNext" if length < 50 else f"{line}\nNext")
