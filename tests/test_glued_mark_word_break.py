import pytest
from scriptconv.phonemizers.base import BasePhonemizer


@pytest.mark.parametrize("text, expected", [
    ("either/or", "either or"),
    ("word(note)", "word note"),
    ("end.Start", "end Start"),
    ("a...b", "a b"),
    ("a/(b", "a b"),
])
def test_a_mark_glued_between_two_words_ends_the_word(text, expected):
    assert BasePhonemizer.remove_punctuation(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("e.g", "eg"),
    ("U.S.A", "USA"),
    ("3.5", "3.5"),
    ("EU:n", "EUn"),
    ("don't", "don't"),
    ("well-known", "well-known"),
])
def test_a_mark_inside_one_word_adds_no_break(text, expected):
    assert BasePhonemizer.remove_punctuation(text) == expected
