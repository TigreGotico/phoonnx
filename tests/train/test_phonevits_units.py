"""PhoneVITS units: IPA segments, specials and phonematcher features read by name."""
import logging
from collections import Counter

import pytest

phonematcher = pytest.importorskip("phonematcher")

from phoonnx.phone_units import (  # noqa: E402
    SPECIAL_IDS, feature_names, group_items, phone_units, readable_segment, segment_units, segment_vector)
from phoonnx_train.phonevits.units import equal_vector_pairs, teacher_tokens  # noqa: E402

STRESS_1, STRESS_2, WORD, PHONE = 5, 6, 3, 4


def test_special_ids():
    assert list(SPECIAL_IDS.values()) == list(range(13))
    assert SPECIAL_IDS[","] == 7 and SPECIAL_IDS[";"] == 12 and SPECIAL_IDS["\u02c8"] == 5


def test_a_list_row_has_stress_punctuation_and_the_word_blank_as_specials():
    items = ["\u02c8ka", "\u0283", ",", " ", "\u02cct", "o", "."]
    assert phone_units(items) == [(STRESS_1, None), (PHONE, "k"), (PHONE, "a"), (PHONE, "\u0283"), (7, None),
                                  (WORD, None), (STRESS_2, None), (PHONE, "t"), (PHONE, "o"), (8, None)]


def test_a_dot_inside_an_item_is_a_syllable_boundary_not_punctuation():
    assert segment_units("ka.sa") == [(PHONE, s) for s in "kasa"]


def test_marks_stay_in_their_segment_and_nfd_equals_nfc():
    expected = [(PHONE, "\u00e3"), (PHONE, "t\u0361\u0283"), (PHONE, "\u0250\u0303"), (PHONE, "x\u02b2\u02d0")]
    assert phone_units(["\u00e3", "t\u0361\u0283", "\u0250\u0303", "x\u02b2\u02d0"]) == expected
    assert phone_units(["a\u0303"]) == [(PHONE, "\u00e3")]


def test_a_phonemizer_row_of_code_points_is_joined_before_it_is_cut():
    assert phone_units(list("ka\u0303 t\u0361\u0283"), joined=True) == [
        (PHONE, "k"), (PHONE, "\u00e3"), (WORD, None), (PHONE, "t\u0361\u0283")]


def test_a_stress_item_never_reaches_vectorize_phones():
    assert phone_units(["\u02c8", "\u02cc", "a"]) == [(STRESS_1, None), (STRESS_2, None), (PHONE, "a")]


def test_features_are_read_by_name_with_true_1_false_minus_1_none_0_and_numbers_as_they_are():
    names = ["tone_is", "syl", "cons", "tone_start", "voi"]
    vowel = dict(zip(names, segment_vector("a", names)))
    assert vowel == {"tone_is": 0, "syl": 1, "cons": -1, "tone_start": 0, "voi": 1}
    # a high tone letter sets the numeric tone features
    toned = dict(zip(names, segment_vector("a\u02e5", names)))
    assert toned["tone_is"] == 1.0 and toned["tone_start"] == 1.0
    # the order of the request is the order of the vector
    assert segment_vector("a", ["voi", "syl"]) == [1, 1]
    assert len(segment_vector("a", feature_names())) == len(phonematcher.FEATURES)


def test_an_unreadable_mark_is_stripped_from_the_end_with_a_warning(caplog):
    readable_segment.cache_clear()
    with caplog.at_level(logging.WARNING, logger="phonevits.units"):
        assert phone_units(["\u0250\u0303\u02b0"]) == [(PHONE, "\u0250\u0303")]
    assert "\u0250\u0303\u02b0" in caplog.text


def test_a_segment_with_no_readable_base_is_dropped_with_a_warning(caplog):
    readable_segment.cache_clear()
    with caplog.at_level(logging.WARNING, logger="phonevits.units"):
        assert phone_units(["@", "a"]) == [(PHONE, "a")]
    assert "dropped" in caplog.text


def test_segments_with_equal_vectors_are_reported():
    names = feature_names()
    # ASCII g and the IPA letter U+0261 have one vector; the apical sibilant differs from s
    assert equal_vector_pairs(["a", "g", "\u0261", "s", "s\u033a"], names) == [["g", "\u0261"]]


PER_SYMBOL_NFD = ["\u02c8", "s", "e", "i", "\u032f", "s"]


def test_a_row_of_one_symbol_per_item_gives_the_segments_of_the_grouped_row():
    expected = [(STRESS_1, None), (PHONE, "s"), (PHONE, "e"), (PHONE, "i\u032f"), (PHONE, "s")]
    assert phone_units(PER_SYMBOL_NFD) == expected
    assert phone_units(["\u02c8", "s", "e", "i\u032f", "s"]) == expected


def test_modifier_letters_and_ties_join_their_base():
    # s + U+033A, k + U+02B2, a + U+02D0, t + U+0361 + U+0283
    assert group_items(["s", "\u033a", "k", "\u02b2", "a", "\u02d0", "t", "\u0361", "\u0283"]) == [
        "s\u033a", "k\u02b2", "a\u02d0", "t\u0361\u0283"]


def test_a_mark_never_joins_across_the_blank_stress_or_punctuation():
    for separator in (" ", "\u02c8", "\u02cc", ",", "."):
        assert group_items(["s", separator, "\u032f"]) == ["s", separator, "\u032f"]
    assert group_items(["\u032f", "s"]) == ["\u032f", "s"]


def test_group_items_gives_nfc_items():
    assert group_items(["c\u0327"]) == ["\u00e7"]


def test_a_modifier_symbol_joins_its_base():
    # the rhotic hook is of the Unicode category Sk
    assert group_items(["a", "\u02de"]) == ["a\u02de"]


def test_a_mark_after_a_stress_mark_never_joins_it():
    assert group_items(["a", "\u02c8", "\u02d0"]) == ["a", "\u02c8", "\u02d0"]
    # a step mark adds no segment, so only the stress rule keeps it apart
    assert group_items(["a", "\u02c8", "\ua71c"]) == ["a", "\u02c8", "\ua71c"]


def test_a_mark_after_a_blank_is_dropped_and_counted_not_joined_to_the_word_before():
    dropped = Counter()
    assert phone_units(["s", " ", "\u032f", "e"], dropped=dropped) == [(PHONE, "s"), (WORD, None), (PHONE, "e")]
    assert dropped == {"\u032f": 1}


def test_teacher_tokens_are_the_same_for_both_forms():
    known = {c: i for i, c in enumerate("\u02c8sei\u032f")}
    expected = ["\u02c8", "s", "e", "i", "\u032f", "s"]
    assert teacher_tokens(PER_SYMBOL_NFD, known) == expected
    assert teacher_tokens(["\u02c8", "s", "e", "i\u032f", "s"], known) == expected


def test_a_teacher_that_knows_the_segment_gets_it_whole():
    known = {"s", "e", "i\u032f"}
    assert teacher_tokens(PER_SYMBOL_NFD[1:], known) == ["s", "e", "i\u032f", "s"]


def test_a_missing_teacher_code_point_is_counted():
    missing = Counter()
    teacher_tokens(["x", " ", "s", "x"], {"s"}, missing)
    assert missing == {"x": 2}


def test_a_dangling_tie_bar_never_joins_a_blank_or_stress_mark():
    assert group_items(["t", "\u0361", " ", "\u0283"]) == ["t\u0361", " ", "\u0283"]
    assert group_items(["t", "\u0361", "\u02c8", "\u0283"]) == ["t\u0361", "\u02c8", "\u0283"]
    assert phone_units(["t", "\u0361", " ", "\u0283"]) == [(PHONE, "t"), (WORD, None), (PHONE, "\u0283")]
    assert phone_units(["t", "\u0361", "\u02c8", "\u0283"]) == [(PHONE, "t"), (STRESS_1, None),
                                                                  (PHONE, "\u0283")]


def test_punctuation_and_the_blank_that_the_teacher_lacks_go_uncounted():
    missing = Counter()
    assert teacher_tokens(["s", " ", "?", "s"], {"s"}, missing) == ["s", " ", "?", "s"]
    assert not missing


def test_a_teacher_without_folding_gets_the_nfd_parts_even_if_its_map_has_the_compound():
    known = {"s", "i", "\u032f", "i\u032f"}
    assert teacher_tokens(["s", "i\u032f"], known, fold_compounds=False) == ["s", "i", "\u032f"]
    assert teacher_tokens(["s", "i\u032f"], known, fold_compounds=True) == ["s", "i\u032f"]
    assert teacher_tokens(["s", "i", "\u032f"], known, fold_compounds=False) == ["s", "i", "\u032f"]
