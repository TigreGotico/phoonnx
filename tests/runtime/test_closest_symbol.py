"""A symbol that an IPA voice lacks reads as the closest phone of its map.

Each map is written by hand, and each expected id is read from it by eye: t̪ is
a t, ɢ is a stop of the ɡ place, and g and ɡ are one phone with two code points.
"""
import subprocess
import sys
from unittest.mock import patch

import pytest

from phoonnx.closest_symbol import ClosestSymbols
from phoonnx.config import VoiceConfig
from phoonnx.formats.export import to_piper_config
from phoonnx.tokenizer import TTSTokenizer, Vocabulary

# "ʲ", "ˈ" and "!" are in the map and are not phones, so they stand in for nothing.
MAP = {"!": 1, "ʲ": 2, "ˈ": 3, "a": 10, "t": 20, "s": 30}
NO_EXTRAS = {"add_blank_char": False, "blank_at_end": False, "blank_at_start": False, "use_eos_bos": False}


def _tokenizer(phoneme_map=None, phoneme_type="espeak", alphabet="ipa", **keys):
    config = {"phoonnx_version": "1.0", "audio": {"sample_rate": 22050}, "phoneme_type": phoneme_type,
              "alphabet": alphabet, "lang_code": "en-US",
              "phoneme_id_map": MAP if phoneme_map is None else phoneme_map, **NO_EXTRAS, **keys}
    return VoiceConfig.from_dict(config).tokenizer


@pytest.mark.parametrize("symbol, ids", [
    ("t̪", [20]),   # one token of two code points, as a phoneme list gives it
    ("ɐ̃", [10]),
    ("z", [30]),
])
def test_a_missing_phone_reads_as_the_closest_one(symbol, ids):
    assert _tokenizer().encode(["a", symbol, "a"]) == [10, *ids, 10]


def test_a_tie_goes_to_the_smaller_id():
    # g and ɡ are equally far from ɢ, and the larger id comes first in the map
    tokenizer = _tokenizer({"a": 10, "g": 25, "ɡ": 15})
    assert tokenizer.encode("ɢ") == [15]


@pytest.mark.parametrize("symbol", ["̃", "ʰ", "ː", "˥", "?", "X", "aɪ"])
def test_what_is_not_a_phone_is_dropped(symbol):
    tokenizer = _tokenizer()
    with patch("phoonnx.tokenizer.LOG.warning") as warning:
        assert tokenizer.encode(["a", symbol, "t"]) == [10, 20]
    assert warning.call_count == 1 and warning.call_args.args[0].endswith("dropping it")


def test_a_blank_token_stands_in_for_nothing():
    assert _tokenizer({"a": 10, "t": 20, "s": 30}, blank="t").encode(["t̪"]) == [30]


def test_a_symbol_with_no_id_stands_in_for_nothing():
    assert _tokenizer({"t": [], "d": 5}).encode(["t̪"]) == [5]


def test_the_closest_symbol_gives_all_its_ids():
    assert _tokenizer({"a": 10, "t": [20, 21]}).encode(["t̪", "a"]) == [20, 21, 10]


@pytest.mark.parametrize("phoneme_type, alphabet", [
    ("graphemes", "ipa"), ("unicode", "ipa"), ("leokani", "ipa"),
    ("espeak", "unicode"), ("cotovia", "cotovia"),
])
def test_a_voice_without_ipa_phones_drops_the_symbol(phoneme_type, alphabet):
    assert _tokenizer(phoneme_type=phoneme_type, alphabet=alphabet).encode(["a", "z", "t"]) == [10, 20]


def test_unknown_id_comes_before_the_closest_phone():
    tokenizer = TTSTokenizer(Vocabulary(char2idx=dict(MAP)), unknown_id=0, **{**NO_EXTRAS, "add_blank_word": False})
    tokenizer.closest = ClosestSymbols(tokenizer.vocabulary)
    assert tokenizer.encode("z") == [0]


def test_a_replacement_is_logged_once_and_still_counts_as_not_found():
    tokenizer = _tokenizer()
    with patch("phoonnx.util.LOG.warning") as warning:
        assert tokenizer.encode("zz") == [30, 30]
        assert tokenizer.encode("z") == [30]
    (line,), = [call.args for call in warning.call_args_list]
    assert "'z'" in line and "'s' (feature distance 0." in line
    # TTSVoice.with_frontend reads this set to refuse a frontend the voice cannot read
    assert tokenizer.not_found_characters == {"z"}


def test_the_decomposed_and_lowercase_forms_come_before_the_closest_phone():
    # ã is a + U+0303 in this map; the closest phone alone is a, without the nasal mark
    tokenizer = _tokenizer({"a": 10, "\u0303": 11, "o": 12, "t": 14})
    assert tokenizer.encode("\u00e3") == [10, 11]
    assert tokenizer.encode("\u00c3") == [10, 11]
    assert tokenizer.not_found_characters == set()


def test_phonematcher_is_not_imported_for_known_symbols():
    code = ("import sys\n"
            "from phoonnx.closest_symbol import ClosestSymbols\n"
            "from phoonnx.tokenizer import TTSTokenizer, Vocabulary\n"
            "t = TTSTokenizer(Vocabulary(char2idx={'a': 1}), False, False, False, False, False)\n"
            "t.closest = ClosestSymbols(t.vocabulary)\n"
            "assert t.encode('aa') == [1, 1]\n"
            "assert 'phonematcher' not in sys.modules\n")
    subprocess.run([sys.executable, "-c", code], check=True)


# six phones, of which training saw a, t, z and n
SIX = {"!": 1, "a": 10, "t": 20, "d": 30, "s": 40, "z": 50, "n": 60}
COUNTS = {"a": 7, "t": 5, "z": 1, "n": 9}


@pytest.mark.parametrize("symbol, of_six, of_trained", [
    ("ɗ", 30, 20),      # outside the map: d among all, t among the trained
    ("d", 30, 20),      # in the map, no count
    ("s", 40, 50),
    ("t", 20, 20),      # a count keeps the id
    ("!", 1, 1),        # punctuation keeps the id, with or without a count
])
def test_training_counts_limit_the_phones(symbol, of_six, of_trained):
    assert _tokenizer(SIX).encode(symbol) == [of_six]
    assert _tokenizer(SIX, phoneme_counts={}).encode(symbol) == [of_six]
    assert _tokenizer(SIX, phoneme_counts=COUNTS).encode(symbol) == [of_trained]


def test_an_untrained_phone_is_logged_once():
    tokenizer = _tokenizer(SIX, phoneme_counts=COUNTS)
    with patch("phoonnx.util.LOG.warning") as warning:
        assert tokenizer.encode("sss") == [50, 50, 50]
    (line,), = [call.args for call in warning.call_args_list]
    assert "'s'" in line and "has no training count" in line and "'z'" in line
    assert tokenizer.not_found_characters == set()


def test_counts_that_name_no_phone_leave_the_ids():
    assert _tokenizer(SIX, phoneme_counts={"!": 3}).encode("ds") == [30, 40]


def test_a_voice_without_ipa_phones_ignores_the_counts():
    assert _tokenizer(SIX, phoneme_type="graphemes", phoneme_counts=COUNTS).encode("ds") == [30, 40]


def test_a_precomposed_symbol_is_trained_when_its_parts_are():
    # Piper reads "ç" as "c" and U+0327, so training never counts "ç" itself
    config = {"piper_version": "1.5.0", "audio": {"sample_rate": 22050}, "language": {"code": "pt_PT"},
              "espeak": {"voice": "pt"},
              "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "c": [16], "s": [31], "̧": [140], "ç": [40]},
              "phoneme_counts": {"c": 3, "̧": 2, "s": 9}}
    assert VoiceConfig.from_dict(config).tokenizer.tokenize("ç") == [1, 0, 16, 0, 140, 0, 2]


def test_the_counts_stay_in_a_config_round_trip():
    config = {"phoonnx_version": "1.0", "audio": {"sample_rate": 22050}, "phoneme_type": "espeak",
              "alphabet": "ipa", "phoneme_id_map": SIX, "phoneme_counts": COUNTS, **NO_EXTRAS}
    native = VoiceConfig.from_dict(config).to_dict()
    assert native["phoneme_counts"] == COUNTS
    assert to_piper_config(native)["phoneme_counts"] == COUNTS
    assert VoiceConfig.from_dict(native).tokenizer.encode("s") == [50]
    assert "phoneme_counts" not in VoiceConfig.from_dict({**config, "phoneme_counts": {}}).to_dict()


# the map of the index voice kokoro/af_bella (misaki_en): each symbol with its id, "␠" for the space
KOKORO = """$0 ;1 :2 ,3 .4 !5 ?6 —9 …10 "11 (12 )13 “14 ”15 ␠16 ̃17 ʣ18 ʥ19 ʦ20 ʨ21 ᵝ22 ꭧ23 A24 I25 O31 Q33
S35 T36 W39 Y41 ᵊ42 a43 b44 c45 d46 e47 f48 h50 i51 j52 k53 l54 m55 n56 o57 p58 q59 r60 s61 t62 u63 v64 w65
x66 y67 z68 ɑ69 ɐ70 ɒ71 æ72 β75 ɔ76 ɕ77 ç78 ɖ80 ð81 ʤ82 ə83 ɚ85 ɛ86 ɜ87 ɟ90 ɡ92 ɥ99 ɨ101 ɪ102 ʝ103 ɯ110 ɰ111
ŋ112 ɳ113 ɲ114 ɴ115 ø116 ɸ118 θ119 œ120 ɹ123 ɾ125 ɻ126 ʁ128 ɽ129 ʂ130 ʃ131 ʈ132 ʧ133 ʊ135 ʋ136 ʌ138 ɣ139 ɤ140
χ142 ʎ143 ʒ147 ʔ148 ˈ156 ˌ157 ː158 ʰ162 ʲ164 ↓169 →171 ↗172 ↘173 ᵻ177"""


def test_a_misaki_voice_reads_the_closest_phone_and_never_a_capital_letter():
    char2idx = {t[0].replace("␠", " "): int(t[1:]) for t in KOKORO.split()}
    closest = _tokenizer(char2idx, phoneme_type="misaki_en").closest
    # ɝ is as close to ɚ (85) as to ɜ (87): the smaller id wins
    assert [closest.ids(s) for s in ["ɝ", "t̪", "ɫ", "ɱ", "ʍ"]] == [[85], [62], [54], [55], [65]]
    # "A" stands for eɪ and "W" for aʊ: neither a candidate nor a symbol to replace
    assert [closest.ids(s) for s in "AIOQSTWY"] == [None] * 8
