"""An IPA voice whose map lacks an r-coloured vowel reads the closest phone its
own map holds.

Each test expects ids read straight from the voice's map, in a spelling written
out by hand. The ARPABET text is converted with the default scriptconv table, in
which ER is ɝ and ER0 and AXR are ɚ.
"""
import types
from unittest.mock import patch

import pytest
from scriptconv.phonemizers.base import BasePhonemizer

from phoonnx.closest_symbol import ClosestSymbols, reads_ipa_phones
from phoonnx.config import Alphabet, PhonemeType, SynthesisConfig
from phoonnx.tokenizer import TTSTokenizer, Vocabulary
from phoonnx.voice import TTSVoice

CONSONANTS = "hbt"
# Rows of the English voice index, by what the map holds beyond CONSONANTS.
ESPEAK_NO_RHOTIC = "ɜəɛɹrɚ"     # piper espeak voices: no ɝ
GLOWTTS_NO_NURSE = "əɛɹɚ"       # gruut GlowTTS voices: no ɝ, ɜ or r
MISAKI_NO_RHOTICS = "ɜəɛɹr"     # 3 of the 43 misaki voices: no ɝ or ɚ
FULL_RHOTICS = "ɜəɛɹrɝɚ"


def _voice(symbols, phonemizer=None, phoneme_type=None):
    # The ids are spaced and start high, so an id cannot equal its position.
    phoneme_map = {s: 100 + 7 * i for i, s in enumerate(CONSONANTS + symbols)}
    tokenizer = TTSTokenizer(Vocabulary(char2idx=phoneme_map),
                             add_blank_char=False, add_blank_word=False,
                             use_eos_bos=False, blank_at_end=False, blank_at_start=False)
    # what VoiceConfig sets on the tokenizer of a voice of IPA phones
    if reads_ipa_phones("ipa", (phoneme_type or PhonemeType.GRUUT).value):
        tokenizer.closest = ClosestSymbols(tokenizer.vocabulary)
    voice = TTSVoice.__new__(TTSVoice)
    voice.phonemizer = phonemizer or _FixedPhonemizer("")
    voice.config = types.SimpleNamespace(phonemizer_identity_by_lang={}, lang_code="en-US", lang_id_map={}, phonemizer_lang=None, alphabet=Alphabet.IPA, text_casing="ignore",
                                         phoneme_type=phoneme_type, add_diacritics=False,
                                         diacritizer_model=None, tokenizer=tokenizer)
    voice.adapter = types.SimpleNamespace(takes_symbols=True, READS_TEXT=False)
    voice._frontend = voice._frontend_key = voice._frontend_phonemizer = None
    return voice, phoneme_map


def _ids(voice, text, src=Alphabet.ARPA):
    syn_config = SynthesisConfig(input_alphabet=None if src == Alphabet.GRAPHEMES else src)
    return [list(utterance.ids) for utterance in voice.prepare(text, syn_config)]


def _spelled(phoneme_map, spelling):
    return [[phoneme_map[c] for c in spelling]]


@pytest.mark.parametrize("arpa, symbols, spelling, missing", [
    ("HH ER1 T", ESPEAK_NO_RHOTIC, "hɜt", {"ɝ"}),     # ɜ and ɚ are as close, ɜ has the smaller id
    ("HH ER2 T", ESPEAK_NO_RHOTIC, "hɜt", {"ɝ"}),
    ("HH ER T", MISAKI_NO_RHOTICS, "hɜt", {"ɝ"}),
    ("HH ER1 T", GLOWTTS_NO_NURSE, "hɚt", {"ɝ"}),
    ("HH ER1 T", "əɹ", "hət", {"ɝ"}),
    ("B ER0", MISAKI_NO_RHOTICS, "bə", {"ɚ"}),
    ("B AXR", MISAKI_NO_RHOTICS, "bə", {"ɚ"}),
    ("HH ER1 T B ER0", MISAKI_NO_RHOTICS, "hɜtbə", {"ɝ", "ɚ"}),
])
def test_missing_rhotic_reads_the_closest_phone(arpa, symbols, spelling, missing):
    voice, phoneme_map = _voice(symbols)
    assert _ids(voice, arpa) == _spelled(phoneme_map, spelling)
    assert voice.tokenizer.not_found_characters == missing


@pytest.mark.parametrize("phoneme_type, spelling", [
    (PhonemeType.ESPEAK, "hɜt"),
    (PhonemeType.MISAKI_EN, "ht"),      # misaki codes are not IPA phones: dropped
    (PhonemeType.MISAKI, "ht"),
    (PhonemeType.GRUUT, "hɜt"),
    (PhonemeType.GORUUT, "hɜt"),
    (None, "hɜt"),
])
def test_stressed_vowel_by_training_phonemizer(phoneme_type, spelling):
    voice, phoneme_map = _voice("ɜːəɛɹɚ", phoneme_type=phoneme_type)
    assert _ids(voice, "HH ER1 T") == _spelled(phoneme_map, spelling)


def test_espeak_voice_without_the_long_mark_reads_the_closest_phone():
    voice, phoneme_map = _voice(ESPEAK_NO_RHOTIC, phoneme_type=PhonemeType.ESPEAK)
    assert _ids(voice, "HH ER1 T") == _spelled(phoneme_map, "hɜt")


def test_espeak_voice_reads_the_unstressed_vowel_as_schwa():
    voice, phoneme_map = _voice("ɜːəɛɹ", phoneme_type=PhonemeType.ESPEAK)
    assert _ids(voice, "B ER0") == _spelled(phoneme_map, "bə")


@pytest.mark.parametrize("arpa, spelling", [
    ("HH ER1 T", "hɝt"),
    ("B ER0", "bɚ"),
    ("B AXR", "bɚ"),
])
def test_voice_with_the_symbol_keeps_it(arpa, spelling):
    voice, phoneme_map = _voice(FULL_RHOTICS)
    assert _ids(voice, arpa) == _spelled(phoneme_map, spelling)


def test_voice_with_one_rhotic_reads_the_other_as_it():
    voice, phoneme_map = _voice("ɝəɹ")
    assert _ids(voice, "HH ER1 T B ER0") == _spelled(phoneme_map, "hɝtbɝ")


@pytest.mark.parametrize("arpa, symbols, missing, spelling", [
    ("HH ER1 T", "ɜɛ", "ɝ", "hɜt"),
    ("HH ER1 T", "ɹɛ", "ɝ", "hɛt"),     # a plain vowel, not the r sound
    ("B ER0", "ɜɹ", "ɚ", "bɜ"),
])
def test_no_rhotic_vowel_reads_a_plain_vowel(arpa, symbols, missing, spelling):
    voice, phoneme_map = _voice(symbols)
    with patch("phoonnx.closest_symbol.LOG.warning") as warning:
        ids = _ids(voice, arpa)
    assert ids == _spelled(phoneme_map, spelling)
    assert voice.tokenizer.not_found_characters == {missing}
    assert warning.call_count == 1 and repr(missing) in warning.call_args.args[0]


class _FixedPhonemizer(BasePhonemizer):
    """Gives the same IPA for any text, in the shape of a real backend."""

    def __init__(self, ipa):
        super().__init__(Alphabet.IPA)
        self.ipa = ipa

    def phonemize_string(self, text, lang):
        return self.ipa


def test_phonemizer_output_reads_the_closest_phone():
    """The stand-in is at the id lookup, so it serves plain text too."""
    voice, phoneme_map = _voice(ESPEAK_NO_RHOTIC, phonemizer=_FixedPhonemizer("hɝt"))
    assert _ids(voice, "hurt", src=Alphabet.GRAPHEMES) == _spelled(phoneme_map, "hɜt")
    assert voice.tokenizer.not_found_characters == {"ɝ"}


def test_ipa_input_reads_the_closest_phone():
    voice, phoneme_map = _voice(ESPEAK_NO_RHOTIC)
    assert _ids(voice, "hɝt", src=Alphabet.IPA) == _spelled(phoneme_map, "hɜt")
    assert voice.tokenizer.not_found_characters == {"ɝ"}


def test_tokenizer_without_a_phoneme_map_is_left_alone():
    """A tokenizer that is not a TTSTokenizer has no phoneme map, and it reads ɝ as text."""
    voice, _ = _voice(ESPEAK_NO_RHOTIC)
    seen = []
    voice.config.tokenizer = types.SimpleNamespace(tokenize=lambda p: seen.append(p) or [1])
    assert _ids(voice, "HH ER1 T") == [[1]]
    assert seen == [list("hɝt")]
