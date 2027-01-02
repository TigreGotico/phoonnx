"""A clause mark with no space after it keeps two kab-DZ words apart (issue 1209).

The frontend matches the index voice OpenVoiceOS/phoonnx_kab-DZ_miro_o2i:
phoneme_type orthography2ipa, keep_punctuation false.
"""
import pytest

from phoonnx.config import _voice_phonemizer, voice_frontend


@pytest.fixture(scope="module")
def frontend():
    return voice_frontend(_voice_phonemizer("orthography2ipa", keep_punctuation=False), "kab-DZ")


def phonemes(frontend, text):
    return "".join(frontend.phonemize_flat(text))


@pytest.mark.parametrize("mark", [",", ";", ":", ".", "!", "?"])
def test_a_word_break_survives_a_removed_clause_mark(frontend, mark):
    text = f"isental{mark}asemres"
    assert phonemes(frontend, text) == "isəntæl æsəmrəs"
    assert phonemes(frontend, text) == phonemes(frontend, f"isental{mark} asemres")


def test_the_word_after_a_colon_keeps_its_initial_spirant(frontend):
    assert phonemes(frontend, "inna-asen:Tumnem") == "ɪnːæ æsən θʊmnəm"
