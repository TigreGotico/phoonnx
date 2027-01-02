"""The eSpeak corrections as a ``symbols`` hook, with the real engine and the real word list."""
import shutil

import pytest

from phoonnx.config import SynthesisConfig
from tests.runtime.test_hooks import voice

correct = pytest.importorskip("scriptconv_copyleft.espeak_corrections").correct
get_lang = pytest.importorskip("scriptconv_copyleft.phonemizers.mul").EspeakPhonemizer.get_lang
pytestmark = pytest.mark.skipif(not shutil.which("espeak-ng"), reason="needs the espeak-ng program")

PHONES = " .,?!abdefhijklmnopstuvwxzæðŋɐɑɔəɚɛɜɡɪɲɹɾʁʃʊʌʒθᵻˈˌː\u0303øœyɥ-"


def espeak_sounds(symbols, context):
    if not context.text or any(len(symbol) != 1 for symbol in symbols):
        return symbols
    return list(correct(context.text, "".join(symbols), get_lang(context.lang)))


espeak_sounds.point = "symbols"


def read(lang, text, *hooks):
    """The text of each utterance of *text*, and the phonemes of all of them without the stress marks."""
    speaker = voice(lang_code=lang, phoneme_type="espeak", alphabet="ipa", keep_punctuation=True, num_symbols=256,
                    phoneme_id_map={symbol: [number] for number, symbol in enumerate("_^$" + PHONES)})
    utterances = list(speaker.prepare(text, SynthesisConfig(hooks=hooks)))
    phonemes = "".join(symbol for utterance in utterances for symbol in utterance.symbols)
    return [utterance.text for utterance in utterances], phonemes.replace("ˈ", "").replace("ˌ", "")


@pytest.mark.parametrize("lang, text, misread, right", [
    ("en-US", "My husband, Tom.", "hʌsbənd", "hʌzbənd"),
    ("en-GB", "My husband, Tom.", "hʌsbənd", "hʌzbənd"),
    ("en-US", "The 21 algorithms.", "ælɡɚɹɪθəmz", "ælɡɚɹɪðəmz"),
    ("en-US", "He left. My husband is abysmal.", "ɐbɪsməl", "ɐbɪzməl"),
])
def test_the_hook_corrects_what_espeak_misreads(lang, text, misread, right):
    texts, plain = read(lang, text)
    corrected_texts, corrected = read(lang, text, espeak_sounds)
    assert misread in plain
    assert right in corrected and misread not in corrected
    assert corrected_texts == texts


def test_the_hook_changes_no_other_language():
    assert read("fr-FR", "Il a cent ans.", espeak_sounds) == read("fr-FR", "Il a cent ans.")
