"""The eSpeak corrections as a ``text`` and a ``symbols`` hook, with the real engine and the real word lists."""
import shutil

import pytest

from phoonnx.config import SynthesisConfig
from tests.runtime.test_hooks import voice

corrections = pytest.importorskip("scriptconv_copyleft.espeak_corrections")
get_lang = pytest.importorskip("scriptconv_copyleft.phonemizers.mul").EspeakPhonemizer.get_lang
pytestmark = pytest.mark.skipif(not shutil.which("espeak-ng"), reason="needs the espeak-ng program")

PHONES = " .,?!abdefhijklmnopstuvwxzæðŋɐɑɔəɚɛɜɡɪɲɹɾʁʃʊʌʒθᵻˈˌː\u0303øœyɥ-"


def espeak_spelling(text, context):
    return corrections.respell(text, get_lang(context.lang))


espeak_spelling.point = "text"


def espeak_sounds(symbols, context):
    if not context.text or any(len(symbol) != 1 for symbol in symbols):
        return symbols
    return list(corrections.correct(context.text, "".join(symbols), get_lang(context.lang)))


espeak_sounds.point = "symbols"


def read(lang, text, *hooks):
    """The phonemes of *text* without its stress marks."""
    speaker = voice(lang_code=lang, phoneme_type="espeak", alphabet="ipa", keep_punctuation=True, num_symbols=256,
                    phoneme_id_map={symbol: [number] for number, symbol in enumerate("_^$" + PHONES)})
    symbols = [symbol for u in speaker.prepare(text, SynthesisConfig(hooks=hooks)) for symbol in u.symbols]
    return "".join(symbols).replace("ˈ", "").replace("ˌ", "")


@pytest.mark.parametrize("lang, text, misread, right", [
    ("fr-FR", "Il a cent ans.", "sɑ̃ ɑ̃", "sɑ̃ tɑ̃"),
    ("en-US", "She read a book.", "ɹiːd", "ɹɛd"),
    ("en-US", "My husband, Tom.", "hʌsbənd", "hʌzbənd"),
    ("en-GB", "My husband, Tom.", "hʌsbənd", "hʌzbənd"),
])
def test_the_hooks_correct_what_espeak_misreads(lang, text, misread, right):
    assert misread in read(lang, text)
    assert right in read(lang, text, espeak_spelling, espeak_sounds)


def test_a_word_that_no_spelling_can_fix_needs_the_symbols_hook():
    assert "hʌzbənd" not in read("en-US", "My husband, Tom.", espeak_spelling)
