"""The eSpeak corrections as a ``symbols`` hook: the code of ``docs/hooks.md``, the real engine and the real word list."""
import re
import shutil
from pathlib import Path

import pytest

from phoonnx.config import SynthesisConfig
from phoonnx.errors import HookError
from tests.runtime.test_hooks import voice

pytest.importorskip("scriptconv_copyleft.espeak_corrections.en")  # the releases before the English words have no such module
pytestmark = pytest.mark.skipif(not shutil.which("espeak-ng"), reason="needs the espeak-ng program")

PAGE = Path(__file__).resolve().parents[2] / "docs" / "hooks.md"
PHONES = " .,?!abdefhijklmnopstuvwxzæðŋɐɑɒɔəɚɛɜɡɪɲɹɾʁʃʊʌʒθᵻˈˌː\u0303øœyɥ-"


def hook_of_the_page():
    """The hook of the section of the page on eSpeak, run as it is written there."""
    section = PAGE.read_text(encoding="utf-8").split("### English words that eSpeak misreads\n")[1]
    names = {"SynthesisConfig": SynthesisConfig}
    exec(re.search(r"```text\n(.*?)```", section, re.DOTALL).group(1), names)
    return names["espeak_sounds"]


espeak_sounds = hook_of_the_page()


def read(lang, text, *hooks, phones=PHONES, **config):
    """The text of each utterance of *text*, and the phonemes of all of them without the stress marks."""
    speaker = voice(**{"lang_code": lang, "phoneme_type": "espeak", "alphabet": "ipa", "keep_punctuation": True,
                       "num_symbols": 256, **config,
                       "phoneme_id_map": {symbol: [number] for number, symbol in enumerate("_^$" + phones)}})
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


@pytest.mark.parametrize("lang, text", [("de-DE", "Mein Mann ist da."), ("en-AU", "My husband, Tom.")])
def test_the_hook_changes_nothing_for_a_voice_of_espeak_with_no_words(lang, text):
    assert read(lang, text, espeak_sounds) == read(lang, text)


def test_the_hook_takes_the_language_that_espeak_reads_with():
    text = "Mister Conley, my husband, has apnea."
    config = {"phonemizer_lang": "en"}
    assert read("en-US", text, espeak_sounds, **config) == read("en-US", text, **config)
    config = {"phonemizer_lang": "en-GB"}
    assert "kɒnl" not in read("en-GH", text, **config)[1]
    assert "kɒnl" in read("en-GH", text, espeak_sounds, **config)[1]


def test_the_hook_leaves_the_symbols_of_another_phonemizer():
    config = {"phoneme_type": "unicode", "alphabet": "unicode"}
    assert read("en-US", "my husband.", espeak_sounds, **config) == read("en-US", "my husband.", **config)


def test_a_correction_with_a_symbol_that_the_voice_lacks_is_an_error():
    with pytest.raises(HookError, match="ɒ"):
        read("en-GB", "Mister Conley has apnea.", espeak_sounds, phones=PHONES.replace("ɒ", ""))
