"""``TTSVoice.correct_readings`` mends what eSpeak misreads, and a voice that does not ask gets the phonemes of eSpeak."""
import shutil
import types

import pytest
from scriptconv import frontend as scriptconv_frontend
from scriptconv.phonemizers.base import BasePhonemizer

from phoonnx.config import Alphabet, PhonemeType, voice_frontend
from phoonnx.voice import TTSVoice

needs_corrections = pytest.mark.skipif(not hasattr(scriptconv_frontend, "espeak_corrections"),
                                       reason="needs a scriptconv with espeak_corrections")
needs_espeak = pytest.mark.skipif(not shutil.which("espeak-ng"), reason="needs the espeak-ng program")


class _Echo(BasePhonemizer):
    """Reads each letter of a text as one symbol."""

    def phonemize_string(self, text, lang):
        return text


def _voice(lang, phoneme_type=PhonemeType.ESPEAK, phonemizer=None):
    voice = TTSVoice.__new__(TTSVoice)
    voice.phonemizer = phonemizer or _Echo()
    voice.config = types.SimpleNamespace(phoneme_type=phoneme_type, alphabet=Alphabet.IPA, lang_code=lang,
                                         phonemizer_lang=None, text_casing="ignore")
    for name in ("_frontend", "_frontend_key", "_frontend_phonemizer", "_pinned_frontend"):
        setattr(voice, name, None)
    return voice


def _read(voice, text):
    return "".join(voice.frontend.phonemize_flat(text))


def test_a_voice_gets_the_phonemes_of_the_engine_by_default():
    voice = _voice("fr-FR")
    assert voice.correct_readings is False
    assert _read(voice, "Allez-y") == "Allez-y"


@needs_corrections
def test_the_switch_reaches_the_next_text_and_goes_off_again():
    voice = _voice("fr-FR")
    before = _read(voice, "Allez-y")
    voice.correct_readings = True
    assert _read(voice, "Allez-y") == "Allez-zy" != before
    voice.correct_readings = False
    assert _read(voice, "Allez-y") == before


@needs_corrections
@pytest.mark.parametrize("phoneme_type", [PhonemeType.MISAKI, PhonemeType.UNICODE])
def test_another_phonemizer_takes_no_corrections_of_espeak(phoneme_type):
    voice = _voice("fr-FR", phoneme_type)
    voice.correct_readings = True
    assert _read(voice, "Allez-y") == "Allez-y"


def test_a_scriptconv_without_the_step_names_what_is_missing(monkeypatch):
    monkeypatch.delattr(scriptconv_frontend, "espeak_corrections", raising=False)
    voice = _voice("fr-FR")
    voice.correct_readings = True
    with pytest.raises(ImportError, match="correct_readings"):
        voice.frontend


def test_a_frontend_with_no_corrections_needs_no_new_scriptconv(monkeypatch):
    seen = {}
    monkeypatch.setattr("phoonnx.config.FrontendConfig", lambda **options: seen.update(options))
    monkeypatch.setattr("phoonnx.config.TextFrontend", lambda config, backend: None)
    voice_frontend(_Echo(), "fr-FR")
    assert "corrections" not in seen


@needs_corrections
@needs_espeak
@pytest.mark.parametrize("lang, text, misread, right", [
    ("fr-FR", "Il a cent ans.", "sɑ̃ ɑ̃", "sɑ̃ tɑ̃"), ("en-US", "She read a book.", "ɹiːd", "ɹɛd"),
])
def test_the_real_engine_reads_right_with_the_switch(lang, text, misread, right):
    from scriptconv_copyleft.phonemizers.mul import EspeakPhonemizer

    def bare(voice):
        return _read(voice, text).replace("ˈ", "").replace("ˌ", "")

    voice = _voice(lang, phonemizer=EspeakPhonemizer())
    assert misread in bare(voice)
    voice.correct_readings = True
    assert right in bare(voice)
