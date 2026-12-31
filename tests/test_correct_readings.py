"""``TTSVoice.correct_readings`` mends what eSpeak misreads, and a voice that does not ask gets the phonemes of eSpeak."""
import shutil
import types
from unittest.mock import patch

import numpy as np
import pytest
from scriptconv import frontend as scriptconv_frontend
from scriptconv.phonemizers.base import BasePhonemizer

from phoonnx.config import Alphabet, AudioPost, PhonemeType, SynthesisConfig, VoiceConfig, voice_frontend
from phoonnx.engines import get_adapter
from phoonnx.pauses import VERSE_LINE_END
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


VERSE = "Maître Corbeau, sur un arbre,\nTenait un fromage\nMaître Renard."


def _verse_as_read(phoneme_type, by_lang=None, language=None):
    """:data:`VERSE` as it reaches the phonemizer, for a voice with the switch on and pauses."""
    symbols = {"_": [0], "^": [1], "$": [2], "a": [3]}
    config = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": phoneme_type, "alphabet": "ipa",
              "lang_code": "fr-FR", "audio": {"sample_rate": 16000}, "lang_id_map": {"und": 0, "fr-FR": 1, "ca": 2},
              "phonemizer_identity_by_lang": {name: {"backend": backend, "distribution": backend, "version": "1.0",
                                                     "lang": name, "revision": "r1", "frontend": None}
                                              for name, backend in (by_lang or {}).items()},
              "phoneme_id_map": symbols}
    seen = []

    class _Recorder(_Echo):
        def phonemize_string(self, text, lang):
            seen.append(text)
            return "a"

    with patch("phoonnx.language_readers._voice_phonemizer", side_effect=lambda *a, **k: _Recorder()), \
            patch("phoonnx.language_readers.check_provenance"), patch("phoonnx.voice.check_provenance"):
        voice = TTSVoice(session=None, config=VoiceConfig.from_dict(config), adapter=get_adapter("vits"),
                         phonemizer=_Recorder())
        voice.correct_readings = True
        voice._infer = lambda *a, **k: (np.ones(1600, np.float32), None)
        list(voice.synthesize(VERSE, SynthesisConfig(language=language, audio=AudioPost(pauses="natural"))))
    return " ".join(seen)


@needs_corrections
@pytest.mark.parametrize("phoneme_type, by_lang, language", [
    ("espeak", None, None), ("unicode", {"ca": "espeak"}, "ca"), ("espeak", {"ca": "orthography2ipa"}, "fr-FR"),
])
def test_the_corrections_get_the_line_ends_of_a_verse(phoneme_type, by_lang, language):
    assert _verse_as_read(phoneme_type, by_lang, language).count(VERSE_LINE_END) == 3


@pytest.mark.parametrize("phoneme_type, by_lang, language", [
    ("unicode", None, None), ("unicode", {"ca": "espeak"}, "fr-FR"),
    pytest.param("espeak", {"ca": "orthography2ipa"}, "ca", marks=needs_corrections),
])
def test_a_phonemizer_without_corrections_gets_no_mark_in_a_verse(phoneme_type, by_lang, language):
    """The mark would also hide the end of the second line, which takes a full stop and so ends a chunk."""
    read = _verse_as_read(phoneme_type, by_lang, language)
    assert VERSE_LINE_END not in read and "fromage" in read and "fromage\n" not in read
