"""TTSVoice takes text to phonemes through scriptconv's TextFrontend.

The contract (``speech-stack-contract.md``, section phoonnx) says: "``TTSVoice``
builds one ``TextFrontend`` at load, and maps ``SynthesisConfig`` overrides to
``Stages`` for each call." The frontend runs inline blocks, normalisation of the
whole text, sentences, diacritization and the backend, in that order.

The diacritizer is replaced with a recorder, so no model is needed. Every
expected value comes from a function outside the voice text path: phoonnx's own
normaliser, a backend called alone, or hand-written symbols.
"""
import json
import os
import tempfile
import types
import unittest
import warnings
from dataclasses import replace
from unittest.mock import MagicMock, patch

import scriptconv.diacritics as scd
from scriptconv.frontend import Stages
from scriptconv.phonemizers.base import GraphemePhonemizer, UnicodeCodepointPhonemizer
from scriptconv_copyleft.phonemizers.mul import EspeakPhonemizer
from scriptconv.phonemizers.shami import ShamiPhonemizer

from phoonnx.config import (Alphabet, PhonemeType, SynthesisConfig, VoiceConfig,
                            get_conversion, get_phonemizer)
from phoonnx.engines import get_adapter
from phoonnx.util import normalize
from phoonnx.version import VERSION_MAJOR
from phoonnx.voice import TTSVoice

ARABIC_DIGITS = "عندي 3 قطط."


class _RecordingDiacritizer:
    """Stands for text2tashkeel: records each text and adds one fatha."""

    def __init__(self, seen):
        self.seen = seen

    def diacritize(self, text):
        self.seen.append(text)
        return text + "َ"


def _recording_tashkeel(seen):
    return patch.object(scd, "_tashkeel", lambda *_, **__: _RecordingDiacritizer(seen))


def _voice(lang, phoneme_type=PhonemeType.UNICODE, alphabet=Alphabet.UNICODE,
           add_diacritics=False, keep_punctuation=False, diacritizer_model=None):
    config = VoiceConfig(num_symbols=1, num_speakers=1, num_langs=1, sample_rate=22050,
                         lang_code=lang, phoneme_type=phoneme_type, alphabet=alphabet,
                         phonemizer_model=None, add_diacritics=add_diacritics,
                         keep_punctuation=keep_punctuation, diacritizer_model=diacritizer_model)
    voice = TTSVoice(config=config, session=MagicMock(), adapter=MagicMock())
    voice.config.tokenizer = types.SimpleNamespace(
        tokenize=lambda phonemes: list(range(len(phonemes))),
        tokenize_with_streams=lambda phonemes, streams: (list(range(len(phonemes))), streams))
    return voice


def _prepared(voice, text, syn_config=None):
    """The utterances of one synthesis call, before the user's phonetic spellings."""
    return list(voice.prepare(text, replace(syn_config or SynthesisConfig(), phonetic_spellings=False)))


def _synthesis_phonemes(voice, text, syn_config=None):
    return [None if utterance.symbols is None else list(utterance.symbols)
            for utterance in _prepared(voice, text, syn_config)]


class TestStageOrder(unittest.TestCase):
    """Normalisation runs before diacritization, as training runs it."""

    def test_digits_reach_the_diacritizer_as_words(self):
        voice = _voice("ar", add_diacritics=True)
        seen = []
        with _recording_tashkeel(seen):
            _synthesis_phonemes(voice, ARABIC_DIGITS)
        self.assertEqual(seen, [normalize(ARABIC_DIGITS, "ar")])
        self.assertNotIn("3", seen[0])

    def test_an_inline_block_never_reaches_the_diacritizer(self):
        voice = _voice("ar", add_diacritics=True)
        seen = []
        with _recording_tashkeel(seen):
            phonemes = _synthesis_phonemes(voice, "عندي [[ab]] قطط.")
        self.assertEqual(seen, ["عندي", "قطط."])
        self.assertEqual(phonemes, [list("عنديَ") + [" ", "a", "b", " "], list("قططَ")])

    def test_the_reference_path_runs_no_diacritizer(self):
        voice = _voice("ar", add_diacritics=True)
        seen = []
        with _recording_tashkeel(seen):
            phonemes = voice.phonemize(ARABIC_DIGITS)
        self.assertEqual(seen, [])
        self.assertEqual(phonemes, [list(normalize("عندي 3 قطط", "ar"))])


class TestInlineBlocks(unittest.TestCase):
    """A block is the shortest ``[[...]]`` on one line, at the place it starts."""

    def test_text_after_an_unclosed_block_is_read(self):
        voice = _voice("en")
        self.assertEqual(voice.phonemize("[[x] y"), [["x", " ", "y"]])

    def test_two_blocks_with_a_space_between_are_one_sentence(self):
        voice = _voice("en")
        # scriptconv puts one space around a block (scriptconv #236).
        self.assertEqual(voice.phonemize("[[a]] [[b]]"), [["a", " ", "b"]])
        self.assertEqual(_synthesis_phonemes(voice, "[[a]] [[b]]"), [["a", " ", "b"]])


def _spy_on_hook(voice):
    """Replace the voice's normalisation hook with a spy that still calls it."""
    spy = MagicMock(side_effect=voice.phonemizer.normalizer)
    voice.phonemizer.normalizer = spy
    return spy


class _TextAdapter(type(get_adapter("vits"))):
    """An engine that reads text: it records what ``encode_text`` receives."""

    def __init__(self):
        super().__init__()
        self.texts = []

    def encode_text(self, text, voice, syn_config):
        self.texts.append(text)
        return [[1]]


def _encoded_text(voice, text, syn_config=None):
    """The text that a text-token engine receives from one synthesis call."""
    voice.adapter = _TextAdapter()
    _prepared(voice, text, syn_config)
    assert len(voice.adapter.texts) == 1
    return voice.adapter.texts[0]


class TestTextTokenEngines(unittest.TestCase):
    """An engine that reads text gets it after normalisation and diacritization."""

    def test_encode_text_gets_digits_as_words(self):
        voice = _voice("en", PhonemeType.GRAPHEMES, Alphabet.GRAPHEMES)
        text = "I have 5 cats"
        self.assertEqual(_encoded_text(voice, text), normalize(text, "en"))
        self.assertNotIn("5", normalize(text, "en"))

    def test_digits_reach_the_diacritizer_as_words(self):
        voice = _voice("ar", PhonemeType.GRAPHEMES, Alphabet.GRAPHEMES, add_diacritics=True)
        seen = []
        with _recording_tashkeel(seen):
            encoded = _encoded_text(voice, ARABIC_DIGITS)
        self.assertEqual(seen, [normalize(ARABIC_DIGITS, "ar")])
        self.assertEqual(encoded, normalize(ARABIC_DIGITS, "ar") + "َ")

    def test_a_per_call_setting_wins_over_the_voice(self):
        voice = _voice("ar", PhonemeType.GRAPHEMES, Alphabet.GRAPHEMES, add_diacritics=True)
        seen = []
        with _recording_tashkeel(seen):
            encoded = _encoded_text(voice, ARABIC_DIGITS, SynthesisConfig(stages=Stages(diacritize=False)))
        self.assertEqual(seen, [])
        self.assertEqual(encoded, normalize(ARABIC_DIGITS, "ar"))

    def test_a_caller_switches_the_hook_off(self):
        voice = _voice("en", PhonemeType.GRAPHEMES, Alphabet.GRAPHEMES)
        text = "I have 5 cats"
        stages = voice._stages(SynthesisConfig())
        self.assertEqual(_encoded_text(voice, text), normalize(text, "en"))
        self.assertEqual(voice.frontend.prepare(text, Stages(normalize=False)), text)
        self.assertEqual(voice.frontend.phonemize(text, Stages(normalize=False)),
                         GraphemePhonemizer().phonemize(text, "en"))
        self.assertEqual(voice.frontend.prepare(text, stages), normalize(text, "en"))


class TestGraphemeVoices(unittest.TestCase):
    """A grapheme voice on the default adapter normalises once, before the diacritizer."""

    def test_digits_reach_the_diacritizer_as_words(self):
        voice = _voice("ar", PhonemeType.GRAPHEMES, Alphabet.GRAPHEMES, add_diacritics=True)
        voice.adapter = get_adapter("vits")
        phonemes = []
        voice.config.tokenizer = types.SimpleNamespace(tokenize=lambda symbols: phonemes.append(symbols) or [0])
        text = "عندي 3 قطط"
        diacritized = []
        spy = _spy_on_hook(voice)
        with _recording_tashkeel(diacritized):
            _synthesis_phonemes(voice, text)
        self.assertEqual(diacritized, [normalize(text, "ar")])
        self.assertEqual([c.args[0] for c in spy.call_args_list], [text])
        self.assertEqual(phonemes, GraphemePhonemizer().phonemize(normalize(text, "ar") + "َ", "ar"))


class TestPerCallSettings(unittest.TestCase):
    """A setting in ``SynthesisConfig`` wins over the voice's own."""

    def test_a_per_call_diacritizer_runs_on_a_voice_without_one(self):
        voice = _voice("ar")
        text = "عندي 3 قطط"
        seen = []
        with _recording_tashkeel(seen):
            phonemes = _synthesis_phonemes(voice, text, SynthesisConfig(stages=Stages(diacritize=True)))
        self.assertEqual(seen, [normalize(text, "ar")])
        self.assertEqual(phonemes, [list(normalize(text, "ar") + "َ")])

    def test_a_per_call_diacritizer_model_wins_over_the_voice_model(self):
        voice = _voice("ar", add_diacritics=True, diacritizer_model="voice-model")
        models = []

        def tashkeel(model=None, waqf=False):
            models.append(model)
            return _RecordingDiacritizer([])

        with patch.object(scd, "_tashkeel", tashkeel):
            _synthesis_phonemes(voice, "قطط", SynthesisConfig(stages=Stages(diacritizer_model="call-model")))
            _synthesis_phonemes(voice, "قطط")
        self.assertEqual(models, ["call-model", "voice-model"])


class TestNormaliser(unittest.TestCase):
    """The voice's normaliser is phoonnx's own, chosen by phoneme type."""

    def test_espeak_keeps_contractions_and_expands_digits(self):
        voice = _voice("en-US", PhonemeType.ESPEAK, Alphabet.IPA)
        text = "I don't have 5 cats"
        expected = EspeakPhonemizer().phonemize(normalize(text, "en-US", expand_contractions=False), "en-US")
        self.assertEqual(_synthesis_phonemes(voice, text), expected)

    def test_the_normaliser_reads_the_whole_text_before_the_sentence_split(self):
        voice = _voice("en")
        seen = []
        voice.phonemizer.normalizer = lambda text, lang: seen.append(text) or text
        self.assertEqual(_synthesis_phonemes(voice, "ab. cd."), [list("ab"), list("cd")])
        self.assertEqual(seen, ["ab. cd."])

    def test_a_shami_voice_runs_the_hook(self):
        voice = _voice("ar", PhonemeType.SHAMI, Alphabet.IPA)
        text = "عندي 12 قطة"
        self.assertEqual(_synthesis_phonemes(voice, text, SynthesisConfig(stages=Stages(diacritize=False))),
                         ShamiPhonemizer().phonemize(_shami_normalize(text), "ar"))
        self.assertNotEqual(_shami_normalize(text), text)

    def test_a_shami_voice_diacritizes_the_normalised_sentence(self):
        voice = _voice("ar", PhonemeType.SHAMI, Alphabet.IPA, add_diacritics=True)
        text, marked = "عندي 12 قطة", "عِنْدِي اثنا عشر قِطَّة"
        with patch("scriptconv.frontend.diacritize", return_value=marked) as diacritize:
            phonemes = _synthesis_phonemes(voice, text)
        self.assertEqual(diacritize.call_args.args[0], _shami_normalize(text))
        self.assertEqual(phonemes, ShamiPhonemizer().phonemize(marked, "ar"))


def _shami_normalize(text):
    """*text* as text2spoken reads it for Shami: each script run in the language Shami names for it."""
    from text2spoken import FrozenMap, NormalizationParams, normalize
    params = NormalizationParams(script_languages=FrozenMap(ShamiPhonemizer().script_languages))
    return normalize(text, "ar", params=params)


class _OwnsNormalisation(UnicodeCodepointPhonemizer):
    """A backend that reads digits itself, with a reading the hook never gives."""

    owned_stages = frozenset({"normalize"})

    def phonemize_string(self, text, lang):
        return super().phonemize_string(text.replace("5", "cinco"), lang)


class TestLazySegments(unittest.TestCase):
    """The text path reads sentences as the caller asks for them, so the first audio waits for no more."""

    def test_the_backend_reads_only_the_first_sentence_before_the_first_utterance(self):
        voice = _voice("en")
        read = []
        phonemize_string = voice.phonemizer.phonemize_string
        voice.phonemizer.phonemize_string = lambda text, lang: read.append(text) or phonemize_string(text, lang)
        utterances = voice.prepare("One. Two. Three. Four. Five.", SynthesisConfig())
        first = next(iter(utterances))
        self.assertEqual("".join(first.symbols), "One")
        self.assertEqual(read, ["One"])
        list(utterances)
        self.assertEqual(read, ["One", "Two", "Three", "Four", "Five"])


class TestOwnedNormalisation(unittest.TestCase):
    """A backend that names ``normalize`` in ``owned_stages`` reads the text as written."""

    def _voice(self, phoneme_type, alphabet):
        """A voice whose backend is swapped after its frontend is built, as TTSModelInfo.load does.

        The new backend keeps the same hook, a spy, so only ``owned_stages`` differs.
        """
        voice = _voice("en", phoneme_type, alphabet)
        spy = _spy_on_hook(voice)
        self.assertIs(voice.frontend.config.normalizer, spy)
        backend = _OwnsNormalisation()
        backend.normalizer = spy
        voice.phonemizer = backend
        return voice, spy

    def test_a_phoneme_voice_skips_the_hook(self):
        voice, spy = self._voice(PhonemeType.UNICODE, Alphabet.UNICODE)
        text = "I have 5 cats"
        phonemes = _synthesis_phonemes(voice, text)
        spy.assert_not_called()
        self.assertEqual(phonemes, _OwnsNormalisation().phonemize(text, "en"))
        self.assertIn("cinco", "".join(phonemes[0]))

    def test_a_text_token_engine_gets_the_text_as_written(self):
        voice, spy = self._voice(PhonemeType.GRAPHEMES, Alphabet.GRAPHEMES)
        text = "I have 5 cats"
        encoded = _encoded_text(voice, text)
        spy.assert_not_called()
        self.assertEqual(encoded, text)


class TestPhonemizerChanges(unittest.TestCase):
    """A change to ``TTSVoice.phonemizer`` after the first call reaches synthesis."""

    def test_a_vosk_dictionary_set_late_is_read(self):
        """TTSModelInfo.load builds the Vosk phonemizer again once the dictionary is known."""
        from phoonnx.config import _voice_phonemizer
        voice = _voice("ru-RU", PhonemeType.VOSK, Alphabet.VOSK)
        self.assertEqual(_synthesis_phonemes(voice, "привет"), [["p", "rj", "i0", "vj", "e0", "t"]])
        with tempfile.TemporaryDirectory() as tmp:
            dictionary = os.path.join(tmp, "dictionary")
            with open(dictionary, "w", encoding="utf-8") as f:
                f.write("привет pj rj i1 vj e0 t\n")
            voice.phonemizer = _voice_phonemizer(PhonemeType.VOSK, Alphabet.VOSK, dictionary)
            self.assertEqual(_synthesis_phonemes(voice, "привет"),
                             [["pj", "rj", "i1", "vj", "e0", "t"]])

    def test_a_phonemizer_of_another_type_is_read(self):
        from phoonnx.config import _voice_phonemizer
        voice = _voice("ru-RU", PhonemeType.VOSK, Alphabet.VOSK)
        _synthesis_phonemes(voice, "привет")
        voice.phonemizer = _voice_phonemizer(PhonemeType.UNICODE, Alphabet.UNICODE)
        self.assertEqual(_synthesis_phonemes(voice, "привет"), [list("привет")])

    def test_keep_punctuation_set_on_the_phonemizer_is_read(self):
        voice = _voice("en")
        self.assertEqual(_synthesis_phonemes(voice, "ab, cd."), [list("ab cd")])
        voice.phonemizer.keep_punctuation = True
        self.assertEqual(_synthesis_phonemes(voice, "ab, cd."), [list("ab, cd.")])


class TestDeprecatedShims(unittest.TestCase):
    removal = f"{VERSION_MAJOR + 1}.0.0"

    def test_get_phonemizer_warns_and_still_normalises(self):
        with self.assertWarns(DeprecationWarning) as caught:
            phonemizer = get_phonemizer(PhonemeType.UNICODE)
        self.assertIn(f"removed in phoonnx {self.removal}", str(caught.warning))
        self.assertEqual(phonemizer.phonemize("2 ab", "en"), [list(normalize("2 ab", "en"))])

    def test_get_conversion_warns_and_still_converts(self):
        voice = _voice("en")
        with self.assertWarns(DeprecationWarning) as caught:
            graph, prepare = get_conversion(voice.phonemizer, voice.config, SynthesisConfig(),
                                            Alphabet.UNICODE)
        self.assertIn(f"removed in phoonnx {self.removal}", str(caught.warning))
        self.assertEqual(list(graph.convert("ab", "text", "unicode")), [(["a", "b"], {})])
        self.assertEqual(prepare("ab"), "ab")

    def test_a_voice_uses_no_deprecated_name(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            voice = _voice("en")
            self.assertEqual(_synthesis_phonemes(voice, "ab"), [["a", "b"]])
            self.assertEqual(voice.phonemize("ab"), [["a", "b"]])


class TestOldConfigs(unittest.TestCase):
    def test_a_voice_with_no_phonemizer_identity_loads(self):
        config = VoiceConfig.from_dict({"lang_code": "en", "phoneme_type": "unicode",
                                        "alphabet": "unicode",
                                        "phoneme_id_map": {"_": [0], "a": [1], "b": [2]}})
        voice = TTSVoice(config=config, session=MagicMock(), adapter=MagicMock())
        self.assertEqual([list(utterance.ids) for utterance in _prepared(voice, "ab")],
                         [voice.tokenizer.tokenize(["a", "b"])])

    def test_a_mimic3_config_with_a_string_phonemizer_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            tokens = os.path.join(tmp, "phonemes.txt")
            with open(tokens, "w", encoding="utf-8") as f:
                f.write("0 _\n1 ^\n2 $\n3 #\n4 a\n5 b\n")
            config = VoiceConfig.from_dict(json.loads(json.dumps({
                "phonemizer": "symbols", "text_language": "en",
                "phonemes": {"blank_between": "tokens_and_words"}})), tokens_txt=tokens)
        self.assertEqual(config.phoneme_type, PhonemeType.GRAPHEMES)
        voice = TTSVoice(config=config, session=MagicMock(), adapter=MagicMock())
        self.assertEqual(voice.phonemize("ab"), [["a", "b"]])


if __name__ == "__main__":
    unittest.main()
