"""Inline [[phoneme]] override blocks must never reach a phonemizer verbatim,
including language-aware phonemizers exposing phonemize_with_language_ids_lazy.
"""
import types
import unittest
from unittest.mock import MagicMock

import numpy as np

from phoonnx.config import Alphabet, PhonemeType, SynthesisConfig, AudioPost
from phoonnx.voice import AudioChunk, TTSVoice
from scriptconv.phonemizers.base import BasePhonemizer


class _LangAwarePhonemizer(BasePhonemizer):
    """Language-aware phonemizer recording every text it is asked to phonemize."""

    def __init__(self, events):
        super().__init__()
        self.events = events

    def phonemize_string(self, text, lang):
        self.events.append(text)
        return text

    def phonemize_with_language_ids_lazy(self, text, lang):
        self.events.append(text)
        for sentence in text.split(". "):
            sentence = sentence.strip()
            if sentence:
                yield list(sentence), [0] * len(sentence)


def _make_voice(phonemizer):
    voice = TTSVoice.__new__(TTSVoice)
    voice.phonetic_spellings = None
    voice.phonemizer = phonemizer
    voice.config = types.SimpleNamespace(
        phonemizer_identity_by_lang={},
        text_casing="ignore",
        phoneme_type=PhonemeType.UNICODE,
        alphabet=Alphabet.IPA,
        lang_code="en", lang_id_map={}, phonemizer_lang=None,
        add_diacritics=False,
        diacritizer_model=None,
        sample_rate=22050,
    )
    voice.adapter = MagicMock()
    voice.config.tokenizer = types.SimpleNamespace(tokenize=lambda phonemes: [1] * len(phonemes))
    voice._infer = lambda phoneme_ids, syn_config, include_alignments=False, streams=None, text=None: (np.zeros(4, dtype=np.float32), None)
    return voice


class TestInlinePhonemeBlockDispatchOrder(unittest.TestCase):
    def test_inline_block_bypasses_language_aware_phonemizer(self):
        events = []
        voice = _make_voice(_LangAwarePhonemizer(events))
        text = "hello [[wɜːld]] there."

        list(voice.synthesize(text, SynthesisConfig(audio=AudioPost(normalize=False))))

        self.assertEqual(events, ["hello", "there"])
        for seen_text in events:
            self.assertNotIn("[[", seen_text,
                              f"inline phoneme block leaked into language-aware phonemizer input: {seen_text!r}")
