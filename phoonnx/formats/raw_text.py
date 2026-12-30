"""Voices of the engines that read raw text."""
from typing import Any

from scriptconv.phonemizers.enums import Alphabet, Phonemizer as PhonemeType

from phoonnx.tokenizer import TTSTokenizer, Vocabulary, DEFAULT_PAD_TOKEN
from phoonnx.formats.base import ConfigLoader, LoadedFields, LoadRequest


class RawTextLoader(ConfigLoader):
    """Codec-LM engines that consume raw text.

    The adapter owns the whole text -> id path (prompt assembly plus the
    checkpoint's own subword tokenizer, loaded from ``engine_params``), so no
    phoneme vocabulary is built here and ``adapter.make_encoder()`` returns an
    encoder that reads text.  Subclasses
    supply only the engine, its codec's sample rate, and — where the adapter
    wants codepoints rather than words — a different alphabet.

    These loaders pin ``engine``: they are selected *by* the engine name, so
    the name is the identity of the branch, not a preference.
    """

    ENGINE: Any = None
    SAMPLE_RATE: int = 24000
    ALPHABET: Alphabet = Alphabet.GRAPHEMES

    @classmethod
    def detect(cls, request: LoadRequest) -> bool:
        name = cls.ENGINE.value
        return request.engine == name or request.config.get("engine") == name

    @classmethod
    def load(cls, request: LoadRequest) -> LoadedFields:
        request.config.setdefault("audio", {}).setdefault("sample_rate", cls.SAMPLE_RATE)
        return LoadedFields(
            # An empty tokenizer: the adapter owns the text -> id path.
            tokenizer=TTSTokenizer(Vocabulary(char2idx={}, pad=DEFAULT_PAD_TOKEN),
                                   add_blank_char=False, add_blank_word=False, use_eos_bos=False,
                                   blank_at_end=False, blank_at_start=False),
            engine=cls.ENGINE,
            lang_code=request.lang_code,
            phoneme_type=request.phoneme_type or PhonemeType.UNICODE,
            alphabet=request.alphabet or cls.ALPHABET,
            pinned=frozenset({"engine"}),
        )
