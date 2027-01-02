"""Chatterbox voices."""
from scriptconv.phonemizers.enums import Alphabet, Phonemizer as PhonemeType

from phoonnx.config import Engine
from phoonnx.formats.base import LoadedFields, LoadRequest
from phoonnx.formats.raw_text import RawTextLoader
from phoonnx.util import is_arabic


class ChatterboxLoader(RawTextLoader):
    """Chatterbox: raw text through its own BPE, loaded from ``tokenizer.json``.

    The multilingual variant uses ChatterboxMTLTokenizer, detected by the
    ``[SPACE]`` token.  Unlike the other codec-LM engines it keeps
    ``Alphabet.UNICODE``, and it vocalizes Arabic and Hebrew, which need
    niqqud/tashkeel restored for a correct pronunciation.
    """

    ENGINE = Engine.CHATTERBOX
    SAMPLE_RATE = 24000
    ALPHABET = Alphabet.UNICODE

    @classmethod
    def load(cls, request: LoadRequest) -> LoadedFields:
        if not request.bpe_tokenizer_json:
            raise ValueError("Chatterbox voices require a tokenizer.json (bpe_tokenizer_json)")
        from phoonnx.tokenizer import load_chatterbox_tokenizer
        tokenizer = load_chatterbox_tokenizer(request.bpe_tokenizer_json)
        config = request.config
        config.setdefault("audio", {}).setdefault("sample_rate", cls.SAMPLE_RATE)
        config.setdefault("num_symbols", tokenizer._tok.get_vocab_size())
        lang = request.lang_code or ""
        return LoadedFields(
            tokenizer=tokenizer,
            engine=Engine.CHATTERBOX,
            lang_code=request.lang_code,
            phoneme_type=request.phoneme_type or PhonemeType.UNICODE,
            alphabet=request.alphabet or cls.ALPHABET,
            add_diacritics=is_arabic(lang) or lang.lower().startswith("he"),
            pinned=frozenset({"engine"}),
        )
