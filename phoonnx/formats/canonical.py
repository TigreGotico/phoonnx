"""The fallback for a config with its own ``phoneme_id_map``."""
from scriptconv.phonemizers.enums import Alphabet, Phonemizer as PhonemeType

from phoonnx.formats.base import ConfigLoader, LoadedFields, LoadRequest
from phoonnx.tokenizer import (TTSTokenizer, DEFAULT_BLANK_TOKEN, DEFAULT_PAD_TOKEN,
                               DEFAULT_BOS_TOKEN, DEFAULT_EOS_TOKEN)


class CanonicalLoader(ConfigLoader):
    """The fallback: a config that ships its own ``phoneme_id_map``.

    Config-shape engine detection is deprecated, so a config that declares its
    engine, phoneme type and alphabet is honoured as-is rather than guessed at
    or rejected.  Unlike the native phoonnx format it does not assume espeak
    phonemes.
    """

    @classmethod
    def detect(cls, request: LoadRequest) -> bool:
        config = request.config
        return bool(config.get("phoneme_id_map") is not None or config.get("engine")
                    or request.engine or request.phoneme_type)

    @classmethod
    def load(cls, request: LoadRequest) -> LoadedFields:
        config = request.config
        inference = config.get("inference") or {}
        # the catch-all loader sees every format, so "language" is not
        # always a piper-style {"code": ...} stanza
        language = config.get("language")
        lang_code = request.lang_code or (
            language.get("code") if isinstance(language, dict) else None)
        # before any config write: an unknown alphabet raises, and the caller's
        # dict must come back untouched when it does
        alphabet = request.alphabet or Alphabet(config.get("alphabet", "ipa"))

        config["pad"] = config.get("pad") or DEFAULT_PAD_TOKEN
        config["blank"] = config.get("blank") or DEFAULT_BLANK_TOKEN
        config["bos"] = config.get("bos") or DEFAULT_BOS_TOKEN
        config["eos"] = config.get("eos") or DEFAULT_EOS_TOKEN

        return LoadedFields(
            tokenizer=TTSTokenizer.from_phoonnx_config(config),
            engine=config.get("engine"),
            lang_code=lang_code,
            phoneme_type=request.phoneme_type or config.get("phoneme_type", PhonemeType.GRAPHEMES),
            alphabet=alphabet,
            add_diacritics=inference.get("add_diacritics", False),
            diacritizer_model=inference.get("diacritizer_model", None),
        )
