"""The native phoonnx ``config.json``."""
from scriptconv.phonemizers.enums import Alphabet, Phonemizer as PhonemeType

from phoonnx.formats.base import ConfigLoader, LoadedFields, LoadRequest
from phoonnx.tokenizer import (TTSTokenizer, BlankBetween,
                               DEFAULT_BLANK_TOKEN, DEFAULT_PAD_TOKEN, DEFAULT_BOS_TOKEN,
                               DEFAULT_EOS_TOKEN)


class PhoonnxLoader(ConfigLoader):
    """phoonnx's own native format."""

    @classmethod
    def detect(cls, request: LoadRequest) -> bool:
        return "phoonnx_version" in request.config

    @classmethod
    def load(cls, request: LoadRequest) -> LoadedFields:
        config = request.config
        for field in ("phoneme_type", "blank_between", "alphabet"):
            if field in config and config[field] is None:
                raise ValueError(f"config field {field} is null")
        inference = config.get("inference") or {}
        # before any config write: an unknown alphabet raises, and the caller's
        # dict must come back untouched when it does
        alphabet = request.alphabet or Alphabet(config.get("alphabet", "ipa"))

        # Preserve the model's own special tokens when present (a native
        # config may use any pad/blank/bos/eos); fall back to phoonnx defaults.
        # "pad": null is a vocabulary with no pad.
        config.setdefault("pad", DEFAULT_PAD_TOKEN)
        config["blank"] = config.get("blank") or DEFAULT_BLANK_TOKEN
        config["bos"] = config.get("bos") or DEFAULT_BOS_TOKEN
        config["eos"] = config.get("eos") or DEFAULT_EOS_TOKEN

        return LoadedFields(
            tokenizer=TTSTokenizer.from_phoonnx_config(config),
            engine=config.get("engine"),
            lang_code=request.lang_code or config.get("lang_code"),
            phoneme_type=request.phoneme_type or config.get("phoneme_type", PhonemeType.ESPEAK),
            alphabet=alphabet,
            add_diacritics=inference.get("add_diacritics"),
            diacritizer_model=inference.get("diacritizer_model", None),
            blank_between=config.get("blank_between", BlankBetween.TOKENS_AND_WORDS),
        )
