"""Mimic 3 voices."""
from typing import Any, Dict

from scriptconv.phonemizers.enums import Alphabet, Phonemizer as PhonemeType

from phoonnx.config import Engine
from phoonnx.formats.base import ConfigLoader, LoadedFields, LoadRequest
from phoonnx.formats.tokens_txt import vocabulary_from_tokens_txt
from phoonnx.tokenizer import TTSTokenizer, Vocabulary, BlankBetween


def vocabulary_from_mimic3_config(cfg: Dict[str, Any], tokens_txt: str) -> 'Vocabulary':
    """
    Build a Vocabulary from a Mimic3 configuration dictionary and the contents of a tokens.txt file.

    Parameters:
        cfg (Dict[str, Any]): Mimic3 configuration dict; special token names are read from the "phonemes" section.
        tokens_txt (str): Raw text of a tokens.txt file that maps token strings to numeric IDs.

    Returns:
        Vocabulary: A Vocabulary populated from the tokens file with special tokens (pad, bos, eos, blank, blank_word) set from the configuration when present.
    """
    voc: 'Vocabulary' = vocabulary_from_tokens_txt(tokens_txt, id_first=True)
    voc.pad = cfg.get("phonemes", {}).get("pad") or cfg.get("phonemes", {}).get("phoneme_separator")
    voc.eos = cfg.get("phonemes", {}).get("eos")
    voc.bos = cfg.get("phonemes", {}).get("bos")
    voc.blank = cfg.get("phonemes", {}).get("blank")
    voc.blank_word = cfg.get("phonemes", {}).get("blank_word") or cfg.get("phonemes", {}).get("word_separator")
    return voc


def from_mimic3_config(cfg: Dict[str, Any], tokens_txt: str) -> 'TTSTokenizer':
    """
    Factory method to create a TTSTokenizer from a Mimic3 configuration and tokens file.

    Parameters:
        cfg: The Mimic3 configuration dictionary.
        tokens_txt: The content of the tokens.txt file.

    Returns:
        A configured TTSTokenizer instance.
    """
    voc: Vocabulary = vocabulary_from_mimic3_config(cfg, tokens_txt)
    phonemes_cfg: Dict[str, Any] = cfg.get("phonemes", {})
    blank_between: str = phonemes_cfg.get("blank_between", BlankBetween.TOKENS_AND_WORDS)
    blank_at_end: bool = phonemes_cfg.get("blank_at_end", True)
    blank_at_start: bool = phonemes_cfg.get("blank_at_start", True)
    use_eos_bos: bool = phonemes_cfg.get("auto_bos_eos", True)

    add_blank: bool = blank_between != BlankBetween.WORDS  # intersperse blank char
    add_blank_word: bool = blank_between != BlankBetween.TOKENS

    return TTSTokenizer(voc, add_blank_char=add_blank, add_blank_word=add_blank_word,
                        blank_at_end=blank_at_end, blank_at_start=blank_at_start,
                        use_eos_bos=use_eos_bos)


class Mimic3Loader(ConfigLoader):
    """mimic3 voices (https://huggingface.co/mukowaty/mimic3-voices).

    The language always comes from the config's ``text_language`` — mimic3
    gruut vocabularies are language-specific, so it is pinned.  ``symbols``
    models are grapheme models whose symbol map lives in the tokens file, so
    they pin the phoneme type and alphabet too.
    """

    @classmethod
    def detect(cls, request: LoadRequest) -> bool:
        config = request.config
        # mimic3 models indicate a phonemizer strategy in their config
        if ("phonemizer" not in config or
                not isinstance(config["phonemizer"], str)):
            return False

        # mimic3 models include a "phonemes" section with token info
        if "phonemes" not in config or not isinstance(config["phonemes"], dict):
            return False

        return config["phonemizer"] in ("symbols", "gruut", "espeak", "epitran")

    @classmethod
    def load(cls, request: LoadRequest) -> LoadedFields:
        config = request.config
        if not request.tokens_txt:
            raise ValueError("mimic3 models require an external phonemes.txt file in addition to the config")
        with open(request.tokens_txt, encoding="utf-8") as tokens_file:
            tokens_txt = tokens_file.read()

        phoneme_type = request.phoneme_type or config.get("phonemizer", PhonemeType.GRUUT)
        phoneme_cfg = config.get("phonemes", {})
        blank_between = BlankBetween(phoneme_cfg.get("blank_between", "tokens_and_words"))
        config.update(phoneme_cfg)

        pinned = {"lang_code"}
        if phoneme_type == "symbols":
            phoneme_type, alphabet = PhonemeType.GRAPHEMES, Alphabet.UNICODE
            pinned |= {"phoneme_type", "alphabet"}
        else:
            alphabet = request.alphabet or Alphabet.IPA

        return LoadedFields(
            tokenizer=from_mimic3_config(config, tokens_txt),
            engine=Engine.MIMIC3,
            lang_code=config.get("text_language"),
            phoneme_type=phoneme_type,
            alphabet=alphabet,
            blank_between=blank_between,
            pinned=frozenset(pinned),
        )
