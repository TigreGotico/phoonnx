"""Coqui grapheme voices."""
from typing import Any, Dict, List, Optional

from scriptconv.phonemizers.enums import Alphabet, Phonemizer as PhonemeType

from phoonnx.config import Engine
from phoonnx.formats.base import ConfigLoader, LoadedFields, LoadRequest
from phoonnx.tokenizer import TTSTokenizer, Vocabulary


def vocabulary_from_coqui_config(cfg: Dict[str, Any]) -> 'Vocabulary':
    """
    Build a Vocabulary from a Coqui TTS configuration dictionary.

    Supports Coqui character classes `TTS.tts.models.vits.VitsCharacters` and
    `TTS.tts.utils.text.characters.Graphemes`; maps configured characters, punctuations,
    and special tokens (pad, bos, eos, blank) to integer IDs according to Coqui's settings.

    Parameters:
        cfg (Dict[str, Any]): Coqui TTS configuration dictionary containing a "characters" section.

    Returns:
        Vocabulary: A Vocabulary whose char2idx maps each token to its index and whose
        special-token fields (pad, eos, bos, blank) are set from the configuration.

    Raises:
        ValueError: If the configuration specifies an unsupported Coqui tokenizer class.
    """
    characters_cfg: Dict[str, Any] = cfg.get("characters", {})
    pad: Optional[str] = characters_cfg.get("pad")
    eos: Optional[str] = characters_cfg.get("eos")
    bos: Optional[str] = characters_cfg.get("bos")
    blank: Optional[str] = characters_cfg.get("blank")
    punctuations: Optional[str] = characters_cfg.get("punctuations")
    characters: Optional[str] = characters_cfg.get("characters")
    clazz: str = characters_cfg.get("characters_class", "N/A")
    sort: bool = characters_cfg.get("is_sorted", False)
    unique: bool = characters_cfg.get("is_unique", False)
    vocab: List[str]

    if clazz == "TTS.tts.models.vits.VitsCharacters":
        vocab = list(punctuations) + list(characters)
        if pad:
            vocab.insert(0, pad)
        if cfg.get("add_blank"):
            blank = blank or "<BLNK>"
        if blank:
            vocab.append(blank)
    elif clazz == "TTS.tts.utils.text.characters.Graphemes":
        vocab = list(characters)
        if unique:
            # As in coqui: set() loses the order, so only a sorted vocab gives stable ids.
            vocab = list(set(vocab))
        if sort:
            vocab = sorted(vocab)
        vocab = [blank, *vocab] if blank is not None and len(blank) > 0 else vocab
        vocab = [bos, *vocab] if bos is not None and len(bos) > 0 else vocab
        vocab = [eos, *vocab] if eos is not None and len(eos) > 0 else vocab
        vocab = [pad, *vocab] if pad is not None and len(pad) > 0 else vocab
        vocab = vocab + list(punctuations)
    else:
        raise ValueError(f"unsupported coqui tokenizer: {clazz}")

    return Vocabulary(char2idx={char: idx for idx, char in enumerate(vocab)},
                      pad=pad,
                      eos=eos,
                      bos=bos,
                      blank=blank)


def from_coqui_config(cfg: Dict[str, Any]) -> 'TTSTokenizer':
    """
    Create a TTSTokenizer configured from a Coqui TTS configuration.

    Interprets the following Coqui config keys:
    - "add_blank": enable inter-character blank insertion and control blank placement at start/end.
    - "enable_eos_bos_chars": enable wrapping token sequences with BOS/EOS.
    This factory does not enable word-level blank mapping (blank_word is False).

    Parameters:
        cfg (Dict[str, Any]): Coqui configuration dictionary.

    Returns:
        TTSTokenizer: Tokenizer instance configured according to the provided Coqui config.
    """
    voc: Vocabulary = vocabulary_from_coqui_config(cfg)
    add_blank_word: bool = False
    # Coqui typically controls blank insertion via 'add_blank' flag
    add_blank: bool = cfg.get("add_blank", False)
    blank_at_end: bool = cfg.get("add_blank", False)
    blank_at_start: bool = cfg.get("add_blank", False)
    use_eos_bos: bool = cfg.get("enable_eos_bos_chars", False)
    return TTSTokenizer(voc, add_blank_char=add_blank, add_blank_word=add_blank_word,
                        blank_at_end=blank_at_end, blank_at_start=blank_at_start,
                        use_eos_bos=use_eos_bos)


class CoquiLoader(ConfigLoader):
    """Coqui VITS grapheme models."""

    @classmethod
    def detect(cls, request: LoadRequest) -> bool:
        characters = request.config.get("characters")
        if not isinstance(characters, dict):
            return False
        # double check this was trained with coqui
        return characters.get("characters_class", "") in ("TTS.tts.models.vits.VitsCharacters",
                                                          "TTS.tts.utils.text.characters.Graphemes")

    @classmethod
    def load(cls, request: LoadRequest) -> LoadedFields:
        config = request.config
        # NOTE: lang code usually not provided and often wrong :(
        ds = config.get("datasets", [])
        lang_code = request.lang_code
        if ds and not lang_code:
            lang_code = ds[0].get("language")

        return LoadedFields(
            tokenizer=from_coqui_config(config),
            engine=Engine.COQUI,
            lang_code=lang_code,
            phoneme_type=request.phoneme_type or PhonemeType.GRAPHEMES,
            alphabet=request.alphabet or Alphabet.UNICODE,
        )
