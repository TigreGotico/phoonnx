"""Piper voices."""
import unicodedata
from typing import Any, Dict, List, Optional, Tuple, Union

from scriptconv.phonemizers.enums import Alphabet, Phonemizer as PhonemeType

from phoonnx.config import Engine
from phoonnx.formats.base import ConfigLoader, LoadedFields, LoadRequest
from phoonnx.tokenizer import (TTSTokenizer, Vocabulary, DEFAULT_BLANK_WORD_TOKEN,
                               DEFAULT_BLANK_TOKEN, DEFAULT_PAD_TOKEN, DEFAULT_BOS_TOKEN,
                               DEFAULT_EOS_TOKEN)
from phoonnx.util import is_arabic


def vocabulary_from_piper_config(cfg: Dict[str, Any], decompose: bool = False) -> 'Vocabulary':
    """
    Creates a Vocabulary instance from a Piper configuration dictionary.

    Piper reads every id of a ``phoneme_id_map`` list. A list of one id gives that id, and a
    longer list, which phoonnx's own export writes for a precomposed symbol that reads as the
    ids of its parts, keeps all of them.

    Parameters:
        cfg: The Piper configuration dictionary.
        decompose: Give a precomposed symbol the ids of its canonical
            decomposition (NFD), as Piper does for the models it trains.

    Returns:
        A Vocabulary instance.
    """
    id_map = cfg.get("phoneme_id_map") or {}
    char2idx: Dict[str, Union[int, List[int]]] = {
        char: idx[0] if len(idx) == 1 else list(idx) for char, idx in id_map.items()}
    if decompose:
        # Piper decomposes the espeak-ng phonemes (NFD) before the id lookup, so
        # "ç" reaches the model as "c" and U+0327 and its own id is never trained
        # (piper1-gpl src/piper/phonemize_espeak.py at v1.5.0, and
        # src/phonemize.cpp of rhasspy/piper-phonemize for the older voices).
        for char in list(char2idx):
            parts = unicodedata.normalize("NFD", char)
            if parts != char:
                char2idx[char] = [i for part in parts if part in id_map for i in id_map[part]]
    pad: Optional[str] = cfg.get("pad") or DEFAULT_PAD_TOKEN
    eos: Optional[str] = cfg.get("eos") or DEFAULT_EOS_TOKEN
    bos: Optional[str] = cfg.get("bos") or DEFAULT_BOS_TOKEN
    blank: Optional[str] = cfg.get("blank") or DEFAULT_BLANK_TOKEN
    return Vocabulary(char2idx=char2idx, pad=pad, eos=eos, bos=bos, blank=blank)


def from_piper_config(cfg: Dict[str, Any], decompose: bool = False) -> 'TTSTokenizer':
    """
    Create a TTSTokenizer configured from a Piper configuration.

    Parameters:
        cfg (Dict[str, Any]): Piper configuration dictionary containing phoneme/token mappings and optional special token names.
        decompose (bool): See :func:`vocabulary_from_piper_config`.

    Returns:
        TTSTokenizer: Tokenizer configured with the Vocabulary derived from `cfg` and Piper-oriented defaults for blank and BOS/EOS handling.
    """
    voc: Vocabulary = vocabulary_from_piper_config(cfg, decompose)
    # Default settings for Piper
    add_blank: bool = True
    blank_at_end: bool = True
    blank_at_start: bool = True
    use_eos_bos: bool = True
    add_blank_word: bool = False
    return TTSTokenizer(voc, add_blank_char=add_blank, add_blank_word=add_blank_word,
                        blank_at_end=blank_at_end, blank_at_start=blank_at_start,
                        use_eos_bos=use_eos_bos)


# Piper phoneme types that name a phonemizer of their own, and the scriptconv
# backend and alphabet that give the same symbols. Each backend gives one
# symbol per code point (a pinyin initial, final or tone digit for g2pW), and
# Piper merges no vowel clusters for these types.
PIPER_PHONEMIZERS: Dict[str, Tuple[str, Alphabet]] = {
    "pinyin": ("g2pw", Alphabet.PINYIN),
    "hebrew": ("hebrew_ipa", Alphabet.IPA),
    "japanese": ("openjtalk_prosody", Alphabet.IPA),
    "thai": ("tltk", Alphabet.IPA),
    "lithuanian": ("espeak_lt_accent", Alphabet.IPA),
}


# The symbols after which a Piper pinyin voice reads a blank: the tone digits,
# the pause marks and the space (GROUP_END_PHONEMES of
# src/piper/phonemize_chinese.py, OHF-Voice/piper1-gpl v1.8.0).
PINYIN_GROUP_END = frozenset("12345。？！.?!—…、，：；,:; ")


# The multi-character keys of Piper's default phoneme id map, at their default ids
# (DEFAULT_PHONEME_ID_MAP of src/piper/phoneme_ids.py, OHF-Voice/piper1-gpl v1.5.0).
# Piper merges them into one id only for a config that lists them in vowel_clusters.
PIPER_DIPHTHONGS = {"aɪ": [161], "aʊ": [162], "ɔɪ": [163], "eɪ": [164], "oʊ": [165]}


class PiperLoader(ConfigLoader):
    """piper checkpoints.

    ``text`` and ``pygoruut`` models pin both the phoneme type and the
    alphabet: their vocabulary is the model's own character or goruut token
    set, so a caller-supplied alphabet would mis-tokenise. The Piper types of
    :data:`PIPER_PHONEMIZERS` pin them too, and read each symbol as one id
    with no compound folding. Hebrew voices diacritize with Nakdimon first,
    as Piper does, and pinyin voices put a blank only after the symbols of
    :data:`PINYIN_GROUP_END`.

    Piper trains with clause punctuation, so its voices keep it at synthesis.
    phoonnx's own ``--piper`` export side-cars are piper-shaped too, but their
    models were trained by phoonnx, without punctuation unless the config says
    otherwise. They are recognised by a ``piper_version`` starting with
    ``phoonnx`` or by an ``alphabet`` key, which Piper never writes.

    Piper phonemizes with the espeak-ng voice that ``espeak.voice`` names
    (``es-419`` for an ``es_MX`` voice), and it reads the phonemes decomposed
    (NFD). The ``vowel_clusters`` of a Piper 1.5 config, such as ``a`` + ``ɪ``,
    each have their own key in ``phoneme_id_map``, and the tokenizer's compound
    folding gives such a key its own id. A Piper config with no
    ``vowel_clusters`` whose only multi-character keys are the diphthongs of
    Piper's default map (:data:`PIPER_DIPHTHONGS`) was trained on the split
    ids, so it folds nothing. Other trainers write Piper configs too, with
    keys of their own that they fold, and those configs keep the folding.
    """

    @classmethod
    def detect(cls, request: LoadRequest) -> bool:
        config = request.config
        if "piper_version" in config:
            return True
        # an explicitly declared non-piper engine wins over shape-sniffing: a
        # canonical config (e.g. engine="coqui" with an espeak phoneme_id_map)
        # must not be mistaken for piper just because it phonemizes with espeak.
        engine = config.get("engine")
        if engine and engine not in ("piper", Engine.PIPER, Engine.PIPER.value):
            return False
        # piper models indicate a phonemizer strategy in their config
        if ("phoneme_type" not in config or
                not isinstance(config["phoneme_type"], str)):
            return False

        # piper models include a "phoneme_id_map" section mapping phonemes to int
        pid = config.get("phoneme_id_map")
        if not isinstance(pid, dict) or not pid:
            return False

        # piper's phoneme_id_map values are *lists* ([id, ...]); a flat
        # phoneme -> int map is the canonical phoonnx/coqui shape, not piper.
        if not all(isinstance(v, (list, tuple)) for v in pid.values()):
            return False

        return config["phoneme_type"] in ("text", "espeak", *PIPER_PHONEMIZERS)

    @staticmethod
    def made_by_phoonnx(config: Dict[str, Any]) -> bool:
        """Whether *config* is a phoonnx export side-car rather than a Piper config."""
        return (str(config.get("piper_version", "")).startswith("phoonnx")
                or "alphabet" in config)

    @classmethod
    def trained_on_split_diphthongs(cls, config: Dict[str, Any]) -> bool:
        """Whether *config* is Piper's default map with no ``vowel_clusters``, so Piper reads
        ``aɪ`` as ``a`` and ``ɪ``."""
        compounds = {key: ids for key, ids in (config.get("phoneme_id_map") or {}).items() if len(key) > 1}
        return (not config.get("vowel_clusters") and not cls.made_by_phoonnx(config)
                and bool(compounds) and compounds.items() <= PIPER_DIPHTHONGS.items())

    @classmethod
    def load(cls, request: LoadRequest) -> LoadedFields:
        config = request.config

        phoneme_type = request.phoneme_type or config.get("phoneme_type", PhonemeType.ESPEAK)
        # The eSpeak voice is the phonemizer language and often drops the region
        # (``en`` for an en_US voice), so the text language comes from language.code.
        espeak_voice = (config.get("espeak") or {}).get("voice")
        lang_code = request.lang_code or (config.get("language") or {}).get("code") or espeak_voice
        phonemizer_lang = espeak_voice if phoneme_type == PhonemeType.ESPEAK else None
        alphabet = request.alphabet
        pinned = set()
        piper_type = None
        if phoneme_type == "text":
            phoneme_type, alphabet = PhonemeType.UNICODE, Alphabet.UNICODE
            pinned = {"phoneme_type", "alphabet"}
        elif phoneme_type == "pygoruut":
            # special case: neurlang models
            phoneme_type, alphabet = PhonemeType.GORUUT, Alphabet.IPA
            pinned = {"phoneme_type", "alphabet"}
        elif phoneme_type in PIPER_PHONEMIZERS:
            piper_type = phoneme_type
            phoneme_type, alphabet = PIPER_PHONEMIZERS[piper_type]
            pinned = {"phoneme_type", "alphabet"}
        else:
            alphabet = alphabet or Alphabet.IPA

        # not configurable in piper
        config["pad"] = DEFAULT_PAD_TOKEN
        config["blank"] = DEFAULT_BLANK_TOKEN
        config["blank_word"] = DEFAULT_BLANK_WORD_TOKEN
        config["bos"] = DEFAULT_BOS_TOKEN
        config["eos"] = DEFAULT_EOS_TOKEN

        # x-vits trains with the phonemizer of its own Piper fork, which looks up each
        # espeak-ng symbol as it comes, so "ç" keeps its own id.
        tokenizer = from_piper_config(config, decompose=not cls.made_by_phoonnx(config)
                                      and request.engine not in (Engine.XVITS, Engine.XVITS.value))
        add_diacritics, diacritizer_model = is_arabic(lang_code or ""), None
        if piper_type is not None or cls.trained_on_split_diphthongs(config):
            tokenizer.fold_compounds = False
        if piper_type == "pinyin":
            tokenizer.blank_after = PINYIN_GROUP_END
        elif piper_type == "hebrew":
            add_diacritics, diacritizer_model = True, "nakdimon"

        return LoadedFields(
            tokenizer=tokenizer,
            engine=Engine.PIPER,
            lang_code=lang_code,
            phonemizer_lang=phonemizer_lang,
            phoneme_type=phoneme_type,
            alphabet=alphabet,
            add_diacritics=add_diacritics,
            diacritizer_model=diacritizer_model,
            keep_punctuation=not cls.made_by_phoonnx(config),
            pinned=frozenset(pinned),
        )
