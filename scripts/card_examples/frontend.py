"""The text-to-ids step of a voice config, as phoonnx runs it, and its lines in an example."""
import importlib
from typing import Any, Dict, List, Optional, Tuple

from scriptconv.phonemizers.enums import Phonemizer
from scriptconv.phonemizers.registry import PHONEMIZER_REGISTRY

from .common import UnsupportedExample


PIPER_TOKENS = {"pad": "_", "blank": "_", "bos": "^", "eos": "$"}


RAW_TEXT = ("graphemes", "unicode")


# text2tashkeel's default model, a rawi model, and the one scriptconv gives phoonnx when the config names none
RAWI = "rawi-ensemble"


def phoneme_type_of(config: Dict[str, Any]) -> str:
    phoneme_type = config.get("phoneme_type") or "espeak"
    return {"text": "unicode", "pygoruut": "goruut"}.get(phoneme_type, phoneme_type)


def keeps_punctuation(config: Dict[str, Any], piper: bool) -> bool:
    """phoonnx's keep_punctuation for *config*: the config's own value, else true for a Piper
    config that phoonnx did not make, as the config loader reads it."""
    if "keep_punctuation" in config:
        return bool(config["keep_punctuation"])
    # Piper trains with clause punctuation; phoonnx's piper-shaped side-cars do not
    made_by_phoonnx = str(config.get("piper_version", "")).startswith("phoonnx") or "alphabet" in config
    return piper and not made_by_phoonnx


def lang(config: Dict[str, Any], lang: Optional[str]) -> Optional[str]:
    """The language phoonnx phonemizes in: the index language, then the config's, as its loaders read them."""
    lang = lang or config.get("phonemizer_lang") or config.get("lang_code")
    if lang or "phoonnx_version" in config:
        return lang
    language = config.get("language")
    code = language.get("code") if isinstance(language, dict) else None
    if not is_piper(config):
        return code
    # Piper phonemizes an espeak model with the espeak-ng voice in espeak.voice
    espeak_voice = (config.get("espeak") or {}).get("voice")
    if config.get("phoneme_type", "espeak") == "espeak":
        return espeak_voice or code
    return code or espeak_voice


def text_lang(config: Dict[str, Any]) -> Optional[str]:
    """The language of the text of a config, as phoonnx's loaders read it: Piper's language block before its
    espeak-ng voice, which only the phonemizer reads."""
    if config.get("lang_code") or "phoonnx_version" in config:
        return config.get("lang_code")
    language = config.get("language")
    code = language.get("code") if isinstance(language, dict) else None
    if not is_piper(config):
        return code
    return code or (config.get("espeak") or {}).get("voice")


def is_arabic(lang: Optional[str]) -> bool:
    """phoonnx's test for Arabic: ``ar`` or an individual Arabic language, in Arabic script."""
    from linguatag import lang_distance
    return bool(lang) and lang_distance(lang, "ar") <= 5


def diacritize(config: Dict[str, Any], lang: Optional[str], piper: bool,
                phoneme_type: str) -> Tuple[List[str], Optional[str]]:
    """The lines that add the vowel marks phoonnx adds before the phonemizer, and their scriptconv extra.

    phoonnx turns diacritization on for an Arabic Piper voice, and for a voice
    whose config sets ``inference.add_diacritics``. A phoonnx config without the
    key, or with it null, turns it on when its language is Arabic. The text
    frontend then skips the step when the backend of *phoneme_type* owns the
    ``diacritize`` stage, because that backend restores the vowel marks itself.
    """
    if not phoonnx_diacritizes(config, lang, piper) or "diacritize" in owned_stages(phoneme_type):
        return [], None
    if not is_arabic(lang):
        raise UnsupportedExample(f"phoonnx diacritizes the {lang} text before the phonemizer")
    return ["# the vowel marks phoonnx adds before the phonemizer, to each sentence on its own",
            f'diacritizer = Diacritizer("{diacritizer_model(config, piper)}")',
            'text = " ".join(diacritizer.diacritize(sentence) for sentence in sentence_tokenize(text))'], \
        "tashkeel,phonemizers"


def phoonnx_diacritizes(config: Dict[str, Any], lang: Optional[str], piper: bool) -> bool:
    """True when phoonnx turns its vowel-mark step on for the voice, before a backend that owns it skips it."""
    if piper:
        return is_arabic(lang)
    enabled = (config.get("inference") or {}).get("add_diacritics", None if "phoonnx_version" in config else False)
    return is_arabic(lang) if enabled is None else bool(enabled)


def diacritizer_model(config: Dict[str, Any], piper: bool) -> str:
    """The text2tashkeel model that phoonnx diacritizes with: the config's, or :data:`RAWI`; Piper configs name none."""
    return (None if piper else (config.get("inference") or {}).get("diacritizer_model")) or RAWI


def _backend(phoneme_type: str) -> Tuple[str, str, Optional[str]]:
    """The module, class name and scriptconv extra of the backend of *phoneme_type*."""
    try:
        return PHONEMIZER_REGISTRY[Phonemizer(phoneme_type)]
    except (KeyError, ValueError):
        raise UnsupportedExample(f"no scriptconv phonemizer for {phoneme_type!r}") from None


def owned_stages(phoneme_type: str) -> frozenset:
    """The text stages that the backend of *phoneme_type* runs itself, so phoonnx's frontend skips them."""
    module, name, _ = _backend(phoneme_type)
    try:
        return getattr(importlib.import_module(module), name).owned_stages
    except ImportError as error:
        raise UnsupportedExample(f"the {phoneme_type} backend does not import, so its own stages are unknown: "
                                 f"{error}") from None


def phonemes(config: Dict[str, Any], lang: Optional[str], keep: bool, model: Optional[str]) -> Tuple[str, str]:
    """The text-to-phonemes lines, and the scriptconv extra they need. *model* is the code of the phonemizer model."""
    phoneme_type = phoneme_type_of(config)
    alphabet = config.get("alphabet") or ("unicode" if phoneme_type in RAW_TEXT else "ipa")
    if phoneme_type in RAW_TEXT and alphabet != "unicode":
        raise UnsupportedExample(f"{phoneme_type} input in the {alphabet} alphabet")
    _, _, extra = _backend(phoneme_type)
    # a backend of scriptconv itself splits the text into sentences with the phonemizers extra
    extra = extra or "phonemizers"
    if phoneme_type in RAW_TEXT:
        lang = lang or "und"
    elif not lang:
        raise UnsupportedExample("the config names no language")
    if phoneme_type == "shami":
        return "\n".join([
            'phonemizer = get_phonemizer("shami")',
            "# each symbol comes with the language it belongs to (Arabic, English, neutral);",
            "# the phonemizer gives one chunk per sentence, and this code reads them as one",
            "phonemes, language_ids = [], []",
            f'for chunk, chunk_language_ids in phonemizer.phonemize_with_language_ids_lazy(text, "{lang}"):',
            "    phonemes += chunk",
            "    language_ids += chunk_language_ids"]), extra
    model = f", model={model}" if model else ""
    punctuation = (", keep_punctuation=True)  # the voice was trained with clause punctuation" if keep
                   else ")")
    lines = [f'phonemizer = get_phonemizer("{phoneme_type}", "{alphabet}"{model}{punctuation}',
             f'phonemes = phonemizer.phonemize_to_list(text, "{lang}")']
    if phoneme_type == "unicode":
        lines.append('phonemes = [p if p in config["phoneme_id_map"] else p.lower() for p in phonemes]'
                     "  # a capital the map lacks reads as its small letter")
    return "\n".join(lines), extra


def is_piper(config: Dict[str, Any]) -> bool:
    """A config phoonnx reads with its Piper loader: Piper's fixed special tokens apply."""
    if "phoonnx_version" in config:
        return False
    if "piper_version" in config:
        return True
    id_map = config.get("phoneme_id_map") or {}
    return (config.get("engine") in (None, "piper") and config.get("phoneme_type") in ("text", "espeak")
            and bool(id_map) and all(isinstance(v, list) for v in id_map.values()))


def ids(config: Dict[str, Any], piper: bool) -> Tuple[str, Optional[str]]:
    """The ids lines, as phoonnx's tokenizer builds them for this config, and the pad symbol.

    *piper* tells that phoonnx reads the config with its Piper loader, whose special
    tokens and flags are fixed.
    """
    id_map = config.get("phoneme_id_map")
    if not id_map:
        raise UnsupportedExample("the config has no phoneme_id_map")
    if "phonemes" in config or "characters" in config:
        raise UnsupportedExample("a mimic3 or Coqui config, which phoonnx reads with other files")
    lists = any(isinstance(v, list) for v in id_map.values())
    # piper writes each id as a one-item list. Other maps give a symbol no id, one or several
    single = lists and all(isinstance(v, list) and len(v) == 1 for v in id_map.values())
    several = lists and not single
    ids = set(id_map)
    if piper:
        tokens, add_blank, at_start, at_end, eos_bos, blank_word, fold = PIPER_TOKENS, True, True, True, True, False, True
    else:
        tokens = {key: config.get(key) or PIPER_TOKENS[key] for key in PIPER_TOKENS}
        add_blank, at_start, at_end = (config.get(k, True) for k in ("add_blank_char", "blank_at_start", "blank_at_end"))
        eos_bos, blank_word = config.get("use_eos_bos", True), config.get("add_blank_word", False)
        fold = config.get("fold_compounds", True)
    blank, bos, eos = (tokens[k] if tokens[k] in ids else None for k in ("blank", "bos", "eos"))
    if single:
        lines = ['id_map = {s: i[0] for s, i in config["phoneme_id_map"].items()}  # each id is a one-item list']
    elif several:
        lines = ['id_map = {s: i if isinstance(i, list) else [i] for s, i in config["phoneme_id_map"].items()}'
                 '  # a symbol gives no id, one or several']
    else:
        lines = ['id_map = config["phoneme_id_map"]']

    def at(token: str) -> str:
        """The list of the ids of *token* in the generated code."""
        return f'id_map["{token}"]' if several else f'[id_map["{token}"]]'
    folds = fold and any(len(s) > 1 for s in ids)
    if blank_word and not folds:
        lines.append('phonemes = [p for p in phonemes if p != " "]  # the config gives no word blank symbol')
    if folds:
        lines += ["# a symbol of several characters (\"aɪ\", \"t͡ʃ\") has its own id: match the longest first",
                  "symbols = sorted((s for s in id_map if len(s) > 1), key=len, reverse=True)",
                  "ids, i = [], 0",
                  "while i < len(phonemes):"]
        if blank_word:
            lines += ['    if phonemes[i] == " ":  # a word boundary: nothing folds across it, and the config '
                      "gives no word blank symbol",
                      "        i += 1",
                      "        continue"]
        lines += ['    n = next((len(s) for s in symbols if "".join(phonemes[i:i + len(s)]) == s), 1)',
                  '    if "".join(phonemes[i:i + n]) in id_map:',
                  f'        ids.{"extend" if several else "append"}(id_map["".join(phonemes[i:i + n])])',
                  "    i += n"]
    elif several:
        lines.append("ids = [i for p in phonemes for i in id_map.get(p, [])]")
    else:
        lines.append("ids = [id_map[p] for p in phonemes if p in id_map]")
    if blank and add_blank:
        interleave = {(True, True): "[x for i in ids for x in (blank, i)] + [blank]",
                      (True, False): "[x for i in ids for x in (blank, i)]",
                      (False, True): "[x for i in ids for x in (i, blank)]",
                      (False, False): "[x for i in ids for x in (i, blank)][:-1]"}[(at_start, at_end)]
        where = {(True, True): " and at both ends", (True, False): " and at the start",
                 (False, True): " and at the end", (False, False): ""}[(at_start, at_end)]
        value = f'id_map["{blank}"][0]' if several else f'id_map["{blank}"]'
        lines += [f"blank = {value}", f"ids = {interleave}  # a blank between symbols{where}, as in training"]
    elif blank and at_start:
        lines += [f"ids = {at(blank)} + ids  # a blank at the start, as in training"]
    if eos_bos and bos and eos:
        lines.append(f"ids = {at(bos)} + ids + {at(eos)}  # start and end of sentence")
    return "\n".join(lines), tokens["pad"] if tokens["pad"] in ids else None
