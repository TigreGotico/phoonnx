"""alphacep vosk-tts voices."""
from typing import Any, Dict

from scriptconv.phonemizers.enums import Alphabet, Phonemizer as PhonemeType

from phoonnx.config import Engine
from phoonnx.formats.base import ConfigLoader, LoadedFields, LoadRequest
from phoonnx.formats.piper import vocabulary_from_piper_config
from phoonnx.tokenizer import (TTSTokenizer, Vocabulary, DEFAULT_BLANK_TOKEN,
                               DEFAULT_PAD_TOKEN, DEFAULT_BOS_TOKEN, DEFAULT_EOS_TOKEN)


def from_vosk_config(cfg: Dict[str, Any]) -> 'TTSTokenizer':
    """
    Create a TTSTokenizer for an alphacep vosk-tts voice.

    Tokenization matches piper (blank id 0 interspersed between every token
    with leading/trailing blanks, BOS/EOS wrapping) — which reproduces
    vosk_tts's own ``^ 0 p 0 p … 0 $`` id stream exactly. Compound folding
    is disabled because the phonemizer already emits complete phoneme
    tokens, so merging neighbours (``s`` + ``h`` -> ``sh``) would be wrong.
    """
    voc: Vocabulary = vocabulary_from_piper_config(cfg)
    return TTSTokenizer(voc, add_blank_char=True, add_blank_word=False,
                        blank_at_end=True, blank_at_start=True,
                        use_eos_bos=True, fold_compounds=False)


class VoskLoader(ConfigLoader):
    """alphacep vosk-tts voices: piper-shaped VITS with a dictionary/rule
    Russian g2p.

    Indexed voices name ``engine: vosk``, resolved by the engine-declared
    branch below; this loader also recognises a *local* vosk model directory
    with no declared engine, whose ``config.json`` is piper-shaped
    (list-valued ``phoneme_id_map``, an ``espeak`` stanza) but — unlike a real
    piper config — carries no ``phoneme_type``. :class:`PiperLoader` already
    rejects a config with no ``phoneme_type`` (its own ``piper_version`` fast
    path aside), so the missing key is what keeps a genuine vosk config out of
    :class:`PiperLoader`'s hands regardless of probing order; the
    romanised-Russian phoneme inventory (``a0``/``a1``/``bj``/``sch`` …) is
    the second signal that keeps a piper-shaped config with some *other*,
    unrelated vocabulary from being mistaken for vosk.
    """

    @classmethod
    def detect(cls, request: LoadRequest) -> bool:
        config = request.config
        # an explicitly declared engine is authoritative in both directions:
        # a config naming vosk is trusted even without the tell-tale
        # inventory, and one naming anything else is never claimed by it.
        engine = config.get("engine")
        if engine in ("vosk", Engine.VOSK, Engine.VOSK.value):
            pid = config.get("phoneme_id_map")
            return isinstance(pid, dict) and bool(pid)
        if engine:
            return False
        pid = config.get("phoneme_id_map")
        if not isinstance(pid, dict) or not pid:
            return False
        # a real vosk config carries no phoneme_type of its own - piper does.
        # Without this, a piper (or piper-shaped) config that merely happens
        # to also define "a0"/"sch" phonemes (a custom vocabulary, a fixture)
        # would be stolen from PiperLoader by the inventory check alone.
        if config.get("phoneme_type"):
            return False
        return "a0" in pid and "sch" in pid

    @classmethod
    def load(cls, request: LoadRequest) -> LoadedFields:
        config = request.config

        # fixed special tokens (ids 0/1/2 in every vosk phoneme_id_map)
        config["pad"] = DEFAULT_PAD_TOKEN
        config["blank"] = DEFAULT_BLANK_TOKEN
        config["bos"] = DEFAULT_BOS_TOKEN
        config["eos"] = DEFAULT_EOS_TOKEN

        # the config's own phoneme_type/espeak stanza describes how the
        # dictionary/rule g2p was *derived*, not how this loader tokenizes;
        # the vocabulary is the fixed romanised-Russian phoneme set, so both
        # are pinned rather than inherited from the config or the caller.
        return LoadedFields(
            tokenizer=from_vosk_config(config),
            engine=Engine.VOSK,
            lang_code=request.lang_code or config.get("lang_code") or "ru",
            phoneme_type=PhonemeType.VOSK,
            alphabet=Alphabet.VOSK,
            pinned=frozenset({"phoneme_type", "alphabet"}),
        )
