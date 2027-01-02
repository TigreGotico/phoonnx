"""Phonemic input to an engine that cuts its text: one utterance for each piece.

Each engine runs its own ``encode_text``. The tokenizer is a stub: the ids of a model call
are the code points of its prompt, so the ids name the pieces that the call reads. The
pieces are written by hand from the rules of ``chunk_text``.
"""
from types import SimpleNamespace

import pytest

from phoonnx.config import Alphabet, SynthesisConfig, VoiceConfig
from phoonnx.engines.arktts import ArkTTSAdapter
from phoonnx.engines.llasa import LlasaAdapter
from phoonnx.engines.magpie import MagpieAdapter
from phoonnx.engines.neutts import NeuTTSAdapter
from phoonnx.engines.orpheus import OrpheusAdapter
from phoonnx.engines.outetts import OuteTTSAdapter
from phoonnx.engines.qwen3tts import Qwen3TTSAdapter
from phoonnx.engines.sparktts import SparkTTSAdapter
from phoonnx.engines.supertonic import SuperTonicAdapter
from phoonnx.voice import TTSVoice

LIMIT = 20
# The first sentence has 57 characters and 11 words, so a limit of 20 characters or of
# 4 words cuts it between words into three pieces. The second sentence is under both limits.
LONG = "alpha one two three bravo four five six carol seven nine."
SHORT = "delta ten."
TEXT = f"{LONG} {SHORT}"
PIECES = ("alpha one two three", "bravo four five six", "carol seven nine.", SHORT)

CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "graphemes",
          "alphabet": "ipa", "lang_code": "en-US", "audio": {"sample_rate": 16000},
          "num_symbols": 64, "phoneme_id_map": {"_": [0]}}


def _ids(text):
    return [ord(c) for c in text]


def _encoded(text, *args, **kwargs):
    return SimpleNamespace(ids=_ids(text))


def _set(adapter, **attributes):
    for name, value in attributes.items():
        setattr(adapter, name, value)
    return adapter


def _arktts():
    return _set(ArkTTSAdapter(), tokenizer=SimpleNamespace(tokenize=_ids))


def _llasa():
    return _set(LlasaAdapter(), tokenizer=SimpleNamespace(encode=_encoded))


def _magpie():
    return _set(MagpieAdapter(), tokenizer=SimpleNamespace(kinds={}, encode=lambda text, lang, name: _ids(text)),
                sub_tokenizer_name=lambda lang: "en")


def _neutts():
    return _set(NeuTTSAdapter(), tokenizer=SimpleNamespace(encode=_encoded), _espeak=lambda text: text)


def _orpheus():
    return _set(OrpheusAdapter(), tokenizer=object(), resolve_voice=lambda voice, config: "tara",
                build_prompt_ids=lambda chunk, name: _ids(chunk))


def _outetts():
    return _set(OuteTTSAdapter(), tokenizer=SimpleNamespace(encode=_encoded),
                resolve_speaker=lambda voice, config: None, build_prompt=lambda chunk, speaker: chunk)


def _qwen3tts():
    return _set(Qwen3TTSAdapter(), tokenizer=SimpleNamespace(tokenize=_ids))


def _sparktts():
    return _set(SparkTTSAdapter(), tokenizer=SimpleNamespace(tokenize=_ids))


def _supertonic():
    return _set(SuperTonicAdapter(), tokenizer=SimpleNamespace(tokenize=_ids))


CHARACTERS = {"max_chunk_chars": LIMIT}
ENGINES = [(_arktts, CHARACTERS), (_llasa, CHARACTERS), (_magpie, CHARACTERS), (_neutts, CHARACTERS),
           (_orpheus, CHARACTERS), (_outetts, {"max_chunk_words": 4}), (_qwen3tts, CHARACTERS),
           (_sparktts, CHARACTERS), (_supertonic, CHARACTERS)]
EACH_ENGINE = pytest.mark.parametrize("make, extra", ENGINES, ids=[make.__name__[1:] for make, _ in ENGINES])


def _voice(adapter):
    return TTSVoice(config=VoiceConfig.from_dict(CONFIG), session=SimpleNamespace(), adapter=adapter)


def _pieces(utterance):
    """The pieces that the ids of one model call spell, by their place in ``PIECES``."""
    prompt = "".join(chr(i) for i in utterance.ids)
    return [n for n, piece in enumerate(PIECES) if piece in prompt]


def test_each_piece_is_within_the_limit_and_the_long_sentence_is_not():
    assert [len(piece) for piece in PIECES] == [19, 19, 17, 10]
    assert [len(piece.split()) for piece in PIECES] == [4, 4, 3, 2]
    assert (len(LONG), len(LONG.split())) == (57, 11)
    assert " ".join(PIECES) == TEXT


@EACH_ENGINE
def test_phonemic_input_gives_one_utterance_for_each_piece(make, extra):
    voice = _voice(make())
    plain = list(voice.prepare(TEXT, SynthesisConfig(extra=extra)))
    phonemic = list(voice.prepare(TEXT, SynthesisConfig(extra=extra, input_alphabet=Alphabet.IPA)))

    assert [_pieces(u) for u in plain] == [[0], [1], [2], [3]]
    assert [_pieces(u) for u in phonemic] == [[0], [1], [2], [3]]
    assert [u.ids for u in phonemic] == [u.ids for u in plain]


@EACH_ENGINE
def test_a_piece_of_a_cut_sentence_has_no_text_and_no_symbols(make, extra):
    """The encoder does not know where the engine cut the sentence. A sentence in one piece
    keeps its text and its symbols."""
    phonemic = _voice(make()).prepare(TEXT, SynthesisConfig(extra=extra, input_alphabet=Alphabet.IPA))

    assert [(u.text, u.symbols) for u in phonemic] == [(None, None)] * 3 + [(SHORT, tuple(SHORT))]
