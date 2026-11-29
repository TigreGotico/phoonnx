"""PhoneVITS inference: text, IPA and mixed ids, read by the VITS feed.

The voice uses the ``graphemes`` phonemizer, which needs no download and gives
one phone per letter. The graph is a stand-in with the VITS inputs. The
expected ids are written by hand from the two maps below.
"""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from onnx import TensorProto, helper, save

from phoonnx.config import SynthesisConfig
from phoonnx.engines import detect_engine
from phoonnx.engines.phonevits import PhoneVitsAdapter
from phoonnx.engines.vits import VitsAdapter
from phoonnx.voice import TTSVoice

PHONE_MAP = {"_": 0, "^": 1, "$": 2, " ": 3, "a": 4, "b": 5, "k": 6, "t": 7, "o": 8}
GRAPHEME_MAP = {"a": 9, "b": 10, "c": 11, "t": 12, "o": 13, "é": 14}
CONFIG = {
    "phoonnx_version": "1.0.0", "engine": "phonevits", "phoneme_type": "graphemes", "alphabet": "unicode",
    "lang_code": "pt-PT", "audio": {"sample_rate": 16000}, "num_symbols": 15, "text_casing": "lower",
    "phoneme_id_map": {k: [v] for k, v in PHONE_MAP.items()}, "grapheme_id_map": GRAPHEME_MAP,
    "pad": "_", "blank": "_", "bos": "^", "eos": "$", "add_blank_char": True, "add_blank_word": False,
    "use_eos_bos": True, "blank_at_start": True, "blank_at_end": True,
}

# text mode: BOS, one id per character, EOS; whitespace is the word blank 3
TEXT_IDS = [
    ("cab", [1, 11, 9, 10, 2]),
    ("a cat", [1, 9, 3, 11, 9, 12, 2]),
    ("Cat", [1, 11, 9, 12, 2]),
    ("té", [1, 12, 14, 2]),
    ("a [[kat]]", [1, 9, 3, 6, 0, 4, 0, 7, 2]),
    ("[[bo]] cat", [1, 5, 0, 8, 3, 11, 9, 12, 2]),
    # a character outside grapheme_id_map is dropped, as VITS drops an unknown phone
    ("cxab", [1, 11, 9, 10, 2]),
]
# ipa mode: the phones of "a bat", a blank between every two ids
IPA_IDS = [1, 0, 4, 0, 3, 0, 5, 0, 4, 0, 7, 0, 2]


def _graph(path: Path):
    """Audio = the ids as floats, one sample per id."""
    inputs = [helper.make_tensor_value_info("input", TensorProto.INT64, [1, "T"]),
              helper.make_tensor_value_info("input_lengths", TensorProto.INT64, [1]),
              helper.make_tensor_value_info("scales", TensorProto.FLOAT, [3])]
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, "T"])
    nodes = [helper.make_node("Cast", ["input"], ["output"], to=TensorProto.FLOAT)]
    model = helper.make_model(helper.make_graph(nodes, "phonevits", inputs, [output]),
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    save(model, str(path))


@pytest.fixture(scope="module")
def voice(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("phonevits")
    _graph(tmp / "pv.onnx")
    (tmp / "pv.json").write_text(json.dumps(CONFIG, ensure_ascii=False), encoding="utf-8")
    return TTSVoice.load(tmp / "pv.onnx", tmp / "pv.json")


def _ids(voice, text, **extra):
    return [list(u.ids) for u in voice.prepare(text, SynthesisConfig(extra=extra))]


def test_detect_engine_picks_phonevits_from_the_config():
    assert type(detect_engine(config={"engine": "phonevits", "phoneme_type": "graphemes"})) is PhoneVitsAdapter


def test_the_voice_loads_the_adapter_and_the_grapheme_map(voice):
    assert type(voice.adapter) is PhoneVitsAdapter
    assert voice.config.grapheme_id_map == GRAPHEME_MAP


@pytest.mark.parametrize("text, ids", TEXT_IDS)
def test_text_mode_ids(voice, text, ids):
    assert _ids(voice, text) == [ids]


def test_text_mode_never_runs_the_phonemizer(voice):
    with patch.object(type(voice.phonemizer), "phonemize_segments", side_effect=AssertionError("phonemizer ran")):
        assert _ids(voice, "a [[kat]]") == [TEXT_IDS[4][1]]


def test_ipa_mode_ids_equal_the_vits_tokenizer(voice):
    assert _ids(voice, "a bat", input_mode="ipa") == [IPA_IDS]
    assert voice.tokenizer.tokenize(list("a bat")) == IPA_IDS


def test_the_voice_default_mode_comes_from_engine_params(voice):
    adapter = PhoneVitsAdapter()
    voice.config.engine_params["input_mode"] = "ipa"
    try:
        encoder = adapter.make_encoder(voice.config, voice.frontend, voice.tokenizer)
        assert [list(u.ids) for u in encoder.encode("a bat", SynthesisConfig())] == [IPA_IDS]
        text = encoder.encode("cab", SynthesisConfig(extra={"input_mode": "text"}))
        assert [list(u.ids) for u in text] == [TEXT_IDS[0][1]]
    finally:
        del voice.config.engine_params["input_mode"]


def test_an_unknown_mode_raises(voice):
    with pytest.raises(ValueError, match="input_mode 'mixed'"):
        _ids(voice, "cab", input_mode="mixed")


def test_synthesis_gives_finite_audio_of_the_text_ids(voice):
    chunks = list(voice.synthesize("a cat"))
    audio = np.concatenate([c.audio_float_array for c in chunks])
    assert np.isfinite(audio).all() and audio.size > 0


def test_vits_adapter_is_unchanged_for_a_vits_config():
    assert type(detect_engine(config={**CONFIG, "engine": "vits"})) is VitsAdapter
