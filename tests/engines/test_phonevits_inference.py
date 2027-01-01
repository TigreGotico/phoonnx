"""PhoneVITS inference: units, features and segment indices in text, IPA and mixed input.

The voice uses the ``graphemes`` phonemizer, which needs no download and gives one
symbol per letter. The stand-in graph has the inputs of the PhoneVITS export. The
expected ids are written by hand from the tables of docs/training/phonevits.md.
``test_phonevits_model.py`` runs a real export through the same adapter.
"""
import json
from pathlib import Path
from unittest.mock import patch

import jsonschema
import numpy as np
import pytest
from onnx import TensorProto, helper, save

pytest.importorskip("phonematcher")

import phoonnx  # noqa: E402
from phoonnx.config import Alphabet, SynthesisConfig, VoiceConfig  # noqa: E402
from phoonnx.encoders import Utterance  # noqa: E402
from phoonnx.engines import detect_engine  # noqa: E402
from phoonnx.engines.phonevits import PhoneVitsAdapter  # noqa: E402
from phoonnx.engines.vits import VitsAdapter  # noqa: E402
from phoonnx.errors import VoiceLoadError  # noqa: E402
from phoonnx.phone_units import SPECIAL_IDS  # noqa: E402
from phoonnx.postprocess import with_params  # noqa: E402
from phoonnx.request import build_request  # noqa: E402
from phoonnx.voice import TTSVoice  # noqa: E402

GRAPHEME_MAP = {"a": 13, "b": 14, "c": 15, "t": 16, "o": 17, "é": 18}
INVENTORY = ["a", "b", "k", "o", "t"]
# a subset in another order than phonematcher's (cons, cont, ant, tense), so a feature is read by name
NAMES = ["cont", "tense", "cons", "ant"]
CONFIG = {
    "phoonnx_version": "1.0.0", "engine": "phonevits", "phoneme_type": "graphemes", "alphabet": "ipa",
    "lang_code": "pt-PT", "audio": {"sample_rate": 16000}, "num_symbols": 19, "text_casing": "lower",
    "keep_punctuation": True, "lang_id_map": {"und": 0, "pt-PT": 1, "es-ES": 2}, "num_langs": 3,
    "special_ids": SPECIAL_IDS, "grapheme_id_map": GRAPHEME_MAP, "feature_names": NAMES,
    "phonematcher_version": "3.3.0a1", "ctc_segments": INVENTORY, "input_modes": ["text", "ipa", "mixed"],
}
_ = None

# text mode: (text, ids, segments); 1 BOS, 2 EOS, 3 the word blank, 4 a phone, 5 and 7 to 12 stress and marks
TEXT_UNITS = [
    ("cab", [1, 15, 13, 14, 2], [_] * 5),
    ("a cat", [1, 13, 3, 15, 13, 16, 2], [_] * 7),
    ("Cat", [1, 15, 13, 16, 2], [_] * 5),
    ("te\u0301", [1, 16, 18, 2], [_] * 4),
    ("a [[kat]]", [1, 13, 3, 4, 4, 4, 2], [_, _, _, "k", "a", "t", _]),
    ("[[ˈbo]] cat", [1, 5, 4, 4, 3, 15, 13, 16, 2], [_, _, "b", "o", _, _, _, _, _]),
    # one phone for a base and its marks, and a word blank between two words of a block
    ("[[t\u0361ʃa\u0303 o]]", [1, 4, 4, 3, 4, 2], [_, "t\u0361ʃ", "ã", _, "o", _]),
    # "." is a syllable boundary in a block, and a full stop in text
    ("[[ka.to]].", [1, 4, 4, 4, 4, 8, 2], [_, "k", "a", "t", "o", _, _]),
    # a character outside grapheme_id_map is dropped
    ("cxab", [1, 15, 13, 14, 2], [_] * 5),
]


def _graph(path: Path):
    """Audio = the ids as floats, one sample per id. The other inputs only have to be fed."""
    inputs = [helper.make_tensor_value_info("input", TensorProto.INT64, ["b", "t"]),
              helper.make_tensor_value_info("features", TensorProto.FLOAT, ["b", "t", len(NAMES)]),
              helper.make_tensor_value_info("segment_index", TensorProto.INT64, ["b", "t"]),
              helper.make_tensor_value_info("input_lengths", TensorProto.INT64, ["b"]),
              helper.make_tensor_value_info("scales", TensorProto.FLOAT, [3]),
              helper.make_tensor_value_info("langid", TensorProto.INT64, ["b"])]
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["b", "t"])
    nodes = [helper.make_node("Cast", ["input"], ["output"], to=TensorProto.FLOAT)]
    model = helper.make_model(helper.make_graph(nodes, "phonevits", inputs, [output]),
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    save(model, str(path))


def _load(tmp_path, **overrides):
    config = {k: v for k, v in {**CONFIG, **overrides}.items() if v is not None}
    _graph(tmp_path / "pv.onnx")
    (tmp_path / "pv.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return TTSVoice.load(tmp_path / "pv.onnx", tmp_path / "pv.json")


@pytest.fixture(scope="module")
def voice(tmp_path_factory):
    return _load(tmp_path_factory.mktemp("phonevits"))


def _units(voice, text, input_alphabet=None, **extra):
    """The ids and the segments of each utterance of *text*."""
    return [(list(u.ids), list(u.params["phone_segments"]))
            for u in voice.prepare(text, SynthesisConfig(input_alphabet=input_alphabet, extra=extra))]


def _feed(voice, utterance, **config):
    request = build_request(voice.config, voice.adapter, utterance.ids,
                            with_params(SynthesisConfig(**config), utterance), defaults=voice.adapter.default_params())
    return voice.adapter.build_feed_dict(request, voice.session)


# --- load ---------------------------------------------------------------------

def test_only_the_engine_name_selects_the_adapter(voice):
    assert type(voice.adapter) is PhoneVitsAdapter
    assert type(detect_engine(config={"engine": "phonevits"})) is PhoneVitsAdapter
    assert type(detect_engine(config={**CONFIG, "engine": "vits"})) is VitsAdapter


@pytest.mark.parametrize("config", [{"engine": "piper"}, {"engine": "coqui"}, {"phoneme_type": "espeak"},
                                    {"audio": {}}, {"engine": "nosuch"}])
def test_a_config_of_another_engine_is_never_detected_as_phonevits(config):
    # PhoneVitsAdapter subclasses VitsAdapter, so only the exact type tells them apart
    assert type(detect_engine(config=config)) is VitsAdapter


#: Six symbols, as a native VITS config names them
VITS_IDS = {"_": 0, "^": 1, "$": 2, " ": 3, "a": 4, "b": 5}


@pytest.mark.parametrize("key", ["special_ids", "grapheme_id_map", "feature_names", "phonematcher_version",
                                 "ctc_segments", "input_modes"])
def test_a_phonevits_key_in_the_config_of_another_engine_is_ignored(key):
    native = {"phoonnx_version": "1.0.0", "engine": "vits", "phoneme_type": "graphemes", "alphabet": "ipa",
              "lang_code": "pt-PT", "audio": {"sample_rate": 16000}, "num_symbols": 6, "phoneme_id_map": VITS_IDS,
              key: CONFIG[key]}
    schema = json.loads((Path(phoonnx.__file__).parent / "config.schema.json").read_text(encoding="utf-8"))
    first = VoiceConfig.from_dict(native)
    assert first.phonevits == {}
    written = first.to_dict()
    jsonschema.validate(written, schema)
    again = VoiceConfig.from_dict(json.loads(json.dumps(written)))
    assert len(again.tokenizer.vocabulary.char2idx) == 6
    assert again.tokenizer.vocabulary.char2idx == VITS_IDS


@pytest.mark.parametrize("key", ["special_ids", "grapheme_id_map", "feature_names", "ctc_segments"])
def test_a_config_without_a_phonevits_field_is_refused(tmp_path, key):
    with pytest.raises(VoiceLoadError, match=f"has no {key}: export the voice again"):
        _load(tmp_path, **{key: None})


def test_other_special_ids_are_refused(tmp_path):
    with pytest.raises(VoiceLoadError, match="phoonnx reads"):
        _load(tmp_path, special_ids={**SPECIAL_IDS, "^": 2, "$": 1})


def test_a_feature_that_the_installed_phonematcher_lacks_is_refused(tmp_path):
    with pytest.raises(VoiceLoadError, match=r"no feature \['whistled'\]: the voice needs phonematcher 3.3.0a1"):
        _load(tmp_path, feature_names=[*NAMES, "whistled"])


def test_a_grapheme_id_outside_the_embedding_is_refused(tmp_path):
    with pytest.raises(VoiceLoadError, match="uses id 18, but the model has num_symbols=18"):
        _load(tmp_path, num_symbols=18)


def test_the_config_reads_back_from_to_dict_and_fits_the_schema(voice):
    schema = json.loads((Path(phoonnx.__file__).parent / "config.schema.json").read_text(encoding="utf-8"))
    native = voice.config.to_dict()
    jsonschema.validate(native, schema)
    assert "phoneme_id_map" not in native
    assert len(voice.config.phonevits) == 6
    again = VoiceConfig.from_dict(json.loads(json.dumps(native)))
    assert again.phonevits == voice.config.phonevits == {k: CONFIG[k] for k in voice.config.phonevits}
    assert again.tokenizer.vocabulary.char2idx == voice.tokenizer.vocabulary.char2idx
    with pytest.raises(jsonschema.ValidationError, match="'ctc_segments' is a required property"):
        jsonschema.validate({k: v for k, v in native.items() if k != "ctc_segments"}, schema)


# --- text to units --------------------------------------------------------------

@pytest.mark.parametrize("text, ids, segments", TEXT_UNITS)
def test_text_mode_units(voice, text, ids, segments):
    assert _units(voice, text) == [(ids, segments)]


def test_text_mode_reads_a_mark_as_its_grapheme_when_the_voice_has_one(voice, tmp_path):
    assert _units(voice, "a, a")[0][0] == [1, 13, 7, 3, 13, 2]
    with_comma = _load(tmp_path, grapheme_id_map={**GRAPHEME_MAP, ",": 19}, num_symbols=20)
    assert _units(with_comma, "a, a")[0][0] == [1, 13, 19, 3, 13, 2]


def test_text_mode_never_runs_the_phonemizer(voice):
    with patch.object(type(voice.phonemizer), "phonemize_segments", side_effect=AssertionError("phonemizer ran")):
        assert _units(voice, "a [[kat]]")[0][0] == [1, 13, 3, 4, 4, 4, 2]


@pytest.mark.parametrize("text", ["", "  ", "x"])
def test_text_with_no_unit_gives_no_utterance(voice, text):
    assert _units(voice, text) == []


def test_ipa_mode_reads_the_phones_of_the_phonemizer(voice):
    assert _units(voice, "a bat.", input_mode="ipa") == [
        ([1, 4, 3, 4, 4, 4, 8, 2], [_, "a", _, "b", "a", "t", _, _])]


def test_ipa_mode_reads_a_syllable_boundary_of_a_block_as_nothing(voice):
    (ids, segments), = _units(voice, "a [[ka.to]]", input_mode="ipa")
    assert (ids, segments) == ([1, 4, 3, 4, 4, 4, 4, 2], [_, "a", _, "k", "a", "t", "o", _])


def test_ipa_input_joins_a_mark_to_its_base(voice):
    assert _units(voice, "ˈka\u0303", input_alphabet=Alphabet.IPA) == [([1, 5, 4, 4, 2], [_, _, "k", "ã", _])]


@pytest.mark.parametrize("text, ids", [
    ("ka.to", [1, 4, 4, 4, 4, 2]),
    ("ka.ˈto", [1, 4, 4, 5, 4, 4, 2]),
    # at the edge of a word it is a full stop
    ("ka.to.", [1, 4, 4, 4, 4, 8, 2]),
    ("ka .to", [1, 4, 4, 3, 8, 4, 4, 2]),
    ("“ka.to.” bo", [1, 4, 4, 4, 4, 8, 3, 4, 4, 2]),
    ("/ˈka.to./", [1, 5, 4, 4, 4, 4, 8, 2]),
    ("[ˈka.to.]", [1, 5, 4, 4, 4, 4, 8, 2]),
    ("(ka.to.) bo", [1, 4, 4, 4, 4, 8, 3, 4, 4, 2]),
    ("a.\nbo", [1, 4, 8, 4, 4, 2]),
    ("kato.‖kato", [1, 4, 4, 4, 4, 8, 4, 4, 4, 4, 2]),
    ("kato.↘ kato", [1, 4, 4, 4, 4, 8, 3, 4, 4, 4, 4, 2]),
    # a parenthesis, a hyphen, a step mark or a combining mark does not end the word
    ("ˈkæm.(ə.)ɹə", [1, 5, 4, 4, 4, 4, 4, 4, 2]),
    ("ka.-to", [1, 4, 4, 4, 4, 2]),
    ("ka.ꜜto", [1, 4, 4, 4, 4, 2]),
    ("ka\u0303.to", [1, 4, 4, 4, 4, 2]),
    # a step mark with no phone after it, a digit or "_" ends the word
    ("ka.to.ꜜ bo", [1, 4, 4, 4, 4, 8, 3, 4, 4, 2]),
    ("ka.to.ꜜ", [1, 4, 4, 4, 4, 8, 2]),
    ("ka.to.ꜛ‖ba", [1, 4, 4, 4, 4, 8, 4, 4, 2]),
    ("ka.1to", [1, 4, 4, 8, 4, 4, 2]),
    ("ka._to", [1, 4, 4, 8, 4, 4, 2]),
    # a mark after the "." ends the word too
    ("ka..to", [1, 4, 4, 8, 8, 4, 4, 2]),
    ("ka.,to", [1, 4, 4, 8, 7, 4, 4, 2]),
])
def test_a_dot_inside_a_word_of_ipa_input_is_a_syllable_boundary(voice, text, ids):
    assert _units(voice, text, input_alphabet=Alphabet.IPA)[0][0] == ids


def test_a_dot_between_two_words_of_arpa_input_is_a_full_stop(voice):
    (ids, _segments), = _units(voice, "HH AH0 L OW1 . HH AH0 L OW1 ?", input_alphabet=Alphabet.ARPA)
    assert ids == [1, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 10, 2]


def test_a_dot_inside_a_word_of_x_sampa_input_is_a_syllable_boundary(voice):
    assert _units(voice, "ka.to.", input_alphabet=Alphabet.XSAMPA)[0][0] == [1, 4, 4, 4, 4, 8, 2]


def test_the_units_equal_those_of_the_preprocess(voice):
    pytest.importorskip("torch")
    from phoonnx.phone_units import phone_units
    from phoonnx_train.preprocess import Utterance as Row, phonevits_fields

    phonemes = voice.frontend.phonemize_flat("a bat, to cab")
    row = Row("a bat, to cab", Path("a.wav"), phonemes=phonemes, prepared_text="a bat to cab")
    segment_ids = {s: i for i, s in enumerate([*INVENTORY, "c"])}
    fields = phonevits_fields(row, phone_units(phonemes, joined=True), GRAPHEME_MAP, segment_ids)
    (ipa_ids, segments), = _units(voice, "a bat, to cab", input_mode="ipa")
    assert ipa_ids == fields["phone_ids"]
    assert [segment_ids.get(s, -1) for s in segments] == fields["segment_index"]
    assert _units(voice, "a bat to cab")[0][0] == fields["text_ids"]


def test_a_tab_or_a_line_break_is_the_word_blank(voice):
    assert _units(voice, "a\tcat\nab")[0][0] == [1, 13, 3, 15, 13, 16, 3, 13, 14, 2]


def test_an_ipa_mode_utterance_holds_its_text_and_symbols(voice):
    utterance, = voice.prepare("a bat.", SynthesisConfig(extra={"input_mode": "ipa"}))
    assert utterance.text == "a bat."
    assert utterance.symbols == ("a", " ", "b", "a", "t", ".")


def test_a_phonemic_utterance_holds_its_symbols(voice):
    utterance, = voice.prepare("kato", SynthesisConfig(input_alphabet=Alphabet.IPA))
    assert utterance.symbols == ("k", "a", "t", "o")


def test_phonemic_input_with_no_phone_gives_no_utterance(voice):
    assert _units(voice, "‖", input_alphabet=Alphabet.IPA) == []


def test_the_voice_default_mode_comes_from_engine_params(tmp_path):
    voice = _load(tmp_path, engine_params={"input_mode": "ipa"})
    assert _units(voice, "bat")[0][0] == [1, 4, 4, 4, 2]
    assert _units(voice, "bat", input_mode="text")[0][0] == [1, 14, 13, 16, 2]


def test_an_unknown_mode_raises(voice):
    with pytest.raises(ValueError, match="input_mode 'mixed' is not one of"):
        _units(voice, "cab", input_mode="mixed")


# --- the feed -------------------------------------------------------------------

def test_the_feed_has_the_vector_and_the_inventory_index_of_each_phone(voice):
    # ʃ is not in the inventory: it has a vector and no index
    utterance, = voice.prepare("a [[tʃ]]")
    feed = _feed(voice, utterance)
    assert set(feed) == {"input", "features", "segment_index", "input_lengths", "scales", "langid"}
    assert feed["input"].tolist() == [[1, 13, 3, 4, 4, 2]]
    assert feed["segment_index"].tolist() == [[-1, -1, -1, INVENTORY.index("t"), -1, -1]]
    assert feed["segment_index"].dtype == np.int64 and feed["features"].dtype == np.float32
    zeros = [0.0] * len(NAMES)
    assert feed["features"].tolist() == [
        [zeros, zeros, zeros, [-1.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0, -1.0], zeros]]


@pytest.mark.parametrize("language, langid", [(None, 1), ("es-ES", 2), (2, 2)])
def test_the_feed_has_the_language_id(voice, language, langid):
    config = SynthesisConfig(language=language)
    utterance, = voice.prepare("cab", config)
    assert _feed(voice, utterance, language=language)["langid"].tolist() == [langid]


@pytest.mark.parametrize("language, langid", [(None, 1), ("es-ES", 2), ("und", 0)])
def test_ipa_input_has_the_language_id_of_the_voice_when_the_call_names_none(voice, language, langid):
    config = SynthesisConfig(language=language, input_alphabet=Alphabet.IPA)
    utterance, = voice.prepare("kato", config)
    assert _feed(voice, utterance, language=language)["langid"].tolist() == [langid]


@pytest.mark.parametrize("input_alphabet", [None, Alphabet.IPA])
def test_a_lang_code_outside_the_map_takes_the_id_of_its_nearest_language(tmp_path, input_alphabet):
    voice = _load(tmp_path, lang_code="pt-AO")
    utterance, = voice.prepare("cab", SynthesisConfig(input_alphabet=input_alphabet))
    assert _feed(voice, utterance)["langid"].tolist() == [1]


def test_phone_ids_without_their_segments_raise(voice):
    with pytest.raises(ValueError, match="needs its segment"):
        voice.render(Utterance(text=None, symbols=None, ids=(1, 4, 2)))
    assert voice.render(Utterance(text=None, symbols=None, ids=(1, 13, 2))).audio_float_array.size == 3


def test_synthesis_runs_the_graph(voice):
    chunk, = voice.synthesize("a [[kat]]")
    assert chunk.phoneme_ids == [1, 13, 3, 4, 4, 4, 2]
    assert np.isfinite(chunk.audio_float_array).all() and chunk.audio_float_array.size == 7
