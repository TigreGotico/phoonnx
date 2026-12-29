"""The x-vits 0.4 runtime: the prosody limits, the style embeddings, the level and pace of a style,
the load of a voice folder and the index entries of the published voices.

The expected values come from arithmetic on the stand-in graphs of ``tests.test_xvits``, from the
tests of the x-vits repository (``tests/test_xvits.py`` and ``tests/test_effort.py`` at commit
ae1afdf) and from the model cards of the three voices.
"""
import json
import math
import re

import numpy as np
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from phoonnx.config import Alphabet, AudioPost, Engine, SynthesisConfig, VoiceConfig
from phoonnx.engines.base import AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.engines.xvits import (XVitsAdapter, cap_stress_frames, fix_voicing, per_channel,
                                   soft_pitch_ceiling, template_offset, voiced_effort)
from phoonnx.model_manager import TTSModelManager
from phoonnx.voice import TTSVoice
from tests.test_prepare_render import CONFIG
from tests.test_xvits import HOP, TEMPLATE, _adapter, _constant, _encoder, _request, _runtime

# ----------------------------------------------------------------------------- helpers


def test_per_channel_gives_one_weight_for_each_target():
    # the three rows of the x-vits test
    assert per_channel("0.5") == [0.5] * 4
    assert per_channel("0.8,0.7") == [0.8, 0.7, 0.7, 0.7]
    assert per_channel("0.8,0.7,1.0") == [0.8, 0.7, 0.7, 1.0]
    # a fifth target, vocal effort, takes the energy weight or its own
    assert per_channel("0.8,0.7,1.0", 5) == [0.8, 0.7, 0.7, 1.0, 1.0]
    assert per_channel("1,2,3,4", 5) == [1.0, 2.0, 2.0, 3.0, 4.0]
    assert per_channel(0.5) == [0.5] * 4 and per_channel([1, 2]) == [1.0, 2.0, 2.0, 2.0]


def test_voiced_effort_bridges_the_unvoiced_tokens():
    effort = np.array([9.0, 1.0, -9.0, 3.0, 9.0])
    np.testing.assert_allclose(voiced_effort(effort, np.array([0.0, 1.0, 0.0, 1.0, 0.0])), [1.0, 1.0, 2.0, 3.0, 3.0])
    np.testing.assert_allclose(voiced_effort(effort, np.zeros(5)), np.full(5, 2.6))


def test_soft_pitch_ceiling_bends_only_the_voiced_tokens_above_it():
    pitch = np.array([0.5, 2.0, 3.5, 3.5], np.float32)
    out = soft_pitch_ceiling(pitch, np.array([1.0, 1.0, 1.0, 0.0]), ceiling=2.5)
    assert out.tolist() == pytest.approx([0.5, 2.0, 2.5 + 0.25 * math.tanh(4.0), 3.5], abs=1e-6)


def test_cap_stress_frames_moves_the_excess_to_the_next_voiced_symbol():
    frames = np.array([4, 18, 2, 3], np.float32)
    assert cap_stress_frames(frames, ["p", "ˌ", "i", "_"], cap=9).tolist() == [4, 9, 11, 3]
    # no voiced symbol in the 10 tokens after the mark: the mark keeps its frames
    assert cap_stress_frames(np.array([18] + [1] * 11, np.float32), ["ˈ"] + ["t"] * 11, cap=9)[0] == 18


def test_fix_voicing_follows_the_phonemes():
    prosody = np.array([[1.0, 5.0, 0.0, 3.0, 0.0, 0.0], [1.0, 0.9, 0.0, 1.0, 0.2, 0.3]], np.float32)
    out = fix_voicing(prosody, ["a", "t", "_", "a", "_", "n"])
    # "t" loses its pitch and most of its voicing; its pad stays; the pad between "a" and "n" and
    # the "n" become voiced, with the pitch of the last voiced token before them
    assert out[0].tolist() == [1.0, 0.0, 0.0, 3.0, 3.0, 3.0]
    assert out[1].tolist() == pytest.approx([1.0, 0.4, 0.0, 1.0, 1.0, 1.0])
    middle = fix_voicing(np.array([[2.0, 0.0, 4.0], [1.0, 0.0, 1.0]], np.float32), ["a", "ə", "a"])
    assert middle.tolist() == [[2.0, 3.0, 4.0], [1.0, 1.0, 1.0]]
    assert prosody[1, 1] == np.float32(0.9)  # the input is not changed


def test_template_offset_is_a_rise_plus_a_bump_and_zero_without_the_shape():
    template = {"energy": {"C": 0.1, "B": 0.2, "mu": 0.0, "s_l": 1.0, "s_r": 1.0},
                "styles": {"happy": {"energy": {"C": 1.0, "B": 0.0, "mu": 0.0, "s_l": 1.0, "s_r": 1.0}}}}
    offsets = np.array([0.0, 1.0, np.nan], np.float32)
    assert template_offset(offsets, template, 2.0, None, "energy").tolist() == pytest.approx(
        [2 * 0.3, 2 * (0.1 + 0.2 * math.exp(-0.5)), 0.0], abs=1e-6)
    assert template_offset(offsets, template, 1.0, "happy", "energy").tolist() == [1.0, 1.0, 0.0]
    assert template_offset(offsets, template, 2.0, None, "tilt").tolist() == [0.0, 0.0, 0.0]


# ----------------------------------------------------------------------------- synthesis


def _five_targets(feed):
    """A constant velocity on five targets: token 1 is unvoiced and has an effort of its own."""
    rows = np.array([[0.0] * 3, [1.0] * 3, [1.0, 0.0, 1.0], [0.5] * 3, [2.0, 9.0, 4.0]], np.float32)
    assert feed["x_t"].shape == (1, 5, 3)
    return rows[None]


def _effort_runtime(tilt_voiced):
    runtime = _runtime()
    runtime["predictor"]["n_targets"] = 5
    runtime["predictor"]["stats"]["tilt_voiced"] = tilt_voiced
    return runtime


def test_a_voice_with_five_targets_feeds_the_effort_bridged_over_the_unvoiced_tokens():
    adapter = _adapter(_five_targets, [0.0] * 3, runtime=_effort_runtime(True))
    adapter.synthesize(_request(emphasis="none"), _encoder())
    # [pitch gated by voicing, voicing, energy, effort]: token 1 takes the effort between its neighbours
    np.testing.assert_allclose(adapter.acoustic.feeds[0]["prosody"][0],
                               [[1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.5] * 3, [2.0, 3.0, 4.0]], atol=1e-6)


def test_the_effort_stays_as_sampled_when_the_voice_measures_it_on_every_token():
    adapter = _adapter(_five_targets, [0.0] * 3, runtime=_effort_runtime(False))
    adapter.synthesize(_request(emphasis="none"), _encoder())
    np.testing.assert_allclose(adapter.acoustic.feeds[0]["prosody"][0, 3], [2.0, 9.0, 4.0], atol=1e-6)


def _styled(**defaults):
    """Free prosody [., 0.2, 0.3, 0.4] and happy prosody [., 0.5, 0.6, 0.1], before guidance."""
    return _adapter(_constant({0: [0.1, 0.2, 0.3, 0.4], 4: [0.5, 0.5, 0.6, 0.1]}), [0.0] * 3,
                    runtime=_runtime(**defaults))


def _pitch(adapter):
    return adapter.acoustic.feeds[-1]["prosody"][0, 0, 0]


def test_guidance_of_the_style_of_the_call_and_the_style_strength():
    # pitch = free + w * (happy - free) = 0.2 + 0.3 w. The runtime default is w = 2.
    adapter = _styled(style_guidance={"happy": "1.0,3.0"})
    adapter.synthesize(_request(style="happy", emphasis="none"), _encoder())
    assert _pitch(adapter) == pytest.approx(0.2 + 0.3 * 3, abs=1e-6)
    adapter.synthesize(_request(style="happy", emphasis="none", guidance="1,4"), _encoder())
    assert _pitch(adapter) == pytest.approx(0.2 + 0.3 * 4, abs=1e-6)
    # a strength of 0.5 halves the distance of each weight from 1: 3 -> 2
    adapter.synthesize(_request(style="happy", emphasis="none", style_strength=0.5), _encoder())
    assert _pitch(adapter) == pytest.approx(0.2 + 0.3 * 2, abs=1e-6)
    # a strength of 0 leaves the unguided style
    adapter.synthesize(_request(style="happy", emphasis="none", style_strength=0.0), _encoder())
    assert _pitch(adapter) == pytest.approx(0.5, abs=1e-6)


def test_prosody_temperature_scales_the_noise_of_each_target():
    adapter = _styled()
    adapter.synthesize(_request(seed=5, prosody_temperature="1,0"), _encoder())
    start = adapter.predictor.feeds[0]["x_t"]
    noise = np.random.default_rng(5).standard_normal((1, 4, 3)).astype(np.float32)
    np.testing.assert_array_equal(start[0, 0], noise[0, 0])
    assert not start[0, 1:].any()
    # the number 0 is a temperature too, not an absent option
    hot = _styled(pp_temperature="1.0")
    hot.synthesize(_request(seed=5), _encoder())
    np.testing.assert_array_equal(hot.predictor.feeds[0]["x_t"], noise)
    hot.synthesize(_request(seed=5, prosody_temperature=0.0), _encoder())
    assert not hot.predictor.feeds[len(hot.predictor.feeds) // 2]["x_t"].any()


def test_a_guidance_of_zero_is_a_weight_and_an_empty_style_is_no_style():
    adapter = _styled()
    def energy():
        return adapter.acoustic.feeds[-1]["prosody"][0, 2, 0]

    # energy = free + w * (happy - free) = 0.4 - 0.3 w, and the runtime default is w = 2
    adapter.synthesize(_request(style="happy", emphasis="none"), _encoder())
    assert energy() == pytest.approx(-0.2, abs=1e-6)
    adapter.synthesize(_request(style="happy", emphasis="none", guidance=0.0), _encoder())
    assert energy() == pytest.approx(0.4, abs=1e-6)
    adapter.synthesize(_request(style="", emphasis="none"), _encoder())
    assert energy() == pytest.approx(0.4, abs=1e-6)  # the free prosody
    # an empty string is an absent option
    adapter.synthesize(_request(style="happy", emphasis="none", guidance="", prosody_temperature=""), _encoder())
    assert energy() == pytest.approx(-0.2, abs=1e-6)


def test_an_unvoiced_style_has_no_pitch_and_no_voicing():
    adapter = _styled(unvoiced_styles=["happy"], voicing_fix=True)
    adapter.symbols = {5: "a", 6: "a", 7: "a"}
    adapter.synthesize(_request(style="happy", emphasis="none"), _encoder())
    prosody = adapter.acoustic.feeds[0]["prosody"][0]
    assert not prosody[:2].any()
    np.testing.assert_allclose(prosody[2], [0.4 + 2 * (0.1 - 0.4)] * 3, atol=1e-6)


def test_voicing_fix_takes_the_pitch_of_a_voiceless_consonant():
    adapter = _adapter(_constant({0: [0.0, 1.0, 1.0, 0.0]}), [0.0] * 3, runtime=_runtime(voicing_fix=True))
    adapter.symbols = {5: "a", 6: "t", 7: "a"}
    adapter.synthesize(_request(emphasis="none"), _encoder())
    prosody = adapter.acoustic.feeds[0]["prosody"][0]
    assert prosody[0].tolist() == [1.0, 0.0, 1.0]
    assert prosody[1].tolist() == pytest.approx([1.0, 0.4, 1.0])


def test_pitch_ceiling_of_a_style():
    adapter = _styled(pitch_ceiling={"happy": 0.5})
    adapter.synthesize(_request(style="happy", emphasis="none"), _encoder())
    # the happy pitch is 0.8: 0.3 above the ceiling, bent with a knee of 0.25
    assert _pitch(adapter) == pytest.approx(0.5 + 0.25 * math.tanh(0.3 / 0.25), abs=1e-6)


def _frames(adapter):
    return adapter.acoustic.feeds[-1]["w_ceil"][0, 0].tolist()


def test_a_style_keeps_its_own_pace_and_the_length_scale_of_the_call_changes_it_in_proportion():
    adapter = _adapter(_constant({0: [0.0] * 4, 4: [0.0] * 4, 6: [0.0] * 4}), [math.log(2.0)] * 3,
                       runtime=_runtime(style_length_scale={"happy": 3.0}))
    adapter.synthesize(_request(style="happy"), _encoder())
    assert _frames(adapter) == [6.0] * 3  # ceil(2 * 3.0)
    adapter.synthesize(_request(style="happy", length_scale=0.75), _encoder())
    assert _frames(adapter) == [3.0] * 3  # 0.75 is half of the default 1.5: ceil(2 * 1.5)
    adapter.synthesize(_request(style="sad"), _encoder())
    assert _frames(adapter) == [3.0] * 3  # a style with no pace of its own: ceil(2 * 1.5)


def test_stress_max_frames_caps_a_stress_mark():
    adapter = _adapter(_constant({0: [0.0] * 4}), [math.log(4.0), 0.0, 0.0],
                       runtime=_runtime(stress_max_frames=2.0))
    adapter.symbols = {5: "ˈ", 6: "a", 7: "t"}
    result = adapter.synthesize(_request(emphasis="none"), _encoder())
    # ceil([4, 1, 1] * 1.5) = [6, 2, 2]; the cap is ceil(2.0 * 1.5) = 3, and the vowel takes the other 3
    assert _frames(adapter) == [3.0, 5.0, 2.0]
    assert result.audio.size == 10 * HOP


def test_the_embeddings_of_the_style_go_to_the_durations_and_the_acoustic_model():
    adapter = _adapter(_constant({0: [0.0] * 4, 4: [0.0] * 4, 6: [0.0] * 4}), [0.0] * 3)
    adapter.runtime["speakers"] = ["sad", "happy"]
    adapter.speaker_g = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
    adapter.speaker_dp_g = np.array([[0.1] * 4, [0.2] * 4], np.float32)
    adapter.synthesize(_request(style="happy"), _encoder())
    assert adapter.acoustic.feeds[0]["spk"].tolist() == [[[3.0], [4.0]]]
    # the happy row of the style offsets (index 4) plus the happy embedding of the durations
    np.testing.assert_allclose(adapter.durations.feeds[0]["h_add"][0, :, 0], np.arange(16, 20) / 10 + 0.2)
    # no style, and no "neutral" embedding: the first one
    adapter.synthesize(_request(), _encoder())
    assert adapter.acoustic.feeds[1]["spk"].tolist() == [[[1.0], [2.0]]]
    np.testing.assert_allclose(adapter.durations.feeds[1]["h_add"][0, :, 0], np.arange(0, 4) / 10 + 0.1)
    adapter.runtime["speakers"] = ["neutral", "happy"]
    adapter.synthesize(_request(style="sad"), _encoder())
    assert adapter.acoustic.feeds[2]["spk"].tolist() == [[[1.0], [2.0]]]


def test_a_voice_without_embeddings_feeds_no_speaker_and_needs_no_duration_offsets():
    adapter = _adapter(_constant({0: [0.0] * 4}), [0.0] * 3)
    adapter.style_offsets = None
    adapter.synthesize(_request(), _encoder())
    assert "spk" not in adapter.acoustic.feeds[0]
    assert not adapter.durations.feeds[0]["h_add"].any()


def test_emphasis_raises_the_energy_of_the_marked_word():
    template = {**TEMPLATE, "energy": {"C": 0.4, "B": 0.0, "mu": 0.0, "s_l": 1.0, "s_r": 1.0}}
    adapter = _adapter(_constant({0: [0.0, 1.0, 1.0, 0.0]}), [0.0] * 4, template=template)
    adapter.symbols = {5: "a", 6: "b", 7: "a", 8: "b"}
    adapter.synthesize(_request(length=4, emphasis="marked", token_words=[0, 0, 1, 1], word_flags=[False, True]),
                       _encoder())
    # log energy 0.4 over the energy deviation 2.0 of the voice
    np.testing.assert_allclose(adapter.acoustic.feeds[0]["prosody"][0, 2], [0.0, 0.0, 0.2, 0.2], atol=1e-6)


# ----------------------------------------------------------------------------- level of a style


class _LoudAdapter(XVitsAdapter):
    def synthesize(self, request, session):
        return AdapterSynthesisResult(audio=np.array([0.5, -0.25, 0.0, 0.25], np.float32))


def _loud_voice():
    adapter = _LoudAdapter()
    voice = TTSVoice(config=VoiceConfig.from_dict(dict(CONFIG)), session=object(), adapter=adapter)
    adapter.configure(voice.config)
    adapter.runtime = _runtime(style_gain_db={"sad": -20.0, "happy": 6.0})
    return voice


def test_output_gain_is_the_level_of_the_style_of_the_call():
    adapter = _loud_voice().adapter
    assert adapter.output_gain({"style": "sad"}) == pytest.approx(0.1)  # -20 dB
    assert adapter.output_gain({"style": "happy"}) == pytest.approx(10 ** 0.3)  # 6 dB
    assert adapter.output_gain({"style": "default"}) == adapter.output_gain({}) == adapter.output_gain({"style": ""}) == 1.0
    assert XVitsAdapter().output_gain({"style": "sad"}) == 1.0  # no runtime, no level


def _spoken(voice, text="hi", normalize=False, **extra):
    config = SynthesisConfig(audio=AudioPost(normalize=normalize), extra={"emphasis": "none", **extra})
    return np.concatenate([chunk.audio_float_array for chunk in voice.synthesize(text, config)])


def test_a_style_of_the_voice_config_has_its_level_and_the_style_of_the_call_wins():
    voice = _loud_voice()
    voice.config.engine_params["style"] = "sad"
    assert np.abs(_spoken(voice)).max() == pytest.approx(0.05)
    assert np.abs(_spoken(voice, style="default")).max() == pytest.approx(0.5)


def test_the_level_is_of_the_style_that_renders_the_utterance():
    voice = _loud_voice()
    utterance = next(voice.prepare("hi", SynthesisConfig(extra={"style": "sad", "emphasis": "none"})))
    raw = AudioPost(normalize=False)
    plain = voice.render(utterance, SynthesisConfig(audio=raw, extra={"style": "default"}))
    quiet = voice.render(utterance, SynthesisConfig(audio=raw, extra={"style": "sad"}))
    assert np.abs(plain.audio_float_array).max() == pytest.approx(0.5)
    assert np.abs(quiet.audio_float_array).max() == pytest.approx(0.05)


def test_phonemic_input_has_the_level_of_the_style():
    voice = _loud_voice()
    config = SynthesisConfig(audio=AudioPost(normalize=False), input_alphabet=Alphabet.IPA, extra={"style": "sad"})
    audio = np.concatenate([chunk.audio_float_array for chunk in voice.synthesize("haɪ", config)])
    assert np.abs(audio).max() == pytest.approx(0.05)


@pytest.mark.parametrize("normalize", [True, False])
def test_the_voice_applies_the_level_of_the_style_after_it_levels_the_sentence(normalize):
    voice = _loud_voice()

    def audio(style):
        config = SynthesisConfig(audio=AudioPost(normalize=normalize), extra={"style": style, "emphasis": "none"})
        return np.concatenate([chunk.audio_float_array for chunk in voice.synthesize("hi", config)])

    np.testing.assert_allclose(audio("sad"), audio("default") * 0.1, atol=1e-6)
    assert np.abs(audio("default")).max() == pytest.approx(1.0 if normalize else 0.5)


def test_the_parts_of_a_stream_have_the_level_of_the_style():
    voice = _loud_voice()
    raw = AudioPost(normalize=False)
    quiet = list(voice.stream("hi", SynthesisConfig(audio=raw, extra={"style": "sad"})))
    plain = list(voice.stream("hi", SynthesisConfig(audio=raw, extra={"style": "default"})))
    np.testing.assert_allclose(quiet[0].audio_float_array, plain[0].audio_float_array * 0.1, atol=1e-6)


# ----------------------------------------------------------------------------- loading a voice folder


def _encoder_graph(path):
    """``ids`` [1, T], ``lengths`` [1] -> ``x`` [1, 1, T], ``x_mask`` [1, 1, T]: the signature of an x-vits encoder."""
    ids = helper.make_tensor_value_info("ids", TensorProto.INT64, [1, "T"])
    lengths = helper.make_tensor_value_info("lengths", TensorProto.INT64, [1])
    outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 1, "T"]) for name in ("x", "x_mask")]
    nodes = [helper.make_node("Cast", ["ids"], ["flat"], to=TensorProto.FLOAT),
             helper.make_node("Unsqueeze", ["flat"], ["x"], axes=[1]),
             helper.make_node("Identity", ["x"], ["x_mask"]),
             helper.make_node("Identity", ["lengths"], ["unused"])]
    model = helper.make_model(helper.make_graph(nodes, "encoder", [ids, lengths], outputs),
                              opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 9
    path.write_bytes(model.SerializeToString())


PIPER_CONFIG = {"audio": {"sample_rate": 22050}, "espeak": {"voice": "de"}, "phoneme_type": "espeak",
                "inference": {"noise_scale": 0.667, "length_scale": 1, "noise_w": 0.8},
                "phoneme_id_map": {"_": [0], "^": [1], "$": [2], " ": [3], "a": [4], "c": [5], "ç": [6],
                                   "\u0327": [7]},
                "num_symbols": 256, "num_speakers": 1, "piper_version": "1.0.0"}


def test_a_piper_config_of_an_x_vits_voice_keeps_a_precomposed_symbol_as_one_id(tmp_path):
    _encoder_graph(tmp_path / "encoder.onnx")
    (tmp_path / "config.json").write_text(json.dumps(PIPER_CONFIG), encoding="utf-8")
    voice = TTSVoice.load(tmp_path / "encoder.onnx", config_path=tmp_path / "config.json")
    assert isinstance(voice.adapter, XVitsAdapter)
    assert voice.config.tokenizer.vocabulary.char2idx["ç"] == 6
    assert ort.InferenceSession(str(tmp_path / "encoder.onnx")).get_outputs()[0].name == "x"
    # the same config as a Piper voice reads "ç" as "c" and the cedilla
    piper = VoiceConfig.from_dict(dict(PIPER_CONFIG), engine=Engine.PIPER)
    assert piper.tokenizer.vocabulary.char2idx["ç"] == [5, 7]


def test_the_word_readings_file_of_a_config_is_the_phonemizer_model(tmp_path):
    _encoder_graph(tmp_path / "encoder.onnx")
    readings = {"language": "nl-NL", "lexicon": {"fiets": "ˈfiːts"}}
    (tmp_path / "pronunciation.json").write_text(json.dumps(readings), encoding="utf-8")
    config = {**CONFIG, "engine": "xvits", "phoneme_type": "orthography2ipa", "alphabet": "ipa",
              "lang_code": "nl-NL", "phonemizer_model": "", "pronunciation": "pronunciation.json"}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    voice = TTSVoice.load(tmp_path / "encoder.onnx", config_path=tmp_path / "config.json")
    assert voice.config.phonemizer_model == str(tmp_path / "pronunciation.json")
    # a phonemizer model that the config names wins
    (tmp_path / "own.json").write_text(json.dumps(readings), encoding="utf-8")
    (tmp_path / "config.json").write_text(
        json.dumps({**config, "phonemizer_model": str(tmp_path / "own.json")}), encoding="utf-8")
    voice = TTSVoice.load(tmp_path / "encoder.onnx", config_path=tmp_path / "config.json")
    assert voice.config.phonemizer_model == str(tmp_path / "own.json")


def test_an_espeak_voice_ignores_a_word_readings_file(tmp_path):
    _encoder_graph(tmp_path / "encoder.onnx")
    (tmp_path / "config.json").write_text(
        json.dumps({**PIPER_CONFIG, "pronunciation": "pronunciation.json"}), encoding="utf-8")
    voice = TTSVoice.load(tmp_path / "encoder.onnx", config_path=tmp_path / "config.json")
    assert not voice.config.phonemizer_model


def test_the_phonemizer_of_the_load_decides_who_reads_the_word_readings_file(tmp_path):
    _encoder_graph(tmp_path / "encoder.onnx")
    (tmp_path / "pronunciation.json").write_text(
        json.dumps({"language": "nl-NL", "lexicon": {"fiets": "ˈfiːts"}}), encoding="utf-8")
    config = {**CONFIG, "engine": "xvits", "alphabet": "ipa", "lang_code": "nl-NL", "phonemizer_model": "",
              "pronunciation": "pronunciation.json"}
    for in_config, of_load, reads in (("espeak", "orthography2ipa", True), ("orthography2ipa", "espeak", False)):
        (tmp_path / "config.json").write_text(json.dumps({**config, "phoneme_type": in_config}), encoding="utf-8")
        voice = TTSVoice.load(tmp_path / "encoder.onnx", config_path=tmp_path / "config.json",
                              phoneme_type_str=of_load)
        assert voice.config.phonemizer_model == (str(tmp_path / "pronunciation.json") if reads else "")


def test_a_piper_voice_still_reads_a_precomposed_symbol_as_two_ids(tmp_path):
    # a VITS graph: ``input``, ``input_lengths``, ``scales`` -> ``output``
    inputs = [helper.make_tensor_value_info("input", TensorProto.INT64, [1, "T"]),
              helper.make_tensor_value_info("input_lengths", TensorProto.INT64, [1]),
              helper.make_tensor_value_info("scales", TensorProto.FLOAT, [3])]
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, "T"])
    nodes = [helper.make_node("Cast", ["input"], ["output"], to=TensorProto.FLOAT),
             helper.make_node("Identity", ["input_lengths"], ["unused"]),
             helper.make_node("Identity", ["scales"], ["unused_scales"])]
    model = helper.make_model(helper.make_graph(nodes, "vits", inputs, [output]),
                              opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 9
    (tmp_path / "voice.onnx").write_bytes(model.SerializeToString())
    (tmp_path / "config.json").write_text(json.dumps(PIPER_CONFIG), encoding="utf-8")
    voice = TTSVoice.load(tmp_path / "voice.onnx", config_path=tmp_path / "config.json")
    assert type(voice.adapter) is VitsAdapter
    assert voice.config.tokenizer.vocabulary.char2idx["ç"] == [5, 7]


# ----------------------------------------------------------------------------- the voice index


# voice id -> (language, phonemizer, licence of the model card)
PUBLISHED = {
    "fdemelo/x-vits": ("en-US", "espeak", "CC-BY-NC-4.0"),
    "fdemelo/x-vits-thorsten-emotional": ("de-DE", "espeak", "CC0-1.0"),
    "fdemelo/x-vits-clone496-emotional": ("nl-NL", "orthography2ipa", "CC-BY-NC-4.0"),
}
FILES = {"durations_path": "durations.onnx", "acoustic_path": "acoustic.onnx", "predictor_path": "predictor.onnx",
         "prominence_path": "prominence.onnx", "dp_cond_path": "dp_cond.npz", "speakers_path": "speakers.npz",
         "emphasis_template_path": "emphasis_template.json", "runtime_path": "runtime.json"}
PINNED = re.compile(r"https://huggingface\.co/(fdemelo/[\w.-]+)/resolve/([0-9a-f]{40})/([\w.]+)$")


@pytest.fixture(scope="module")
def index():
    path = TTSModelManager.voice_index_path() / "xvits.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_index_holds_the_three_published_voices(index):
    assert set(index) == set(PUBLISHED)
    for voice_id, (lang, phoneme_type, licence) in PUBLISHED.items():
        entry = index[voice_id]
        assert (entry["engine"], entry["lang"], entry["phoneme_type"], entry["alphabet"], entry["license"]) \
            == ("xvits", lang, phoneme_type, "ipa", licence)
        assert entry["license_source"] == f"https://huggingface.co/{voice_id}"


def test_each_file_of_a_voice_comes_from_one_pinned_commit_of_its_repository(index):
    for voice_id, entry in index.items():
        urls = {"model": entry["model_url"], "config": entry["config_url"], **entry["aux_model_urls"]}
        if entry.get("dictionary_url"):
            urls["dictionary"] = entry["dictionary_url"]
        matches = {key: PINNED.match(url) for key, url in urls.items()}
        assert all(matches.values()), voice_id
        assert {m.group(1) for m in matches.values()} == {voice_id}
        assert len({m.group(2) for m in matches.values()}) == 1
        names = {key: m.group(3) for key, m in matches.items()}
        assert names.pop("model") == "encoder.onnx" and names.pop("config") == "config.json"
        assert names.pop("dictionary", "pronunciation.json") == "pronunciation.json"
        assert names == FILES


def test_only_the_voice_that_reads_with_orthography2ipa_has_a_word_readings_file(index):
    assert {v for v, e in index.items() if e.get("dictionary_url")} == {"fdemelo/x-vits-clone496-emotional"}
    assert index["fdemelo/x-vits"]["phonemizer_lang"] == "en"
    assert index["fdemelo/x-vits-thorsten-emotional"]["phonemizer_lang"] == "de"


def test_the_manager_reads_the_entries(tmp_path):
    manager = TTSModelManager(cache_path=str(tmp_path / "cache.json"))
    manager.merge_default_voices()
    for voice_id, (lang, _, _) in PUBLISHED.items():
        info = manager.voices[voice_id]
        assert info.engine == Engine.XVITS and info.lang == lang
        assert set(info.aux_model_urls) == set(FILES)
