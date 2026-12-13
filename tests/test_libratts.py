"""Libra-TTS adapter: prompt, sampler, frontend, decoder state and trimming, without weights."""
import json
import sys

import numpy as np
import onnxruntime
import pytest
from onnx import TensorProto, helper

from phoonnx.engines.libratts import (
    DECODE_CHUNK, ChineseSplit, EnglishLexicon, LibraTTSAdapter, arpa_to_ipa, build_prompt,
    decoder_state_inputs, detect_language, end_run_on, first_code, hash_uniform, language_runs,
    residual_code, sample, spell_arpa, split_utterances, style_text, utterance_seed,
)

# The fields of the published config.json that the adapter reads.
CFG = {
    "sample_rate": 24000, "frame_rate": 12.5, "max_frames": 1200, "num_code_groups": 16,
    "tokens": {"im_start": 151644, "im_end": 151645, "assistant": 77091, "newline": 198, "user": 872,
               "tts_pad": 151671, "tts_bos": 151672, "tts_eos": 151673},
    "codec_ids": {"pad": 2148, "bos": 2149, "eos": 2150, "think": 2154, "nothink": 2155,
                  "think_bos": 2156, "think_eos": 2157},
    "suppressed_code0": [2048, 3072],
    "sampling": {"temperature": 0.5, "top_k": 50, "repetition_penalty": 1.05, "min_new_frames": 2,
                 "sub_temperature": 0.5, "sub_top_k": 50},
    "languages": {"en": {"name": "english", "id": 2050, "chars_per_second": 13.8},
                  "es": {"name": "spanish", "id": 2054, "chars_per_second": 13.2},
                  "zh": {"name": "chinese", "id": 2055, "chars_per_second": 4.3}},
    "voices": [{"name": "nina", "id": 3062}, {"name": "jon", "id": 3068}],
    "default_voice": "nina",
    "styles": {"warm": ["warm and gentle", "soft and kind"]},
    "paces": {"slow": "slowly", "fast": "quickly"},
    "tags": ["<laugh>"],
}

# ----------------------------------------------------------------------------- registration


def test_registered_and_detected_by_name_only():
    from phoonnx.engines import list_engines
    assert "libratts" in list_engines()
    assert LibraTTSAdapter.detect({"engine": "libratts"})
    assert not LibraTTSAdapter.detect({"engine": "qwen3tts"})
    assert not LibraTTSAdapter.detect(None)


def test_voice_config_reads_text_at_24k():
    from phoonnx.config import Alphabet, Engine, VoiceConfig
    cfg = VoiceConfig.from_dict({"phoneme_type": "unicode"}, engine=Engine.LIBRATTS, lang_code="en")
    assert cfg.engine == Engine.LIBRATTS
    assert cfg.alphabet == Alphabet.GRAPHEMES
    assert cfg.sample_rate == 24000


def test_default_params_are_upstream_sampling():
    assert LibraTTSAdapter().default_params() == {
        "temperature": 0.5, "top_k": 50.0, "repetition_penalty": 1.05,
        "sub_temperature": 0.5, "sub_top_k": 50.0}


# ----------------------------------------------------------------------------- prompt


def test_prompt_layout_matches_the_upstream_template():
    # <|im_start|> assistant \n  x1 x2 x3  <|im_end|> \n <|im_start|> assistant \n
    ids = [151644, 77091, 198, 11, 22, 33, 151645, 198, 151644, 77091, 198]
    p = build_prompt(CFG, ids, voice_id=3068, lang_id=2054)
    pad, bos, eos = 151671, 151672, 151673
    assert p["text_ids"][0].tolist() == [151644, 77091, 198, pad, pad, pad, pad, pad, bos, 11, 22, 33, eos, pad]
    assert p["codec_ids"][0].tolist() == [0, 0, 0, 2154, 2156, 2054, 2157, 3068, 2148,
                                          2148, 2148, 2148, 2148, 2149]
    assert p["codec_mask"][0].tolist() == [0.0] * 3 + [1.0] * 11
    assert p["text_mask"][0].tolist() == [1.0] * 14
    assert {k: v.dtype for k, v in p.items()} == {"text_ids": np.int64, "text_mask": np.float32,
                                                  "codec_ids": np.int64, "codec_mask": np.float32}


def test_style_ids_go_before_the_role_on_the_text_channel_only():
    ids = [151644, 77091, 198, 11, 151645, 198, 151644, 77091, 198]
    style = [151644, 872, 198, 500, 151645, 198]
    p = build_prompt(CFG, ids, 3062, 2050, style)
    assert p["text_ids"][0, :9].tolist() == style + [151644, 77091, 198]
    assert p["codec_ids"][0, :9].tolist() == [0] * 9
    assert p["codec_mask"][0, :9].tolist() == [0.0] * 9


def test_prompt_refuses_ids_outside_the_template():
    with pytest.raises(ValueError):
        build_prompt(CFG, [1, 2, 3, 4, 5, 6, 7, 8, 9], 3062, 2050)


def test_style_text():
    assert style_text(CFG, "warm") == "warm and gentle"
    assert style_text(CFG, "Soft and kind", "slow") == "soft and kind, slowly"
    assert style_text(CFG, None) is None
    with pytest.raises(ValueError):
        style_text(CFG, None, "fast")
    with pytest.raises(ValueError):
        style_text(CFG, "angry")


# ----------------------------------------------------------------------------- sampler

def _fmix(h):
    """MurmurHash3 fmix32 on Python ints, the reference for the numpy version."""
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    return h ^ (h >> 16)


def _uniform(seed, frame, group, tok):
    h = _fmix((seed * 0x9E3779B1 + frame * 0x85EBCA77 + group * 0xC2B2AE3D) & 0xFFFFFFFF)
    h = _fmix(h ^ ((tok * 0x27D4EB2F) & 0xFFFFFFFF))
    h = _fmix((h + 0x6A09E667) & 0xFFFFFFFF)
    # float32 arithmetic, as upstream: (h >> 8) + 0.5 rounds to 24 bits above 2**23
    return float((np.float32(h >> 8) + np.float32(0.5)) / np.float32(1 << 24))


@pytest.mark.parametrize("seed,frame,group", [(0, 0, 0), (7, 3, 15), (123456789, 1199, 9), (2**31 - 1, 5, 1)])
def test_hash_uniform_is_the_counter_hash(seed, frame, group):
    got = hash_uniform(seed, frame, group, 64)
    assert got.dtype == np.float32
    assert got.tolist() == [_uniform(seed, frame, group, t) for t in range(64)]


def test_sample_is_the_gumbel_argmax_and_never_picks_a_masked_token():
    rng = np.random.default_rng(1)
    x = rng.normal(size=300).astype(np.float32)
    x[::3] = -np.inf
    for frame in range(20):
        u = np.array([_uniform(9, frame, 2, t) for t in range(300)])
        expected = int(np.argmax(np.where(np.isinf(x), -np.inf, x - np.log(-np.log(u)))))
        assert sample(x, 9, frame, 2) == expected
        assert np.isfinite(x[expected])


def test_first_code_order_penalty_then_eos_floor_then_suppress_then_temperature_then_top_k():
    s = {**CFG["sampling"], "top_k": 3}
    logits = np.full(3072, -5.0, np.float32)
    logits[[10, 11, 12, 13]] = [4.0, 3.0, -2.0, 2.5]
    logits[2150] = 6.0   # EOS
    logits[2500] = 9.0   # a control id
    seen = np.zeros(3072, bool)
    seen[[10, 12]] = True
    early = first_code(logits, seen, 0, s, 2150, (2048, 3072))
    # 4/1.05 then /0.5; -2*1.05 then /0.5; EOS blocked before frame 2; control id gone
    assert np.isclose(early[10], 4.0 / 1.05 / 0.5)
    assert early[2150] == -np.inf and early[2500] == -np.inf
    assert sorted(np.flatnonzero(np.isfinite(early)).tolist()) == [10, 11, 13]
    late = first_code(logits, seen, 2, s, 2150, (2048, 3072))
    assert sorted(np.flatnonzero(np.isfinite(late)).tolist()) == [10, 11, 2150]
    assert np.isclose(late[2150], 12.0)


def test_residual_code_is_temperature_then_top_k():
    x = np.arange(2048, dtype=np.float32)
    out = residual_code(x, {"sub_temperature": 0.5, "sub_top_k": 50})
    assert np.flatnonzero(np.isfinite(out)).tolist() == list(range(1998, 2048))
    assert out[2047] == 4094.0


def test_utterance_seed():
    assert utterance_seed(0, 0) == 0
    assert utterance_seed(1, 2) == (1000003 + 2 * 7919) & 0x7FFFFFFF
    assert utterance_seed(10**9, 3) == (10**9 * 1000003 + 3 * 7919) % 2**31


# ----------------------------------------------------------------------------- frontend


def test_arpa_hint_ipa():
    # the examples in the upstream frontend.py docstring
    assert arpa_to_ipa("P AO1 R SH AH0") == "pˈɔɹʃə"
    assert arpa_to_ipa(spell_arpa("NIH")) == "ˌɛnˌaɪˈeɪtʃ"
    assert spell_arpa("UN", "s") == "Y UW2 EH1 N Z"


@pytest.fixture
def lexicon(tmp_path):
    lex = tmp_path / "en_lexicon.tsv"
    lex.write_text("# name\tarpa\tcase\nPorsche\tP AO1 R SH AH0\tfold\n"
                   "Yves Saint Laurent\tIY1 V|S AE1 N|L AO0 R AA1 N\tfold\n"
                   "Visa\tV IY1 Z AH0\texact\n", encoding="utf-8")
    acr = tmp_path / "en_acronyms.txt"
    acr.write_text("# abbreviations\nNIH\nNASA joined\n", encoding="utf-8")
    return EnglishLexicon(str(lex), str(acr))


def test_english_lexicon_hints(lexicon):
    assert lexicon.apply("I drove a porsche.") == "I drove a /pˈɔɹʃə/."
    assert lexicon.apply("Porsche's car") == "/pˈɔɹʃəz/ car"
    assert lexicon.apply("Yves Saint Laurent") == "/ˈiv/ /sˈæn/ /lɔɹˈɑn/"
    assert lexicon.apply("a visa and a Visa") == "a visa and a /vˈizə/"
    # one hint per letter, each letter stressed; a "joined" entry is one hint
    assert lexicon.apply("The NIH said <laugh> so.") == "The /ˈɛn/ /ˈaɪ/ /ˈeɪtʃ/ said <laugh> so."
    assert lexicon.apply("We asked NASA about it") == "We asked /ˌɛnˌeɪˌɛsˈeɪ/ about it"
    # in capitals the text is a heading, and the letters stay a word
    assert lexicon.apply("THE NIH SAID SO") == "THE NIH SAID SO"


class _CharTokenizer:
    """A tokenizer whose id 900 is the rare token 龍龜 and every other char its code point."""

    def decode(self, ids, skip_special_tokens=True):
        return "".join("龍龜" if i == 900 else chr(i) for i in ids)

    def tokenize(self, text):
        return [ord(c) for c in text]


def test_chinese_split_spells_rare_tokens(tmp_path):
    rare = tmp_path / "zh_rare_tokens.json"
    rare.write_text(json.dumps({"ids": [900, 901]}), encoding="utf-8")
    split = ChineseSplit(str(rare), _CharTokenizer())
    ids = [151644, 77091, 198, 20320, 900, 901, 151645, 198, 151644, 77091, 198]
    # 901 decodes to a single char, so it is not a multi-character Han token and stays
    assert split(ids) == [151644, 77091, 198, 20320, ord("龍"), ord("龜"), 901,
                          151645, 198, 151644, 77091, 198]


def test_japanese_without_pyopenjtalk_is_an_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyopenjtalk", None)
    with pytest.raises(ImportError, match="phoonnx\\[ja\\]"):
        LibraTTSAdapter().kana("今日は")


@pytest.mark.parametrize("text,lang", [
    ("Hello there.", "en"), ("Hola, ¿qué tal?", "en"), ("こんにちは", "ja"), ("今天天气很好", "zh"),
    ("안녕하세요", "ko"), ("नमस्ते", "hi"), ("ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "pa"), ("নমস্কার", "bn"),
    ("مرحبا", "ar"), ("یہ ہے", "ur"), ("Привет", "ru")])
def test_detect_language_by_script(text, lang):
    assert detect_language(text) == lang


def test_language_runs_split_mixed_text_by_sentence():
    assert language_runs("Hello there. 今天天气很好。 Привет, мир! 123.") == [
        ("en", "Hello there."), ("zh", "今天天气很好。"), ("ru", "Привет, мир! 123.")]
    # kana anywhere makes Han Japanese
    assert [lang for lang, _ in language_runs("東京です。今日は晴れ。")] == ["ja"]
    assert language_runs("Dr. Smith arrived. He sat.") == [("en", "Dr. Smith arrived. He sat.")]


def test_split_utterances_keeps_the_budget():
    text = " ".join(["This sentence has exactly seven words."] * 20)
    parts = split_utterances(text, 13.8)
    assert all(len(p) <= int(13.8 * 20) for p in parts)
    assert " ".join(parts) == text


# ----------------------------------------------------------------------------- decoder state


def _toy_decoder(path, state_shape=(1, 2, 3)):
    """wave = pre flattened; new_pre = pre + start, so each call's wave is the previous start sum."""
    codes = helper.make_tensor_value_info("codes", TensorProto.INT64, [1, "L", 16])
    start = helper.make_tensor_value_info("start", TensorProto.INT64, [1])
    pre = helper.make_tensor_value_info("pre", TensorProto.FLOAT, list(state_shape))
    wave = helper.make_tensor_value_info("wave", TensorProto.FLOAT, [1, None])
    new_pre = helper.make_tensor_value_info("new_pre", TensorProto.FLOAT, list(state_shape))
    nodes = [helper.make_node("Flatten", ["pre"], ["wave"], axis=1),
             helper.make_node("Cast", ["start"], ["startf"], to=TensorProto.FLOAT),
             helper.make_node("Add", ["pre", "startf"], ["new_pre"]),
             helper.make_node("Shape", ["codes"], ["unused"])]
    graph = helper.make_graph(nodes, "toy", [codes, start, pre], [wave, new_pre])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path.write_bytes(model.SerializeToString())
    return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def test_decoder_state_is_read_from_the_graph(tmp_path):
    session = _toy_decoder(tmp_path / "dec.onnx")
    assert decoder_state_inputs(session) == [("pre", (1, 2, 3))]


def test_decoder_state_needs_fixed_shapes(tmp_path):
    session = _toy_decoder(tmp_path / "dec.onnx", state_shape=(1, "T", 3))
    with pytest.raises(ValueError, match="pre"):
        decoder_state_inputs(session)


def test_decode_stream_carries_state_and_start(tmp_path):
    adapter = LibraTTSAdapter()
    adapter.decoder = _toy_decoder(tmp_path / "dec.onnx")
    frames = [[1] * 16 for _ in range(2 * DECODE_CHUNK + 3)]
    waves = [w.tolist() for w in adapter.decode_stream(iter(frames))]
    # calls start at 0, 8, 16: the state is 0, then 0 + 0, then 0 + 8
    assert waves == [[0.0] * 6, [0.0] * 6, [8.0] * 6]


# ----------------------------------------------------------------------------- trimming


def _frames(pattern, n=1920):
    """Audio of one frame per character: v voiced, s silent."""
    rng = np.random.default_rng(0)
    return np.concatenate([rng.uniform(-0.3, 0.3, n).astype(np.float32) if c == "v"
                           else np.full(n, 1e-4, np.float32) for c in pattern])


@pytest.mark.parametrize("pattern,estimated", [
    ("ss" + "v" * 30 + "s" * 60 + "v" * 5, 40.0),   # long silence ends the utterance
    ("v" * 10 + "s" * 60 + "v" * 5, 400.0),         # too early: min_fraction keeps it all
    ("s" * 50 + "v" * 20 + "s" * 3, 30.0),          # no long silence after speech
    ("s" * 70, 10.0),                               # never voiced
])
def test_trim_stream_equals_end_run_on(pattern, estimated):
    adapter = LibraTTSAdapter()
    adapter.cfg = CFG
    audio = _frames(pattern)
    chunks = [audio[i:i + DECODE_CHUNK * 1920] for i in range(0, len(audio), DECODE_CHUNK * 1920)]
    streamed = np.concatenate(list(adapter.trim_stream(iter(chunks), estimated)))
    np.testing.assert_array_equal(streamed, end_run_on(audio, estimated))


def test_end_run_on_cut_point():
    audio = _frames("v" * 30 + "s" * 60)
    # 44 silent frames (3.5 s) after the last voiced frame end it; 0.35 s of silence stays
    assert len(end_run_on(audio, 40.0)) == 30 * 1920 + 8400


# ----------------------------------------------------------------------------- index


def test_voice_index_entries():
    from pathlib import Path
    import phoonnx
    index = json.loads((Path(phoonnx.__file__).parent / "voice_index" / "libratts.json").read_text())
    sha = "a29b9e64155bffd08966f180502ca412cb358c92"
    assert len(index) == 13
    for voice_id, entry in index.items():
        _, speaker, lang = voice_id.split("/")
        assert entry["engine"] == "libratts" and entry["config_url"] is None
        assert entry["engine_options"] == {"speaker": speaker, "language": lang}
        assert entry["lang"] == lang
        urls = [entry["model_url"], *entry["aux_model_urls"].values()]
        assert all(u.startswith(f"https://huggingface.co/Ekam/Libra-TTS/resolve/{sha}/") for u in urls)
        assert entry["model_url"].endswith("onnx/talker.onnx")
