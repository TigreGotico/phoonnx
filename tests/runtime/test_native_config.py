"""Round-trip: foreign config -> VoiceConfig.to_dict() -> native config.

Modernizing community mirrors to native phoonnx configs must reproduce the exact
tokenization, including models that differ from the phoonnx defaults (e.g. MMS /
matcha use no BOS/EOS). The native config must carry the tokenizer flags.
"""
from phoonnx.config import VoiceConfig
from phoonnx.formats import LoadRequest, PiperLoader


def _ids(vc):
    keys = [k for k in vc.tokenizer.vocabulary.char2idx if len(k) == 1][2:10]
    return vc.tokenizer.tokenize(keys)


def _roundtrip(vc):
    native = vc.to_dict()
    assert "phoonnx_version" in native
    assert native["phoneme_id_map"]
    vc2 = VoiceConfig.from_dict(dict(native))
    return vc, vc2, native


def test_piper_roundtrip():
    cfg = {
        "piper_version": "1.0.0", "phoneme_type": "espeak",
        "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3], "b": [4],
                            "c": [5], "!": [6], " ": [7]},
        "num_symbols": 8, "num_speakers": 1, "audio": {"sample_rate": 22050},
        "espeak": {"voice": "en-us"},
        "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
    }
    vc = VoiceConfig.from_dict(cfg)
    vc, vc2, native = _roundtrip(vc)
    assert _ids(vc) == _ids(vc2)
    assert native["use_eos_bos"] == vc.tokenizer.use_eos_bos


def test_mms_style_roundtrip_no_eos_bos():
    # transformers/MMS path: add_blank, no bos/eos
    vocab = {"_": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, " ": 6}
    tok_cfg = {"add_blank": True, "language": "en", "pad_token": "_"}
    vc = VoiceConfig.from_dict({"sampling_rate": 16000}, vocab=vocab, tokenizer_config=tok_cfg,
                               phoneme_type="graphemes", alphabet="unicode",
                               lang_code="en")
    assert vc.tokenizer.use_eos_bos is False  # the case the old native path broke
    vc, vc2, native = _roundtrip(vc)
    assert native["use_eos_bos"] is False
    assert vc2.tokenizer.use_eos_bos is False
    assert _ids(vc) == _ids(vc2)


def test_native_carries_tokenizer_flags():
    vocab = {"_": 0, "a": 1, "b": 2, "c": 3}
    vc = VoiceConfig.from_dict({"sampling_rate": 16000}, vocab=vocab,
                               tokenizer_config={"add_blank": True, "language": "en", "pad_token": "_"},
                               phoneme_type="graphemes", alphabet="unicode", lang_code="en")
    native = vc.to_dict()
    for k in ("add_blank_char", "add_blank_word", "use_eos_bos",
              "blank_at_start", "blank_at_end", "pad", "blank", "phoneme_id_map"):
        assert k in native, k


def test_canonical_coqui_config_with_espeak_map_is_not_piper():
    # A canonical coqui-VITS config that declares engine="coqui" and ships a
    # flat (int-valued) espeak phoneme_id_map must load via the canonical path,
    # NOT be mistaken for piper (whose phoneme_id_map values are lists).  This
    # is the HiTZ ca VITS shape.
    cfg = {
        "engine": "coqui", "phoneme_type": "espeak", "alphabet": "ipa",
        "lang_code": "ca-ES", "num_symbols": 60, "num_speakers": 1,
        "audio": {"sample_rate": 22050},
        "phoneme_id_map": {"_": 0, " ": 10, "l": 33, "s": 40, "ˈɔ": 125, "ʎ": 46},
        "pad": "_", "blank": "_",
    }
    assert PiperLoader.detect(LoadRequest(config=cfg)) is False
    vc = VoiceConfig.from_dict(cfg)
    from phoonnx.config import Engine, PhonemeType
    assert vc.engine == Engine.COQUI
    assert vc.phoneme_type == PhonemeType.ESPEAK
    # ids come straight from the declared map
    for k, v in cfg["phoneme_id_map"].items():
        assert vc.tokenizer.vocabulary.char2idx[k] == v


def test_piper_map_still_detected_as_piper():
    # guard: a real piper config (list-valued map, no explicit engine) is still piper
    cfg = {
        "phoneme_type": "espeak",
        "phoneme_id_map": {"_": [0], "a": [3], "b": [4], " ": [7]},
        "espeak": {"voice": "ca"},
    }
    assert PiperLoader.detect(LoadRequest(config=cfg)) is True


def test_native_roundtrip_preserves_hop_length():
    vocab = {"_": 0, "a": 1, "b": 2, "c": 3}
    vc = VoiceConfig.from_dict({"sampling_rate": 16000}, vocab=vocab,
                               tokenizer_config={"add_blank": True, "language": "en", "pad_token": "_"},
                               phoneme_type="graphemes", alphabet="unicode", lang_code="en")
    vc.hop_length = 512
    native = vc.to_dict()
    assert native["hop_length"] == 512
    vc2 = VoiceConfig.from_dict(dict(native))
    assert vc2.hop_length == 512


def test_native_roundtrip_preserves_lang_tokens():
    vocab = {"_": 0, "a": 1, "b": 2, "c": 3}
    vc = VoiceConfig.from_dict({"sampling_rate": 16000}, vocab=vocab,
                               tokenizer_config={"add_blank": True, "language": "en", "pad_token": "_"},
                               phoneme_type="graphemes", alphabet="unicode", lang_code="en")
    vc.lang_tokens = {"en": "[EN]", "fr": "[FR]"}
    native = vc.to_dict()
    assert native["lang_tokens"] == {"en": "[EN]", "fr": "[FR]"}
    vc2 = VoiceConfig.from_dict(dict(native))
    assert vc2.lang_tokens == {"en": "[EN]", "fr": "[FR]"}


def test_native_roundtrip_preserves_lang_id_map():
    vocab = {"_": 0, "a": 1, "b": 2, "c": 3}
    vc = VoiceConfig.from_dict({"sampling_rate": 16000}, vocab=vocab,
                               tokenizer_config={"add_blank": True, "language": "en", "pad_token": "_"},
                               phoneme_type="graphemes", alphabet="unicode", lang_code="en")
    vc.lang_id_map = {"en": 0, "fr": 1}
    native = vc.to_dict()
    assert native["lang_id_map"] == {"en": 0, "fr": 1}
    vc2 = VoiceConfig.from_dict(dict(native))
    assert vc2.lang_id_map == {"en": 0, "fr": 1}


def test_canonical_coqui_config_compound_stress_tokens():
    # the espeak stressed-vowel compound keys (ˈV) fold via the tokenizer's
    # compound logic, matching the AhoTTS ca fused stressed-vowel tokens.
    cfg = {
        "engine": "coqui", "phoneme_type": "espeak", "alphabet": "ipa",
        "lang_code": "ca-ES", "num_symbols": 60,
        "audio": {"sample_rate": 22050},
        "phoneme_id_map": {"_": 0, " ": 10, "s": 40, "l": 33, "ˈɔ": 125},
        "pad": "_", "blank": "_",
    }
    vc = VoiceConfig.from_dict(cfg)
    # "sˈɔl" -> s, ˈɔ (one compound token), l
    ids = vc.tokenizer.encode("sˈɔl")
    assert ids == [40, 125, 33]


def test_native_roundtrip_keeps_a_missing_pad(tmp_path):
    tokens = tmp_path / "tokens.txt"
    tokens.write_text("a 0\nb 1\n_ 2\n", encoding="utf-8")
    vc = VoiceConfig.from_dict({"audio": {"sample_rate": 22050}}, tokens_txt=str(tokens))
    assert vc.tokenizer.vocabulary.pad is None
    _, vc2, native = _roundtrip(vc)
    assert native["pad"] is None
    assert vc2.tokenizer.vocabulary.pad is None
    assert vc2.tokenizer.pad_id is None


def test_native_config_without_a_pad_key_pads_with_the_default():
    vc = VoiceConfig.from_dict({"phoonnx_version": "1.0", "phoneme_id_map": {"a": 0, "b": 1, "_": 2},
                                "audio": {"sample_rate": 22050}})
    assert vc.tokenizer.vocabulary.pad == "_"
    assert vc.tokenizer.pad_id == 2


def test_the_transformers_blank_is_token_id_zero_not_the_pad_token():
    # transformers' VitsTokenizer inserts token id 0 between tokens. In
    # joefox/tts_vits_ru_hf, id 0 is " " and <pad> is 42, the last row of the
    # embedding table; upstream feeds [0, 19, 0, 20, 0] for "пр".
    vocab = {" ": 0, "_": 1, "п": 19, "р": 20, "<unk>": 41, "<pad>": 42}
    vc = VoiceConfig.from_dict({"sampling_rate": 16000}, vocab=vocab,
                               tokenizer_config={"add_blank": True, "language": "ru",
                                                 "pad_token": "<pad>"},
                               phoneme_type="graphemes", alphabet="unicode")
    assert vc.tokenizer.tokenize(["п", "р"]) == [0, 19, 0, 20, 0]


def test_a_null_speaker_or_language_map_loads_as_empty():
    from tests.config_fixtures import CANONICAL, PIPER
    for config in (PIPER, CANONICAL):
        vc = VoiceConfig.from_dict({**config, "speaker_id_map": None, "lang_id_map": None})
        assert (vc.speaker_id_map, vc.lang_id_map) == ({}, {})
        assert (vc.to_dict()["speaker_id_map"], vc.to_dict()["lang_id_map"]) == ({}, {})
