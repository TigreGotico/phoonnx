"""
Cross-framework tokenization golden tests.

For each supported TTS framework, verify phoonnx's text -> phoneme_ids pipeline
matches the *original* framework's tokenizer. Each test is guarded on the
original library being importable, so CI (phoonnx core only) skips them while a
full/dev environment runs them and proves the match.

These guard the class of bug where a vocab order / phonemizer mismatch yields the
right timbre but the wrong words.
"""
import tempfile
import pytest

from tests.conftest import retry_download


def _manager():
    from phoonnx.model_manager import TTSModelManager
    m = TTSModelManager(cache_path=tempfile.mktemp(suffix=".json"))
    m.merge_default_voices()
    return m


def _load_voice(model_info):
    """Load a voice, retrying on transient network errors from model download."""
    return retry_download(model_info.load)


def _phoonnx_ids(voice, text):
    ids = []
    for chunk in voice.phonemize(text):
        ids.extend(voice.tokenizer.tokenize(chunk))
    return ids


def _phoonnx_phoneme_str(voice, text):
    return "".join(p for chunk in voice.phonemize(text) for p in chunk).replace(" ", "")


def _pick(m, pred, why):
    hit = [k for k in m.voices if pred(k)]
    if not hit:
        pytest.skip(why)
    return hit[0]


# --- transformers (Meta MMS / HF-VITS): VitsTokenizer is the literal original ---

def test_tokenization_transformers_mms():
    import transformers
    text = "hello world"
    tok = retry_download(transformers.VitsTokenizer.from_pretrained, "facebook/mms-tts-eng")
    orig = tok(text)["input_ids"]
    if hasattr(orig, "tolist"):
        orig = orig.tolist()
    if orig and isinstance(orig[0], list):
        orig = orig[0]
    m = _manager()
    voice = _load_voice(m.voices["facebook/mms-tts-eng-English"])
    assert _phoonnx_ids(voice, text) == orig


# --- piper: pinned espeak-id regression (piper_phonemize has no cp312/manylinux
# wheel on PyPI, so it cannot be installed here or in CI; this pins phoonnx's
# own known-good ids for a fixed voice/text instead of a live cross-check) ---

def test_tokenization_piper():
    m = _manager()
    vid = _pick(m, lambda k: "piper" in k.lower() and ("en-us" in k.lower() or "en_us" in k.lower()),
               "no en-US piper voice in index")
    text = "hello world"
    voice = _load_voice(m.voices[vid])
    expected = [1, 0, 20, 0, 59, 0, 24, 0, 120, 0, 27, 0, 100, 0, 3, 0,
                35, 0, 120, 0, 62, 0, 122, 0, 24, 0, 17, 0, 2]
    assert _phoonnx_ids(voice, text) == expected


# --- piper: native reimplementation of piper_phonemize.phoneme_ids_espeak.
#     phoonnx builds a piper voice's ids from the voice's own phoneme_id_map,
#     so it needs no GPL-linked piper_phonemize wrapper. This is a self-
#     contained fixture (no voice download, no espeak): a piper-format config
#     plus a fixed espeak phoneme string, asserting phoonnx reproduces piper's
#     documented [BOS, PAD, id, PAD, ..., id, PAD, EOS] espeak id scheme. ---

def test_tokenization_piper_native_id_scheme():
    from phoonnx import formats
    # piper's phoneme_id_map format: {symbol: [id, ...]}. The special-token ids
    # (pad "_"=0, bos "^"=1, eos "$"=2, space " "=3) and the phoneme ids below
    # are piper's documented espeak values (the same ids piper_phonemize would
    # emit); the espeak phoneme string is what "hello world" phonemizes to.
    cfg = {"phoneme_id_map": {
        "_": [0], "^": [1], "$": [2], " ": [3],
        "h": [20], "ə": [59], "l": [24], "ˈ": [120], "o": [27], "ʊ": [100],
        "w": [35], "ɜ": [62], "ː": [122], "d": [17],
    }}
    tok = formats.from_piper_config(cfg)
    # piper_phonemize.phoneme_ids_espeak(list("həlˈoʊ")) -> this exact sequence
    assert tok.tokenize("həlˈoʊ") == [1, 0, 20, 0, 59, 0, 24, 0, 120, 0, 27, 0, 100, 0, 2]
    assert tok.tokenize("həlˈoʊ wˈɜːld") == [
        1, 0, 20, 0, 59, 0, 24, 0, 120, 0, 27, 0, 100, 0, 3, 0,
        35, 0, 120, 0, 62, 0, 122, 0, 24, 0, 17, 0, 2]


# --- gruut: Larynx (GlowTTS) and Mimic 3 give the phonemes of gruut to
#     phonemes2ids. The fixtures hold the ids of the upstream code. ---

def _gruut_voice(config, adapter):
    from phoonnx.engines import get_adapter
    from phoonnx.voice import TTSVoice
    return TTSVoice(config=config, session=None, adapter=get_adapter(adapter))


def _assert_upstream_ids(voice, upstream):
    """*upstream* holds the ids of each sentence, for each text. Every id counts."""
    from phoonnx.config import SynthesisConfig
    for text, ids in upstream.items():
        calls = list(voice.prepare(text, SynthesisConfig(phonetic_spellings=False)))
        assert [list(u.ids) for u in calls] == ids, (text, ["".join(u.symbols) for u in calls])
    assert not voice.config.tokenizer.not_found_characters


def test_tokenization_larynx_gruut_ids(tmp_path):
    """The converted config, and its config.json, give the ids of Larynx."""
    import json
    import os
    from phoonnx.config import VoiceConfig
    from phoonnx.engines.glowtts_config import voice_config_from_larynx

    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "fixtures", "larynx_en_us_cmu_slt.json")
    with open(path, encoding="utf-8") as f:
        fixture = json.load(f)
    config = voice_config_from_larynx({}, fixture["phonemes_txt"], lang_code="en-US")
    assert config.num_symbols == len(fixture["phonemes_txt"].splitlines())
    _assert_upstream_ids(_gruut_voice(config, "glowtts"), fixture["upstream"])
    written = VoiceConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    _assert_upstream_ids(_gruut_voice(written, "glowtts"), fixture["upstream"])


def test_tokenization_a_mark_inside_an_ipa_word_is_no_pause():
    """"." is the syllable break of IPA and ":" stands for its length mark."""
    from phoonnx.engines.glowtts_config import voice_config_from_larynx

    config = voice_config_from_larynx({}, "0 _\n1 |\n2 ‖\n3 #\n4 a\n5 ˈ\n6 t\n7 \u0303\n", lang_code="en-US")
    tokenize = config.tokenizer.tokenize
    assert tokenize("a.ta:t") == tokenize("atat")
    assert tokenize("a\u0303.ˈa") == tokenize("a\u0303ˈa")
    assert tokenize("a. a: a") == [3, 4, 3, 2, 3, 4, 3, 1, 3, 4, 3]
    assert tokenize("a.") == [3, 4, 3, 2, 3]
    assert tokenize(".a") == [3, 2, 4, 3]
    assert tokenize("a,a") == [3, 4, 3, 1, 4, 3]


def test_tokenization_mimic3_gruut_ids():
    """A native Mimic 3 config gives the upstream ids, blanks and word blanks included.

    The fixture holds the native config of the en_US vctk voice and the ids that
    upstream Mimic 3 gives for each sentence (see its "source"). The sentences
    end in a full stop, so Mimic 3's auto_append_text adds nothing, and one
    sentence has a comma, so the break ids are compared too.
    """
    import json
    import os
    from phoonnx.config import VoiceConfig

    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "fixtures", "mimic3_en_us_vctk_low.json")
    with open(path, encoding="utf-8") as f:
        fixture = json.load(f)
    voice = _gruut_voice(VoiceConfig.from_dict(fixture["config"]), "vits")
    assert voice.config.tokenizer.vocabulary.char2idx, "the voice has an empty phoneme_id_map"
    _assert_upstream_ids(voice, {text: [u["ids"]] for text, u in fixture["upstream"].items()})


# --- coqui: coqui-tts won't install in a transformers>=5 env, so we assert the
#     bridge reproduces coqui's BaseCharacters._create_vocab order exactly:
#     [pad, eos, bos, blank] + characters + punctuations (blank at id 3). ---

def test_tokenization_coqui_vocab_order():
    from phoonnx.engines.glowtts_config import voice_config_from_coqui
    cfg = {"use_phonemes": False, "add_blank": True, "audio": {"sample_rate": 22050},
           "characters": {"pad": "_", "eos": "~", "bos": "^", "blank": "<BLNK>",
                          "characters": "abc", "punctuations": "!?"}}
    vc = voice_config_from_coqui(cfg, lang_code="en")
    assert list(vc.tokenizer.vocabulary.char2idx) == ["_", "~", "^", "<BLNK>", "a", "b", "c", "!", "?"]


def test_tokenization_coqui_vocab_order_no_blank():
    from phoonnx.engines.glowtts_config import voice_config_from_coqui
    cfg = {"use_phonemes": False, "add_blank": False, "audio": {"sample_rate": 22050},
           "characters": {"pad": "_", "eos": "~", "bos": "^",
                          "characters": "abc", "punctuations": "!?"}}
    vc = voice_config_from_coqui(cfg, lang_code="en")
    assert list(vc.tokenizer.vocabulary.char2idx) == ["_", "~", "^", "a", "b", "c", "!", "?"]


# --- Matcha: pinned-golden-fixture (mirrors the piper test). matcha-tts's
#     text.cleaned_text_to_sequence maps each IPA symbol through matcha's
#     _symbol_to_id table; importing it instantiates a global espeak-ng backend
#     via GPL-linked wrappers (phonemizer / espeakng_loader), so instead of a
#     live cross-check we pin matcha's symbol->id sequence for a fixed phoneme
#     string as an in-repo fixture and assert phoonnx reproduces it. No matcha /
#     phonemizer / espeakng_loader import, no espeak, no skip. ---

# IPA phoneme string for "hello world" (what matcha's cleaner emits downstream).
_MATCHA_PHONEMES = "həlˈoʊ wˈɚld"
# Golden ids: matcha-tts's _symbol_to_id applied to _MATCHA_PHONEMES. Captured
# from the Matxa Catalan voice's shipped phoneme_id_map, whose symbol->id table
# is byte-identical to upstream matcha-tts's text.symbols._symbol_to_id (the
# previous live cross-check via cleaned_text_to_sequence confirmed the match).
_MATCHA_GOLDEN_IDS = [50, 83, 54, 156, 57, 135, 16, 65, 156, 85, 54, 46]


def test_tokenization_matcha():
    m = _manager()
    # a *phonemes* matxa voice ships matcha's IPA symbol table
    vid = _pick(m, lambda k: "matxa" in k.lower() and "grapheme" not in k.lower(),
                "no matcha (phonemes) voice in index")
    voice = _load_voice(m.voices[vid])
    assert voice.config.tokenizer.encode(_MATCHA_PHONEMES) == _MATCHA_GOLDEN_IDS
