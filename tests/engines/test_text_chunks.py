"""The one text chunker, and the limit each raw-text engine gives it."""
import random
import re
from types import SimpleNamespace

import pytest

from phoonnx.engines import base
from phoonnx.engines.arktts import ArkTTSAdapter
from phoonnx.engines.llasa import LlasaAdapter
from phoonnx.engines.magpie import MagpieAdapter
from phoonnx.engines.neutts import NeuTTSAdapter
from phoonnx.engines.orpheus import OrpheusAdapter
from phoonnx.engines.outetts import OuteTTSAdapter, count_words
from phoonnx.engines.qwen3tts import Qwen3TTSAdapter
from phoonnx.engines.sparktts import SparkTTSAdapter
from phoonnx.engines.supertonic import SuperTonicAdapter
from phoonnx.engines.text_chunks import chunk_text

LIMITS = {ArkTTSAdapter: 200, LlasaAdapter: 300, MagpieAdapter: 200, NeuTTSAdapter: 200,
          OrpheusAdapter: 300, Qwen3TTSAdapter: 300, SparkTTSAdapter: 200, SuperTonicAdapter: 300,
          OuteTTSAdapter: 30}


def _extra(**extra):
    return SimpleNamespace(extra=extra)


# ------------------------------------------------------------------ the rules

def test_a_blank_line_ends_a_piece():
    assert chunk_text("One up. Two in.\n\nSix on.\n \n\n  Ten out.", 100) == [
        "One up. Two in.", "Six on.", "Ten out."]


def test_without_paragraphs_a_blank_line_does_not_end_a_piece():
    assert chunk_text("Aa.\n\nBb.", 9, paragraphs=False) == ["Aa.\n\nBb."]


def test_whole_sentences_are_packed_while_they_fit():
    text = "One up. Two in. Six on."
    assert chunk_text(text, 15) == ["One up. Two in.", "Six on."]
    assert chunk_text(text, 14) == ["One up.", "Two in.", "Six on."]


def test_a_piece_keeps_the_gap_of_the_text():
    assert chunk_text("One up.\nTwo in.", 100) == ["One up.\nTwo in."]
    assert chunk_text("我有三本书。你有几本？", 100) == ["我有三本书。你有几本？"]


def test_a_long_sentence_is_cut_between_words_and_packed_with_no_other():
    assert chunk_text("Go. Alpha beta gamma delta. End.", 12) == [
        "Go.", "Alpha beta", "gamma delta.", "End."]


def test_a_long_word_is_cut_between_characters():
    assert chunk_text("ab abcdefghij cd", 5) == ["ab", "abcde", "fghij", "cd"]
    assert chunk_text("一二三四五六七八九", 4) == ["一二三四", "五六七八", "九"]


def test_a_phoneme_span_is_never_cut():
    text = "Say |ah. Bo| now. Go."
    assert chunk_text(text, 10) == ["Say |ah.", "Bo| now.", "Go."]
    assert chunk_text(text, 18, spans=True) == ["Say |ah. Bo| now.", "Go."]
    assert chunk_text(text, 10, spans=True) == ["Say", "|ah. Bo|", "now.", "Go."]
    # a span longer than the limit is a piece of its own, also inside a long word
    assert chunk_text("ab|c d|efgh", 4, spans=True) == ["ab", "|c d|", "efgh"]
    # a "|" that no later "|" closes is a plain character
    assert chunk_text("Use a | be. Go on.", 11, spans=True) == ["Use a | be.", "Go on."]


def test_without_packing_each_sentence_is_a_piece():
    assert chunk_text("One up. Two in. Six on.", 100, pack=False) == ["One up.", "Two in.", "Six on."]
    assert chunk_text("Go. Alpha beta gamma delta. End.", 12, pack=False) == [
        "Go.", "Alpha beta", "gamma delta.", "End."]
    assert chunk_text("One up\n\nTwo in. Six on.", 100, pack=False) == ["One up", "Two in.", "Six on."]
    assert chunk_text("ab abcdefghij. cd", 5, pack=False) == ["ab", "abcde", "fghij", ".", "cd"]
    assert chunk_text("Say |ah. Bo| now. Go.", 18, spans=True, pack=False) == ["Say |ah. Bo| now.", "Go."]


def test_the_text_order_holds_when_a_length_does_not_grow_with_the_text():
    assert chunk_text("Hi. Aaaa bbbb cccc dddd. End.", 8, length=lambda t: 0 if "Hi" in t else len(t)) == [
        "Hi.", "Aaaa", "bbbb", "cccc", "dddd.", "End."]


def test_a_pipe_that_nothing_closes_does_not_join_sentences():
    assert chunk_text("| Go on. Go on.", 12, spans=True) == ["| Go on.", "Go on."]


@pytest.mark.parametrize("text", ["", "   ", "\n\n", " \n \t\n "])
def test_a_blank_text_gives_no_piece(text):
    assert chunk_text(text, 10) == []


def test_length_measures_the_pieces():
    assert chunk_text("a bb ccc dddd e", 2, length=lambda t: len(t.split())) == ["a bb", "ccc dddd", "e"]


def test_count_words_counts_the_characters_of_chinese_and_japanese():
    assert count_words("one two  three") == 3
    assert count_words("中文 ab") == 4
    assert count_words("ひら カタ") == 4
    assert count_words("ｶﾞｷﾞ") == 2  # half-width katakana, as the prompt holds it


def test_outetts_keeps_the_full_width_sentence_marks_until_the_cut():
    prompts = []
    adapter = OuteTTSAdapter()
    adapter.tokenizer = SimpleNamespace(
        encode=lambda prompt, add_special_tokens: prompts.append(prompt) or SimpleNamespace(ids=[1]))
    voice = SimpleNamespace(config=SimpleNamespace(engine_params={}))
    adapter.encode_text("駅はどこですか？散歩に行きましょう！", voice, _extra(max_chunk_words=12))
    assert len(prompts) == 2
    assert "駅はどこですか?" in prompts[0]
    assert "散歩に行きましょう!" in prompts[1]


# ------------------------------------------------------------------ properties

def _corpus():
    rng = random.Random(0)
    units = ["a", "be", "Dr.", "3.14", "word", "x" * 40, ".", "?!", "...", "。", "中文字", "かな", "안녕",
             "|h ə . ˈ l o ʊ|", "|", "|" + "o " * 40 + "|", "\n", "\n\n", "\t", "  "]
    texts = ["", " ", "z" * 700, "我有三本书。" * 80, "word " * 400]
    for _ in range(150):
        texts.append("".join(rng.choice(units) + rng.choice(["", " ", " ", " "])
                             for _ in range(rng.randint(1, 120))))
    return texts


CORPUS = _corpus()
SPAN = re.compile(r"\|[^|]*\|")


@pytest.mark.parametrize("pack", [False, True])
@pytest.mark.parametrize("spans", [False, True])
@pytest.mark.parametrize("max_len,length", [(1, len), (7, len), (120, len), (200, len), (300, len),
                                            (1, count_words), (30, count_words)])
def test_no_piece_is_too_long_and_no_text_is_lost(max_len, length, spans, pack):
    for text in CORPUS:
        pieces = chunk_text(text, max_len, length=length, spans=spans, pack=pack)
        assert all(piece and piece == piece.strip() for piece in pieces)
        assert [p for p in pieces if length(p) > max_len and not (spans and SPAN.fullmatch(p))] == []
        assert "".join("".join(p.split()) for p in pieces) == "".join(text.split())
        if spans:
            for paragraph in re.split(r"\n\s*\n", text):
                for span in SPAN.findall(paragraph):
                    joined = "".join(span.split())
                    assert any(joined in "".join(piece.split()) for piece in pieces)


# ------------------------------------------------------------------ the engines

@pytest.mark.parametrize("adapter,limit", LIMITS.items(), ids=lambda v: getattr(v, "__name__", str(v)))
def test_each_engine_cuts_at_its_limit(adapter, limit):
    word = "a " if adapter is OuteTTSAdapter else "a"
    assert len(adapter().utterances((word * limit).strip())) == 1
    assert len(adapter().utterances((word * (limit + 1)).strip())) == 2


def test_magpie_alone_does_not_pack_sentences():
    for adapter in LIMITS:
        pieces = adapter().utterances("One. Two. Three.")
        assert pieces == (["One.", "Two.", "Three."] if adapter is MagpieAdapter else ["One. Two. Three."])


@pytest.mark.parametrize("adapter", LIMITS)
def test_a_null_limit_reads_as_an_absent_key(adapter):
    text = "Alpha beta gamma. " * 40
    nulls = {key: None for key in adapter.utterance_len_keys}
    assert adapter().utterances(text, _extra(**nulls)) == adapter().utterances(text)


def test_a_null_word_key_leaves_the_character_key():
    assert OuteTTSAdapter().utterances("one two three four", _extra(max_chunk_words=None, max_chunk_chars=2)) == [
        "one two", "three four"]


@pytest.mark.parametrize("value", ["abc", [200], {}, float("inf")])
def test_a_limit_that_is_no_number_names_the_key(value):
    with pytest.raises(ValueError, match="max_chunk_chars must be a number, got "):
        LlasaAdapter().utterances("Hello.", _extra(max_chunk_chars=value))


@pytest.mark.parametrize("adapter", LIMITS)
def test_the_call_sets_the_limit(adapter):
    text = "Alpha beta gamma. " * 4
    measure = adapter.utterance_length
    assert adapter().utterances(text, _extra(max_chunk_chars="3" if measure is count_words else "18")) \
        == ["Alpha beta gamma."] * 4
    # the key wins over the limit the engine passes
    assert len(adapter().utterances("Alpha beta gamma " * 4, _extra(max_chunk_chars=1000), max_len=1)) == 1


def test_outetts_reads_the_word_key_before_the_character_key():
    text = "one two three four five six"
    assert OuteTTSAdapter().utterances(text, _extra(max_chunk_chars=2, max_chunk_words=3)) == [
        "one two three", "four five six"]


@pytest.mark.parametrize("value", [0, -5])
def test_a_limit_below_one_is_one(monkeypatch, value):
    seen = []
    monkeypatch.setattr(base, "chunk_text", lambda text, max_len, **kwargs: seen.append(max_len) or [])
    LlasaAdapter().utterances("Hello.", _extra(max_chunk_chars=value))
    assert seen == [1]


@pytest.mark.parametrize("lang,sentences", [("en", [30, 10]), ("ko", [12, 12, 12, 4]), ("ja", [12, 12, 12, 4])])
def test_supertonic_cuts_korean_and_japanese_at_120(lang, sentences):
    read = []
    adapter = SuperTonicAdapter()
    adapter.tokenizer = SimpleNamespace(tokenize=lambda text: read.append(text) or [1])
    voice = SimpleNamespace(config=SimpleNamespace(lang_code=lang))
    adapter.encode_text(" ".join(["Abcd efg."] * 40), voice, SimpleNamespace(language=None, extra={}))
    assert [text.count("Abcd") for text in read] == sentences


def _magpie(kind, read):
    adapter = MagpieAdapter()
    adapter.tokenizer = SimpleNamespace(kinds={"tok": {"kind": kind}},
                                        encode=lambda text, lang, name: read.append(text) or [1])
    adapter.sub_tokenizer_name = lambda lang: "tok"
    return adapter


@pytest.mark.parametrize("kind,pieces", [("IPATokenizer", ["Say", "|ah. Bo|", "now.", "Go."]),
                                         ("byt5", ["Say |ah.", "Bo| now.", "Go."])])
def test_magpie_keeps_a_span_whole_for_an_ipa_sub_tokenizer(kind, pieces):
    read = []
    voice = SimpleNamespace(config=SimpleNamespace(lang_code="en"))
    _magpie(kind, read).encode_text("Say |ah. Bo| now. Go.", voice, _extra(max_chunk_chars=10))
    assert read == pieces


def test_magpie_reads_a_line_break_in_a_sentence_as_a_space():
    read = []
    voice = SimpleNamespace(config=SimpleNamespace(lang_code="en"))
    _magpie("byt5", read).encode_text("One up\ntwo in.", voice, None)
    assert read == ["One up two in."]


def test_outetts_reads_a_line_break_in_a_piece_as_a_space():
    prompts = []
    adapter = OuteTTSAdapter()
    adapter.tokenizer = SimpleNamespace(
        encode=lambda prompt, add_special_tokens: prompts.append(prompt) or SimpleNamespace(ids=[1]))
    adapter.encode_text("one up\ntwo in", SimpleNamespace(config=SimpleNamespace(engine_params={})), None)
    assert len(prompts) == 1
    assert "one up two in" in prompts[0]


@pytest.mark.parametrize("lang", ["ko", "ja"])
def test_supertonic_reads_120_characters_of_korean_and_japanese_in_one_call(lang):
    read = []
    adapter = SuperTonicAdapter()
    adapter.tokenizer = SimpleNamespace(tokenize=lambda text: read.append(text) or [1])
    voice = SimpleNamespace(config=SimpleNamespace(lang_code=lang))
    syn = SimpleNamespace(language=None, extra={})
    adapter.encode_text("a" * 120, voice, syn)
    assert len(read) == 1
    del read[:]
    adapter.encode_text("a" * 121, voice, syn)
    assert len(read) == 2
