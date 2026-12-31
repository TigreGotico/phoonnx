"""Packed sentences keep the gap the source text has between them."""
import pytest

from phoonnx.engines import text_chunks
from phoonnx.engines.arktts import ArkTTSAdapter
from phoonnx.engines.llasa import LlasaAdapter
from phoonnx.engines.neutts import NeuTTSAdapter
from phoonnx.engines.orpheus import OrpheusAdapter
from phoonnx.engines.qwen3tts import Qwen3TTSAdapter
from phoonnx.engines.sparktts import SparkTTSAdapter
from phoonnx.engines.supertonic import SuperTonicAdapter
from phoonnx.engines.text_chunks import chunk_text

CHINESE = "我有三本书。你有几本？太好了！"
LATIN = "Hello there. How are you? Fine."

PACKERS = [(lambda text, n, adapter=adapter: adapter().utterances(text, max_len=n))
           for adapter in (ArkTTSAdapter, LlasaAdapter, NeuTTSAdapter, OrpheusAdapter,
                           Qwen3TTSAdapter, SparkTTSAdapter, SuperTonicAdapter)]


@pytest.mark.parametrize("pack", PACKERS)
def test_chinese_under_budget_is_one_chunk_equal_to_the_input(pack):
    assert pack(CHINESE, 100) == [CHINESE]


@pytest.mark.parametrize("pack", PACKERS)
def test_chinese_over_budget_joins_back_to_the_input(pack):
    chunks = pack(CHINESE, 11)
    assert "".join(chunks) == CHINESE
    assert all(chunk == chunk.strip() for chunk in chunks)
    assert all(chunk[-1] in "。？！" for chunk in chunks)


@pytest.mark.parametrize("pack", PACKERS)
def test_latin_keeps_its_single_space(pack):
    assert pack(LATIN, 100) == [LATIN]
    assert pack(LATIN, 28) == ["Hello there. How are you?", "Fine."]


@pytest.mark.parametrize("pack", PACKERS)
def test_paragraphs_stay_separate_chunks(pack):
    assert pack("你好。\n\n再见。", 100) == ["你好。", "再见。"]


def test_packing_splits_only_at_sentence_ends(monkeypatch):
    # sentence spans of "我有三本书。你有几本？太好了！" as a splitter that breaks after 。？！ reports them
    spans = [(0, 6, "我有三本书。"), (6, 11, "你有几本？"), (11, 15, "太好了！")]
    monkeypatch.setattr(text_chunks, "span_indexed_sentence_tokenize", lambda text: spans)
    assert chunk_text(CHINESE, 100) == [CHINESE]
    # the sentences touch, so the limit counts no space between them
    assert chunk_text(CHINESE, 11) == ["我有三本书。你有几本？", "太好了！"]
    assert chunk_text(CHINESE, 10) == ["我有三本书。", "你有几本？太好了！"]
    # a sentence longer than the limit has no space, so it is cut between characters
    assert chunk_text(CHINESE, 3) == ["我有三", "本书。", "你有几", "本？", "太好了", "！"]
