"""The text chunkers of the autoregressive engines give the stored output.

``python tests/test_text_chunks.py > tests/fixtures/text_chunks.json`` writes the file.
"""
import inspect
import json
from pathlib import Path

import pytest

from phoonnx.engines import arktts, magpie, outetts, qwen3tts, sparktts, supertonic
from phoonnx.engines.llasa import LlasaAdapter
from phoonnx.engines.neutts import NeuTTSAdapter
from phoonnx.engines.orpheus import OrpheusAdapter

GOLDEN = Path(__file__).parent / "fixtures" / "text_chunks.json"

_EN = "The quick brown fox jumps over the lazy dog. "
_ZH = "我有三本书。你有几本？太好了！"
_JA = "今日はいい天気ですね。散歩に行きましょう！"

TEXTS = [
    "",
    "   \n\t ",
    "Hi.",
    "Hello there. How are you? Fine.",
    _EN * 4,
    _EN * 12,
    "  " + _EN * 3 + "\n\n" + _EN * 5 + "  ",
    "First paragraph.\n\nSecond paragraph.\n \n\nThird.",
    "one line\nanother line\nand a third one",
    "no punctuation at all just a few words",
    "word " * 150,
    "a" * 450,
    "Short. " + "b" * 350 + " then more words. End.",
    _ZH,
    _ZH * 25,
    _JA * 10,
    "这是一个没有标点符号的很长的句子" * 25,
    "안녕하세요. 오늘 날씨가 좋네요. " * 12,
    "Mixed 中文 and English words. " * 14,
    "Say |h ə . ˈ l o ʊ| now. Then go.",
    "Use a | b here. Then go. Stop.",
    "start " + "|" + "a . " * 60 + "| end. Then more.",
    "Il a dit | non. Elle a répondu | oui. Fin.",
    "Dr. Smith met Mr. Jones at 3. p.m. in St. Louis, e.g. today.",
    "« Òc ! » Aiçò es tot. Adieu.",
    "... !!! ??? ...",
    "Wait... what?! Really?!! Yes.",
    "Semi; colons, and commas, only: here — nothing else, " * 8,
    "ﬁne ﬂow ① ② Ｆｕｌｌ　ｗｉｄｔｈ。" * 6,
    "مرحبا بك في العالم. كيف حالك اليوم؟ " * 10,
]

_PARAGRAPH = [arktts, qwen3tts, sparktts]

# name -> (chunker, the argument sets). The first sets are the ones the engine passes.
COPIES = {
    **{m.__name__.rsplit(".", 1)[1]: (m.chunk_text, [{}, {"max_len": 20}]) for m in _PARAGRAPH},
    "supertonic": (supertonic.chunk_text, [{"max_len": 120}, {"max_len": 300}, {}, {"max_len": 20}]),
    "magpie": (magpie.chunk_text, [{"spans": False}, {"spans": True}, {"max_len": 20, "spans": False},
                                   {"max_len": 20, "spans": True}]),
    "llasa": (LlasaAdapter().chunk_text, [{"max_chars": 300}, {"max_chars": 20}, {"max_chars": 1}]),
    "neutts": (NeuTTSAdapter().chunk_text, [{"max_chars": 200}, {"max_chars": 20}, {"max_chars": 1}]),
    "orpheus": (OrpheusAdapter().chunk_text, [{"max_chars": 300}, {"max_chars": 20}, {"max_chars": 1}]),
    "outetts": (outetts.chunk_text, [{"max_words": 30}, {"max_words": 12}, {"max_words": 4},
                                     {"max_words": 1}]),
}


def outputs(name):
    chunk, argument_sets = COPIES[name]
    return {
        "signature": str(inspect.signature(chunk)).replace("'", ""),
        "calls": [{"arguments": kwargs, "chunks": [chunk(text, **kwargs) for text in TEXTS]}
                  for kwargs in argument_sets],
    }


@pytest.mark.parametrize("name", list(COPIES))
def test_chunker_gives_the_stored_output(name):
    assert outputs(name) == json.loads(GOLDEN.read_text(encoding="utf-8"))[name]


if __name__ == "__main__":
    print(json.dumps({name: outputs(name) for name in COPIES}, ensure_ascii=False, sort_keys=True))
