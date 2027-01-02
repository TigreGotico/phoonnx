"""A blank line does not end a piece for the codec language models."""
from types import SimpleNamespace

import pytest

from phoonnx.engines.llasa import LlasaAdapter
from phoonnx.engines.magpie import MagpieAdapter
from phoonnx.engines.neutts import NeuTTSAdapter
from phoonnx.engines.orpheus import OrpheusAdapter
from phoonnx.engines.outetts import OuteTTSAdapter
from phoonnx.engines.supertonic import SuperTonicAdapter

LINES = ["To do today", "Call the dentist", "Buy milk and eggs", "Water the plants",
         "Pay the electricity bill"]
LIST = "\n\n".join(LINES)


@pytest.mark.parametrize("adapter_class", [LlasaAdapter, NeuTTSAdapter, OrpheusAdapter, OuteTTSAdapter])
def test_a_list_with_blank_lines_is_one_model_call(adapter_class):
    prompts = []
    adapter = adapter_class()
    adapter.tokenizer = SimpleNamespace(
        encode=lambda prompt, add_special_tokens=True: prompts.append(prompt) or SimpleNamespace(ids=[1]))
    if adapter_class is NeuTTSAdapter:
        adapter._phones = lambda text: text  # no espeak
    voice = SimpleNamespace(config=SimpleNamespace(engine_params={}, speaker_id_map={}))

    assert len(adapter.encode_text(LIST, voice, None)) == 1
    assert len(prompts) == 1
    read = " ".join(prompts[0].split()).lower()
    assert [line for line in LINES if line.lower() not in read] == []


@pytest.mark.parametrize("adapter_class", [MagpieAdapter, SuperTonicAdapter])
def test_a_list_with_blank_lines_is_a_piece_per_line_for_other_engines(adapter_class):
    assert adapter_class().utterances(LIST) == LINES
