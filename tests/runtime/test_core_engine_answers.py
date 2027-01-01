"""The core asks an adapter for the engine of the voice config and for its tokenizer file."""
import ast
from pathlib import Path

import pytest

import phoonnx.voice
from phoonnx.config import Engine
from phoonnx.engines import get_adapter, list_engines
from phoonnx.loading import reads_tokenizer_json


def test_the_voice_module_imports_no_engine_module():
    tree = ast.parse(Path(phoonnx.voice.__file__).read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.module.startswith("phoonnx.engines.")}
    assert imported == {"phoonnx.engines.base"}


@pytest.mark.parametrize("name, engine", [("xvits", Engine.XVITS), ("vits", None), ("chatterbox", None)])
def test_the_engine_an_adapter_gives_its_voice(name, engine):
    assert get_adapter(name).ENGINE is engine


def test_only_chatterbox_reads_a_tokenizer_json():
    assert [name for name in list_engines() if reads_tokenizer_json(name)] == ["chatterbox"]


@pytest.mark.parametrize("engine, answer", [(Engine.CHATTERBOX, True), (Engine.VITS, False),
                                            (Engine.PIPER, False), ("Chatterbox", False), (None, False)])
def test_an_engine_value_that_names_no_adapter_reads_no_tokenizer_json(engine, answer):
    assert reads_tokenizer_json(engine) is answer
