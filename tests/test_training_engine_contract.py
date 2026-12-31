"""The shape of a training engine, as docs/training/engine_contract.md states it."""
import importlib
from pathlib import Path

from phoonnx_train import engines
from phoonnx_train.engines import get_engine, list_engines
from phoonnx_train.engines.base import BaseTrainingEngine

ROOT = Path(engines.__file__).parents[1]

# Folders of phoonnx_train/ that no engine name matches, with the reason.
TOOLS = {
    "engines": "the registry and the adapter classes",
    "evaluation": "checkpoint scoring that the training run and eval_loop share",
    "mosstts": "a separate pipeline: python -m phoonnx_train.mosstts.train",
    "norm_audio": "audio trim and cache for preprocess",
    "preprocess": "the dataset step: python -m phoonnx_train.preprocess",
    "vocos": "a vocoder trainer, not a TTS engine",
}


def test_each_model_folder_is_registered_or_a_tool():
    folders = {path.name for path in ROOT.iterdir() if path.is_dir() and any(path.rglob("*.py"))}
    assert folders - set(list_engines()) == set(TOOLS)


def test_each_adapter_class_is_registered():
    """Each registered name has its adapter module, and each adapter module is registered."""
    registered = {type(get_engine(name)) for name in list_engines()}
    classes = set()
    for path in (ROOT / "engines").glob("*.py"):
        if path.stem in ("__init__", "base"):
            continue
        module = importlib.import_module(f"phoonnx_train.engines.{path.stem}")
        found = {cls for cls in vars(module).values()
                 if isinstance(cls, type) and issubclass(cls, BaseTrainingEngine)
                 and cls.__module__ == module.__name__}
        assert found, f"{path.name} has no engine class"
        classes |= found
    assert registered == classes
