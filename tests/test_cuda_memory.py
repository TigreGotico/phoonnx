"""A CUDA session gives its spare GPU memory back after each run.

No GPU is needed: the model runs on the CPU, the provider options say CUDA, and the tests
read the run options that reach ONNX Runtime.
"""
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime
import pytest
from onnx import TensorProto, helper

from phoonnx import providers
from phoonnx.providers import make_session

SHRINK = "memory.enable_memory_arena_shrinkage"
FEED = {"x": np.zeros((1, 4), np.float32)}


@pytest.fixture
def model(tmp_path):
    """The path of a graph that returns its input."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "tiny", [x], [y])
    tiny = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    tiny.ir_version = 8
    onnx.save(tiny, str(tmp_path / "tiny.onnx"))
    return str(tmp_path / "tiny.onnx")


def cuda_session(model, **options):
    """A session on the CPU that reports CUDA with these provider options."""
    with patch.object(onnxruntime.InferenceSession, "get_provider_options",
                      lambda self: {"CUDAExecutionProvider": options, "CPUExecutionProvider": {}}):
        return providers._CudaSession(model, providers=["CPUExecutionProvider"])


def options_of_a_run(session, *run_options):
    """The run options that ONNX Runtime receives for one run."""
    with patch.object(onnxruntime.InferenceSession, "run", return_value=["y"]) as run:
        assert session.run(None, FEED, *run_options) == ["y"]
    return run.call_args.args[2]


@pytest.mark.parametrize("device, expected", [("0", "gpu:0"), ("1", "gpu:1")])
def test_each_run_frees_the_memory_of_its_own_device(model, device, expected):
    options = options_of_a_run(cuda_session(model, device_id=device))
    assert options.get_run_config_entry(SHRINK) == expected


def test_run_options_of_the_caller_are_kept(model):
    mine = onnxruntime.RunOptions()
    assert options_of_a_run(cuda_session(model, device_id="0"), mine) is mine


def test_a_session_that_fell_back_to_the_cpu_runs_without_the_option(model):
    session = providers._CudaSession(model, providers=["CPUExecutionProvider"])
    assert options_of_a_run(session) is None
    assert session.run(None, FEED)[0].shape == (1, 4)


@pytest.mark.parametrize("provider, releases", [
    ("CUDAExecutionProvider", True),
    (("CUDAExecutionProvider", {"device_id": 1}), True),
    ("ROCMExecutionProvider", False),
    ("CPUExecutionProvider", False),
])
def test_only_cuda_gets_the_releasing_session(provider, releases):
    chosen = providers._session_class([provider, "CPUExecutionProvider"])
    assert chosen is (providers._CudaSession if releases else onnxruntime.InferenceSession)


def test_make_session_uses_it_with_and_without_the_graph_cache(model, tmp_path, monkeypatch):
    monkeypatch.setenv("PHOONNX_SHARE_ONNX_SESSIONS", "0")
    monkeypatch.setattr(providers, "_session_class", lambda resolved: providers._CudaSession)
    for cache in (None, tmp_path / "cache", tmp_path / "cache"):
        session = make_session(model, ["CPUExecutionProvider"], cache_dir=cache)
        assert type(session) is providers._CudaSession
