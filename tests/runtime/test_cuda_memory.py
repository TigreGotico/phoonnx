"""A CUDA session gives its spare GPU memory back after a run.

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

#: The names are literal here: a wrong one in the module must fail a test.
SHRINK = "memory.enable_memory_arena_shrinkage"
SWITCH = "PHOONNX_CUDA_RELEASE_MEMORY"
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
    """The run options that ONNX Runtime receives for one run, when no release is recent."""
    session._released_at = float("-inf")
    with patch.object(onnxruntime.InferenceSession, "run", return_value=["y"]) as run:
        assert session.run(None, FEED, *run_options) == ["y"]
    return run.call_args.args[2]


@pytest.mark.parametrize("device, expected", [("0", "gpu:0"), ("1", "gpu:1")])
def test_a_run_frees_the_memory_of_its_own_device(model, device, expected):
    options = options_of_a_run(cuda_session(model, device_id=device))
    assert options.get_run_config_entry(SHRINK) == expected


def test_runs_that_follow_each_other_share_one_release(model, monkeypatch):
    """A token loop runs its model hundreds of times for a sentence."""
    session, now, received = cuda_session(model, device_id="0"), [100.0], []
    monkeypatch.setattr(providers.time, "monotonic", lambda: now[0])
    with patch.object(onnxruntime.InferenceSession, "run",
                      side_effect=lambda names, feed, options: received.append(options)):
        for step in (0.0, 0.001, 0.09, 0.02, 0.001):
            now[0] += step
            session.run(None, FEED)
    assert [options is not None for options in received] == [True, False, False, True, False]


def test_the_interval_between_two_releases():
    assert providers.RELEASE_INTERVAL == 0.1


def test_run_options_of_the_caller_are_kept(model):
    mine = onnxruntime.RunOptions()
    assert options_of_a_run(cuda_session(model, device_id="0"), mine) is mine


def test_a_session_that_fell_back_to_the_cpu_runs_without_the_option(model):
    session = providers._CudaSession(model, providers=["CPUExecutionProvider"])
    assert options_of_a_run(session) is None
    assert session.run(None, FEED)[0].shape == (1, 4)


def test_a_caller_with_its_own_gpu_allocator_runs_without_the_option(model):
    """That memory has no arena, and ONNX Runtime refuses a run that names one."""
    theirs = cuda_session(model, device_id="0", gpu_external_alloc="140245", gpu_external_free="140246")
    assert options_of_a_run(theirs) is None
    none_given = cuda_session(model, device_id="0", gpu_external_alloc="0", gpu_external_free="0")
    assert options_of_a_run(none_given).get_run_config_entry(SHRINK) == "gpu:0"


def test_a_session_that_leaves_cuda_stops_naming_the_gpu(model):
    """ONNX Runtime keeps the options object for the second try, so the object itself must change."""
    session = cuda_session(model, device_id="0")
    held = options_of_a_run(session)
    assert held.get_run_config_entry(SHRINK) == "gpu:0"
    session.set_providers(["CPUExecutionProvider"])
    assert held.get_run_config_entry(SHRINK) == ""
    assert options_of_a_run(session) is held
    assert session.run(None, FEED)[0].shape == (1, 4)


def test_a_cuda_run_that_fails_is_run_again_on_the_cpu(model):
    """The recovery of ONNX Runtime itself: the first run raises EPFail, the second is on the CPU."""
    session = cuda_session(model, device_id="0")
    session.enable_fallback()
    session._fallback_providers = ["CPUExecutionProvider"]
    seen = []

    class Failing:
        """The inner session of ONNX Runtime, on a GPU that fails."""

        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def run(self, names, feed, options):
            seen.append(options.get_run_config_entry(SHRINK))
            raise onnxruntime.capi.onnxruntime_pybind11_state.EPFail("the GPU is gone")

    session._sess = Failing(session._sess)
    assert session.run(None, FEED)[0].shape == (1, 4)
    assert seen == ["gpu:0"]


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


@pytest.mark.parametrize("value, expected", [
    (None, "gpu:0"), ("1", "gpu:0"), ("", "gpu:0"), ("0", None), ("false", None), (" OFF ", None), ("no", None),
])
def test_the_switch_turns_the_release_off(model, monkeypatch, value, expected):
    """The run options that reach ONNX Runtime from a session of make_session on CUDA."""
    monkeypatch.setenv("PHOONNX_SHARE_ONNX_SESSIONS", "0")
    monkeypatch.delenv("PHOONNX_ORT_CACHE_DIR", raising=False)
    monkeypatch.delenv(SWITCH, raising=False)
    if value is not None:
        monkeypatch.setenv(SWITCH, value)
    monkeypatch.setattr(providers, "resolve_providers", lambda requested: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    load = onnxruntime.InferenceSession.__init__
    monkeypatch.setattr(onnxruntime.InferenceSession, "__init__",
                        lambda self, path, sess_options=None, providers=None: load(self, path, sess_options,
                                                                                    ["CPUExecutionProvider"]))
    monkeypatch.setattr(onnxruntime.InferenceSession, "get_provider_options",
                        lambda self: {"CUDAExecutionProvider": {"device_id": "0"}, "CPUExecutionProvider": {}})
    received = []
    monkeypatch.setattr(onnxruntime.InferenceSession, "run",
                        lambda self, names, feed, options=None: received.append(options) or ["y"])
    make_session(model, ["CUDAExecutionProvider"]).run(None, FEED)
    (options,) = received
    assert (options and options.get_run_config_entry(SHRINK)) == expected


def test_the_growth_of_the_arena_is_left_to_onnx_runtime():
    """With kSameAsRequested the memory of a token loop grows between two releases."""
    with patch.object(onnxruntime, "get_available_providers",
                      return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]):
        (_, options), _ = providers.resolve_providers(["CUDAExecutionProvider"])
    assert "arena_extend_strategy" not in options
