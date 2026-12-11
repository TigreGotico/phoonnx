"""The VAD session gets its thread counts from SessionOptions at creation."""
import importlib.util
from pathlib import Path

import pytest
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parent.parent
VAD_FILES = {
    "norm_audio": ROOT / "phoonnx_train/norm_audio/vad.py",
    "optispeech": ROOT / "phoonnx_train/optispeech/dataset/feature_extractors/norm_audio/vad.py",
}


def _load_vad(path):
    # Load by path: the package __init__ files import torch, which the test does not need.
    spec = importlib.util.spec_from_file_location("vad_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tiny_model(tmp_path):
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = tmp_path / "tiny.onnx"
    path.write_bytes(model.SerializeToString())
    return path


@pytest.mark.parametrize("name", sorted(VAD_FILES))
def test_session_options_hold_one_thread(name, tiny_model):
    detector = _load_vad(VAD_FILES[name]).SileroVoiceActivityDetector(tiny_model)
    options = detector.session.get_session_options()
    assert options.intra_op_num_threads == 1
    assert options.inter_op_num_threads == 1
