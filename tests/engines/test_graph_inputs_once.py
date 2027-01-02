"""The mapping of the inputs of an ONNX graph is built once per session, not at each synthesis call."""
import gc
import unittest

import numpy as np
import onnxruntime
from onnx import TensorProto, helper

from phoonnx.engines import base
from phoonnx.engines.base import AdapterSynthesisRequest
from phoonnx.engines.vits import VitsAdapter


class _Input:
    def __init__(self, name, shape):
        self._name = name
        self.shape = shape
        self.name_reads = 0

    @property
    def name(self):
        self.name_reads += 1
        return self._name


class _Session:
    """Gives the same list at each call, as onnxruntime does."""

    def __init__(self, *inputs):
        self.inputs = list(inputs)

    def get_inputs(self):
        return self.inputs


def _vits_inputs():
    return [_Input("input", [1, "T"]), _Input("input_lengths", [1]),
            _Input("scales", [3]), _Input("sid", [1])]


def _real_session():
    """A two-node graph with the inputs ``x`` (rank 2) and ``scales`` (rank 1)."""
    graph = helper.make_graph(
        [helper.make_node("ReduceSum", ["scales"], ["s"], keepdims=0), helper.make_node("Mul", ["x", "s"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, "T"]),
         helper.make_tensor_value_info("scales", TensorProto.FLOAT, [3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    return onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])


class TestBuildFeedDictWalksOnce(unittest.TestCase):
    def test_two_calls_read_each_input_name_once(self):
        inputs = _vits_inputs()
        session = _Session(*inputs)
        request = AdapterSynthesisRequest(np.array([[1, 2, 3]], dtype=np.int64),
                                          np.array([3], dtype=np.int64), speaker_id=0)
        feeds = [VitsAdapter().build_feed_dict(request, session) for _ in range(2)]
        self.assertEqual([i.name_reads for i in inputs], [1, 1, 1, 1])
        self.assertEqual(sorted(feeds[0]), ["input", "input_lengths", "scales", "sid"])
        self.assertEqual(sorted(feeds[1]), sorted(feeds[0]))


class TestGraphInputs(unittest.TestCase):
    def test_names_in_graph_order_with_the_objects_of_the_session(self):
        inputs = _vits_inputs()
        found = base.graph_inputs(_Session(*inputs))
        self.assertEqual(list(found), ["input", "input_lengths", "scales", "sid"])
        self.assertEqual([found[n] is i for n, i in zip(found, inputs)], [True] * 4)

    def test_each_session_has_its_own_answer(self):
        one = _Session(_Input("a", [1]))
        two = _Session(_Input("b", [1]), _Input("c", [1, 2]))
        self.assertEqual(list(base.graph_inputs(one)), ["a"])
        self.assertEqual(list(base.graph_inputs(two)), ["b", "c"])
        self.assertEqual(list(base.graph_inputs(one)), ["a"])

    def test_a_new_list_from_the_session_gives_a_new_mapping(self):
        session = _Session(_Input("a", [1]))
        first = base.graph_inputs(session)
        session.inputs = [_Input("b", [1])]
        self.assertEqual(list(base.graph_inputs(session)), ["b"])
        self.assertEqual(list(first), ["a"])

    def test_a_freed_session_leaves_the_cache(self):
        before = len(base._GRAPH_INPUTS)
        session = _Session(_Input("a", [1]))
        base.graph_inputs(session)
        self.assertEqual(len(base._GRAPH_INPUTS), before + 1)
        del session
        gc.collect()
        self.assertEqual(len(base._GRAPH_INPUTS), before)

    def test_rank_and_filter_read_the_mapping(self):
        session = _Session(*_vits_inputs())
        self.assertEqual(base.BaseOnnxAdapter._input_rank(session, "scales"), 1)
        self.assertEqual(base.BaseOnnxAdapter._input_rank(session, "input"), 2)
        self.assertIsNone(base.BaseOnnxAdapter._input_rank(session, "missing"))
        self.assertEqual(base.BaseOnnxAdapter._filter_inputs({"scales": 1, "other": 2}, session), {"scales": 1})
        self.assertEqual([i.name_reads for i in session.inputs], [1, 1, 1, 1])


class TestWithARealSession(unittest.TestCase):
    def test_the_mapping_is_built_once(self):
        session = _real_session()
        first = base.graph_inputs(session)
        self.assertIs(base.graph_inputs(session), first)
        self.assertEqual({name: len(arg.shape) for name, arg in first.items()}, {"x": 2, "scales": 1})

    def test_a_provider_reset_drops_the_inputs_of_the_replaced_session(self):
        session = _real_session()
        before = base.graph_inputs(session)
        session.set_providers(["CPUExecutionProvider"])
        after = base.graph_inputs(session)
        self.assertIsNot(after, before)
        self.assertEqual([after[arg.name] is arg for arg in session.get_inputs()], [True, True])
        self.assertIs(base._GRAPH_INPUTS[session][0], session.get_inputs())

    def test_a_freed_session_leaves_the_cache(self):
        before = len(base._GRAPH_INPUTS)
        session = _real_session()
        base.graph_inputs(session)
        del session
        gc.collect()
        self.assertEqual(len(base._GRAPH_INPUTS), before)
