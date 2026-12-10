"""The inputs of an ONNX graph are read from the session once, not at each synthesis call."""
import gc
import unittest

import numpy as np

from phoonnx.engines import base


class _Input:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _Session:
    def __init__(self, *inputs):
        self.inputs = list(inputs)
        self.reads = 0

    def get_inputs(self):
        self.reads += 1
        return list(self.inputs)


def _vits_inputs():
    return [_Input("input", [1, "T"]), _Input("input_lengths", [1]),
            _Input("scales", [3]), _Input("sid", [1])]


class TestBuildFeedDictReadsOnce(unittest.TestCase):
    def test_two_calls_read_the_session_once(self):
        from phoonnx.engines.base import AdapterSynthesisRequest
        from phoonnx.engines.vits import VitsAdapter
        session = _Session(*_vits_inputs())
        adapter = VitsAdapter()
        request = AdapterSynthesisRequest(np.array([[1, 2, 3]], dtype=np.int64),
                                          np.array([3], dtype=np.int64), speaker_id=0)
        feeds = [adapter.build_feed_dict(request, session) for _ in range(2)]
        self.assertEqual(session.reads, 1)
        self.assertEqual(sorted(feeds[0]), ["input", "input_lengths", "scales", "sid"])
        self.assertEqual(sorted(feeds[1]), sorted(feeds[0]))


class TestGraphInputs(unittest.TestCase):
    def test_names_in_graph_order_with_the_objects_of_the_session(self):
        inputs = _vits_inputs()
        found = base.graph_inputs(_Session(*inputs))
        self.assertEqual(list(found), ["input", "input_lengths", "scales", "sid"])
        self.assertTrue(all(found[i.name] is i for i in inputs))

    def test_each_session_has_its_own_answer(self):
        one = _Session(_Input("a", [1]))
        two = _Session(_Input("b", [1]), _Input("c", [1, 2]))
        self.assertEqual(list(base.graph_inputs(one)), ["a"])
        self.assertEqual(list(base.graph_inputs(two)), ["b", "c"])
        self.assertEqual(list(base.graph_inputs(one)), ["a"])

    def test_a_freed_session_leaves_the_cache(self):
        before = len(base._GRAPH_INPUTS)
        session = _Session(_Input("a", [1]))
        base.graph_inputs(session)
        self.assertEqual(len(base._GRAPH_INPUTS), before + 1)
        del session
        gc.collect()
        self.assertEqual(len(base._GRAPH_INPUTS), before)

    def test_rank_and_filter_use_the_cached_inputs(self):
        session = _Session(*_vits_inputs())
        self.assertEqual(base.BaseOnnxAdapter._input_rank(session, "scales"), 1)
        self.assertEqual(base.BaseOnnxAdapter._input_rank(session, "input"), 2)
        self.assertIsNone(base.BaseOnnxAdapter._input_rank(session, "missing"))
        kept = base.BaseOnnxAdapter._filter_inputs({"scales": 1, "other": 2}, session)
        self.assertEqual(kept, {"scales": 1})
        self.assertEqual(session.reads, 1)
