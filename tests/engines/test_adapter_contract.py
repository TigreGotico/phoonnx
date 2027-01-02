"""Each registered engine runs its model one of two ways.

An engine of one graph defines ``build_feed_dict`` and ``parse_outputs``, and the
base ``synthesize`` calls them. An engine of several graphs, or with a sampling
loop, defines ``synthesize``. An engine with neither would fail at its first request.
"""
import numpy as np
import pytest

from phoonnx.engines import get_adapter, list_engines
from phoonnx.engines.base import AdapterSynthesisRequest, BaseOnnxAdapter


def _defines(cls, name: str) -> bool:
    return getattr(cls, name) is not getattr(BaseOnnxAdapter, name)


@pytest.mark.parametrize("engine", list_engines())
def test_an_engine_defines_synthesize_or_both_graph_methods(engine):
    cls = type(get_adapter(engine))
    assert _defines(cls, "synthesize") or (_defines(cls, "build_feed_dict") and _defines(cls, "parse_outputs"))


def test_the_registry_has_every_engine():
    assert len(list_engines()) >= 32


@pytest.mark.parametrize("engine", [name for name in list_engines()
                                    if not _defines(type(get_adapter(name)), "build_feed_dict")])
def test_an_engine_with_its_own_loop_refuses_the_graph_methods_by_name(engine):
    adapter = get_adapter(engine)
    request = AdapterSynthesisRequest(phoneme_ids=np.array([[1]], dtype=np.int64),
                                      phoneme_lengths=np.array([1], dtype=np.int64))
    with pytest.raises(NotImplementedError, match=type(adapter).__name__):
        adapter.build_feed_dict(request, None)
    with pytest.raises(NotImplementedError, match=type(adapter).__name__):
        adapter.parse_outputs([], request)


def test_an_adapter_with_no_graph_method_says_what_it_lacks():
    class Bare(BaseOnnxAdapter):
        def default_params(self):
            return {}

    request = AdapterSynthesisRequest(phoneme_ids=np.array([[1]], dtype=np.int64),
                                      phoneme_lengths=np.array([1], dtype=np.int64))
    with pytest.raises(NotImplementedError) as error:
        Bare().build_feed_dict(request, None)
    assert str(error.value) == ("Bare has no build_feed_dict(): an adapter of one graph defines build_feed_dict() "
                                "and parse_outputs(), and any other adapter defines its own synthesize()")
    with pytest.raises(NotImplementedError, match=r"^Bare has no parse_outputs\(\): "):
        Bare().parse_outputs([], request)
