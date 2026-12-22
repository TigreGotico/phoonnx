"""The Engine enum names the adapter registry, and the removed hooks warn."""
import unittest

from phoonnx.config import ENGINE_ALIASES, Engine
from phoonnx.engines import _PRIORITIES, _REGISTRY, _register_builtins, detect_engine
from phoonnx.engines.base import BaseOnnxAdapter

# Config-format names a published config may carry. Detection maps each to an
# adapter by probing the model, so none of them is a registry entry.
FORMAT_NAMES = {"phoonnx", "piper", "mimic3", "coqui", "transformers"}


class TestEngineEnumMatchesRegistry(unittest.TestCase):
    def setUp(self):
        _register_builtins()

    def test_every_registered_engine_is_an_enum_member(self):
        self.assertEqual(set(_REGISTRY) - {e.value for e in Engine}, set())

    def test_every_enum_member_is_registered_or_a_config_format(self):
        self.assertEqual({e.value for e in Engine} - set(_REGISTRY), FORMAT_NAMES)

    def test_kokoro_is_the_one_alias_and_not_a_registry_name(self):
        self.assertEqual(ENGINE_ALIASES, {"kokoro": "styletts2"})
        self.assertIs(Engine("kokoro"), Engine.STYLETTS2)
        self.assertNotIn("kokoro", _REGISTRY)


class TestDetectEngineReadsTheNamedEngine(unittest.TestCase):
    def setUp(self):
        _register_builtins()

    def test_a_member_and_its_name_give_the_same_adapter(self):
        for named in ("styletts2", " StyleTTS2 ", Engine.STYLETTS2):
            self.assertIs(type(detect_engine({"engine": named})), _REGISTRY["styletts2"])


class TestRemovedHooks(unittest.TestCase):
    def test_no_adapter_has_a_removed_hook(self):
        for name, cls in _REGISTRY.items():
            for hook in ("parse_config", "param_labels"):
                with self.subTest(engine=name, hook=hook):
                    self.assertFalse(hasattr(cls, hook))

    def test_setup_methods_attribute_is_gone(self):
        self.assertFalse(hasattr(BaseOnnxAdapter, "SETUP_METHODS"))


if __name__ == "__main__":
    unittest.main()


def test_no_two_adapters_share_a_detect_priority():
    explicit = [p for p in _PRIORITIES.values() if p != 100]
    shared = sorted({p for p in explicit if explicit.count(p) > 1})
    assert shared == []
