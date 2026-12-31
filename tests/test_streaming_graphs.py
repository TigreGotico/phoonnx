"""A voice with a decoder graph and "streaming": true streams only when its engine is a plain VITS graph."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from phoonnx.config import Engine
from phoonnx.engines.matcha import MatchaAdapter
from phoonnx.engines.vits import VitsAdapter, VitsPriorSplitAdapter
from phoonnx.loading import streaming_graphs
from phoonnx.voice import TTSVoice

# shami, yourtts and xvits are VITS-family graphs, but their inputs (language ids,
# a speaker embedding, five graphs) are not the ones the vits_streaming encoder takes.
# vits_prior_split subclasses VitsAdapter, but its second graph is decode_path.
EXPECTED = {
    "vits": True, "vits_streaming": True, "vosk": True, 
    "piper": True, "mimic3": True, "coqui": True, "phoonnx": True, "transformers": True,
    "vits_prior_split": False, "shami": False, "yourtts": False, "xvits": False, "styletts2": False, "phonevits": False,
}


def _streams(engine, streaming=True):
    config = {"streaming": streaming, "engine_params": {"decoder_path": "d.onnx"}}
    if engine is not None:
        config["engine"] = engine
    return bool(streaming_graphs("m.onnx", config, "/voice")[2])


def _load(folder, engine, **extra):
    """Load a ``"streaming": true`` voice of *engine* from *folder*, with a fake session."""
    config = {"phoneme_type": "unicode", "alphabet": "unicode", "audio": {"sample_rate": 22050},
              "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3]}, "streaming": True,
              "engine": engine, **extra}
    (folder / "model.onnx.json").write_text(json.dumps(config), encoding="utf-8")
    with patch("phoonnx.loading.make_session", return_value=MagicMock()):
        return TTSVoice.load(folder / "model.onnx")


class TestStreamingGraphs(unittest.TestCase):
    def test_a_vits_subclass_loads_through_its_own_adapter(self):
        with tempfile.TemporaryDirectory() as folder:
            voice = _load(Path(folder), "vits_prior_split", engine_params={"decoder_path": "d.onnx"})
        self.assertIs(type(voice.adapter), VitsPriorSplitAdapter)

    def test_a_subclass_of_the_vits_adapter_gets_no_streaming_adapter(self):
        class Subclass(VitsAdapter):
            pass

        config = {"streaming": True, "engine_params": {"decoder_path": "d.onnx"}}
        self.assertIsNone(Subclass.graphs_to_open("m.onnx", config, "/voice")[2])

    def test_an_engine_that_does_not_split_keeps_its_adapter_and_graph(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch("phoonnx.engines.vits_split.ensure_split_vits") as split, \
                patch.object(MatchaAdapter, "configure"):
            voice = _load(Path(folder), "matcha")
            self.assertEqual(voice.model_path, str(Path(folder) / "model.onnx"))
        self.assertIs(type(voice.adapter), MatchaAdapter)
        split.assert_not_called()

    def test_a_voice_whose_engine_is_not_a_name_loads_with_no_split(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch("phoonnx.engines.vits_split.ensure_split_vits") as split:
            voice = _load(Path(folder), 5)
            self.assertEqual(voice.model_path, str(Path(folder) / "model.onnx"))
        self.assertIs(type(voice.adapter), VitsAdapter)
        split.assert_not_called()

    def test_only_a_plain_vits_graph_is_split(self):
        for engine in ("matcha", "vits_prior_split", "no_such_engine", 5, ["vits"]):
            with self.subTest(engine=engine), patch("phoonnx.engines.vits_split.ensure_split_vits") as split:
                opened = streaming_graphs("m.onnx", {"streaming": True, "engine": engine}, "/voice")
                self.assertEqual(opened, ("m.onnx", {}, None))
                split.assert_not_called()
        for engine in (None, "vits", "piper", "mimic3", "coqui", "phoonnx", "transformers", "vosk", "vits_streaming"):
            with self.subTest(engine=engine), patch("phoonnx.engines.vits_split.ensure_split_vits",
                                                    return_value=("e.onnx", "d.onnx")) as split:
                opened = streaming_graphs("m.onnx", {"streaming": True, "engine": engine}, "/voice")
                self.assertEqual(opened, ("e.onnx", {"decoder_path": "d.onnx"}, "vits_streaming"))
                split.assert_called_once_with("m.onnx")

    def test_a_vosk_voice_with_a_decoder_streams(self):
        self.assertTrue(_streams("vosk"))

    def test_each_engine(self):
        for engine, streams in EXPECTED.items():
            with self.subTest(engine=engine):
                self.assertIs(_streams(engine), streams)

    def test_an_unset_engine_streams(self):
        self.assertTrue(_streams(None))

    def test_an_engine_enum_value_streams(self):
        self.assertTrue(_streams(Engine.VOSK))

    def test_no_streaming_flag_never_streams(self):
        self.assertFalse(_streams("vits", streaming=False))

    def test_the_decoder_path_is_resolved_from_the_config_folder(self):
        self.assertEqual(streaming_graphs("m.onnx", {"engine_params": {"decoder_path": "d.onnx"}}, "/voice")[1],
                         {"decoder_path": "/voice/d.onnx"})


if __name__ == "__main__":
    unittest.main()
