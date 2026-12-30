"""A voice with a decoder graph and "streaming": true streams only when its engine is a plain VITS graph."""
import unittest

from phoonnx.config import Engine
from phoonnx.loading import streaming_graphs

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
    return streaming_graphs("m.onnx", config, "/voice")[2]


class TestStreamingGraphs(unittest.TestCase):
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
