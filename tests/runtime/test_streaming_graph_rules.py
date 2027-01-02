"""The streaming graphs of a voice: the subclass rule, a decoder from the caller, and the engine value."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import phoonnx.downloads as downloads
import phoonnx.model_manager as mm
from phoonnx.engines.vits_streaming import VitsStreamingAdapter
from phoonnx.loading import streaming_graphs
from phoonnx.voice import TTSVoice

CONFIG = {"phoneme_type": "unicode", "alphabet": "unicode", "audio": {"sample_rate": 22050},
          "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3]}, "streaming": True}


class TestStreamingGraphRules(unittest.TestCase):
    def test_a_subclass_of_the_streaming_adapter_gets_no_streaming_adapter(self):
        class Subclass(VitsStreamingAdapter):
            pass

        config = {"streaming": True, "engine_params": {"decoder_path": "d.onnx"}}
        self.assertIsNone(Subclass.streaming_adapter())
        self.assertIsNone(Subclass.graphs_to_open("m.onnx", config, "/voice")[2])
        with patch("phoonnx.engines.vits_split.ensure_split_vits") as split:
            self.assertEqual(Subclass.graphs_to_open("m.onnx", {"streaming": True}, "/voice"), ("m.onnx", {}, None))
        split.assert_not_called()

    def test_a_decoder_from_the_caller_stops_the_split(self):
        for engine in (None, "vits", "vosk", "piper", "vits_streaming"):
            with self.subTest(engine=engine), patch("phoonnx.engines.vits_split.ensure_split_vits") as split:
                opened = streaming_graphs("m.onnx", {"streaming": True, "engine": engine}, "/voice",
                                          {"decoder_path": "/caller/d.onnx"})
                self.assertEqual(opened, ("m.onnx", {}, "vits_streaming"))
                split.assert_not_called()

    def test_a_voice_loads_with_the_decoder_of_the_caller(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch("phoonnx.engines.vits_split.ensure_split_vits") as split, \
                patch("phoonnx.loading.make_session", return_value=MagicMock()), \
                patch("phoonnx.engines.vits_streaming.make_session", return_value=MagicMock()) as decoder:
            folder = Path(folder)
            (folder / "model.onnx.json").write_text(json.dumps(CONFIG), encoding="utf-8")
            voice = TTSVoice.load(folder / "model.onnx", engine_params={"decoder_path": "/caller/d.onnx"})
            self.assertEqual(voice.model_path, str(folder / "model.onnx"))
        self.assertIs(type(voice.adapter), VitsStreamingAdapter)
        self.assertEqual(decoder.call_args.args[0], "/caller/d.onnx")
        split.assert_not_called()

    def test_a_decoder_of_the_index_entry_stops_the_split(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch("phoonnx.engines.vits_split.ensure_split_vits") as split, \
                patch("phoonnx.model_manager.make_session", return_value=MagicMock()), \
                patch("phoonnx.engines.vits_streaming.make_session", return_value=MagicMock()) as decoder:
            def resolve(url, timeout=120, graph_url=None):
                path = Path(folder) / url.rsplit("/", 1)[1]
                path.write_text(json.dumps(CONFIG) if url.endswith(".json") else "x", encoding="utf-8")
                return path

            with patch.object(downloads, "resolve", resolve), patch.object(downloads, "sidecar_urls", lambda url, graph: []):
                info = mm.TTSModelInfo(voice_id="x/voice", lang="en", model_url="http://h/model.onnx",
                                       config_url="http://h/config.json", phoneme_type="graphemes",
                                       alphabet="unicode", engine_options={"decoder_path": "/entry/d.onnx"})
                voice = info.load()
            self.assertEqual(voice.model_path, str(Path(folder) / "model.onnx"))
        self.assertIs(type(voice.adapter), VitsStreamingAdapter)
        self.assertEqual(decoder.call_args.args[0], "/entry/d.onnx")
        split.assert_not_called()

    def test_an_engine_that_does_not_split_gets_its_paths_from_the_config_folder(self):
        for engine in ("matcha", "styletts2", "vits_prior_split", "no_such_engine", 5):
            with self.subTest(engine=engine):
                config = {"engine": engine, "streaming": True,
                          "engine_params": {"vocoder_path": "v.onnx", "style_path": "/abs/s.npy", "decoder_path": "d.onnx"}}
                self.assertEqual(streaming_graphs("m.onnx", config, "/voice"),
                                 ("m.onnx", {"vocoder_path": "/voice/v.onnx", "style_path": "/abs/s.npy",
                                             "decoder_path": "/voice/d.onnx"}, None))

    def test_a_false_value_of_engine_is_an_unset_engine(self):
        for engine in ("", 0, [], False):
            with self.subTest(engine=engine), patch("phoonnx.engines.vits_split.ensure_split_vits",
                                                    return_value=("e.onnx", "d.onnx")) as split:
                opened = streaming_graphs("m.onnx", {"streaming": True, "engine": engine}, "/voice")
                self.assertEqual(opened, ("e.onnx", {"decoder_path": "d.onnx"}, "vits_streaming"))
                split.assert_called_once_with("m.onnx")

    def test_an_engine_name_in_upper_case_is_split(self):
        for engine in ("VITS", "Piper", "Vosk", "VITS_STREAMING"):
            with self.subTest(engine=engine), patch("phoonnx.engines.vits_split.ensure_split_vits",
                                                    return_value=("e.onnx", "d.onnx")):
                self.assertEqual(streaming_graphs("m.onnx", {"streaming": True, "engine": engine}, "/voice")[2],
                                 "vits_streaming")
