"""A voice with no model: a real adapter and a session that answers with a sine."""
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from phoonnx.config import VoiceConfig
from phoonnx.engines.base import AdapterSynthesisResult, BaseOnnxAdapter
from phoonnx.voice import TTSVoice

SAMPLE_RATE = 22050
SYMBOLS = " abcdefghijklmnopqrstuvwxyz.,!?"
CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode",
          "alphabet": "unicode", "lang_code": "en-US", "audio": {"sample_rate": SAMPLE_RATE},
          "num_symbols": len(SYMBOLS) + 3,
          "phoneme_id_map": {"_": [0], "^": [1], "$": [2], **{s: [i + 3] for i, s in enumerate(SYMBOLS)}}}


class Node(NamedTuple):
    name: str
    shape: tuple


class FakeSession:
    """Stands in for an ONNX Runtime session: ``runs`` holds each feed it got."""

    def __init__(self):
        self.runs = []

    def get_inputs(self):
        return [Node("input", (1, None)), Node("input_lengths", (1,))]

    def get_outputs(self):
        return [Node("output", (1, None))]

    def run(self, output_names, input_feed, run_options=None):
        self.runs.append(dict(input_feed))
        t = np.arange(256 * input_feed["input"].shape[1])
        return [(0.1 * np.sin(2 * np.pi * 220 * t / SAMPLE_RATE)).astype(np.float32)[None]]


class FakeAdapter(BaseOnnxAdapter):
    """A real adapter with no model: one sample of a sine for each id times 256."""

    def default_params(self):
        return {"noise_scale": 0.667, "length_scale": 1.0, "noise_w_scale": 0.8}

    def build_feed_dict(self, request, session):
        return {"input": request.phoneme_ids, "input_lengths": request.phoneme_lengths}

    def parse_outputs(self, outputs, request, output_names=None):
        return AdapterSynthesisResult(audio=outputs[0][0])


def fake_voice(config=None, **config_fields) -> TTSVoice:
    """A ``TTSVoice`` on the fake engine; *config_fields* replace fields of *config*."""
    config = config or VoiceConfig.from_dict(CONFIG)
    return TTSVoice(config=replace(config, **config_fields), session=FakeSession(), adapter=FakeAdapter())
