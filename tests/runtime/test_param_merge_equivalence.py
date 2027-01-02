"""What every reader of the engine parameters computes, over a grid of the layers that set them.

The layers are the adapter's defaults, the config's ``inference`` block, ``engine_params``,
the fields of ``SynthesisConfig`` and ``SynthesisConfig.extra``. A grid point says, per key,
which layers set it, and to what (``null`` is an explicit ``None``). The expected values are
in ``fixtures/param_merge.json``. Running this file prints that table. No model runs.
"""
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pytest

from phoonnx.config import AudioPost, SynthesisConfig, VoiceConfig
from phoonnx.engines.base import AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.postprocess import level_engine_audio, pace_stretch
from phoonnx.request import build_request, native_pitch
from phoonnx.settings import voice_settings
from phoonnx.ssml.pieces import Piece
from phoonnx.ssml.render import Renderer
from phoonnx.voice import TTSVoice

EXPECTED = Path(__file__).parent.parent / "fixtures" / "param_merge.json"
CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode",
          "alphabet": "unicode", "lang_code": "en-US", "audio": {"sample_rate": 16000},
          "num_symbols": 8, "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3]}}

LAYERS = ("default", "inference", "engine_params", "call", "extra")
NUMBERS = {"length_scale": (1.1, 1.2, 1.3, 1.4, 1.5),
           "noise_scale": (0.11, 0.12, 0.13, 0.14, 0.15),
           "noise_w_scale": (0.21, 0.22, 0.23, 0.24, 0.25)}
# the engine's own speed key, which only these layers can name
SPEED = {"default": 2.1, "engine_params": 2.3, "extra": 2.5}
INFERENCE_KEY = {"noise_w_scale": "noise_w"}


def grid():
    """No layer, each layer alone, each pair of layers, then 300 seeded mixtures."""
    points = [{}]
    for key, numbers in NUMBERS.items():
        number = dict(zip(LAYERS, numbers))
        for size in (1, 2):
            for layers in itertools.combinations(LAYERS, size):
                for given in itertools.product((True, False), repeat=size):
                    points.append({key: {layer: number[layer] if set_ else None
                                         for layer, set_ in zip(layers, given)}})
    choose = random.Random(1616).choice
    cells = [(key, layer, number) for key, numbers in NUMBERS.items()
             for layer, number in zip(LAYERS, numbers)]
    cells += [("speed", layer, number) for layer, number in SPEED.items()]
    for _ in range(300):
        point = {}
        for key, layer, number in cells:
            state = choose(("absent", None, number))
            if state != "absent":
                point.setdefault(key, {})[layer] = state
        points.append(point)
    return points


class _Plain(VitsAdapter):
    """Records what it is handed; its defaults are those of the grid point."""

    PACE_CONTROL = False

    def __init__(self, defaults):
        super().__init__()
        self.defaults, self.seen = defaults, {}

    def default_params(self):
        return dict(self.defaults)

    def synthesize(self, request, session):
        self.seen["warmup"] = request.params
        return AdapterSynthesisResult(audio=np.zeros(1, dtype=np.float32))

    def pitch_range_params(self, pitch_range, params, session, speaker=None):
        self.seen["pitch_range"] = dict(params)
        return {}

    def pitch_shift_params(self, semitones, params, session, speaker=None):
        self.seen["pitch_shift"] = dict(params)
        return {}

    def output_gain(self, params):
        self.seen["level"] = dict(params)
        return 1.0


class _Speed(_Plain):
    """An engine with a speed key of its own."""

    def length_scale_params(self, length_scale):
        return {"speed": 1.0 / length_scale}


class _Voice(TTSVoice):
    frontend = None


def read(point):
    """What each reader of the parameters computes at *point*."""
    layers = {layer: {key: values[layer] for key, values in point.items() if layer in values}
              for layer in LAYERS}
    inference = {INFERENCE_KEY.get(key, key): value for key, value in layers["inference"].items()}
    config = VoiceConfig.from_dict(dict(CONFIG, inference=inference,
                                        **({"engine_params": layers["engine_params"]}
                                           if layers["engine_params"] else {})))
    call = SynthesisConfig(**layers["call"], extra=layers["extra"],
                           audio=AudioPost(normalize=False, stretch_pace=True))
    out = {}
    for name, adapter_type in (("request", _Plain), ("request_speed", _Speed)):
        voice = _Voice.__new__(_Voice)  # no session or phonemizer
        adapter = adapter_type(layers["default"])
        voice.config, voice.adapter, voice.session, voice.model_path = config, adapter, None, None
        try:
            out[name] = build_request(voice.config, voice.adapter, [3], call,
                                      defaults=voice._engine_defaults).params
        except TypeError:  # an explicit None reaches length_scale_params
            out[name] = "TypeError"
    voice = _Voice.__new__(_Voice)
    adapter = _Plain(layers["default"])
    voice.config, voice.adapter, voice.session, voice.model_path = config, adapter, None, None
    out["ssml_base_length"] = Renderer(voice, call, None, None, False, None, None).base_length
    out["voice_length"] = voice_settings(voice.config, voice._engine_defaults).get("length_scale")
    out["pace_stretch"] = pace_stretch(voice, call)
    native_pitch(voice.config, voice.adapter, voice.session, Piece(text="a", pitch=2.0, pitch_range=1.5), call,
                 voice._engine_defaults)
    level_engine_audio(np.zeros(1, dtype=np.float32), voice.config, voice.adapter, call, voice.model_path,
                       defaults=voice._engine_defaults)
    voice.warmup()
    out.update(adapter.seen)
    return out


def table():
    """The text of the expected values, one grid point per line."""
    rows = [json.dumps([point, read(point)], sort_keys=True, separators=(",", ":")) for point in grid()]
    return "[\n" + ",\n".join(rows) + "\n]"


ROWS = json.loads(EXPECTED.read_text(encoding="utf-8")) if EXPECTED.exists() else []


def test_the_table_covers_the_grid():
    assert len(ROWS) == 451
    assert [point for point, _ in ROWS] == grid()


@pytest.mark.parametrize("point, expected", ROWS, ids=[str(i) for i in range(len(ROWS))])
def test_every_reader_computes_the_recorded_values(point, expected):
    assert read(point) == expected


if __name__ == "__main__":
    print(table())
