"""The voice hands the pace and level steps of ``phoonnx.postprocess`` its config, adapter,
engine defaults and model path, and the call config joined to the utterance. No model runs."""
import numpy as np
import pytest

from phoonnx.config import AudioPost, SynthesisConfig, VoiceConfig
from phoonnx.encoders import Utterance
from phoonnx.engines.base import AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.errors import NonFiniteAudioError
from phoonnx.voice import TTSVoice

CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode", "alphabet": "unicode",
          "lang_code": "en-US", "audio": {"sample_rate": 16000}, "num_symbols": 8,
          "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3]}}
STRETCH = AudioPost(normalize=False, stretch_pace=True)
AS_IS = AudioPost(normalize=False)


class Engine(VitsAdapter):
    """An engine with no pace control: half a second for every request, whole or in two parts."""

    PACE_CONTROL = False
    value = 0.5

    def default_params(self):
        return {**super().default_params(), "length_scale": 2.0}

    def output_gain(self, params):
        return params.get("gain", 1.0)

    def synthesize(self, request, session):
        return AdapterSynthesisResult(audio=np.full(8000, self.value, dtype=np.float32))

    def synthesize_stream(self, request, session):
        for _ in range(2):
            yield AdapterSynthesisResult(audio=np.full(4000, self.value, dtype=np.float32))


class Voice(TTSVoice):
    params = {}

    def prepare(self, text, config=None):
        yield Utterance(text="a", symbols=("a",), ids=(3,), params=self.params)


def voice(params=None, value=0.5):
    spoken = Voice(config=VoiceConfig.from_dict(dict(CONFIG)), session=object(), adapter=Engine(),
                   model_path="/cache/pt-PT_ana.onnx")
    spoken.params = params or {}
    spoken.adapter.value = value
    return spoken


def chunks(spoken, method, config):
    if method == "render":
        return [spoken.render(next(spoken.prepare("a")), config)]
    return list(getattr(spoken, method)("a", config))


@pytest.mark.parametrize("method", ["render", "stream"])
def test_the_pace_is_measured_against_the_engine_default(method):
    # 3.0 over the engine's 2.0 is a stretch of 1.5: one chunk of 12000 samples
    spoken = chunks(voice(), method, SynthesisConfig(length_scale=3.0, audio=STRETCH))
    assert [chunk.audio_float_array.size for chunk in spoken] == [12000]


def test_the_pace_of_an_utterance_stretches_its_audio():
    spoken = chunks(voice({"length_scale": 3.0}), "render", SynthesisConfig(audio=STRETCH))
    assert spoken[0].audio_float_array.size == 12000


def test_the_params_of_an_utterance_reach_the_output_gain():
    spoken = chunks(voice({"gain": 0.5}), "render", SynthesisConfig(audio=AS_IS))
    assert float(spoken[0].audio_float_array.max()) == 0.25


@pytest.mark.parametrize("method", ["render", "stream"])
def test_the_extra_of_a_call_reaches_the_output_gain(method):
    spoken = chunks(voice(), method, SynthesisConfig(extra={"gain": 0.5}, audio=AS_IS))
    assert [float(chunk.audio_float_array.max()) for chunk in spoken] == [0.25] * len(spoken)


@pytest.mark.parametrize("method", ["render", "stream"])
def test_non_finite_audio_is_an_error_that_names_the_model(method):
    with pytest.raises(NonFiniteAudioError) as error:
        chunks(voice(value=np.nan), method, SynthesisConfig(audio=AS_IS))
    assert "/cache/pt-PT_ana.onnx" in str(error.value)
