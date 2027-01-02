"""The voice hands its own frontend, engine parameters and adapter to the reading and level steps. No model runs."""
import numpy as np
import pytest
from scriptconv.frontend import FrontendConfig

from phoonnx.config import AudioPost, SynthesisConfig, VoiceConfig
from phoonnx.engines.base import AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.voice import TTSVoice

LETTERS = " abcdefghijklmnopqrstuvwxyz.,?!"
CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode", "alphabet": "unicode",
          "lang_code": "en-US", "audio": {"sample_rate": 16000}, "num_symbols": 64,
          "phoneme_id_map": {"_": [0], "^": [1], "$": [2], **{c: [i + 3] for i, c in enumerate(LETTERS)}}}


class Engine(VitsAdapter):
    def output_gain(self, params):
        return params.get("gain", 1.0)

    def synthesize(self, request, session):
        return AdapterSynthesisResult(audio=np.full(8000, 0.5, dtype=np.float32))

    def synthesize_stream(self, request, session):
        for _ in range(2):
            yield AdapterSynthesisResult(audio=np.full(4000, 0.5, dtype=np.float32))


def voice():
    return TTSVoice(config=VoiceConfig.from_dict(dict(CONFIG)), session=object(), adapter=Engine(),
                    model_path="/cache/v.onnx")


def test_the_encoder_of_a_voice_with_a_frontend_reads_through_that_frontend():
    spoken = voice()
    own = spoken.encoder.frontend  # the voice has built its own frontend and encoder
    new = spoken.with_frontend(FrontendConfig(phonemizer="unicode", lang="en"))
    assert new.encoder.frontend is new.frontend
    assert new.encoder.frontend is not own
    assert spoken.encoder.frontend is own


@pytest.mark.parametrize("method", ["render", "stream"])
def test_the_engine_params_of_the_voice_reach_the_output_gain(method):
    spoken = voice()
    spoken.config.engine_params = {"gain": 0.5}
    config = SynthesisConfig(audio=AudioPost(normalize=False))
    if method == "render":
        chunks = [spoken.render(next(spoken.prepare("a")), config)]
    else:
        chunks = list(spoken.stream("a", config))
    assert [float(chunk.audio_float_array.max()) for chunk in chunks] == [0.25] * len(chunks)


def test_the_probe_of_with_frontend_reads_through_the_encoder_of_the_adapter():
    class Cutter(Engine):
        takes_symbols = True  # as NeuTTS: it reads text and takes symbols

        def encode_text(self, text, voice, syn_config):
            seen.append(text)
            return [[3]]

    seen = []
    spoken = TTSVoice(config=VoiceConfig.from_dict(dict(CONFIG)), session=object(), adapter=Cutter())
    spoken.with_frontend(FrontendConfig(phonemizer="unicode", lang="en"), probe_text="hi")
    assert seen == ["hi"]
