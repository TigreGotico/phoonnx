"""The voice hands the engine defaults and its own name to ``phoonnx.request``. No model runs."""
import numpy as np
import pytest

from phoonnx.config import AudioPost, SynthesisConfig, VoiceConfig
from phoonnx.engines.base import AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.voice import TTSVoice

LETTERS = " abcdefghijklmnopqrstuvwxyz.,?!"
CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode", "alphabet": "unicode",
          "lang_code": "en-US", "audio": {"sample_rate": 16000}, "num_symbols": 64,
          "inference": {"noise_scale": 0.5, "length_scale": 1.0, "noise_w": 0.5},
          "phoneme_id_map": {"_": [0], "^": [1], "$": [2], **{c: [i + 3] for i, c in enumerate(LETTERS)}},
          "num_speakers": 3, "speaker_id_map": {"ana": 0, "rui": 2}, "num_langs": 2, "lang_id_map": {"pt": 0, "en": 1}}
RAW = SynthesisConfig(audio=AudioPost(normalize=False))


class Engine(VitsAdapter):
    """Records each request and the parameters that the pitch hook gets."""

    def __init__(self):
        super().__init__()
        self.requests, self.pitch = [], []

    def default_params(self):
        return {**super().default_params(), "own_default": 7}

    def synthesize(self, request, session):
        self.requests.append(request)
        return AdapterSynthesisResult(audio=np.zeros(160, dtype=np.float32))

    def pitch_shift_params(self, semitones, params, session, speaker=None):
        self.pitch.append(dict(params))
        return {}


def voice():
    return TTSVoice(config=VoiceConfig.from_dict(CONFIG), session=object(), adapter=Engine(),
                    model_path="/cache/pt-PT_ana.onnx")


@pytest.mark.parametrize("method", ["synthesize", "stream"])
def test_the_engine_defaults_reach_the_request(method):
    spoken = voice()
    list(getattr(spoken, method)("hi there.", RAW))
    assert spoken.adapter.requests[0].params["own_default"] == 7


def test_the_engine_defaults_reach_the_pitch_hook_of_an_ssml_piece():
    spoken = voice()
    list(spoken.synthesize_ssml("<speak><prosody pitch='+2st'>hi there.</prosody></speak>", RAW))
    assert spoken.adapter.pitch[0]["own_default"] == 7


@pytest.mark.parametrize("method", ["synthesize", "stream"])
def test_an_unknown_speaker_is_an_error_that_names_the_voice(method):
    with pytest.raises(ValueError) as error:
        list(getattr(voice(), method)("hi there.", SynthesisConfig(speaker="leo", audio=AudioPost(normalize=False))))
    assert str(error.value) == "voice pt-PT_ana has no speaker 'leo'. Its speakers are: ['ana', 'rui']"


def test_an_unknown_language_is_an_error_that_names_the_voice():
    with pytest.raises(ValueError) as error:
        list(voice().prepare("hi there.", SynthesisConfig(language="xx")))
    assert str(error.value) == "voice pt-PT_ana has no language 'xx'. Its languages are: ['en', 'pt']"
