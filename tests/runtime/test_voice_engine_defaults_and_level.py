"""A voice reads its engine's default params once, and the level step never writes into
the array the engine returned. The engine is a fake, so no model runs."""
import numpy as np
import pytest

from phoonnx.config import AudioPost, SynthesisConfig, VoiceConfig
from phoonnx.engines.base import AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.postprocess import level_engine_audio
from phoonnx.voice import TTSVoice, Utterance

CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode",
          "alphabet": "unicode", "lang_code": "en-US", "audio": {"sample_rate": 16000},
          "num_symbols": 8, "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3]}}


class _Engine(VitsAdapter):
    PACE_CONTROL = False

    def __init__(self):
        super().__init__()
        self.reads = 0
        self.returned = []

    def default_params(self):
        self.reads += 1
        return {"temperature": 0.7}

    def synthesize(self, request, session):
        audio = np.full(800, 1.5, dtype=np.float32)  # out of range, so the clip changes it
        self.returned.append(audio)
        return AdapterSynthesisResult(audio=audio)


class _Voice(TTSVoice):
    def prepare(self, text, config=None):
        for _ in range(3):
            yield Utterance(text="a", symbols=("a",), ids=(3,))


def _voice():
    voice = _Voice.__new__(_Voice)
    voice.config, voice.adapter, voice.session = VoiceConfig.from_dict(dict(CONFIG)), _Engine(), None
    voice.model_path = None
    return voice


def test_two_calls_of_three_sentences_read_the_engine_defaults_once():
    voice = _voice()
    config = SynthesisConfig(length_scale=1.5, audio=AudioPost(normalize=False, stretch_pace=True))
    for _ in range(2):
        assert len(list(voice.synthesize("a. a. a.", config))) == 3
    assert voice.adapter.reads == 1


def test_the_defaults_of_the_voice_cannot_be_changed_by_a_caller():
    with pytest.raises(TypeError):
        _voice()._engine_defaults["temperature"] = 0.1


@pytest.mark.parametrize("audio", [AudioPost(normalize=False), AudioPost(normalize=True),
                                   AudioPost(normalize=False, volume=0.5)],
                         ids=["as-is", "peak", "volume"])
def test_the_level_step_leaves_the_engine_output_unchanged(audio):
    voice = _voice()
    chunk = voice.render(Utterance(text="a", symbols=("a",), ids=(3,)), SynthesisConfig(audio=audio))
    assert np.all(voice.adapter.returned[0] == 1.5)
    assert chunk.audio_float_array.dtype == np.float32
    assert chunk.audio_float_array.max() == (0.75 if audio.volume == 0.5 else 1.0)


def test_a_one_sample_audio_takes_the_volume():
    voice = _voice()
    config = SynthesisConfig(audio=AudioPost(normalize=False, volume=0.5))
    assert level_engine_audio(np.array(0.7, dtype=np.float32), voice.config, voice.adapter, config, voice.model_path,
                              defaults=voice._engine_defaults) \
        == pytest.approx(0.35)
