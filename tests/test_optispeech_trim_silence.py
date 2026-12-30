"""OptiSpeech `trim_silence=True` runs on the Silero model that the package ships."""
import numpy as np
import pytest
import soundfile as sf

from phoonnx_train.optispeech.dataset.feature_extractors import (
    make_silence_detector,
    trim_audio,
)

SR = 16000


def _clip(path, extra_samples=0):
    """Write 1 s of silence, 1 s of voiced sound and 1 s of silence.

    The voiced part is a modulated 200 Hz harmonic series: Silero VAD does not
    score a plain tone as speech.
    """
    t = np.arange(SR) / SR
    voiced = sum(np.sin(2 * np.pi * 200 * k * t) / k for k in range(1, 15))
    voiced *= 0.3 * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
    voiced += np.random.default_rng(0).normal(0, 0.01, SR)
    silence = np.zeros(SR)
    audio = np.concatenate([silence, voiced, silence, np.zeros(extra_samples)])
    sf.write(path, audio.astype(np.float32), SR, subtype="FLOAT")
    return len(audio)


def test_detector_builds_with_the_shipped_model():
    assert make_silence_detector().session is not None


# 40 samples leave a last VAD chunk that the model cannot score without padding.
@pytest.mark.parametrize("extra_samples", [0, 40])
def test_trim_audio_cuts_the_silence(tmp_path, extra_samples):
    path = tmp_path / "clip.wav"
    length = _clip(path, extra_samples)

    audio, sample_rate = trim_audio(path, make_silence_detector(), SR)

    assert sample_rate == SR
    assert SR / 2 < len(audio) < length


def test_the_feature_extractor_trims_with_no_trim_arguments(tmp_path):
    from phoonnx_train.optispeech.dataset.feature_extractors import CommonFeatureExtractor

    path = tmp_path / "clip.wav"
    length = _clip(path)
    extractor = CommonFeatureExtractor(
        sample_rate=SR, n_feats=80, n_fft=1024, hop_length=256, win_length=1024, f_min=0, f_max=8000,
        center=False, pitch_extractor=lambda **_: lambda wav, mel_length: np.zeros(mel_length),
        trim_silence=True)
    extractor.initialize_components()

    wav, mel, energy, pitch = extractor(path)

    assert SR / 2 < len(wav) < length
    assert mel.shape == (80, len(pitch)) and len(energy) == len(pitch)
