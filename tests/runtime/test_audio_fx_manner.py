"""The raised voice and the trembling voice of :mod:`phoonnx.audio_fx`."""
import numpy as np
import pytest

from phoonnx import audio_fx

RATE = 16000


def _speechlike(seconds: float = 1.0) -> np.ndarray:
    """A buzz at 150 Hz with the falling harmonics of a voice."""
    time = np.arange(int(RATE * seconds)) / RATE
    return (0.18 * sum(np.sin(2 * np.pi * 150 * k * time) / k for k in range(1, 20))).astype(np.float32)


def _bright(audio: np.ndarray) -> float:
    """The part of the energy of one second of *audio* between 1 and 4 kHz."""
    power = np.abs(np.fft.rfft(audio)) ** 2
    return power[1000:4000].sum() / power.sum()


def test_a_shout_is_louder_and_brighter_and_as_long():
    speech = _speechlike()
    loud = audio_fx.shout(speech, RATE)
    assert np.sqrt(np.mean(loud ** 2)) > 1.3 * np.sqrt(np.mean(speech ** 2))
    assert _bright(loud) > 1.5 * _bright(speech)
    assert len(loud) == len(speech)


def test_a_shout_stays_in_range():
    assert np.abs(audio_fx.shout(np.ones(4000, np.float32), RATE)).max() <= 0.97


def test_the_loudest_shout_is_not_distorted():
    time = np.arange(RATE) / RATE
    tone = (np.sin(2 * np.pi * 200 * time) * np.where((time > 0.4) & (time < 0.6), 1.0, 0.4)).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(audio_fx.shout(tone, RATE) * np.hanning(RATE)))
    assert spectrum[600] < 0.001 * spectrum[200]  # flattened peaks are a third harmonic, at 0.1


def test_a_trembling_voice_keeps_its_length_and_its_level_wavers():
    speech = _speechlike()
    moved = audio_fx.tremble(speech, RATE)
    assert len(moved) == len(speech) and np.isfinite(moved).all()
    level = [np.sqrt(np.mean(moved[i:i + 800] ** 2)) for i in range(1600, len(moved) - 1600, 400)]
    assert max(level) > 1.1 * min(level)


def test_the_pitch_of_a_trembling_voice_wavers():
    """The time between two zero crossings of a steady tone moves, by about 2 % either way."""
    tone = np.sin(2 * np.pi * 150 * np.arange(RATE) / RATE).astype(np.float32)
    moved = audio_fx.tremble(tone, RATE)[1600:-1600]
    at = np.flatnonzero((moved[:-1] < 0) & (moved[1:] >= 0))
    crossings = at - moved[at] / (moved[at + 1] - moved[at])
    pitch = RATE / np.diff(crossings)
    assert 1.02 < pitch.max() / pitch.min() < 1.06


@pytest.mark.parametrize("effect", [audio_fx.shout, audio_fx.tremble])
@pytest.mark.parametrize("size", [0, 1, 511, 512, 513])
def test_a_very_short_clip_keeps_its_length(effect, size):
    assert len(effect(np.full(size, 0.1, np.float32), RATE)) == size
