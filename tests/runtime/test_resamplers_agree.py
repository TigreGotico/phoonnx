"""Which resamplers of the runtime are the same filter.

``python tests/runtime/test_resamplers_agree.py`` prints the measurement table.
"""
import math
import sys

import numpy as np
import pytest
from scipy.signal import resample_poly
from scipy.signal.windows import tukey

from phoonnx import audio, audio_fx
from phoonnx.engines import sparktts
from phoonnx.engines.speaker_encoders.base import BaseSpeakerEncoder
from phoonnx.engines.omnivoice import audio as omnivoice_audio

RESAMPLERS = {
    # takes a speed ratio, not two rates
    "audio_fx.resample": lambda audio, sr, target: audio_fx.resample(audio, sr / target),
    "audio.resample": audio.resample,
    "speaker_encoder.resample": BaseSpeakerEncoder.resample,
    "omnivoice.resample": omnivoice_audio.resample,
}

PAIRS = [(16000, 22050), (16000, 24000), (22050, 16000), (22050, 24000),
         (24000, 16000), (24000, 22050), (44100, 16000), (48000, 24000)]

#: the filter each resampler applies, by whether scipy.signal imports
FILTERS = {
    True: {"audio_fx.resample": "linear", "audio.resample": "polyphase",
           "speaker_encoder.resample": "polyphase", "omnivoice.resample": "sinc_hann"},
    False: {"audio_fx.resample": "linear", "audio.resample": "linear",
            "speaker_encoder.resample": "linear_no_endpoint", "omnivoice.resample": "sinc_hann"},
}

#: dB per filter, in the order of PAIRS
STOP_BAND_DB = {
    "polyphase": [-28.12, -28.12, -16.04, -28.05, -17.63, -9.53, -22.33, -20.22],
    "linear": [-14.05, -13.88, -4.18, -16.77, -3.66, -4.87, -2.81, -3.02],
    "linear_no_endpoint": [-14.03, -13.12, -4.21, -16.64, -2.64, -4.89, -2.81, 0.01],
    "sinc_hann": [-22.58, -22.58, -14.28, -22.56, -15.76, -8.31, -20.81, -18.56],
}


def _sweep(sr, top, n):
    """A linear sine sweep from 50 Hz to ``top`` Hz."""
    t = np.arange(n) / sr
    return (0.5 * np.sin(2 * np.pi * (50 * t + (top - 50) * t * t / (2 * n / sr)))).astype(np.float32)


def signals(sr, target, n=None):
    n = n or sr
    rng = np.random.default_rng(22)
    t = np.arange(n) / sr
    harmonics = np.arange(1, int(0.45 * sr / 120) + 1)
    phases = rng.uniform(0, 2 * np.pi, harmonics.size)
    voiced = sum(np.sin(2 * np.pi * 120 * k * t + p) / k for k, p in zip(harmonics, phases))
    speech = voiced * (0.55 - 0.45 * np.cos(2 * np.pi * 4 * t))
    return {
        "sweep": _sweep(sr, 0.45 * min(sr, target), n),
        "noise": (0.2 * rng.standard_normal(n)).astype(np.float32),
        "speech": (0.5 * speech / np.abs(speech).max()).astype(np.float32),
    }


def _db(power, reference):
    return 10 * math.log10(max(power, 1e-30) / reference)


def stop_band_db(resample, sr, target):
    """Level of what must not be in the output, for a sweep from 50 Hz to 0.49 x ``sr``.

    Down: the output while the sweep is above the new Nyquist, against the input then.
    Up: the output energy above the old Nyquist (images), against all of it.
    """
    top = 0.49 * sr
    sweep = _sweep(sr, top, sr)
    out = np.asarray(resample(sweep, sr, target), np.float64)
    if target < sr:
        start = (target / 2 - 50) / (top - 50)
        above = out[math.ceil(start * target):-target // 200]
        fed = sweep[math.ceil(start * sr):-sr // 200].astype(np.float64)
        return _db(np.mean(above ** 2), np.mean(fed ** 2))
    power = np.abs(np.fft.rfft(out * tukey(out.size, 0.1))) ** 2
    freqs = np.fft.rfftfreq(out.size, 1 / target)
    return _db(power[freqs > sr / 2].sum(), power.sum())


def outputs(sr, target):
    return {name: {kind: resample(audio, sr, target) for kind, audio in signals(sr, target).items()}
            for name, resample in RESAMPLERS.items()}


def largest_difference(a, b, sr, target):
    """Over the three signals; None when the lengths differ."""
    worst = 0.0
    for audio in signals(sr, target).values():
        x, y = RESAMPLERS[a](audio, sr, target), RESAMPLERS[b](audio, sr, target)
        if x.shape != y.shape:
            return None
        worst = max(worst, float(np.abs(x - y).max()))
    return worst


@pytest.fixture(params=[True, False], ids=["scipy", "without_scipy"])
def with_scipy(request, monkeypatch):
    if not request.param:
        monkeypatch.setitem(sys.modules, "scipy.signal", None)
    return request.param


def _polyphase(audio, sr, target):
    g = math.gcd(sr, target)
    return resample_poly(audio, target // g, sr // g).astype(np.float32)


def _linear(audio, sr, target):
    n = int(round(len(audio) * target / sr))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def _linear_no_endpoint(audio, sr, target):
    n = int(round(len(audio) * target / sr))
    return np.interp(np.arange(n) / n, np.arange(len(audio)) / len(audio), audio).astype(np.float32)


REFERENCES = {"polyphase": _polyphase, "linear": _linear, "linear_no_endpoint": _linear_no_endpoint}


@pytest.mark.parametrize("sr, target", PAIRS)
def test_output_length_and_dtype(with_scipy, sr, target):
    for n in (sr, sr + 7):
        for name, resample in RESAMPLERS.items():
            rounding = round if FILTERS[with_scipy][name].startswith("linear") else math.ceil
            out = resample(signals(sr, target, n)["noise"], sr, target)
            assert out.shape == (rounding(n * target / sr),), name
            assert out.dtype == np.float32, name


@pytest.mark.parametrize("sr, target", PAIRS)
def test_each_resampler_is_the_filter_it_is_recorded_as(with_scipy, sr, target):
    for name, resample in RESAMPLERS.items():
        reference = REFERENCES.get(FILTERS[with_scipy][name])
        if reference is None:
            continue
        for kind, audio in signals(sr, target).items():
            np.testing.assert_allclose(resample(audio, sr, target), reference(audio, sr, target),
                                       rtol=0, atol=1e-6, err_msg=f"{name} {kind}")


@pytest.mark.parametrize("sr, target", PAIRS)
def test_stop_band_level(with_scipy, sr, target):
    for name, resample in RESAMPLERS.items():
        expected = STOP_BAND_DB[FILTERS[with_scipy][name]][PAIRS.index((sr, target))]
        assert stop_band_db(resample, sr, target) == pytest.approx(expected, abs=0.5), name


class _SpectrogramRecorder:
    def run(self, _outputs, feeds):
        self.spec = feeds["spec"]
        return [np.zeros((1, 1), np.int64)]


@pytest.mark.parametrize("sr", sorted({sr for sr, _ in PAIRS} - {sparktts.SAMPLE_RATE}))
def test_sparktts_reference_clip_is_resampled_with_the_shared_filter(with_scipy, sr):
    adapter = object.__new__(sparktts.SparkTTSAdapter)
    adapter.speaker_tokenizer = recorder = _SpectrogramRecorder()
    clip = signals(sr, sparktts.SAMPLE_RATE)["speech"]
    # two channels of float64: the call flattens them and casts
    adapter.tokenize_reference(clip.astype(np.float64).reshape(2, -1), sr)

    reference = REFERENCES[FILTERS[with_scipy]["audio.resample"]]
    wav = sparktts.volume_normalize(reference(clip, sr, sparktts.SAMPLE_RATE))
    expected = sparktts.magnitude_spectrogram(sparktts.reference_clip(wav))
    np.testing.assert_allclose(recorder.spec, expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("sr, target", PAIRS)
def test_speaker_encoder_resample_is_the_same_filter_as_audio_resample_only_with_scipy(with_scipy, sr, target):
    difference = largest_difference("audio.resample", "speaker_encoder.resample", sr, target)
    if with_scipy:
        assert difference < 1e-6
    else:
        assert difference > 0.008


@pytest.mark.parametrize("sr, target", PAIRS)
def test_omnivoice_resample_is_its_own_filter(with_scipy, sr, target):
    for name in RESAMPLERS:
        if name != "omnivoice.resample":
            assert largest_difference(name, "omnivoice.resample", sr, target) > 0.008, name


def report():
    names = list(RESAMPLERS)
    for i, name in enumerate(names):
        print(f"[{i}] {name}")
    print("\nresampler x pair: length for 1 s / length for 1 s + 7 samples / stop-band dB / dtype")
    for sr, target in PAIRS:
        for name, resample in RESAMPLERS.items():
            out = resample(signals(sr, target)["noise"], sr, target)
            longer = resample(signals(sr, target, sr + 7)["noise"], sr, target)
            print(f"{sr:>5}->{target:<5} {name:<26} {out.size:>6} {longer.size:>6} "
                  f"{stop_band_db(resample, sr, target):8.2f} {out.dtype}")
    print("\nlargest absolute sample difference over the three signals (1 s)")
    for sr, target in PAIRS:
        print(f"{sr}->{target}")
        print("      " + "".join(f"{'[%d]' % i:>10}" for i in range(len(names))))
        for i, a in enumerate(names):
            row = [largest_difference(a, b, sr, target) for b in names]
            print(f"  [{i}] " + "".join(f"{'len':>10}" if d is None else f"{d:10.2e}" for d in row))


if __name__ == "__main__":
    if "--without-scipy" in sys.argv:
        sys.modules["scipy.signal"] = None
        print("WITHOUT scipy.signal")
    report()
