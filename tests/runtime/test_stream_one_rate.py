"""A stream is written at one sample rate, also when voice conversion or
super-resolution change the rate of some chunks."""
import io
import unittest
import wave
from unittest.mock import MagicMock, patch

import numpy as np

from phoonnx.audio import write_wav
from phoonnx.config import Alphabet, SynthesisConfig
from phoonnx.postprocess import PostProcessing, VoiceConversion, write_wav_file
from phoonnx.voice import TTSVoice, Utterance
from tests.harness.fake_engine import FakeAdapter


class _NoPaceAdapter(FakeAdapter):
    PACE_CONTROL = False
    takes_symbols = False

    def default_params(self):
        return {"length_scale": 1.0}


VOICE_RATE = 22050
CLONER_RATE = 16000


def _voice():
    v = TTSVoice.__new__(TTSVoice)
    v.config = MagicMock(sample_rate=VOICE_RATE, alphabet=Alphabet.IPA, engine_params={},
                         noise_scale=None, length_scale=None, noise_w_scale=None)
    v._engine_defaults = {}
    v.phonetic_spellings = None
    v.session = None  # read by native_pitch, which no piece here needs
    return v


def _synthesize(lengths, vc=None, sr_engine=None):
    """Chunks of ``lengths`` samples at the voice rate, through VC and SR fakes."""
    audios = iter(np.full(n, 0.3, dtype=np.float32) for n in lengths)
    utterances = [Utterance(f"s{i}", ("a",), (1, 2, 3)) for i in range(len(lengths))]
    with patch.object(TTSVoice, "prepare", return_value=iter(utterances)), \
            patch.object(TTSVoice, "_infer", side_effect=lambda *a, **k: (next(audios), None)), \
            patch.object(PostProcessing, "voice_conversion", return_value=vc), \
            patch.object(PostProcessing, "super_resolution", return_value=sr_engine):
        return list(TTSVoice.synthesize(_voice(), "x", SynthesisConfig()))


def _ssml_voice():
    v = _voice()
    v.adapter = _NoPaceAdapter()
    v._engine_defaults = {"length_scale": 1.0}
    v.config.length_scale = 1.0
    v.config.engine_params = {}
    v.config.lang_id_map = {}
    return v


def _synthesize_ssml(engine):
    ssml = '<speak>One.<break time="500ms"/>Two.<break time="500ms"/>Three.</speak>'
    with patch.object(TTSVoice, "prepare",
                      side_effect=lambda *a, **k: iter([Utterance("s", ("a",), (1, 2, 3))])), \
            patch.object(TTSVoice, "_infer",
                         side_effect=lambda *a, **k: (np.full(2000, 0.3, dtype=np.float32), None)), \
            patch.object(TTSVoice, "frontend", None), \
            patch.object(PostProcessing, "voice_conversion", return_value=None), \
            patch.object(PostProcessing, "super_resolution", return_value=engine):
        return list(_ssml_voice().synthesize_ssml(ssml, SynthesisConfig()))


def _cloner():
    """A cloner that writes a 16 kHz file of the length it was given, as seconds."""
    cloner = MagicMock(name="cloner")
    cloner.sample_rate = CLONER_RATE

    def clone(src, ref, dst):
        with wave.open(src) as w:
            seconds = w.getnframes() / w.getframerate()
        write_wav_file(dst, np.zeros(round(seconds * CLONER_RATE), dtype=np.float32), CLONER_RATE)

    cloner.clone_voice.side_effect = clone
    return cloner


def _header_rate(chunks):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        write_wav(chunks, w)
    buf.seek(0)
    with wave.open(buf) as w:
        return w.getframerate()


class _SuperResolution:
    """Doubles the rate; raises on the call numbers in ``fail_on`` (1-based)."""

    def __init__(self, fail_on):
        self.fail_on = fail_on
        self.calls = 0

    def upscale(self, audio, sr):
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError("boom")
        return np.zeros(len(audio) * 2, dtype=np.float32), sr * 2


class TestEveryChunkOfAStreamHasTheHeaderRate(unittest.TestCase):
    def test_every_chunk_of_a_stream_has_the_header_rate(self):
        """A chunk under 0.3 s is resampled to the cloner rate, as the long one is."""
        chunks = _synthesize([VOICE_RATE, 1000], vc=VoiceConversion(_cloner(), "/ref.wav"))
        self.assertEqual([c.sample_rate for c in chunks], [CLONER_RATE, CLONER_RATE])
        self.assertEqual(_header_rate(chunks), CLONER_RATE)
        self.assertEqual(len(chunks[1].audio_float_array), round(1000 * CLONER_RATE / VOICE_RATE))

    def test_a_failure_after_an_upscaled_chunk_raises(self):
        with self.assertRaises(RuntimeError):
            _synthesize([100, 100, 100], sr_engine=_SuperResolution(fail_on={2}))

    def test_a_failure_before_any_upscaled_chunk_keeps_the_voice_rate(self):
        engine = _SuperResolution(fail_on={1})
        chunks = _synthesize([100, 100, 100], sr_engine=engine)
        self.assertEqual([c.sample_rate for c in chunks], [VOICE_RATE] * 3)
        self.assertEqual(_header_rate(chunks), VOICE_RATE)
        self.assertEqual(engine.calls, 1)

    def test_super_resolution_gives_one_rate_when_it_works(self):
        chunks = _synthesize([100, 100], sr_engine=_SuperResolution(fail_on=set()))
        self.assertEqual([c.sample_rate for c in chunks], [VOICE_RATE * 2] * 2)


class TestSuperResolutionOff(unittest.TestCase):
    def test_no_engine_logs_no_warning(self):
        with patch("phoonnx.postprocess.LOG") as log:
            chunks = _synthesize([100, 100])
        log.warning.assert_not_called()
        self.assertEqual([c.sample_rate for c in chunks], [VOICE_RATE] * 2)


class TestSsmlOneRate(unittest.TestCase):
    def test_a_failure_in_a_later_piece_after_an_upscaled_one_raises(self):
        with self.assertRaises(RuntimeError):
            _synthesize_ssml(_SuperResolution(fail_on={2}))

    def test_a_failure_in_the_first_piece_keeps_every_piece_at_the_voice_rate(self):
        engine = _SuperResolution(fail_on={1})
        chunks = _synthesize_ssml(engine)
        self.assertEqual({c.sample_rate for c in chunks}, {VOICE_RATE})
        self.assertEqual(engine.calls, 1)
        self.assertGreaterEqual(len(chunks), 5)

    def test_super_resolution_gives_every_chunk_one_rate(self):
        chunks = _synthesize_ssml(_SuperResolution(fail_on=set()))
        self.assertEqual({c.sample_rate for c in chunks}, {VOICE_RATE * 2})


class TestWriteWavRefusesTwoRates(unittest.TestCase):
    def test_a_chunk_at_another_rate_raises_and_names_both(self):
        from phoonnx.voice import AudioChunk
        chunks = [AudioChunk(sample_rate=r, sample_width=2, sample_channels=1,
                             audio_float_array=np.zeros(10, dtype=np.float32))
                  for r in (16000, 22050)]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w, self.assertRaises(ValueError) as ctx:
            write_wav(chunks, w)
        self.assertIn("22050", str(ctx.exception))
        self.assertIn("16000", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
