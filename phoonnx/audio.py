"""The audio of one sentence: its chunk type, its level, the WAV writer and the sample rate converter."""
import wave
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence

import numpy as np

from phoonnx.util import LOG

if TYPE_CHECKING:
    from phoonnx.config import SynthesisConfig


@dataclass
class PhonemeAlignment:
    """A single phoneme paired with the number of audio samples it spans."""

    phoneme: str
    num_samples: int


def stretched_counts(counts: Sequence[int], ratio: float) -> np.ndarray:
    """Sample counts scaled by `ratio`, rounded at the running total so they sum to the scaled total."""
    edges = np.rint(np.cumsum(counts, dtype=np.float64) * ratio).astype(np.int64)
    return np.diff(edges, prepend=0)


@dataclass
class AudioChunk:
    """Chunk of raw audio."""

    sample_rate: int
    """Rate of chunk samples in Hertz."""

    sample_width: int
    """Width of chunk samples in bytes."""

    sample_channels: int
    """Number of channels in chunk samples."""

    audio_float_array: np.ndarray
    """Audio data as float numpy array in [-1, 1]."""

    phonemes: List[str] = field(default_factory=list)
    """Phonemes that produced this audio chunk (empty for text-token models)."""

    phoneme_ids: List[int] = field(default_factory=list)
    """Phoneme/token ids that produced this audio chunk."""

    phoneme_id_samples: Optional[np.ndarray] = None
    """Number of audio samples for each phoneme id — only populated when
    ``synthesize(include_alignments=True)`` and the model exposes durations."""

    phoneme_alignments: Optional[List[PhonemeAlignment]] = None
    """Per-phoneme (phoneme, num_samples) alignments — only populated when
    ``synthesize(include_alignments=True)`` and the model exposes durations."""

    _audio_int16_array: Optional[np.ndarray] = None
    _audio_int16_bytes: Optional[bytes] = None
    _MAX_WAV_VALUE: float = 32767.0

    @property
    def audio_int16_array(self) -> np.ndarray:
        """
        Get audio as an int16 numpy array.

        :return: Audio data as int16 numpy array.
        """
        if self._audio_int16_array is None:
            self._audio_int16_array = np.clip(
                self.audio_float_array * self._MAX_WAV_VALUE, -self._MAX_WAV_VALUE, self._MAX_WAV_VALUE
            ).astype(np.int16)

        return self._audio_int16_array

    @property
    def audio_int16_bytes(self) -> bytes:
        """
        Get audio as 16-bit PCM bytes.

        :return: Audio data as signed 16-bit sample bytes.
        """
        return self.audio_int16_array.tobytes()


_LOUDNESS_WARNED = False


def level_audio(audio: np.ndarray, syn_config: "SynthesisConfig", sample_rate: int) -> np.ndarray:
    """Set a synthesized sentence's level: a loudness target if asked for, else the peak."""
    global _LOUDNESS_WARNED
    if not audio.size:
        return audio
    if syn_config.audio.target_loudness is not None:
        try:
            from phoonnx.audio_fx import normalize_loudness
            return normalize_loudness(audio, float(syn_config.audio.target_loudness), rate=sample_rate)
        except ImportError:
            if not _LOUDNESS_WARNED:
                _LOUDNESS_WARNED = True
                LOG.warning("target_loudness needs scipy, which is not installed: "
                            "using peak normalization")
    if syn_config.audio.normalize:
        max_val = np.max(np.abs(audio))
        if max_val < 1e-8:
            # Prevent division by zero
            return np.zeros_like(audio)
        return audio / max_val
    return audio


def write_wav(chunks: Iterable[AudioChunk], wav_file: wave.Wave_write, *,
              sample_rate: Optional[int] = None, set_wav_format: bool = True) -> None:
    """Write a stream of :class:`AudioChunk` to an open WAV writer.

    The first chunk sets the format of the file: its sample rate, sample width
    and channel count. Voice conversion and super-resolution can change the
    rate, so the voice's own rate is not always correct. A later chunk at
    another rate raises ``ValueError``.

    :param chunks: The chunks to write, in order, such as the output of
        ``TTSVoice.synthesize`` or ``TTSVoice.synthesize_ssml``.
    :param wav_file: A writer from ``wave.open(path, "wb")``.
    :param sample_rate: The rate to set before the first chunk, so that a
        stream with no chunks still gives a valid, empty WAV file.
    :param set_wav_format: False leaves the format of ``wav_file`` as the
        caller set it.
    """
    if set_wav_format and sample_rate is not None:
        wav_file.setframerate(sample_rate)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
    first = True
    rate = None
    for chunk in chunks:
        if first and set_wav_format:
            wav_file.setframerate(chunk.sample_rate)
            wav_file.setsampwidth(chunk.sample_width)
            wav_file.setnchannels(chunk.sample_channels)
        if set_wav_format:
            rate = rate or chunk.sample_rate
            if chunk.sample_rate != rate:
                raise ValueError(f"a chunk has sample rate {chunk.sample_rate} Hz, "
                                 f"but the WAV file is at {rate} Hz")
        first = False
        wav_file.writeframes(chunk.audio_int16_bytes)


def resample(audio: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Resample *audio* from *from_rate* to *to_rate* Hz (polyphase; linear without scipy)."""
    if from_rate == to_rate:
        return audio
    try:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(from_rate, to_rate)
        return resample_poly(audio, to_rate // g, from_rate // g).astype(np.float32)
    except Exception:
        n = int(round(len(audio) * to_rate / from_rate))
        return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
