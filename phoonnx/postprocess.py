"""What runs on a sentence after the engine made it: voice conversion, then super-resolution."""
import hashlib
import os.path
import shutil
import tempfile
import threading
import wave
import weakref
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from phoonnx import audio_fx
from phoonnx.config import SynthesisConfig
from phoonnx.reference_audio import load_reference_audio
from phoonnx.util import LOG


def write_wav_file(path: str, audio: np.ndarray, sample_rate: int) -> str:
    """Write mono float32 ``audio`` to ``path`` as 16-bit PCM WAV.

    voiceclonnx is a file-in/file-out API, so the in-memory chunks have to land on
    disk for the conversion hop.
    """
    pcm = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes((pcm * 32767.0).astype("<i2").tobytes())
    return path


def _unlink(path: str) -> None:
    with suppress(OSError):
        os.unlink(path)


@dataclass
class SuperResolutionRun:
    """The super-resolution engine of one call and what it did so far.

    A call writes one stream at one rate: once one chunk is upscaled, a later
    failure is an error, and a failure before any upscale turns the stage off
    for the rest of the call.
    """
    engine: Any
    upscaled: bool = False
    failed: bool = False


class VoiceConversion:
    """A loaded voiceclonnx cloner together with the reference WAV it reads.

    voiceclonnx re-reads the reference file on every ``clone_voice`` call, so the
    file lives as long as this object: a request still streaming keeps it when a
    later call for another speaker replaces the cached conversion.
    """

    def __init__(self, cloner, ref_path: str):
        self.cloner = cloner
        self.ref_path = ref_path
        weakref.finalize(self, _unlink, ref_path)


def upscale(audio: np.ndarray, run: Optional[SuperResolutionRun], in_sr: int):
    """``(audio, sample_rate)`` upscaled by the engine of *run*, or as given when it has none.

    When the engine raises before any chunk of the call was upscaled, the stage is
    off for the rest of the call. When it raises after an upscaled chunk, the error
    propagates: the stream would otherwise hold two rates.
    """
    if run is None or run.engine is None or run.failed:
        return audio, in_sr
    try:
        up, out_sr = run.engine.upscale(audio, in_sr)
    except Exception as exc:
        if run.upscaled:
            LOG.error(f"Super-resolution failed ({exc}) after an upscaled chunk")
            raise
        run.failed = True
        LOG.warning(f"Super-resolution failed ({exc}); this call keeps the native "
                    f"{in_sr} Hz rate")
        return audio, in_sr
    run.upscaled = True
    return up.astype(np.float32), out_sr


def convert(audio: np.ndarray, conversion: Optional[VoiceConversion],
            in_sr: int) -> Tuple[np.ndarray, int]:
    """``(audio, sample_rate)`` converted to the target speaker, or as given when *conversion* is None.

    Per chunk, which is safe because voiceclonnx engines keep no state across calls.
    A chunk under 0.3 s is too short for the content encoders: it is only resampled
    to the cloner rate, so the stream keeps one rate. A conversion failure raises,
    because the source speaker is a wrong answer, not a degraded one.
    """
    if conversion is None:
        return audio, in_sr
    if audio.size < int(0.3 * in_sr):
        LOG.debug("chunk too short for voice conversion; resampling to the cloner rate")
        target = conversion.cloner.sample_rate
        return audio_fx.resample_rate(audio, in_sr, target), target

    tmpdir = tempfile.mkdtemp(prefix="phoonnx_vc_")
    try:
        src = os.path.join(tmpdir, "src.wav")
        dst = os.path.join(tmpdir, "out.wav")
        write_wav_file(src, audio, in_sr)
        conversion.cloner.clone_voice(src, conversion.ref_path, dst)
        return load_reference_audio(dst)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@dataclass
class PostRun:
    """The post-processing of one call. Every chunk of the call goes through it, so the stream has one rate."""
    conversion: Optional[VoiceConversion]
    super_resolution: SuperResolutionRun

    @property
    def active(self) -> bool:
        return self.conversion is not None or self.super_resolution.engine is not None

    def apply(self, audio: np.ndarray, rate: int) -> Tuple[np.ndarray, int]:
        """``(audio, sample_rate)``: converted, then upscaled."""
        audio, rate = convert(audio, self.conversion, rate)
        return upscale(audio, self.super_resolution, rate)


class PostProcessing:
    """The post-processing engines of one voice. Each loads at its first use and stays loaded."""

    def __init__(self):
        # Super-resolution engines by model name; the lock makes concurrent first requests load once.
        self._sr_engines: Dict[str, Any] = {}
        self._sr_lock = threading.Lock()
        # ``(key, conversion)`` of the last reference, in one attribute so that a reader
        # never pairs one request's key with another request's conversion.
        self._vc: Optional[Tuple[tuple, VoiceConversion]] = None

    def start(self, syn_config: SynthesisConfig) -> PostRun:
        """Load what *syn_config* asks for, super-resolution first."""
        run = SuperResolutionRun(self.super_resolution(syn_config))
        return PostRun(self.voice_conversion(syn_config), run)

    def super_resolution(self, syn_config: SynthesisConfig):
        """The ``audiosronnx`` engine of ``audio.super_resolution``, or None when it is off."""
        if not syn_config.audio.super_resolution:
            return None
        name = syn_config.audio.super_resolution_model or "novasr"
        engine = self._sr_engines.get(name)
        if engine is not None:
            return engine
        try:
            from audiosronnx import load_sr
        except ImportError as e:
            raise ImportError(
                "audio.super_resolution is enabled but 'audiosronnx' is not installed; "
                "install it with `pip install phoonnx[audiosr]` (or set "
                "audio.super_resolution=False)") from e

        with self._sr_lock:
            engine = self._sr_engines.get(name)
            if engine is None:
                engine = self._sr_engines[name] = load_sr(engine=name)
                LOG.info(f"Audio super-resolution enabled (engine={name}); "
                         "output will be upscaled to 48 kHz")
        return engine

    def voice_conversion(self, syn_config: SynthesisConfig) -> Optional[VoiceConversion]:
        """The conversion of ``audio.voice_conversion``, or None when it names no reference.

        The reference goes through :func:`load_reference_audio`, which guards URL
        fetches. The cache key is the samples, not the path: a file rewritten under
        the same name is another speaker. A missing install, file or reference
        raises, because the source speaker is a wrong answer.
        """
        target = syn_config.audio.voice_conversion
        ref = None if target is None else target.audio
        if ref is None:
            return None

        engine = syn_config.audio.voice_conversion_engine or "openvoice"
        if isinstance(ref, (str, Path)) and not str(ref).lower().startswith(
                ("http://", "https://")) and not os.path.isfile(str(ref)):
            raise FileNotFoundError(
                f"audio.voice_conversion points at no readable file: {str(ref)!r}")

        audio, sr = load_reference_audio(ref)
        key = (engine, hashlib.sha1(audio.tobytes()).hexdigest(), int(sr))
        cached = self._vc
        if cached is not None and cached[0] == key:
            return cached[1]

        try:
            from voiceclonnx import VoiceCloner
        except ImportError as e:
            raise ImportError(
                "audio.voice_conversion is set but 'voiceclonnx' is not installed; "
                "install it with `pip install phoonnx[vc]` (or set "
                "audio.voice_conversion=None)") from e

        cloner = VoiceCloner(engine=engine)
        fd, ref_path = tempfile.mkstemp(prefix="phoonnx_vc_ref_", suffix=".wav")
        os.close(fd)
        try:
            write_wav_file(ref_path, audio, sr)
        except BaseException:
            _unlink(ref_path)
            raise

        conversion = VoiceConversion(cloner, ref_path)
        self._vc = (key, conversion)
        LOG.info(f"Voice conversion enabled (engine={engine}); output will be "
                 f"converted to the reference speaker at {cloner.sample_rate} Hz")
        return conversion
