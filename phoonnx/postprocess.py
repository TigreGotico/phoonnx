"""The steps on the audio of a sentence: its pace and level, then voice conversion and super-resolution."""
import hashlib
import os.path
import shutil
import tempfile
import threading
import wave
import weakref
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Tuple

import numpy as np

from phoonnx import audio_fx
from phoonnx.audio import level_audio, resample
from phoonnx.config import SynthesisConfig, VoiceConfig
from phoonnx.encoders import Utterance
from phoonnx.engines.base import BaseOnnxAdapter
from phoonnx.errors import NonFiniteAudioError
from phoonnx.reference_audio import load_reference_audio
from phoonnx.util import LOG

if TYPE_CHECKING:
    from phoonnx.voice import TTSVoice


def voice_length_scale(config: VoiceConfig, defaults: Mapping[str, Any]) -> Any:
    """The voice's own length scale, the one a call's is measured against: the voice's
    ``engine_params``, then its ``inference`` block, then the engine's default, then 1."""
    # Unlike voice_params(), a None in engine_params falls through to the next layer, and the last value is 1.
    for value in (config.engine_params.get("length_scale"), config.length_scale,
                  defaults.get("length_scale")):
        if value is not None:
            return value
    return 1.0


def pace_stretch(voice: "TTSVoice", syn_config: SynthesisConfig) -> float:
    """How much ``audio.stretch_pace`` stretches this call's audio (1.0: not at all).

    Only an engine without pace control, or one that sets ``PACE_BY_STRETCH``, is
    stretched, and the latter not when the call names the engine's own speed key. The
    factor is the call's length scale (``extra`` first, then ``length_scale``) over the
    voice's own (:func:`voice_length_scale`), within 0.5 to 2.

    It takes the voice because the adapter and its defaults are read only for a stretch.
    """
    if not syn_config.audio.stretch_pace:
        return 1.0
    if voice.adapter.PACE_CONTROL and (
            not voice.adapter.PACE_BY_STRETCH
            or any(key in syn_config.extra for key in voice.adapter.length_scale_params(1.0))):
        return 1.0
    call = syn_config.extra.get("length_scale", syn_config.length_scale)
    if call is None:
        return 1.0
    try:
        factor = float(call) / float(voice_length_scale(voice.config, voice._engine_defaults))
    except (TypeError, ValueError, ZeroDivisionError):
        return 1.0
    if not np.isfinite(factor) or factor <= 0 or abs(factor - 1.0) < 1e-3:
        return 1.0
    return min(2.0, max(0.5, factor))


def with_params(syn_config: SynthesisConfig, utterance: Utterance) -> SynthesisConfig:
    """*syn_config* with the language id of *utterance* where the call names none, and its params joined to ``extra``."""
    if syn_config.language is None and utterance.language_id is not None:
        syn_config = replace(syn_config, language=utterance.language_id)
    if not utterance.params:
        return syn_config
    return replace(syn_config, extra={**syn_config.extra, **utterance.params})


def level_engine_audio(audio: np.ndarray, config: VoiceConfig, adapter: BaseOnnxAdapter,
                       syn_config: SynthesisConfig, model_path: Optional[str],
                       stretch: float = 1.0) -> np.ndarray:
    """The engine's *audio* levelled, scaled by ``syn_config.audio.volume`` and clipped to [-1, 1].

    One channel of samples is first time-stretched by *stretch* (:func:`pace_stretch`).
    The adapter's ``output_gain`` for the parameters of the call also scales it.

    Raises :class:`NonFiniteAudioError` when the engine returned NaN or inf, which
    the int16 cast would write as silence.
    """
    if not np.isfinite(audio).all():
        raise NonFiniteAudioError(model_path or "<voice>")
    if stretch != 1.0:  # after the check: a stretch turns NaN into silence
        mono = np.squeeze(np.asarray(audio, dtype=np.float32))
        if mono.ndim <= 1:
            audio = audio_fx.time_stretch(mono.reshape(-1), stretch, config.sample_rate)
    audio = level_audio(audio, syn_config, config.sample_rate)
    volume = syn_config.audio.volume
    if isinstance(adapter, BaseOnnxAdapter):
        # Not call_params(): no adapter defaults, inference block or call scales reach output_gain.
        volume *= adapter.output_gain({**config.engine_params, **syn_config.extra})
    if volume == 1.0:
        return np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)
    # A new array, so the clip writes into it. asarray: a 0-d audio times a float is a scalar.
    scaled = np.asarray(audio * volume)
    np.clip(scaled, -1.0, 1.0, out=scaled)
    return scaled.astype(np.float32, copy=False)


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
        return resample(audio, in_sr, target), target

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
