"""What the reader gives and a voice speaks."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sound:
    """A piece that is only a sound."""

    kind: str  # "beep", "breath" or a sound of phoonnx.sounds
    ms: int
    volume: float = 1.0


@dataclass(frozen=True)
class Breaths:
    """A breath after every `every`-th sentence of a piece."""

    volume: float
    ms: int
    every: int


@dataclass(frozen=True)
class Mark:
    """A ``<mark name>`` event at the start of a piece, `at_ms` milliseconds into its pause."""

    name: str
    at_ms: int


@dataclass(frozen=True)
class Piece:
    """Some text to say, how to say it, and the silence before it.

    `pitch` is a shift in semitones; `pitch_range` is how far the pitch moves around its mean,
    as a factor of the voice's own (``<prosody range>``; only an engine with a range control of its
    own follows it); `tract` is the part of `pitch` that ``vocal-tract-length`` asks for, a shift of
    the voice and its formants together, always made on the finished audio; `effects` are names
    from :mod:`phoonnx.audio_fx` (``"whisper"``, ``"soft"``, ``"shout"``, ``"tremble"``, ``"drc"``); `marks` are the events at
    the start of the piece, each with how much of `pause_ms` comes before it (a mark written ahead
    of a ``<break>`` is heard before the silence, one written after it is heard after); `sound` is
    set for a piece that is only a sound (``text`` is then empty); `duration_ms` is the time
    ``<prosody duration>`` asks for this text and `max_duration_ms` the most
    ``amazon:max-duration`` allows (speech is stretched or squeezed to fit, within a factor of
    two). `voice_lang` is the first language of ``<voice languages>``, without its accent: it picks
    the voice (the language id of a multilingual one) and leaves `lang`, the language of the text,
    alone. `broke` says that a ``<break>`` is in the pause, and `edge` is ``"p"`` or ``"s"`` when a
    paragraph or a sentence edge is; `reading` is the style of :mod:`phoonnx.pauses` that
    ``<amazon:domain>`` names; `own_pitch` says that the author set the pitch, also to the voice's own.
    """

    text: str
    lang: str | None = None
    rate: float = 1.0
    volume: float = 1.0
    pause_ms: int = 0
    pitch: float = 0.0
    effects: tuple[str, ...] = ()
    pitch_range: float = 1.0
    tract: float = 0.0
    breaths: Breaths | None = None
    marks: tuple[Mark, ...] = ()
    sound: Sound | None = None
    duration_ms: int | None = None
    max_duration_ms: int | None = None
    voice_lang: str | None = None
    broke: bool = False
    edge: str = ""
    reading: str = ""
    own_pitch: bool = False
