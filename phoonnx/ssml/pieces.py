"""What the reader gives and a voice speaks."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Piece:
    """Some text to say, how to say it, and the silence before it.

    `pitch` is a shift in semitones; `pitch_range` is how far the pitch moves around its mean,
    as a factor of the voice's own (``<prosody range>``; only an engine with a range control of its
    own follows it); `tract` is the part of `pitch` that ``vocal-tract-length`` asks for, a shift of
    the voice and its formants together, always made on the finished audio; `effects` are names
    from :mod:`phoonnx.audio_fx` (``"whisper"``, ``"soft"``, ``"drc"``); `breaths` is ``(volume, duration_ms, every)``: a
    breath after every `every`-th sentence; `marks` are ``<mark name>`` events at the start of the
    piece, and `mark_pauses` holds, for each, how many milliseconds of the piece's `pause_ms` come
    before it (a mark written ahead of a ``<break>`` is heard before the silence, one written after it
    is heard after); `sound` is ``("beep"|"breath", duration_ms, volume)`` for a piece that is only a
    sound (``text`` is then empty); `duration_ms` is the time ``<prosody duration>`` asks for this
    text and `max_duration_ms` the most ``amazon:max-duration`` allows (speech is stretched or
    squeezed to fit, within a factor of two). `voice_lang` is the first language of ``<voice
    languages>``, without its accent: it picks the voice (the language id of a multilingual one) and
    leaves `lang`, the language of the text, alone.
    """

    text: str
    lang: str | None = None
    rate: float = 1.0
    volume: float = 1.0
    pause_ms: int = 0
    pitch: float = 0.0
    effects: tuple = ()
    pitch_range: float = 1.0
    tract: float = 0.0
    breaths: tuple | None = None
    marks: tuple = ()
    sound: tuple | None = None
    mark_pauses: tuple = ()
    duration_ms: int | None = None
    max_duration_ms: int | None = None
    voice_lang: str | None = None
