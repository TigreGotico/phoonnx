"""Attribute values: the keywords, the number forms and the limits of each."""
from __future__ import annotations

import math
import re

# What a <break strength> is worth.
STRENGTH_MS = {"none": 0, "x-weak": 100, "weak": 250, "medium": 500,
               "strong": 750, "x-strong": 1250}
# A skill asking for a minute of silence is asking for a hang.
MAX_BREAK_MS = 10_000
# `<prosody duration>`: the time asked for a stretch of speech, not a pause.
MAX_DURATION_MS = 600_000
_RATES = {"x-slow": 0.6, "slow": 0.8, "medium": 1.0, "default": 1.0, "fast": 1.25, "x-fast": 1.5}
_VOLUMES = {"silent": 0.0, "x-soft": 0.4, "soft": 0.65, "medium": 1.0, "default": 1.0,
            "loud": 1.3, "x-loud": 1.6}
# (rate, volume) multipliers: emphasis is slower and a little louder.
EMPHASIS = {"strong": (0.9, 1.15), "moderate": (0.95, 1.1),
            "reduced": (1.05, 0.85), "none": (1.0, 1.0)}
_PITCHES = {"x-low": -6.0, "low": -3.0, "medium": 0.0, "default": 0.0, "high": 3.0, "x-high": 6.0}
MAX_SEMITONES = 12.0
# `<prosody range>`: how far the pitch moves around its mean, as a factor of the voice's own.
_RANGES = {"x-low": 0.25, "low": 0.5, "medium": 1.0, "default": 1.0, "high": 1.5, "x-high": 2.0}
_MAX_RANGE = 2.0
# `<amazon:auto-breaths frequency=...>`: a breath after every n-th sentence of the piece.
BREATH_EVERY = {"x-low": 5, "low": 4, "medium": 3, "default": 3, "high": 2, "x-high": 1}
BREATH_MS = {"x-short": 150, "short": 250, "medium": 350, "default": 350, "long": 500, "x-long": 700}
# `<amazon:domain name>`: the way of reading that fits it, a style of phoonnx.pauses.
READINGS = {"long-form": "story", "story": "story", "conversational": "natural", "fun": "joke"}
# `<amazon:emotion name>`: the manner of phoonnx.expression that says it.
EMOTIONS = {"excited": "excited", "happy": "excited", "disappointed": "sighing", "sad": "sobbing", "crying": "sobbing",
            "laughing": "laughing", "angry": "shouted"}
# How much of the manner: `<amazon:emotion intensity>`.
INTENSITIES = {"low": 0.5, "medium": 1.0, "high": 1.5}
# A number as float() reads it: "1.5", "2.", ".5". Not "1.2.3" or ".", which
# a looser [\d.]+ admitted and float() then refused, losing the reply.
_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)"


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def duration_ms(value: str | None, cap: int = MAX_BREAK_MS) -> int | None:
    """A time value (``500ms``, ``1.5s``; the unit is required) in milliseconds, at most `cap`."""
    match = re.fullmatch(rf"\s*({_NUMBER})\s*(ms|s)\s*", (value or "").lower())
    if not match:
        return None
    number = float(match.group(1)) * (1000 if match.group(2) == "s" else 1)
    # Bounded before int(): a run of digits reads as infinity.
    return int(min(number, cap))


def rate(value: str | None, current: float) -> float:
    if not value:
        return current
    value = value.strip().lower()
    if value in _RATES:
        return current * _RATES[value]
    match = re.fullmatch(rf"([+-]?{_NUMBER})%", value)
    if match:
        number = float(match.group(1))
        # "+20%" is relative, "120%" absolute, as the spec has it.
        factor = 1 + number / 100 if value[0] in "+-" else number / 100
        return clamp(current * factor, 0.5, 2.0)
    match = re.fullmatch(_NUMBER, value)
    if match:  # a bare number multiplies the default rate: SSML 1.0, kept as an extension
        return clamp(current * float(value), 0.5, 2.0)
    return current


def volume(value: str | None, current: float) -> float:
    if not value:
        return current
    value = value.strip().lower()
    if value in _VOLUMES:
        return current * _VOLUMES[value]
    match = re.fullmatch(rf"([+-]?{_NUMBER})\s*db", value)
    if match:
        # Past +-96 dB (all 16 bits) nothing changes, and 10 ** 5000 overflows.
        decibels = clamp(float(match.group(1)), -96.0, 96.0)
        return clamp(current * 10 ** (decibels / 20), 0.0, 2.0)
    match = re.fullmatch(rf"([+-]?{_NUMBER})%?", value)
    if match:
        # An extension: SSML 1.1 has only signed dB values and keywords. "+20%" and "-10" are
        # relative, "50%" and "50" a share of the full level (0 to 100).
        number = float(match.group(1))
        factor = 1 + number / 100 if value[0] in "+-" else number / 100
        return clamp(current * factor, 0.0, 2.0)
    return current


def pitch_range(value: str | None, current: float) -> float:
    """The pitch range after applying a ``range`` value: ``x-high``, ``+50%``, ``50%``.

    A keyword or a percentage scales the range in force (nested elements multiply). Semitone
    and Hz forms need the pitch of the speaker, which phoonnx does not measure, so they are
    ignored, as an absolute ``pitch`` in Hz is.
    """
    if not value:
        return current
    value = value.strip().lower()
    if value in _RANGES:
        return clamp(current * _RANGES[value], 0.0, _MAX_RANGE)
    match = re.fullmatch(rf"([+-]?{_NUMBER})%", value)
    if match:
        number = float(match.group(1))
        factor = 1 + number / 100 if value[0] in "+-" else number / 100
        if factor >= 0:
            return clamp(current * factor, 0.0, _MAX_RANGE)
    return current


def pitch(value: str | None, current: float) -> float:
    """Semitones after applying a ``pitch`` value: ``+2st``, ``-10%``, ``high``. Hz is ignored."""
    if not value:
        return current
    value = value.strip().lower()
    if value in _PITCHES:
        return clamp(current + _PITCHES[value], -MAX_SEMITONES, MAX_SEMITONES)
    match = re.fullmatch(rf"([+-]?{_NUMBER})\s*st", value)
    if match:
        return clamp(current + float(match.group(1)), -MAX_SEMITONES, MAX_SEMITONES)
    match = re.fullmatch(rf"([+-]?{_NUMBER})%", value)
    if match:
        number = float(match.group(1))
        factor = 1 + number / 100 if value[0] in "+-" else number / 100
        if factor > 0:
            return clamp(current + 12.0 * math.log2(factor), -MAX_SEMITONES, MAX_SEMITONES)
    return current


def tract_semitones(value: str | None) -> float:
    """A longer vocal tract (``+10%``) sounds lower; the shift that mimics it, in semitones."""
    if not value:
        return 0.0
    match = re.fullmatch(rf"\s*([+-]?{_NUMBER})\s*%\s*", value.strip())
    if not match:
        return 0.0
    factor = 1 + float(match.group(1)) / 100
    return -12.0 * math.log2(factor) if factor > 0.1 else 0.0
