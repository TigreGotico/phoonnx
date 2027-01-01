"""How ``<amazon:emotion>`` changes the voice: its pitch, its pace, its level and an effect."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Manner:
    """A way to say some words, against the voice's own."""

    pitch: float = 0.0
    """Semitones."""
    rate: float = 1.0
    volume: float = 1.0
    effects: tuple[str, ...] = ()
    """Names of :mod:`phoonnx.audio_fx` effects, as in :attr:`phoonnx.ssml.pieces.Piece.effects`."""

    def as_much(self, much: float) -> Manner:
        """This manner *much* times as strong. The effects have one strength and stay."""
        return Manner(self.pitch * much, self.rate ** much, self.volume ** much, self.effects)


_HAPPY = Manner(pitch=1.5, rate=1.05, volume=1.1)
_SAD = Manner(pitch=0.5, rate=0.9, effects=("tremble",))
EMOTIONS: dict[str, Manner] = {
    "excited": _HAPPY,
    "happy": _HAPPY,
    "laughing": Manner(pitch=1.0, rate=1.05),
    "disappointed": Manner(pitch=-0.7, rate=0.92),
    "sad": _SAD,
    "crying": _SAD,
    "angry": Manner(pitch=2.0, rate=1.03, effects=("shout",)),
}
"""The names of ``<amazon:emotion name>``. The numbers are chosen values, not measured ones."""
INTENSITIES = {"low": 0.5, "medium": 1.0, "high": 1.5}
"""``<amazon:emotion intensity>``: how much of the manner."""


def manner_of(name: str | None, intensity: str | None) -> Manner | None:
    """The manner of an emotion, or ``None`` for a name that is not in :data:`EMOTIONS`. An unknown intensity is
    ``medium``."""
    manner = EMOTIONS.get((name or "").strip().lower())
    return manner and manner.as_much(INTENSITIES.get((intensity or "").strip().lower(), 1.0))
