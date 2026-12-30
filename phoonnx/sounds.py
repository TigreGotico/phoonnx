"""The sounds a voice makes that are not words: a laugh, a sob, a scream.

A text-to-speech model knows only words, so these are recordings (or the output of another model) in the timbre of the
voice, one folder for each voice: ``laugh-1.wav``, ``laugh-2.wav``, ``sob-1.wav``. The key ``sounds`` of the voice config
names the folder, from the folder of the config when the path is relative. ``<audio src="sound:laugh">`` plays one, and
:mod:`phoonnx.expression` finds the places of a tale or a joke that ask for one.
"""
from __future__ import annotations

import re
import wave
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from phoonnx.audio_fx import declick, resample_rate

NAMES = ("laugh", "giggle", "sob", "cry", "scream", "gasp", "sigh")
"""The sounds that :mod:`phoonnx.expression` asks for. A folder can hold others, for ``<audio src>``."""

_FILE = re.compile(r"([a-z][a-z0-9_]*)(?:-\d+)?\.wav")
_LONGEST_S = 10


class Sounds:
    """The sounds in a folder, by name, read once."""

    def __init__(self, folder: Union[str, Path]) -> None:
        """
        :param folder: Holds mono or stereo 16-bit WAV files, ``name.wav`` or ``name-1.wav``, at any rate.
        :raises ValueError: For a folder that is not there, and for a file that is not 16-bit PCM or is over 10 seconds.
        """
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise ValueError(f"sounds: no folder {self.folder}")
        self._takes: Dict[str, List[tuple]] = {}
        self._played: Dict[str, int] = {}
        for path in sorted(self.folder.iterdir()):
            match = _FILE.fullmatch(path.name)
            if match:
                self._takes.setdefault(match[1], []).append(self._read(path))

    @staticmethod
    def _read(path: Path) -> tuple:
        try:
            with wave.open(str(path), "rb") as wav:
                rate, channels, width, frames = wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()
                data = wav.readframes(frames)
        except (wave.Error, EOFError) as error:
            raise ValueError(f"sounds: {path} is not a WAV file: {error}") from error
        if width != 2:
            raise ValueError(f"sounds: {path} has {8 * width}-bit samples, not 16")
        if not 0 < frames <= _LONGEST_S * rate:
            raise ValueError(f"sounds: {path} must last up to {_LONGEST_S} s, and lasts {frames / rate:.1f}")
        samples = np.frombuffer(data, "<i2").reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768
        return samples, rate

    def names(self) -> List[str]:
        """The names of the sounds."""
        return sorted(self._takes)

    def length_ms(self, name: str) -> Optional[int]:
        """The time to count for *name*, that of its longest take, or ``None`` when there is no such sound."""
        takes = self._takes.get(name)
        return max(-(-len(samples) * 1000 // rate) for samples, rate in takes) if takes else None

    def take(self, name: str, rate: int, volume: float = 1.0, seed: Optional[int] = None) -> np.ndarray:
        """The samples of *name* at *rate*. The takes follow each other, so that two laughs of a tale differ.

        :param seed: Picks the take, for a result that repeats.
        """
        takes = self._takes[name]
        if seed is None:
            seed = self._played[name] = self._played.get(name, -1) + 1
        samples, own = takes[seed % len(takes)]
        samples = resample_rate(samples, own, rate) if own != rate else samples
        return declick(np.clip(samples * volume, -1.0, 1.0).astype(np.float32), rate)
