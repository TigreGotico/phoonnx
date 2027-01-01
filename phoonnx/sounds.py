"""The sounds of a voice that are not words, such as a laugh or a sob.

A text-to-speech model knows only words. A voice can have recordings of such sounds in its own timbre, as WAV files in
one folder: ``laugh-1.wav``, ``laugh-2.wav``, ``sob.wav``. The key ``inference.sounds`` of the voice config names the
folder, and ``<audio src="sound:laugh">`` plays one of its files.
"""
import os
import re
import wave
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

from phoonnx.audio import resample
from phoonnx.audio_fx import declick
from phoonnx.util import LOG

LONGEST_S = 10
"""The longest sound, in seconds."""


def sounds_folder(value: Any, config_dir: str) -> str:
    """The path of the folder that the key ``inference.sounds`` names, in the folder of the voice config.

    The folder does not have to exist: a voice without its sounds speaks.

    :raises ValueError: For a value that is not text, and for a path that is absolute or leaves *config_dir*.
    """
    if not isinstance(value, str):
        raise ValueError(f"inference.sounds is the name of a folder, not {value!r}")
    base = os.path.realpath(config_dir)
    folder = os.path.realpath(os.path.join(base, value))
    if os.path.isabs(value) or os.path.commonpath([base, folder]) != base:
        raise ValueError(f"inference.sounds names a folder inside the folder of the voice config, not {value!r}")
    return folder


def _read(path: Path) -> Tuple[np.ndarray, int]:
    """The mono samples of a WAV file and their rate."""
    try:
        with wave.open(str(path), "rb") as wav:
            rate, channels, width, frames = wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()
            if width != 2:
                raise ValueError(f"{path} has {8 * width}-bit samples, not 16-bit")
            if not 0 < frames <= LONGEST_S * rate:
                raise ValueError(f"{path} has {frames} samples at {rate} Hz, and a sound is at most {LONGEST_S} s long")
            data = wav.readframes(frames)
    except (wave.Error, EOFError, OSError) as error:
        raise ValueError(f"{path} is not a WAV file that can be read: {error}") from error
    return np.frombuffer(data, "<i2").reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768, rate


@lru_cache(maxsize=32)
def _takes(folder: str, name: str) -> Tuple[Tuple[np.ndarray, int], ...]:
    """The files of the sound *name* in *folder*, in the order of their numbers: ``name.wav``, then ``name-1.wav``.

    :raises ValueError: For a file that leaves *folder* through a link, or that is not a WAV file of a sound.
    """
    found: List[Tuple[int, Path]] = []
    for path in Path(folder).glob(f"{name}*.wav"):
        match = re.fullmatch(rf"{name}(?:-(\d+))?\.wav", path.name)
        if match:
            found.append((int(match[1] or 0), path))
    for _, path in found:
        if path.resolve().parent != Path(folder).resolve():
            raise ValueError(f"{path} is a link to a file outside its folder")
    return tuple(_read(path) for _, path in sorted(found))


class Sounds:
    """The sounds that one call can play. It reads a file when a text asks for it, and not before."""

    def __init__(self, folder: Optional[str]) -> None:
        """
        :param folder: The folder of the sounds, or ``None`` for a voice that has none.
        """
        self.folder = folder
        self._played: Counter = Counter()

    def length_ms(self, name: str) -> Optional[int]:
        """The time to count for *name*, that of its longest take, or ``None`` when it cannot play."""
        if self.folder is None:
            return None
        try:
            takes = _takes(self.folder, name)
        except ValueError as error:
            LOG.warning("the sound %r cannot play: %s", name, error)
            return None
        return max((-(-len(samples) * 1000 // rate) for samples, rate in takes), default=None)

    def take(self, name: str, rate: int, volume: float) -> np.ndarray:
        """The samples of *name* at *rate*. The takes follow each other, so that two laughs of one text differ."""
        takes = _takes(self.folder, name)
        samples, own = takes[self._played[name] % len(takes)]
        self._played[name] += 1
        return declick(np.clip(resample(samples, own, rate) * volume, -1.0, 1.0), rate)
