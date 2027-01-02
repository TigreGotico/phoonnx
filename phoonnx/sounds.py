"""The sounds of a voice that are not words, such as a laugh or a sob.

A text-to-speech model knows only words. A voice can have recordings of such sounds in its own timbre, as WAV files in
one folder: ``laugh-1.wav``, ``laugh-2.wav``, ``sob.wav``. The key ``inference.sounds`` of the voice config names the
folder, and ``<audio src="sound:laugh">`` plays one of its files.
"""
import os
import re
import stat
import wave
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from phoonnx.audio import resample
from phoonnx.audio_fx import declick
from phoonnx.util import LOG

LONGEST_S = 10
"""The longest sound, in seconds."""
HIGHEST_RATE = 192_000
"""The highest sample rate of a file. A higher one comes from a damaged header, and its resampling takes gigabytes."""


def sounds_folder(value: Any, config_dir: str) -> str:
    """The absolute path of the folder that the key ``inference.sounds`` names, in the folder of the voice config.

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


@dataclass(frozen=True, eq=False)
class Take:
    """One recording of a sound: its mono samples and their rate."""

    samples: np.ndarray
    rate: int
    _converted: Dict[int, np.ndarray] = field(default_factory=dict, init=False, repr=False)

    @property
    def ms(self) -> int:
        """Its length in milliseconds, rounded up."""
        return -(-len(self.samples) * 1000 // self.rate)

    def samples_at(self, rate: int) -> np.ndarray:
        """Its samples at *rate*. The first call for a rate converts them, and the take keeps the result."""
        if rate not in self._converted:
            self._converted[rate] = resample(self.samples, self.rate, rate)
        return self._converted[rate]

    def at(self, rate: int, volume: float) -> np.ndarray:
        """Its samples at *rate*, with the gain *volume*."""
        return declick(np.clip(self.samples_at(rate) * volume, -1.0, 1.0), rate)


@lru_cache(maxsize=32)
def _read(path: Path, _stamp: Tuple[int, ...]) -> Take:
    """The sound in a WAV file. A file with another *_stamp* is another file, and is read again."""
    try:
        with wave.open(str(path), "rb") as wav:
            rate, channels, width, frames = wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()
            if width != 2:
                raise ValueError(f"{path} has {8 * width}-bit samples, not 16-bit")
            if channels > 2:
                raise ValueError(f"{path} has {channels} channels, not one or two")
            if rate > HIGHEST_RATE:
                raise ValueError(f"{path} has a sample rate of {rate} Hz, more than {HIGHEST_RATE}")
            if not 0 < frames <= LONGEST_S * rate:
                raise ValueError(f"{path} has {frames} samples at {rate} Hz, and a sound is at most {LONGEST_S} s long")
            data = wav.readframes(frames)
    except (wave.Error, EOFError, OSError, RuntimeError) as error:  # RuntimeError: a chunk longer than the file
        raise ValueError(f"{path} is not a WAV file that can be read: {error}") from error
    if len(data) != frames * channels * width:
        raise ValueError(f"{path} ends before its last sample")
    return Take(np.frombuffer(data, "<i2").reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768, rate)


def _takes(folder: str, name: str) -> Tuple[Take, ...]:
    """The files of the sound *name* in *folder*, in the order of their numbers: ``name.wav``, then ``name-1.wav``.

    :raises ValueError: For a file that leaves *folder* through a link, or that is not a WAV file of a sound.
    :raises OSError: When the files of *folder* cannot be listed.
    """
    found: List[Tuple[int, Path]] = []
    for path in Path(folder).glob(f"{name}*.wav"):
        match = re.fullmatch(rf"{name}(?:-(\d+))?\.wav", path.name)
        if match:
            found.append((int(match[1] or 0), path))
    takes = []
    for _, path in sorted(found):
        if os.path.dirname(os.path.realpath(path)) != os.path.realpath(folder):  # no error for a link to itself
            raise ValueError(f"{path} is a link to a file outside its folder")
        status = path.stat()
        if not stat.S_ISREG(status.st_mode):  # the open of a named pipe waits for its writer
            raise ValueError(f"{path} is not a regular file")
        takes.append(_read(path, (status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)))
    return tuple(takes)


class Sounds:
    """The sounds that one call can play. It reads a file when a text asks for it, and not before."""

    def __init__(self, folder: Optional[str], key: Optional[str] = None) -> None:
        """
        :param folder: The absolute path of the folder of the sounds, or ``None`` for a voice that has none.
        :param key: The value of ``inference.sounds``. Without a *folder* it gives a warning when a text asks for a sound.
        """
        self.folder = folder
        self.key = key
        self._found: Dict[str, Tuple[Take, ...]] = {}  # one look for each name: the takes stay the same in a call
        self._played: Counter = Counter()

    def next(self, name: str) -> Optional[Take]:
        """The next take of the sound *name*, or ``None`` when it cannot play. The first take follows the last one."""
        if name not in self._found:
            self._found[name] = self._find(name)
        takes = self._found[name]
        if not takes:
            return None
        self._played[name] += 1
        return takes[(self._played[name] - 1) % len(takes)]

    def _find(self, name: str) -> Tuple[Take, ...]:
        """The takes of the sound *name*, or none, with a warning, when its files cannot play."""
        if self.folder is None:
            if self.key is not None:
                LOG.warning("the sound %r cannot play: the config names the folder %r, and its sounds_folder is not set",
                            name, self.key)
            return ()
        try:
            return _takes(self.folder, name)
        except (OSError, ValueError) as error:
            LOG.warning("the sound %r cannot play: %s", name, error)
            return ()
