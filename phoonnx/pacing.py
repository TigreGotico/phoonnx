"""The pauses in the audio of a call: the silence between its chunks and at each mark inside them."""
import re
from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

import numpy as np

from phoonnx import audio_fx
from phoonnx.alignment import fold_alignments
from phoonnx.audio import AudioChunk
from phoonnx.encoders import Utterance
from phoonnx.pauses import MARK_SYMBOLS, Pauses, edges, heard, kinds_of, widen

LEADING_MARK = re.compile(r"\s*[.,;:!?…]+(?=\s)")
_BREATH_ROOM_S = 0.55
"""A shorter pause has no room for a breath."""
_BREATH_AFTER_S = 3.0
_BREATH_MS = 300


@dataclass
class Join:
    """The silence still owed between two chunks of one call, in seconds, and the pauses it comes from.

    ``synthesize_ssml`` carries one from piece to piece, so a sentence that ends just before a tag still
    gets its stop. A ``<break>`` says its own time and clears what is owed."""

    pauses: Optional[Pauses]
    owed: float = 0.0
    trailing: float = 0.0
    """The silence that the last chunk ended with. It counts in what is owed."""
    spoken: float = 0.0
    """The seconds of speech since the last breath."""
    shared: bool = False
    stop: float = 0.0
    """The silence that the words before ask for. What is owed is the part that the last chunk did not have."""
    broke: bool = False
    """A ``<break>`` came after the last words. Marks at the start of the next words then add nothing."""

    def follows(self, trailing: float) -> None:
        """Start again after a chunk that ends with *trailing* seconds of silence."""
        self.owed, self.trailing, self.stop = 0.0, trailing, 0.0

    def resized(self, trailing: float) -> None:
        """Owe the same stop after the last chunk was stretched and ends with *trailing* seconds of silence."""
        self.owed, self.trailing = max(0.0, self.stop - trailing), trailing

    def paid(self, seconds: float) -> None:
        """Take a silence that is already there off what is owed."""
        self.owed = max(0.0, self.owed - seconds)

    def at_least(self, milliseconds: float) -> None:
        """Owe a silence of *milliseconds* or more."""
        self.stop = max(self.stop, milliseconds / 1000)
        self.owed = max(self.owed, milliseconds / 1000 - self.trailing)


def without_end(counts: Sequence[int], cut: int) -> np.ndarray:
    """The sample *counts* of consecutive sounds once the last *cut* samples of the audio are gone."""
    ends = np.cumsum(counts)
    return np.diff(np.minimum(ends, max(0, int(ends[-1]) - cut)), prepend=0)


def joined(chunk: AudioChunk, join: Join, trailing: bool = False) -> AudioChunk:
    """*chunk* with the silence that *join* owes at its start, and a breath in it when the pauses have one.

    With *trailing* the silence at the end goes: the words go on in the next piece."""
    rate = chunk.sample_rate
    audio = np.asarray(chunk.audio_float_array, dtype=np.float32)
    first, last = edges(audio, rate)
    cut = max(0, last - rate * 3 // 100) if trailing else 0
    join.paid(first / rate)
    silence = np.zeros(int(join.owed * rate), dtype=np.float32)
    breath = join.pauses.breath if join.pauses is not None else 0.0
    seconds = (len(audio) - first - last) / rate
    if breath and join.owed >= _BREATH_ROOM_S and seconds + join.spoken > _BREATH_AFTER_S:
        sound = audio_fx.breath(rate, _BREATH_MS, breath, seed=len(audio))
        at = len(silence) - len(sound) - rate * 6 // 100
        silence[at:at + len(sound)] = sound
        join.spoken = 0.0
    join.spoken += seconds
    if not len(silence) and not cut:
        return chunk
    samples, alignments = chunk.phoneme_id_samples, chunk.phoneme_alignments
    if samples is not None and len(samples):
        samples = np.asarray(samples).copy()
        samples[0] += len(silence)
        samples = without_end(samples, cut)
    if alignments:
        alignments = list(alignments)
        alignments[0] = replace(alignments[0], num_samples=alignments[0].num_samples + len(silence))
        counts = without_end([alignment.num_samples for alignment in alignments], cut)
        alignments = [replace(alignment, num_samples=int(count)) for alignment, count in zip(alignments, counts)]
    return replace(chunk, audio_float_array=np.concatenate([silence, audio[:len(audio) - cut]]),
                   phoneme_id_samples=samples, phoneme_alignments=alignments,
                   _audio_int16_array=None, _audio_int16_bytes=None)


def with_pauses(chunk: AudioChunk, utterance: Utterance, pauses: Pauses, tokenizer: Any, keep: bool) -> AudioChunk:
    """*chunk* with the silence of *pauses* at each mark inside the sentence.

    The duration of each id says where a mark is. For a voice that gives none, :func:`phoonnx.pauses.heard` finds
    the silences that the marks left. The durations and the alignments leave the chunk unless *keep* is set."""
    samples = chunk.phoneme_id_samples
    dropped = {} if keep else {"phoneme_id_samples": None, "phoneme_alignments": None}
    vocabulary = tokenizer.vocabulary if tokenizer is not None else None
    audio = np.asarray(chunk.audio_float_array, dtype=np.float32)
    if samples is None and utterance.text and audio.ndim == 1:
        paused, _ = widen(audio, chunk.sample_rate, heard(audio, chunk.sample_rate, utterance.text, pauses), pauses)
        return replace(chunk, audio_float_array=paused, _audio_int16_array=None, _audio_int16_bytes=None, **dropped)
    if samples is None or vocabulary is None or len(samples) != len(chunk.phoneme_ids) or audio.ndim != 1:
        return replace(chunk, **dropped) if dropped else chunk
    silent = {tokenizer.blank_id, vocabulary.bos_id, vocabulary.eos_id}
    symbols = [None if i in silent else vocabulary.idx2char.get(i, "?") for i in chunk.phoneme_ids]
    kinds = iter(kinds_of([s for s in symbols if s in MARK_SYMBOLS], utterance.text))
    # Voice conversion and super-resolution can change the number of samples.
    ends = np.cumsum(samples) * (len(audio) / max(1, int(np.sum(samples))))
    spans, owners, start, open_ = [], [], 0, None
    for index, symbol in enumerate(symbols):
        if symbol in MARK_SYMBOLS:
            kind = next(kinds)
            if open_ is None or getattr(pauses, kind, 0) > getattr(pauses, open_[0], 0):
                open_ = (kind, index)
        elif symbol is not None and not symbol.isspace():
            begins = int(ends[index - 1]) if index else 0
            if open_ is not None and start:
                spans.append((open_[0], start, begins))
                owners.append(open_[1])
            open_, start = None, int(ends[index])
    audio, added = widen(audio, chunk.sample_rate, spans, pauses)
    if keep and any(added):
        samples = np.asarray(samples).copy()
        for index, extra in zip(owners, added):
            samples[index] += extra
        dropped = {"phoneme_id_samples": samples, "phoneme_alignments": fold_alignments(
            list(chunk.phoneme_ids), samples, tokenizer)}
    return replace(chunk, audio_float_array=audio, _audio_int16_array=None, _audio_int16_bytes=None, **dropped)
