"""The pauses in the audio of a call: the silence between its chunks and at each mark inside them."""
import re
from dataclasses import dataclass, replace
from typing import Iterable, Iterator, Optional, Sequence, Tuple

import numpy as np

from phoonnx import audio_fx
from phoonnx.alignment import as_written, fold_alignments
from phoonnx.audio import AudioChunk
from phoonnx.config import VoiceConfig
from phoonnx.encoders import Utterance
from phoonnx.pauses import MARK_SYMBOLS, Pauses, between, edges, heard, kinds_of, widen

LEADING_MARK = re.compile(r"\s*[.,;:!?…]+(?=\s|$)")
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
    aside: Optional[float] = None
    """What :attr:`stop` is instead when the words of the next piece go on with the sentence."""
    broke: bool = False
    """A ``<break>`` came after the last words. Marks at the start of the next words then add nothing."""

    def follows(self, trailing: float) -> None:
        """Start again after a chunk that ends with *trailing* seconds of silence."""
        self.owed, self.trailing, self.stop, self.aside = 0.0, trailing, 0.0, None

    def resized(self, trailing: float) -> None:
        """Owe the same stop after the last chunk was stretched and ends with *trailing* seconds of silence."""
        self.owed, self.trailing = max(0.0, self.stop - trailing), trailing

    def paid(self, seconds: float) -> None:
        """Take a silence that is already there off what is owed."""
        self.owed = max(0.0, self.owed - seconds)

    def at_least(self, milliseconds: float) -> None:
        """Owe a silence of *milliseconds* or more."""
        self.aside = None
        self.stop = max(self.stop, milliseconds / 1000)
        self.owed = max(self.owed, milliseconds / 1000 - self.trailing)

    def runs_on(self) -> None:
        """Owe only the silence of an aside, or less when some of it is there already: the sentence goes on."""
        if self.aside is not None:
            self.stop, self.owed = self.aside, min(self.owed, max(0.0, self.aside - self.trailing))


def changed_counts(counts: np.ndarray, scale: float, changes: Sequence[Tuple[int, int]], owners: Sequence[int]) -> np.ndarray:
    """The samples of each sound after the *changes* of :func:`phoonnx.pauses.widen`.

    A silence that was put in belongs to the mark that asked for it, by its index in *owners*. One that was cut
    comes off the sounds that held it. *scale* is the samples of the audio for one of *counts*."""
    ends = np.cumsum(counts) * scale
    kept = ends - sum(np.clip(ends - at, 0, -size) for at, size in changes if size < 0)
    changed = np.diff(np.round(kept / scale).astype(np.int64), prepend=0)
    for owner, (_, size) in zip(owners, changes):
        if size > 0:
            changed[owner] += round(size / scale)
    return changed


def without_end(counts: Sequence[int], cut: int) -> np.ndarray:
    """The sample *counts* of consecutive sounds once the last *cut* samples of the audio are gone."""
    ends = np.cumsum(counts)
    return np.diff(np.minimum(ends, max(0, int(ends[-1]) - cut)), prepend=0)


def is_known(utterance: Utterance) -> bool:
    """Whether *utterance* says which words are in it. An engine that cuts a long text itself does not."""
    return bool(utterance.text or utterance.symbols)


def runs_on(following: Optional[str]) -> bool:
    """Whether the sentence goes on with *following*, the words after a question or an exclamation in it."""
    return next((char for char in following or "" if char.isalnum()), "").islower()


def stop_ms(audio: np.ndarray, rate: int, kind: str, pauses: Pauses, following: Optional[str] = None) -> float:
    """The milliseconds of silence after a sentence with the mark *kind*, when *following* is what is said next.

    In "Who is there?" asked the wolf, the sentence goes on: its mark is an ``aside``, as inside one utterance."""
    if kind in ("question", "exclamation") and runs_on(following):
        kind = "aside"
    return between(audio, rate, kind, pauses) * 1000 / rate


def with_last(utterances: Iterable[Utterance]) -> Iterator[Tuple[Utterance, bool]]:
    """Each of *utterances*, and whether it is a last one that does not say which words are in it.

    Only such an utterance waits for the next one: any other is rendered before the next is prepared."""
    held: Optional[Utterance] = None
    for utterance in utterances:
        if held is not None:
            yield held, False
        held = None if is_known(utterance) else utterance
        if held is None:
            yield utterance, False
    if held is not None:
        yield held, True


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


def with_pauses(chunk: AudioChunk, utterance: Utterance, pauses: Pauses, config: VoiceConfig, keep: bool) -> AudioChunk:
    """*chunk* with the silence of *pauses* at each mark inside the sentence.

    The duration of each id says where a mark is. For a voice that gives none, :func:`phoonnx.pauses.heard` finds
    the silences that the marks left. The durations and the alignments leave the chunk unless *keep* is set."""
    samples = chunk.phoneme_id_samples
    dropped = {} if keep else {"phoneme_id_samples": None, "phoneme_alignments": None}
    tokenizer = config.tokenizer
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
    # The durations of an engine can sum to a little less or more than its audio.
    scale = len(audio) / max(1, int(np.sum(samples)))
    ends = np.cumsum(samples) * scale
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
    audio, changes = widen(audio, chunk.sample_rate, spans, pauses)
    if keep and any(size for _, size in changes):
        samples = changed_counts(np.asarray(samples), scale, changes, owners)
        dropped = {"phoneme_id_samples": samples, "phoneme_alignments": as_written(
            fold_alignments(list(chunk.phoneme_ids), samples, tokenizer), utterance, config)}
    return replace(chunk, audio_float_array=audio, _audio_int16_array=None, _audio_int16_bytes=None, **dropped)
