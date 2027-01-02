"""The pauses of a voice: how long it stops at each punctuation mark and between two sentences.

Most voices learned their pauses from single sentences, so they stop for about as long at a full
stop as at a comma, and not at all between two paragraphs. :class:`Pauses` holds one time for each
kind of mark, and ``SynthesisConfig.audio.pauses`` names it. The times of the styles are chosen
values, not measured ones.

This module works on the samples. It reads the kind of a mark from the symbols that the voice reads
(:data:`MARKS`), finds the silence that the voice left there from the duration of each id, or with
:func:`heard` for a voice that gives none, and makes that silence longer. It never makes a silence
inside a sentence shorter and never cuts speech. The split of a text into sentences and paragraphs
is that of the text frontend: no text is changed here.
"""
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scriptconv.frontend import Chunk

from phoonnx import audio_fx
from phoonnx.alignment import fold_alignments
from phoonnx.audio import AudioChunk
from phoonnx.encoders import Utterance
from phoonnx.postprocess import PostRun
from phoonnx.settings import voice_settings

if TYPE_CHECKING:
    from phoonnx.config import SynthesisConfig
    from phoonnx.voice import TTSVoice


@dataclass(frozen=True)
class Pauses:
    """The silence at each mark, in milliseconds, with the pace and the breaths of a way of reading."""

    comma: int = 300
    semicolon: int = 550
    colon: int = 500
    dash: int = 420
    bracket: int = 300
    """Before "(" and after ")"."""
    stop: int = 750
    question: int = 800
    exclamation: int = 750
    ellipsis: int = 900
    aside: int = 260
    """A mark of the end of a sentence that the sentence runs past: ``"Stop!" he said.``"""
    line: int = 500
    """A blank line after words that do not end a sentence: a title, or ``Milk, eggs:``."""
    paragraph: int = 1200
    pace: float = 1.0
    """The speaking rate against the voice's own: 0.9 is slower."""
    breath: float = 0.0
    """The level of a breath in each long pause, as in ``<amazon:breath volume>``. 0 is none."""

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 10_000:
                raise ValueError(f"pauses: {name} must be a number from 0 to 10000, not {value!r}")
        if not 0.5 <= self.pace <= 2:
            raise ValueError(f"pauses: pace must be from 0.5 to 2, not {self.pace!r}")


STYLES: Dict[str, Pauses] = {
    "natural": Pauses(),
    "story": Pauses(comma=420, semicolon=800, colon=700, dash=600, bracket=420, stop=1100, question=1150,
                    exclamation=1100, ellipsis=1300, aside=380, line=700, paragraph=1800, pace=0.8, breath=0.5),
}
"""``natural`` answers a question, and ``story`` reads a tale or a chapter to somebody."""

_STORY_WORDS = 90
"""``auto`` takes ``story`` for a text of this many words, as the spaces of the text count them."""


def pauses_for(setting: Union[None, bool, str, Mapping[str, Any], Pauses], text: str = "") -> Optional[Pauses]:
    """The :class:`Pauses` that *setting* names.

    :param setting: ``None``, ``False`` or ``"off"`` for the voice's own pauses; ``True`` or ``"auto"`` for the
        style that fits *text*; the name of a style; or a mapping of :class:`Pauses` fields, whose ``style``
        names the style that they change.
    :param text: The whole text of the call.
    :raises ValueError: For a style or a field that does not exist.
    """
    if setting is None or isinstance(setting, Pauses):
        return setting
    if isinstance(setting, bool):
        setting = "auto" if setting else "off"
    if isinstance(setting, Mapping):
        fields = dict(setting)
        base = pauses_for(fields.pop("style", "auto"), text) or Pauses()
        try:
            return replace(base, **fields)
        except TypeError:
            raise ValueError(f"pauses: unknown field in {sorted(fields)}; the fields are {sorted(vars(base))}") from None
    name = str(setting).strip().lower()
    if name in ("", "off", "none", "false"):
        return None
    if name in ("auto", "true"):
        name = "story" if len(text.split()) >= _STORY_WORDS else "natural"
    if name not in STYLES:
        raise ValueError(f"pauses: unknown style {setting!r}; the styles are {sorted(STYLES)}")
    return STYLES[name]


# -- the marks in the symbols of a voice -------------------------------------------------------------------------------

MARKS: Dict[str, str] = {symbol: kind for kind, symbols in {
    "comma": ",،、，", "semicolon": ";؛；", "colon": ":：", "dash": "—–", "bracket": "()（）",
    "stop": ".。．।۔", "question": "?？؟\u037e", "exclamation": "!！", "ellipsis": "…"}.items() for symbol in symbols}
"""The kind of each punctuation symbol. A symbol that is not here makes no pause."""

SENTENCE_ENDS = ("stop", "question", "exclamation", "ellipsis")
_IN_A_NUMBER = ".,:"
_NO_SOUND = "ˈˌ"


def _is_sound(symbol: Optional[str]) -> bool:
    """Whether *symbol* takes time in the speech: a letter, a phone or a digit, and not a stress mark."""
    return symbol is not None and symbol not in _NO_SOUND and any(map(str.isalnum, symbol))


def marks_in(symbols: Sequence[str], sentence: bool = False) -> List[Tuple[int, str]]:
    """The place in *symbols* and the kind of each mark.

    The mark inside "3.5" or "16:30" is no mark. With *sentence*, *symbols* are one sentence of the
    frontend, so a mark that could end it and has a sound after it is an ``aside``."""
    last = max((place for place, symbol in enumerate(symbols) if _is_sound(symbol)), default=-1)
    marks = []
    for place, symbol in enumerate(symbols):
        kind = MARKS.get(symbol)
        if kind is None or (symbol in _IN_A_NUMBER and 0 < place < len(symbols) - 1
                            and symbols[place - 1].isdigit() and symbols[place + 1].isdigit()):
            continue
        marks.append((place, "aside" if sentence and kind in SENTENCE_ENDS and place < last else kind))
    return marks


def end_of(symbols: Sequence[str], pauses: Optional[Pauses] = None) -> str:
    """The kind of the mark after the last sound of *symbols*, or ``""`` when none is there.

    Marks side by side are one: the one that *pauses* gives the longest time. But a bracket that closes after the end
    of a sentence, as in "(Really?)", gives the kind of that end."""
    last = max((place for place, symbol in enumerate(symbols) if _is_sound(symbol)), default=-1)
    kinds = [kind for place, kind in marks_in(symbols) if place > last]
    ends = [kind for kind in kinds if kind in SENTENCE_ENDS]
    return ends[-1] if ends else max(kinds, key=vars(pauses or Pauses()).__getitem__, default="")


def start_of(symbols: Sequence[str]) -> List[str]:
    """The kinds of the marks before the first sound of *symbols*. An opening bracket is not one of them."""
    first = next((place for place, symbol in enumerate(symbols) if _is_sound(symbol)), len(symbols))
    return [kind for _, kind in marks_in(symbols[:first]) if kind != "bracket"]


# -- the silence in the samples ----------------------------------------------------------------------------------------

_FRAME_MS = 5
_QUIET = 0.02
"""A frame this far under the loudest one of the sentence (-34 dB) is silence."""
_EMPTY = 0.001
"""A frame this far under the loudest one (-60 dB) has nothing to hear, and only such frames are cut."""
_SHORTEST_SILENCE_S = 0.08
"""A shorter silence is a consonant: the lips are closed for up to about this long in a "p"."""
_SURE_SILENCE_S = 0.2
"""No consonant is this long. :func:`heard` takes a shorter silence only close to the mark."""
_MOST_PAIRS = 100_000
"""No sentence that somebody reads has more than 300 marks and 300 silences."""


def _levels(audio: np.ndarray, rate: int) -> Tuple[np.ndarray, int]:
    """The RMS level of each frame of *audio*, and the samples in one frame."""
    size = max(1, rate * _FRAME_MS // 1000)
    whole = len(audio) // size
    if not whole:
        return np.zeros(0, dtype=np.float32), size
    return np.sqrt(np.mean(audio[:whole * size].reshape(whole, size) ** 2, axis=1)), size


def edges(audio: np.ndarray, rate: int, quiet: float = _QUIET) -> Tuple[int, int]:
    """The samples of silence at the start and at the end of *audio*: the frames up to *quiet* times the loudest."""
    levels, size = _levels(audio, rate)
    loud = np.flatnonzero(levels > (levels.max() * quiet if len(levels) else 0.0))
    if not len(loud):
        return len(audio), 0
    return int(loud[0]) * size, len(audio) - min(len(audio), (int(loud[-1]) + 1) * size)


def _scaled(target_ms: float, spoken_s: float, kind: str) -> float:
    """*target_ms* for a phrase of *spoken_s* seconds: "Oui," takes a shorter stop than a long clause."""
    low = 0.9 if kind in SENTENCE_ENDS else 0.75
    return target_ms * min(1.15, max(low, 0.6 + 0.22 * spoken_s))


def _places(symbols: Sequence[str], pauses: Pauses, sentence: bool) -> Tuple[List[Tuple[str, int]], int]:
    """The kind of each mark inside *symbols* with the sounds before it, and all the sounds.

    Marks side by side are one: the one that *pauses* gives the longest time."""
    before = np.cumsum([0, *map(_is_sound, symbols)])
    places: List[Tuple[str, int]] = []
    for place, kind in marks_in(symbols, sentence):
        sounds = int(before[place])
        if places and places[-1][1] == sounds:
            if getattr(pauses, kind) > getattr(pauses, places[-1][0]):
                places[-1] = (kind, sounds)
        elif 0 < sounds < before[-1]:
            places.append((kind, sounds))
    return places, int(before[-1])


def heard(audio: np.ndarray, rate: int, symbols: Sequence[str], pauses: Optional[Pauses] = None,
          sentence: bool = False) -> List[Tuple[str, int, int]]:
    """The spans that :func:`widen` takes, for a voice that gives no duration of its sounds.

    Speech goes on at an even pace, so the sounds before a mark say about when it comes. The mark takes a silence
    that the voice left near there, a long one rather than a short one, and the marks keep their order. A mark with no
    silence near it is left out: a stop there could cut a word. The closed lips of a "p" are silent for up to about
    0.1 s, so a short silence has to be closer to the mark than a long one."""
    marks, sounds = _places(symbols, pauses or Pauses(), sentence)
    levels, size = _levels(audio, rate)
    if not marks or not len(levels) or not levels.max():
        return []
    quiet = np.concatenate([[0], (levels <= levels.max() * _QUIET).astype(np.int8), [0]])
    turns = np.flatnonzero(np.diff(quiet))
    runs = [(int(a), int(b)) for a, b in zip(turns[::2], turns[1::2])]
    spoken_frames = len(levels) - sum(b - a for a, b in runs)
    silences, before, last = [], 0, 0  # (start, end, speech before it), in frames
    for a, b in runs:
        before, last = before + a - last, b
        if a and b < len(levels) and (b - a) * size >= _SHORTEST_SILENCE_S * rate:
            silences.append((a, b, before))
    if len(marks) * len(silences) > _MOST_PAIRS:
        return []
    reach = max(0.35 * rate / size, 0.12 * spoken_frames)
    lengths = [(b - a) * size / rate for a, b, _ in silences]
    near = [min(1.0, (length - 0.06) / (_SURE_SILENCE_S - 0.06)) * reach for length in lengths]
    # best[i][j]: the most that the marks from i on can get from the silences from j on.
    best = np.zeros((len(marks) + 1, len(silences) + 1))
    gain = np.zeros((len(marks), len(silences)))
    for i in range(len(marks) - 1, -1, -1):
        for j in range(len(silences) - 1, -1, -1):
            away = abs(silences[j][2] - spoken_frames * marks[i][1] / sounds)
            gain[i, j] = 1 - away / reach + min(1.0, lengths[j] / 0.3) if away < near[j] else 0.0
            best[i, j] = max(best[i + 1, j], best[i, j + 1], (gain[i, j] + best[i + 1, j + 1]) if gain[i, j] else 0.0)
    spans, i, j = [], 0, 0
    while i < len(marks) and j < len(silences):
        if gain[i, j] and best[i, j] == gain[i, j] + best[i + 1, j + 1]:
            spans.append((marks[i][0], silences[j][0] * size, silences[j][1] * size))
            i, j = i + 1, j + 1
        elif best[i, j] == best[i + 1, j]:
            i += 1
        else:
            j += 1
    return spans


def widen(audio: np.ndarray, rate: int, spans: Sequence[Tuple[str, int, int]],
          pauses: Pauses) -> Tuple[np.ndarray, List[int]]:
    """Give each mark inside a sentence the silence that *pauses* asks for.

    :param audio: The mono samples of one sentence.
    :param rate: The samples in one second.
    :param spans: ``(kind, start, end)`` of each mark: the samples between the sounds on its two sides.
    :returns: The new audio, and the samples added at each span.

    The silence goes in at the quietest point of the span, with a fade of a few milliseconds on each side. A mark
    where the voice left no silence stays as it is, because a stop there would cut a sound. Each silence
    serves one mark: the search goes a little past the span, but not past the middle of the sound before the next one."""
    levels, size = _levels(audio, rate)
    added = [0] * len(spans)
    if not len(levels) or not levels.max():
        return audio, added
    quiet = levels.max() * _QUIET
    pieces: List[np.ndarray] = []
    done, phrase = 0, edges(audio, rate)[0]
    taken = 0  # the frames up to here have the silence of a mark before
    for number, (kind, start, end) in enumerate(spans):
        middle = (end + spans[number + 1][1]) // 2 // size if number + 1 < len(spans) else len(levels)
        first, last = max(taken, start // size - 4), min(len(levels), middle, end // size + 5)
        if last <= first:
            continue
        low = first + int(np.argmin(levels[first:last]))
        if levels[low] > quiet:
            continue
        left = right = low
        while left > 0 and levels[left - 1] <= quiet:
            left -= 1
        while right + 1 < len(levels) and levels[right + 1] <= quiet:
            right += 1
        if right + 1 >= len(levels):  # the silence at the end of the audio
            continue
        target = _scaled(getattr(pauses, kind), max(0, left * size - phrase) / rate, kind) * rate / 1000
        phrase = (right + 1) * size
        taken = right + 1
        missing = int(target - (right + 1 - left) * size)
        if missing < rate // 100:
            continue
        at = (left + right + 1) // 2 * size
        fade = min(size * 2, at - done, len(audio) - at)
        before, after = audio[done:at].copy(), audio[at:at + fade]
        if fade > 0:
            slope = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            before[-fade:] *= slope
            audio = audio if pieces else audio.copy()
            audio[at:at + fade] = after * slope[::-1]
        pieces += [before, np.zeros(missing, dtype=np.float32)]
        done, added[number] = at, missing
    if not pieces:
        return audio, added
    return np.concatenate([*pieces, audio[done:]]).astype(np.float32), added


def between(audio: np.ndarray, rate: int, kind: str, pauses: Pauses) -> float:
    """The milliseconds of silence that *pauses* asks for after a sentence, with the mark *kind* at its end."""
    start, end = edges(audio, rate)
    return _scaled(getattr(pauses, kind), max(0, len(audio) - start - end) / rate, "stop")


def with_pauses(chunk: AudioChunk, utterance: Utterance, pauses: Pauses, tokenizer: Any, keep: bool,
                sentence: bool = False) -> AudioChunk:
    """*chunk* with the silence of *pauses* at each mark inside the sentence.

    The duration of each id says where a mark is. For a voice that gives none, :func:`heard` finds
    the silences that the marks left. The durations and the alignments leave the chunk unless *keep* is set."""
    samples = chunk.phoneme_id_samples
    dropped = {} if keep else {"phoneme_id_samples": None, "phoneme_alignments": None}
    vocabulary = tokenizer.vocabulary if tokenizer is not None else None
    audio = np.asarray(chunk.audio_float_array, dtype=np.float32)
    if samples is None and audio.ndim == 1:
        spans = heard(audio, chunk.sample_rate, symbols_of(utterance) or (), pauses, sentence)
        return replace(chunk, audio_float_array=widen(audio, chunk.sample_rate, spans, pauses)[0],
                       _audio_int16_array=None, _audio_int16_bytes=None, **dropped)
    if samples is None or vocabulary is None or len(samples) != len(chunk.phoneme_ids) or audio.ndim != 1:
        return replace(chunk, **dropped) if dropped else chunk
    silent = {tokenizer.blank_id, vocabulary.bos_id, vocabulary.eos_id}
    symbols = [None if i in silent else vocabulary.idx2char.get(i, "?") for i in chunk.phoneme_ids]
    shown = [index for index, symbol in enumerate(symbols) if symbol is not None]
    kinds = {shown[place]: kind for place, kind in marks_in([symbols[index] for index in shown], sentence)}
    # Voice conversion and super-resolution can change the number of samples.
    ends = np.cumsum(samples) * (len(audio) / max(1, int(np.sum(samples))))
    spans, owners, start, open_ = [], [], 0, None
    for index, symbol in enumerate(symbols):
        kind = kinds.get(index)
        if kind is not None:
            if open_ is None or getattr(pauses, kind) > getattr(pauses, open_[0]):
                open_ = (kind, index)
        elif symbol is not None and symbol not in MARKS and not symbol.isspace():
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


# -- the silence between the chunks ------------------------------------------------------------------------------------

_BREATH_ROOM_S = 0.55
"""A shorter pause has no room for a breath."""
_BREATH_AFTER_S = 3.0
_BREATH_MS = 300


@dataclass
class Join:
    """What the audio of a call ended with, and the silence that has to follow it. All times are in seconds.

    :func:`spoken` and the SSML renderer share one for a document. It yields no audio: the silence that
    :meth:`silence` gives goes to whoever yields the chunks."""

    pauses: Optional[Pauses]
    stop: float = 0.0
    """The silence that the words before ask for."""
    trailing: float = 0.0
    """The silence that is there already: the end of the last chunk, and the pauses of the markup after it."""
    breathless: float = 0.0
    """The speech since the last breath."""
    started: bool = False
    """Some words were spoken. Nothing is owed before the first ones."""
    kind: str = ""
    """The mark at the end of the last chunk."""

    @property
    def owed(self) -> float:
        """The silence still missing before the next words."""
        return max(0.0, self.stop - self.trailing)

    def at_least(self, milliseconds: float) -> None:
        """Ask for a silence of *milliseconds* or more, when words came before it."""
        if self.started:
            self.stop = max(self.stop, milliseconds / 1000)

    def clear(self) -> None:
        """Owe nothing more: a ``<break>`` said the whole pause."""
        self.stop = self.trailing = 0.0

    def follows(self, chunk: AudioChunk, kind: str = "") -> None:
        """Start again after *chunk*, whose last words end in the mark *kind*."""
        audio, rate = np.asarray(chunk.audio_float_array), chunk.sample_rate
        self.stop, self.trailing, self.kind, self.started = 0.0, 0.0, kind, True
        if audio.ndim == 1:
            self.trailing = edges(audio, rate)[1] / rate
            if kind and self.pauses is not None:
                self.at_least(between(audio, rate, kind, self.pauses))

    def silence(self, chunk: AudioChunk) -> np.ndarray:
        """The samples to play before *chunk*, with a breath in them when the pauses have one."""
        audio, rate = np.asarray(chunk.audio_float_array, dtype=np.float32), chunk.sample_rate
        if audio.ndim != 1:
            return np.zeros(int(self.owed * rate), dtype=np.float32)
        first, last = edges(audio, rate)
        self.trailing += first / rate
        silence = np.zeros(int(self.owed * rate), dtype=np.float32)
        breath = self.pauses.breath if self.pauses is not None else 0.0
        seconds = (len(audio) - first - last) / rate
        if breath and self.owed >= _BREATH_ROOM_S and seconds + self.breathless > _BREATH_AFTER_S:
            sound = audio_fx.breath(rate, _BREATH_MS, breath, seed=len(audio))
            at = len(silence) - len(sound) - rate * 6 // 100
            silence[at:at + len(sound)] = sound
            self.breathless = 0.0
        self.breathless += seconds
        return silence


def without_end(counts: Sequence[int], cut: int) -> np.ndarray:
    """The sample *counts* of consecutive sounds once the last *cut* samples of the audio are gone."""
    ends = np.cumsum(counts)
    return np.diff(np.minimum(ends, max(0, int(ends[-1]) - cut)), prepend=0)


def joined(chunk: AudioChunk, silence: np.ndarray, trailing: bool = False) -> AudioChunk:
    """*chunk* with the samples of *silence* before it.

    With *trailing* the silence at its end goes, but for 30 ms, because the words go on in the next piece. A sound is
    never cut: the end goes only where it is 60 dB under the loudest frame. Audio with two dimensions stays as it is."""
    audio = np.asarray(chunk.audio_float_array, dtype=np.float32)
    if audio.ndim != 1:
        return chunk
    cut = max(0, edges(audio, chunk.sample_rate, _EMPTY)[1] - chunk.sample_rate * 3 // 100) if trailing else 0
    if not len(silence) and not cut:
        return chunk
    samples, alignments = chunk.phoneme_id_samples, chunk.phoneme_alignments
    if samples is not None and len(samples):
        samples = np.asarray(samples).copy()
        samples[0] += len(silence)
        samples = without_end(samples, cut)
    if alignments:
        counts = [alignment.num_samples for alignment in alignments]
        counts[0] += len(silence)
        alignments = [replace(alignment, num_samples=int(count))
                      for alignment, count in zip(alignments, without_end(counts, cut))]
    return replace(chunk, audio_float_array=np.concatenate([silence, audio[:len(audio) - cut]]),
                   phoneme_id_samples=samples, phoneme_alignments=alignments,
                   _audio_int16_array=None, _audio_int16_bytes=None)


# -- a text with its pauses --------------------------------------------------------------------------------------------


def symbols_of(utterance: Utterance) -> Optional[Sequence[str]]:
    """What the voice read for *utterance*: its symbols, or the characters of its text for an engine that
    reads text. ``None`` when an engine that cuts a long text itself does not say which words these are."""
    return utterance.symbols or utterance.text or None


def _ask_between(last: Optional[Utterance], utterance: Utterance, join: Join, sentence: bool, marked: bool) -> None:
    """Ask *join* for the silence between *last* and *utterance*, two utterances of one text."""
    if utterance.continues:
        join.clear()  # the mark that the last part showed is the one at the end of the whole sentence
        return
    if last is None or symbols_of(last) is None:
        return
    pauses = join.pauses
    if last.ends_paragraph:
        join.at_least(pauses.paragraph if join.kind in SENTENCE_ENDS or not marked else pauses.line)
    elif sentence and not join.kind:  # the frontend ended a sentence here, and the voice shows no mark
        join.at_least(pauses.stop)


def spoken(voice: "TTSVoice", text: str, config: "SynthesisConfig", include_alignments: bool, post: PostRun,
           join: Join, apart: bool = False) -> Iterator[Tuple[np.ndarray, AudioChunk]]:
    """Each chunk of *text* with the pauses of *join* inside it, and the samples to play before it.

    :param config: The synthesis settings, with the cloning reference resolved.
    :param post: The post-processing of the call.
    :param join: The silence owed before *text*. After the last chunk it holds what is owed after *text*.
    :param apart: *text* is one piece of a document. Where it ends in no mark the words go on in the next
        piece, so the silence at its end goes.
    """
    pauses = join.pauses
    if pauses.pace != 1.0:
        length = config.length_scale
        if length is None:
            length = voice_settings(voice.config, voice._engine_defaults).get("length_scale")
            length = 1.0 if length is None else length
        config = replace(config, length_scale=length / pauses.pace)
    sentence = config.stages.chunk in (None, Chunk.SENTENCE)
    marked = bool(voice.config.keep_punctuation)  # the voice shows its marks
    last: Optional[Utterance] = None
    for utterance in voice.prepare(text, config):
        _ask_between(last, utterance, join, sentence, marked)
        symbols = symbols_of(utterance)
        marked = marked or bool(marks_in(symbols or ()))
        chunk = with_pauses(voice._render(utterance, config, True, post), utterance, pauses,
                            voice.config.tokenizer, include_alignments, sentence and utterance.symbols is not None)
        kind = end_of(symbols, pauses) if symbols else ""
        silence = join.silence(chunk)
        if apart and marked and symbols and not kind:
            chunk = joined(chunk, silence[:0], trailing=True)
        join.follows(chunk, kind)
        yield silence, chunk
        last = utterance
    if last is not None and symbols_of(last) is None:
        join.follows(chunk, end_of(text, pauses))


def paused(voice: "TTSVoice", text: str, config: "SynthesisConfig", include_alignments: bool, post: PostRun,
           pauses: Pauses) -> Iterator[AudioChunk]:
    """The chunks of :meth:`TTSVoice.synthesize` with *pauses*.

    The silence between two sentences is at the start of the second one, so a chunk never waits for the next."""
    for silence, chunk in spoken(voice, text, config, include_alignments, post, Join(pauses)):
        yield joined(chunk, silence)
