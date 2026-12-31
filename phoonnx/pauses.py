"""How long a voice stops at each punctuation mark.

Most voices learned their pauses from single sentences, so they stop for about as
long at a full stop as at a comma, and not at all between two paragraphs. A
person who reads aloud stops longer at the end of a sentence than at a comma, and
longer again at the end of a paragraph (Campione and Véronis, "A Large-Scale
Multilingual Study of Silent Pause Duration", Speech Prosody 2002). The times here
are longer than their averages: a listener follows a voice with no face, and one that
stops for only 0.2 s at a comma sounds hurried.

:class:`Pauses` holds one time for each mark. :meth:`phoonnx.voice.TTSVoice.synthesize`
reads it from ``SynthesisConfig.audio.pauses``: this module splits the text into
:class:`Passage` values, finds the marks in it, and widens the silence that the voice
left at each one. It never shortens a silence inside a sentence and never cuts speech.
"""
import re
from dataclasses import dataclass, replace
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class Pauses:
    """The silence at each mark, in milliseconds, with the pace and the breaths of a way of reading."""

    comma: int = 300
    semicolon: int = 550
    colon: int = 500
    dash: int = 420
    """A dash or a hyphen with spaces around it."""
    bracket: int = 300
    """Before "(" and after ")"."""
    stop: int = 750
    question: int = 800
    exclamation: int = 750
    ellipsis: int = 900
    aside: int = 260
    """A closing mark that the sentence runs past: "« Qui est là ? » demanda le loup."."""
    line: int = 500
    """The end of a line of verse or of a list that has no mark."""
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
                    exclamation=1100, ellipsis=1300, aside=380, line=700, paragraph=1800, pace=0.8),
    "joke": Pauses(question=1200, ellipsis=1100, colon=600),
}
"""``natural`` answers a question, ``story`` reads a tale or a chapter to somebody, and ``joke`` waits before the
answer of a riddle."""

_STORY_WORDS = 90
"""A text of this many words is read out and not said: ``auto`` takes ``story`` for it."""


def pauses_for(setting: Union[None, bool, str, Mapping, Pauses], text: str = "") -> Optional[Pauses]:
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


@dataclass(frozen=True)
class Passage:
    """Some text to read in one go, and the kind of break after it: ``""``, ``line`` or ``paragraph``.

    ``verse`` says that it is some of a poem, with :data:`VERSE_LINE_END` after the last word of each line."""

    text: str
    after: str = ""
    verse: bool = False


_QUOTES = "«»“”„\"‹›"
_CLOSERS = r"(?:\s*[»”\"’)\]›\u2060]+)?"
# passages() runs these two first, so no other pattern meets a long run of white space.
_BLANK_LINES = re.compile(r"\n\s*\n")
_SPACES = re.compile(r"[^\S\n]{2,}")
# "Il part.Elle reste": a space is missing. A lower-case letter before and a capital with a small letter after
# tell it from "exemple.com", and a short left part stays as it is.
_NO_SPACE = re.compile(r"(?<=[^\W\d_A-Z]{2})([.!?…])(?=[A-ZÀ-Ý][a-zà-ÿ]+(?:\s|[,;:.!?…]|$))")
_DOTS = re.compile(r"\s*(?:\.\s?){2,}\.|(?<=\w)\.\.(?!\.)")
# After one of these and a capital, an opening quote or a dash, a new sentence starts. A sentence splitter that wants
# the mark next to its word misses the French "Il part ! Elle reste".
_SENTENCE_END = re.compile(r"([!?…]" + _CLOSERS + r")\s+(?=(?:[«“\"—–-]\s*)?[A-ZÀ-ÝŒ])")
_NO_WIDTH = re.compile("[\u200b\u2060\ufeff]")
_LINE_MARK = re.compile(r"[.,;:!?…—–]" + _CLOSERS + r"$")
_WRAPPED_AVERAGE = 28
"""The lines of wrapped prose have this many characters or more on average, and the items of a list have fewer."""
_LAST_WORD = re.compile(r"[\w'’](?=[^\w'’]*$)")
_LONGEST_VERSE = 75
_QUOTE_RUN = re.compile(r"[\s\u00a0\u202f]*[«»“”„‹›][\s\u00a0\u202f«»“”„‹›]*")


def _unquoted(part: str) -> str:
    """*part* without its quotation marks. The space or the line break beside one stays between its two words."""
    def gap(run: "re.Match[str]") -> str:
        after = part[run.end():run.end() + 1]
        if after in ("", ",", ".", ";", ":", "…", ")", "]") and "\n" not in run[0]:
            return ""
        return "\n" if "\n" in run[0] else " " if any(map(str.isspace, run[0])) else ""

    return _QUOTE_RUN.sub(gap, part).strip()


VERSE_LINE_END = "\u2060"
"""What follows the last word of a line of verse in :attr:`Passage.text`: a word joiner, which is silent. The corrections of espeak-ng in
scriptconv-copyleft read it and say each mute e of the line."""


def _is_verse(lines: Sequence[str], ends: Sequence[bool]) -> bool:
    """Whether *lines* are some of a poem: short lines with a capital at the start and, for most, a mark at the end."""
    return (len(lines) >= 3 and sum(ends) * 2 >= len(ends) and all(line[:1].isupper() for line in
            (line.lstrip(_QUOTES + "—–- \u00a0\u202f") for line in lines))
            and max(map(len, lines)) <= _LONGEST_VERSE)


def _run_on(block: str) -> str:
    """*block* with the line breaks that end nothing made spaces: those of wrapped prose, and of a line of verse
    with no mark.

    In a book or an e-mail most lines go on in lower case. In a poem most lines end in a mark, and one with none goes
    on in the next. In a list no line, or nearly none, has a mark, and there each line is an end."""
    lines = [line.strip() for line in block.split("\n")]
    if len(lines) < 2:
        return block
    ends = [bool(_LINE_MARK.search(line)) for line in lines[:-1]]
    going_on = [following[:1].islower() for following in lines[1:]]
    long_enough = sum(map(len, lines[:-1])) / len(ends) >= _WRAPPED_AVERAGE
    if long_enough and sum(going_on) * 2 >= len(going_on):
        return " ".join(lines)
    if _is_verse(lines, ends):
        return "\n".join(_LAST_WORD.sub(r"\g<0>" + VERSE_LINE_END, line, count=1) for line in lines)
    if len(lines) < 3 or sum(ends) * 2 < len(ends):
        return block
    return "".join(line + ("\n" if end else " ") for line, end in zip(lines, ends)) + lines[-1]


def passages(text: str) -> Iterator[Passage]:
    """Split *text* at its paragraphs and at the ends of sentences that need no language to be seen.

    Dots become one ellipsis, a missing space after a sentence comes back, and the quotation marks go: they
    are silent, and one that stands alone after "?" would be read as a sentence of its own."""
    text = _SPACES.sub(" ", _BLANK_LINES.sub("\n\n", _NO_WIDTH.sub("", text).strip()))
    text = _DOTS.sub("…", text)
    text = _NO_SPACE.sub(r"\1 ", text)
    blocks: List[str] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if blocks and block[:1].islower() and len(blocks[-1]) >= _WRAPPED_AVERAGE and not _LINE_MARK.search(blocks[-1]):
            blocks[-1] += " " + block  # a page of a book ended in the middle of the sentence
        elif block:
            blocks.append(block)
    for number, block in enumerate(blocks):
        parts = _SENTENCE_END.sub(r"\1\0", _run_on(block)).split("\0")
        parts = [part for part in map(_unquoted, parts) if any(c.isalnum() for c in part)]
        for index, part in enumerate(parts):
            last = index + 1 == len(parts)
            yield Passage(part, "paragraph" if last and number + 1 < len(blocks) else "", VERSE_LINE_END in part)


_MARKS = re.compile(
    r"(?P<ellipsis>…|\.{2,})|(?P<question>[!?]*\?[!?]*)|(?P<exclamation>!+)|(?P<semicolon>;)|(?P<colon>:(?!\d))|"
    r"(?P<comma>,(?!\d))|(?P<bracket>[()])|(?P<dash>(?<=\s)[—–-]+(?=\s)|(?<=\w)—(?=\w))|(?P<stop>\.(?!\w))")
# The marks that a phonemizer writes for each mark of the text.
_WRITTEN_AS = {"ellipsis": ";.,…", "question": "?", "exclamation": "!", "semicolon": ";,", "colon": ":,;", "comma": ",",
               "bracket": "(),", "dash": ";,—–-", "stop": "."}
_KIND_OF = {"…": "ellipsis", "?": "question", "!": "exclamation", ";": "semicolon", ":": "colon", ",": "comma",
            ".": "stop", "(": "bracket", ")": "bracket", "—": "dash", "–": "dash", "¿": "", "¡": ""}
MARK_SYMBOLS = frozenset(mark for mark, kind in _KIND_OF.items() if kind)
SENTENCE_ENDS = ("stop", "question", "exclamation", "ellipsis")


_AFTER_MARK = re.compile("[ \u00a0\u202f" + re.escape(_QUOTES) + VERSE_LINE_END + ")]*(.?)", re.DOTALL)


def marks_of(text: str) -> List[str]:
    """The kind of each mark in *text*, in order. A closing mark that the sentence runs past is an ``aside``."""
    kinds = []
    for match in _MARKS.finditer(text):
        kind = match.lastgroup or ""
        if kind in ("question", "exclamation") and _AFTER_MARK.match(text, match.end())[1].islower():
            kind = "aside"
        kinds.append(kind)
    return kinds


_MOST_PAIRS = 100_000
"""The alignment compares each mark with each symbol, and no sentence that somebody reads has more than 300 of them."""


def _fits(kind: str, symbol: str) -> bool:
    return symbol in _WRITTEN_AS.get(kind, "?!")


def kinds_of(symbols: Sequence[str], text: Optional[str]) -> List[str]:
    """The kind of each mark in *symbols*, read from the marks of *text* where the two agree.

    A phonemizer writes "…" and " - " as ";" or ",", and it drops some marks, so the two lists are aligned on their
    longest common part. A symbol with no mark in the text has the kind it shows."""
    marks = marks_of(text or "")
    rows, columns = len(symbols), len(marks)
    if rows == columns and all(map(_fits, marks, symbols)):
        return marks
    if rows * columns > _MOST_PAIRS:
        return [_KIND_OF.get(symbol, "") for symbol in symbols]
    best = [[0] * (columns + 1) for _ in range(rows + 1)]
    for i in range(rows - 1, -1, -1):
        for j in range(columns - 1, -1, -1):
            best[i][j] = (1 + best[i + 1][j + 1] if _fits(marks[j], symbols[i])
                          else max(best[i + 1][j], best[i][j + 1]))
    kinds, i, j = [], 0, 0
    while i < rows:
        if j < columns and _fits(marks[j], symbols[i]) and best[i][j] == 1 + best[i + 1][j + 1]:
            kinds.append(marks[j])
            i, j = i + 1, j + 1
        elif j < columns and best[i][j + 1] >= best[i + 1][j]:
            j += 1
        else:
            kinds.append(_KIND_OF.get(symbols[i], ""))
            i += 1
    return kinds


def end_of(text: Optional[str], symbols: Sequence[str]) -> str:
    """The kind of the mark that ends *text*, or ``""`` when it ends in a word or in a symbol such as "%".

    A bracket that closes after the end of a sentence, as in "(Really?)", gives the kind of that end."""
    tail = (text or "").rstrip(" \n\t\u00a0\u202f" + _QUOTES + VERSE_LINE_END)
    if not tail:
        return _KIND_OF.get(symbols[-1], "") if symbols else ""
    ending, end = "", len(tail)
    for match, kind in reversed(list(zip(_MARKS.finditer(tail), marks_of(tail)))):
        if any(map(str.isalnum, tail[match.end():end])):
            break  # words come after this mark: it is inside the text
        if kind != "bracket":
            return kind if not ending or kind in SENTENCE_ENDS else ending
        ending, end = kind, match.start()
    return ending


_FRAME_MS = 5
_QUIET = 0.02
"""A frame this far under the loudest one of the sentence (-34 dB) is silence."""


def _levels(audio: np.ndarray, rate: int) -> Tuple[np.ndarray, int]:
    """The RMS level of each frame of *audio*, and the samples in one frame."""
    size = max(1, rate * _FRAME_MS // 1000)
    whole = len(audio) // size
    if not whole:
        return np.zeros(0, dtype=np.float32), size
    return np.sqrt(np.mean(audio[:whole * size].reshape(whole, size) ** 2, axis=1)), size


def edges(audio: np.ndarray, rate: int) -> Tuple[int, int]:
    """The samples of silence at the start and at the end of *audio*."""
    levels, size = _levels(audio, rate)
    loud = np.flatnonzero(levels > (levels.max() * _QUIET if len(levels) else 0.0))
    if not len(loud):
        return len(audio), 0
    return int(loud[0]) * size, len(audio) - min(len(audio), (int(loud[-1]) + 1) * size)


def _scaled(target_ms: float, spoken_s: float, kind: str) -> float:
    """*target_ms* for a phrase of *spoken_s* seconds: "Oui," takes a shorter stop than a long clause."""
    low = 0.9 if kind in SENTENCE_ENDS else 0.75
    return target_ms * min(1.15, max(low, 0.6 + 0.22 * spoken_s))


_TOO_LONG = 1.5
"""A voice varies: one comma in ten can last twice what it should. Its silence is cut above this many times the pause."""


_SHORTEST_SILENCE_S = 0.08
"""A shorter silence is a consonant: the lips are closed for up to about this long in a "p"."""


def _places(text: str, pauses: Pauses) -> Tuple[List[Tuple[str, float]], float]:
    """The kind of each mark inside *text* with the letters before it, and all the letters.

    Marks side by side are one: the one that *pauses* gives the longest time."""
    places: List[Tuple[str, float]] = []
    letters, at = 0, 0
    for match, kind in zip(_MARKS.finditer(text), marks_of(text)):
        letters += sum(map(str.isalnum, text[at:match.start()]))
        at = match.end()
        if places and places[-1][1] == letters:
            if getattr(pauses, kind, 0) > getattr(pauses, places[-1][0], 0):
                places[-1] = (kind, letters)
        elif letters:
            places.append((kind, letters))
    total = letters + sum(map(str.isalnum, text[at:]))
    return [place for place in places if place[1] < total], total


def heard(audio: np.ndarray, rate: int, text: str, pauses: Optional[Pauses] = None) -> List[Tuple[str, int, int]]:
    """The spans that :func:`widen` takes, for a voice that gives no duration of its sounds.

    Speech goes on at an even pace, so the letters before a mark say about when it comes. The mark takes a silence that
    the voice left near there, a long one rather than a short one, and the marks keep their order. A mark with no
    silence near it is left out: a stop there could cut a word."""
    marks, letters = _places(text, pauses or Pauses())
    levels, size = _levels(audio, rate)
    if not marks or not len(levels) or not levels.max():
        return []
    quiet = np.concatenate([[0], (levels <= levels.max() * _QUIET).astype(np.int8), [0]])
    turns = np.flatnonzero(np.diff(quiet))
    runs = [(int(a), int(b)) for a, b in zip(turns[::2], turns[1::2])]
    spoken = len(levels) - sum(b - a for a, b in runs)
    silences, before, last = [], 0, 0  # (start, end, speech before it), in frames
    for a, b in runs:
        before, last = before + a - last, b
        if a and b < len(levels) and (b - a) * size >= _SHORTEST_SILENCE_S * rate:
            silences.append((a, b, before))
    if len(marks) * len(silences) > _MOST_PAIRS:
        return []
    reach = max(0.35 * rate / size, 0.12 * spoken)
    # best[i][j]: the most that the marks from i on can get from the silences from j on.
    best = np.zeros((len(marks) + 1, len(silences) + 1))
    gain = np.zeros((len(marks), len(silences)))
    for i in range(len(marks) - 1, -1, -1):
        for j in range(len(silences) - 1, -1, -1):
            a, b, place = silences[j]
            away = abs(place - spoken * marks[i][1] / letters) / reach
            gain[i, j] = 1 - away + min(1.0, (b - a) * size / rate / 0.3) if away < 1 else 0.0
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
          pauses: Pauses) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Give each mark inside a sentence the silence that *pauses* asks for.

    :param audio: The mono samples of one sentence.
    :param rate: The samples in one second.
    :param spans: ``(kind, start, end)`` of each mark: the samples between the sounds on its two sides.
    :returns: The new audio, and for each span the sample of *audio* where the change starts and the samples added
        there, below zero where that many samples were cut.

    The silence goes in at the quietest point of the span, with a fade of a few milliseconds on each side. A mark
    where the voice did not come near silence stays as it is, because a stop there would cut a sound. Each silence
    serves one mark: the search goes a little past the span, but not past the middle of the sound before the next one.
    A silence far longer than its mark asks for loses its middle."""
    levels, size = _levels(audio, rate)
    changes = [(0, 0)] * len(spans)
    if not len(levels) or not levels.max():
        return audio, changes
    quiet = levels.max() * _QUIET
    given, audio = audio, audio.copy()
    pieces: List[np.ndarray] = []
    done, phrase = 0, edges(audio, rate)[0]
    taken = searched = 0  # the frames up to here have the silence of the mark before, or were its to search
    for number, (kind, start, end) in enumerate(spans):
        middle = (end + spans[number + 1][1]) // 2 // size if number + 1 < len(spans) else len(levels)
        first, last = max(taken, searched, start // size - 4), min(len(levels), middle, end // size + 5)
        searched = middle
        if last <= first:
            continue
        window = levels[first:last]
        low = first + int(np.argmin(window))
        left = right = low
        while left > 0 and levels[left - 1] <= quiet:
            left -= 1
        while right + 1 < len(levels) and levels[right + 1] <= quiet:
            right += 1
        silent = (right + 1 - left) * size if levels[low] <= quiet else 0
        if levels[low] > quiet * 4 or right + 1 >= len(levels) or left < taken:  # the last: next to a silence taken
            continue
        target = _scaled(getattr(pauses, kind, 0), max(0, left * size - phrase) / rate, kind) * rate / 1000
        phrase = (right + 1) * size
        taken = right + 1
        missing = int(target - silent)
        excess = int(silent - target * _TOO_LONG) if target > 0 else 0
        if max(missing, excess) < rate // 100:
            continue
        stops = starts = (left + right + 1) // 2 * size
        if excess >= rate // 100:
            stops = max(left * size, stops - excess // 2)
            starts = min((right + 1) * size, stops + excess)
        fade_out, fade_in = min(size * 2, stops - done), min(size * 2, len(audio) - starts)
        if starts > stops:  # what is left of the silence can be shorter than a fade
            fade_out, fade_in = min(fade_out, stops - left * size), min(fade_in, (right + 1) * size - starts)
        audio[stops - fade_out:stops] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
        audio[starts:starts + fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        pieces += [audio[done:stops], np.zeros(max(0, missing), dtype=np.float32)]
        done, changes[number] = starts, (stops, missing if missing > 0 else stops - starts)
    if not pieces:
        return given, changes
    return np.concatenate([*pieces, audio[done:]]).astype(np.float32), changes


def between(audio: np.ndarray, rate: int, kind: str, pauses: Pauses) -> int:
    """The samples of silence that *pauses* asks for after a sentence, with the mark *kind* at its end."""
    start, end = edges(audio, rate)
    return int(_scaled(getattr(pauses, kind, 0), max(0, len(audio) - start - end) / rate, "stop") * rate / 1000)
