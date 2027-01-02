"""Cut a text into one piece for each model call."""

import re
from itertools import groupby
from typing import Callable, Iterable, List, Tuple

from quebra_frases import span_indexed_sentence_tokenize

#: A word when ``|...|`` spans are phonemes: a run of spans and other characters with no
#: white space between them, where a span can hold white space. NeMo's IPA
#: sub-tokenizers read such a span unchanged.
SPAN_WORD = re.compile(r"(?:\|[^|]*\||[^\s|]+|\|)+")
#: What a cut inside such a word keeps whole: a span, else one character.
SPAN_CHARACTER = re.compile(r"\|[^|]*\||.", re.DOTALL)


def chunk_text(text: str, max_len: int, *, length: Callable[[str], int] = len,
               spans: bool = False, pack: bool = True, paragraphs: bool = True) -> List[str]:
    """``text`` in pieces of at most ``max_len``, as ``length`` measures a text.

    1. A blank line ends a piece.
    2. Whole sentences are packed into a piece while it fits. The gap between two
       sentences of a piece is the one of the text.
    3. A sentence longer than ``max_len`` is cut between words, and its pieces hold
       no other sentence.
    4. A word longer than ``max_len`` is cut between characters.
    5. With ``spans``, rules 2 to 4 never cut a ``|...|`` phoneme span. A span longer
       than ``max_len`` is a piece of its own.
    6. A blank text gives no piece.
    7. Without ``pack``, rule 2 is off: each sentence starts its own piece.
    8. Without ``paragraphs``, rule 1 is off: a blank line is a line break like any other.
    """
    return [piece
            for paragraph in (re.split(r"\n\s*\n", text) if paragraphs else [text])
            if paragraph.strip()
            for piece in _cut_paragraph(paragraph.strip(), max_len, length, spans, pack)]


def _cut_paragraph(paragraph: str, max_len: int, length: Callable[[str], int],
                   spans: bool, pack: bool) -> List[str]:
    pieces: List[str] = []
    first = last = None  # the bounds of the sentences packed so far
    for start, end in _sentences(paragraph, spans):
        if first is not None and (not pack or length(paragraph[first:end].strip()) > max_len):
            pieces.append(paragraph[first:last].strip())
            first = None
        sentence = paragraph[start:end].strip()
        if length(sentence) > max_len:
            if first is not None:  # ``length`` need not grow with the text
                pieces.append(paragraph[first:last].strip())
                first = None
            pieces += _cut_sentence(sentence, max_len, length, spans)
            continue
        if first is None:
            first = start
        last = end
    if first is not None:
        pieces.append(paragraph[first:last].strip())
    return pieces


def _sentences(paragraph: str, spans: bool) -> List[Tuple[int, int]]:
    """The bounds of each sentence. With ``spans``, a sentence that ends inside a span
    joins the next one; a ``|`` that no later ``|`` closes is a plain character."""
    found = [(start, end) for start, end, sentence in span_indexed_sentence_tokenize(paragraph)
             if sentence.strip()] or [(0, len(paragraph))]
    if not spans:
        return found
    joined: List[Tuple[int, int]] = []
    last_pipe = paragraph.rfind("|")
    for start, end in found:
        if joined and paragraph[slice(*joined[-1])].count("|") % 2 and start <= last_pipe:
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    return joined


def _cut_sentence(sentence: str, max_len: int, length: Callable[[str], int],
                  spans: bool) -> List[str]:
    words = SPAN_WORD.findall(sentence) if spans else sentence.split()
    pieces: List[str] = []
    for too_long, run in groupby(words, lambda word: length(word) > max_len):
        if not too_long:
            pieces += _pack(run, " ", max_len, length)
            continue
        for word in run:
            characters = SPAN_CHARACTER.findall(word) if spans else word
            pieces += _pack(characters, "", max_len, length)
    return pieces


def _pack(units: Iterable[str], joint: str, max_len: int,
          length: Callable[[str], int]) -> List[str]:
    """``units`` joined with ``joint`` into pieces of at most ``max_len``. A unit that is
    longer on its own is a piece."""
    pieces: List[str] = []
    current = ""
    for unit in units:
        longer = f"{current}{joint}{unit}" if current else unit
        if current and length(longer) > max_len:
            pieces.append(current)
            current = unit
        else:
            current = longer
    return pieces + [current] if current else pieces
