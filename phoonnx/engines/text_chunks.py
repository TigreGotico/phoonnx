"""The rules that cut a text into one piece per model call."""

import re
import unicodedata
from typing import Callable, List

from quebra_frases import sentence_tokenize, span_indexed_sentence_tokenize

from phoonnx.engines.base import pack_sentences

#: The units of a text for a whitespace cut when ``|...|`` spans are phonemes: a run of
#: spans and other characters with no white space between them, where a span can hold
#: white space. NeMo's IPA sub-tokenizers read such a span unchanged.
SPAN_WORD = re.compile(r"(?:\|[^|]*\||[^\s|]+|\|)+")

#: Word-count bounds of upstream's ``chunk_text``.
CHUNK_MIN_WORDS = 10
CHUNK_MAX_WORDS = 30

_SENTENCE_END = re.compile(r"([.!?。！？︕︖]+\s*)")


def paragraph_chunker(default_len: int) -> Callable[..., List[str]]:
    """Whole sentences up to ``max_len`` characters; a blank line always ends a chunk."""

    def chunk(text: str, max_len: int = default_len) -> List[str]:
        chunks: List[str] = []
        for paragraph in (p.strip() for p in re.split(r"\n\s*\n+", text.strip())):
            if not paragraph:
                continue
            chunks.extend(pack_sentences(paragraph, max_len))
        return chunks or ([text.strip()] if text.strip() else [])

    return chunk


def word_split_chunks(text: str, max_chars: int) -> List[str]:
    """Whole sentences up to ``max_chars``; a longer sentence is split on word boundaries."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    current = ""
    previous_end = None
    for start, end, _ in span_indexed_sentence_tokenize(text) or [(0, len(text), text)]:
        sentence = text[start:end].strip()
        if not sentence:
            continue
        # no space between sentences where the text has none (Chinese, Japanese)
        joint = "" if start == previous_end else " "
        previous_end = end
        pieces = [sentence]
        if len(sentence) > max_chars:
            pieces, word_chunk = [], ""
            for word in sentence.split():
                if word_chunk and len(word_chunk) + 1 + len(word) > max_chars:
                    pieces.append(word_chunk)
                    word_chunk = word
                else:
                    word_chunk = f"{word_chunk} {word}".strip()
            if word_chunk:
                pieces.append(word_chunk)
        for index, piece in enumerate(pieces):
            separator = joint if index == 0 else " "
            if current and len(current) + len(separator) + len(piece) > max_chars:
                chunks.append(current)
                current = ""
            if current:
                current += separator
            current += piece
    if current:
        chunks.append(current)
    return chunks


def phoneme_span_chunker(default_len: int) -> Callable[..., List[str]]:
    """One sentence per chunk; a sentence longer than ``max_len`` is cut on whitespace.

    With ``spans``, for an IPA sub-tokenizer, a ``|...|`` phoneme span is never cut: a
    sentence that ends inside a span joins the next one, and the whitespace cut keeps a
    span whole. A span longer than ``max_len`` is a chunk of its own. A ``|`` that no later
    ``|`` closes is a plain character, as in NeMo.
    """

    def chunk(text: str, max_len: int = default_len, spans: bool = False) -> List[str]:
        split = [sentence.strip() for sentence in sentence_tokenize(text) if sentence.strip()]
        # pipes_after[i]: a sentence from i on holds a "|" that can close an open span
        pipes_after = [False] * (len(split) + 1)
        for i in range(len(split) - 1, -1, -1):
            pipes_after[i] = pipes_after[i + 1] or "|" in split[i]
        sentences: List[str] = []
        for i, sentence in enumerate(split):
            if spans and sentences and sentences[-1].count("|") % 2 and pipes_after[i]:
                sentences[-1] += " " + sentence
            else:
                sentences.append(sentence)
        chunks: List[str] = []
        for sentence in sentences:
            if len(sentence) <= max_len:
                chunks.append(sentence)
                continue
            current = ""
            for word in (SPAN_WORD.findall(sentence) if spans else sentence.split()):
                if current and len(current) + len(word) + 1 > max_len:
                    chunks.append(current)
                    current = word
                else:
                    current = f"{current} {word}".strip()
            if current:
                chunks.append(current)
        return chunks or ([text.strip()] if text.strip() else [])

    return chunk


def _is_cjk(text: str) -> bool:
    """True when *text* contains Hiragana, Katakana or Han — upstream's language probe."""
    return any("぀" <= c <= "ゟ" or "゠" <= c <= "ヿ"
               or "一" <= c <= "鿿" for c in text)


def _tokenize_words(text: str) -> List[str]:
    """Split *text* into the units ``word_count_chunks`` counts.

    Upstream sends CJK text through MeCab (``-Owakati``) and everything else through
    ``str.split``. MeCab is a Japanese-only morphological analyser and a heavyweight
    optional dependency, so CJK is split per character here instead. That changes only
    *where* a long passage is cut into chunks, never the tokens inside a chunk, and a
    character is a tighter bound than a MeCab word — so a chunk stays under the model's
    budget either way.
    """
    if not text.strip():
        return []
    if _is_cjk(text):
        return [c for c in text if not c.isspace()]
    return text.split()


def split_into_sentences(text: str) -> List[str]:
    """Split on sentence-final punctuation, keeping the marks attached."""
    parts = _SENTENCE_END.split(text)
    sentences = []
    for i in range(0, len(parts), 2):
        current = parts[i]
        if i + 1 < len(parts):
            current += parts[i + 1]
        if current.strip():
            sentences.append(current.strip())
    return sentences


def word_count_chunks(text: str, min_words: int = CHUNK_MIN_WORDS,
                      max_words: int = CHUNK_MAX_WORDS) -> List[str]:
    """Pack sentences into chunks of ``min_words``..``max_words`` — upstream's default
    ``GenerationType.CHUNKED`` behaviour.

    The LM degrades on long prompts, so upstream synthesizes chunk by chunk and
    concatenates the code streams. An over-long sentence is cut at ``max_words``.
    """
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()
    if not text:
        return []

    def join(tokens: List[str]) -> str:
        return "".join(tokens) if _is_cjk("".join(tokens)) else " ".join(tokens)

    chunks: List[str] = []
    current = ""
    count = 0
    for sentence in split_into_sentences(text) or [text]:
        sentence = sentence.strip()
        if not sentence:
            continue
        tokens = _tokenize_words(sentence)
        n = len(tokens)

        if n > max_words:
            if current:
                chunks.append(current)
                current, count = "", 0
            part: List[str] = []
            for token in tokens:
                part.append(token)
                if len(part) >= max_words:
                    chunks.append(join(part))
                    part = []
            if part:
                chunks.append(join(part))
            continue

        if count + n <= max_words:
            current = f"{current} {sentence}" if current else sentence
            count += n
        elif count >= min_words:
            chunks.append(current)
            current, count = sentence, n
        else:
            space_left = max_words - count
            head, tail = tokens[:space_left], tokens[space_left:]
            if current:
                joined = join(head)
                chunks.append(current + ("" if _is_cjk(joined) else " ") + joined)
            else:
                chunks.append(join(head))
            current = join(tail)
            count = len(tail)
    if current:
        chunks.append(current)
    return chunks
