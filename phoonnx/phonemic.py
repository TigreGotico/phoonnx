"""Input that is already phonemes, and the inline ``[[...]]`` blocks of plain text."""
import re
from typing import Callable, Optional

from scriptconv.graph import DEFAULT_GRAPH
from scriptconv.phonemizers.base import BasePhonemizer, PhonemizedChunks

from phoonnx.config import Alphabet
from phoonnx.engines.base import INLINE_BLOCK
from phoonnx.util import LOG


def phonemic_chunks(text: str, alphabet: Optional[Alphabet]) -> PhonemizedChunks:
    """Split an already-phonemic string into per-sentence symbol lists.

    Space-separated notations (ARPA) tokenize on whitespace; char-based
    alphabets tokenize per character.
    """
    chunks = BasePhonemizer.chunk_text(text)
    if alphabet == Alphabet.ARPA:
        return [chunk.split() for chunk, _, _ in chunks if chunk.strip()]
    return [[c for c in chunk] for chunk, _, _ in chunks if chunk]


_SKIPPED_BLOCKS = re.compile(r"\s*(?:\[\[.*?\]\]\s*)+")


def _gap(match: "re.Match[str]") -> str:
    """What stands where a run of skipped blocks was: nothing when a mark follows the last block
    directly, else the whitespace around or between them with the most line breaks, else one space."""
    spaces = INLINE_BLOCK.split(match[0])[::2]
    following = match.string[match.end():match.end() + 1]
    if not spaces[-1] and not following.isalnum():
        return ""
    widest = max(spaces, key=lambda space: space.count("\n"))
    return widest if "\n" in widest else " "


def outside_blocks(text: str, change: Callable[[str], str]) -> str:
    """*text* with *change* on the plain text around its ``[[...]]`` blocks. A block stays as written."""
    return "".join(f"[[{part}]]" if index % 2 else change(part)
                   for index, part in enumerate(INLINE_BLOCK.split(text)))


def inline_blocks(text: str, alphabet: Optional[Alphabet], takes_symbols: bool, lang_code: str,
                  voice_name: str) -> str:
    """*text* with each ``[[...]]`` block in the voice's *alphabet*, or with the blocks left out.

    A block holds IPA. A voice that takes no symbols has no input for it, so the
    blocks are left out with one warning. Else a block is converted to *alphabet*
    where scriptconv has a path, and kept as written where it has none. ARPA
    symbols have more than one character, and the frontend adds a block one
    character at a time, so an ARPA voice keeps the IPA.
    """
    blocks = INLINE_BLOCK.findall(text)
    if not blocks:
        return text
    if not takes_symbols:
        LOG.warning("Voice %s takes no symbol input: skipping the inline blocks %s", voice_name,
                    ["[[%s]]" % block for block in blocks])
        return _SKIPPED_BLOCKS.sub(_gap, text).strip()
    if alphabet in (None, Alphabet.IPA, Alphabet.ARPA):
        return text

    def convert(block: "re.Match[str]") -> str:
        try:
            symbols = DEFAULT_GRAPH.convert(block[1], Alphabet.IPA.value, alphabet.value,
                                            lang=lang_code)
        except ValueError:
            return block[0]
        return f"[[{symbols}]]"

    return INLINE_BLOCK.sub(convert, text)
