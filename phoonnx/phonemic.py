"""Input that is already phonemes, and the inline ``[[...]]`` blocks of plain text."""
import re
from typing import Mapping, Optional

from scriptconv.graph import DEFAULT_GRAPH
from scriptconv.phonemizers.base import BasePhonemizer, PhonemizedChunks

from phoonnx.config import Alphabet, PhonemeType
from phoonnx.engines.base import INLINE_BLOCK
from phoonnx.util import LOG

# Spellings of the r-coloured vowels for a voice whose map lacks the first one,
# best first. ɹ comes before r because English phonemizers write ɹ.
_RHOTIC_FALLBACKS = {
    "ɝ": ("ɜɹ", "ɚ", "əɹ"),
    "ɚ": ("əɹ",),
}
# espeak-ng writes the stressed r-coloured vowel of en-us and en-gb as ɜː, never ɜɹ.
_ESPEAK_NURSE = "ɜː"


def respell_rhotics(ipa: str, phoneme_map: Mapping[str, int],
                    phoneme_type: Optional[PhonemeType] = None) -> str:
    """Replace each r-coloured vowel that ``phoneme_map`` cannot encode with the
    first fallback it can. For an espeak voice, ɝ becomes ɜː first. A vowel with no
    such fallback stays in place, so the tokenizer warns about it."""
    def held(spelling: str) -> bool:
        return all(c in phoneme_map for c in spelling)

    for vowel, fallbacks in _RHOTIC_FALLBACKS.items():
        if vowel == "ɝ" and phoneme_type == PhonemeType.ESPEAK:
            fallbacks = (_ESPEAK_NURSE, *fallbacks)
        if not held(vowel):
            ipa = ipa.replace(vowel, next(filter(held, fallbacks), vowel))
    return ipa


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
