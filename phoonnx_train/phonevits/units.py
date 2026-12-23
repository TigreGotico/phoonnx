"""The PhoneVITS units that only training needs: teacher tokens and the equal-vector report.

The units themselves are in :mod:`phoonnx.phone_units`, which synthesis reads too.
"""
import unicodedata
from collections import Counter, defaultdict
from typing import Container, Iterable, List, Optional, Sequence

from phoonnx.phone_units import PUNCTUATION, group_items, segment_vector


def teacher_tokens(items: Sequence[str], known: Container[str], missing: Optional[Counter] = None,
                   fold_compounds: bool = True) -> List[str]:
    """The tokens of *items* for a teacher whose symbols are *known*.

    With *fold_compounds*, an item that the teacher knows is one token. Without
    it, only a single code point is: the teacher read every other item as its
    NFD code points. An item that is not one token is one token for each code
    point of its NFD form. A phone code point that the teacher lacks is counted
    in *missing*. The teacher never saw the word blank and the punctuation it
    lacks: they go uncounted.
    """
    tokens: List[str] = []
    for item in group_items(items):
        if item == " " or item in PUNCTUATION or (item in known and (fold_compounds or len(item) == 1)):
            tokens.append(item)
            continue
        parts = list(unicodedata.normalize("NFD", item))
        if missing is not None:
            missing.update(c for c in parts if c not in known)
        tokens.extend(parts)
    return tokens


def equal_vector_pairs(segments: Iterable[str], names: Sequence[str]) -> List[List[str]]:
    """The groups of segments that have one vector."""
    groups = defaultdict(list)
    for segment in segments:
        groups[tuple(segment_vector(segment, names))].append(segment)
    return [group for group in groups.values() if len(group) > 1]
