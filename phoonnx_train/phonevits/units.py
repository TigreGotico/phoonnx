"""The input units of PhoneVITS: special ids, IPA segments and their phonematcher feature vectors.

A phone is one IPA segment, read as the vector of its phonematcher features. A
sequence is a list of units: ``(id, segment)`` where the segment is None unless
the id is the phone id.
"""
import functools
import logging
import unicodedata
from collections import Counter, defaultdict
from typing import Container, Dict, Iterable, List, Optional, Sequence, Tuple

import phonematcher

_LOGGER = logging.getLogger("phonevits.units")

PAD, BOS, EOS, WORD, PHONE = 0, 1, 2, 3, 4
STRESS = {"ˈ": 5, "ˌ": 6}
PUNCTUATION = {",": 7, ".": 8, "!": 9, "?": 10, ":": 11, ";": 12}
FIRST_GRAPHEME_ID = 13
#: The special ids by symbol, as the config records them.
SPECIAL_IDS: Dict[str, int] = {"_": PAD, "^": BOS, "$": EOS, " ": WORD, "<phone>": PHONE, **STRESS, **PUNCTUATION}

Unit = Tuple[int, Optional[str]]


def feature_names() -> List[str]:
    """The ordered feature names of the installed phonematcher."""
    return list(phonematcher.FEATURES)


def phonematcher_version() -> str:
    return phonematcher.version.VERSION_STR


@functools.lru_cache(maxsize=None)
def readable_segment(segment: str) -> Optional[str]:
    """*segment*, or the longest prefix of it that phonematcher reads, or None.

    Marks are removed from the end until phonematcher reads the rest. Each
    segment logs its warning once.
    """
    for end in range(len(segment), 0, -1):
        try:
            phonematcher.vectorize_phones(segment[:end])
        except ValueError:
            continue
        if end < len(segment):
            _LOGGER.warning("phonematcher cannot read %r: using %r", segment, segment[:end])
        return segment[:end]
    _LOGGER.warning("phonematcher cannot read %r: dropped", segment)
    return None


def _special_or_segment(item: str, dropped: Optional[Counter] = None) -> Optional[Unit]:
    if item == " ":
        return WORD, None
    if item in STRESS:
        return STRESS[item], None
    if item in PUNCTUATION:
        return PUNCTUATION[item], None
    if (segment := readable_segment(item)) is not None:
        return PHONE, segment
    if dropped is not None:
        dropped[item] += 1
    return None


def segment_units(ipa: str, dropped: Optional[Counter] = None) -> List[Unit]:
    """The units of an IPA string, cut by ``phonematcher.segments`` with the stress marks kept.

    ``.`` is a syllable boundary and ``segments`` drops it. A segment that
    phonematcher cannot read at all is counted in *dropped*.
    """
    units = (_special_or_segment(item, dropped) for item in phonematcher.segments(unicodedata.normalize("NFC", ipa),
                                                                          keep_stress=True))
    return [unit for unit in units if unit is not None]


def _is_mark(item: str) -> bool:
    """True for an item made only of combining marks and modifier letters, stress marks excepted."""
    return item not in STRESS and all(unicodedata.combining(c) or unicodedata.category(c) in ("Lm", "Sk")
                                      for c in item)


TIE_BARS = "\u035c\u0361"


def group_items(items: Sequence[str]) -> List[str]:
    """The NFC *items* with each mark item joined to the phone item before it.

    A dataset may give one symbol per item, with a combining mark or a modifier
    letter as an item of its own, and a tie bar is followed by the item of its
    second half. Such an item joins the previous item when phonematcher reads
    both as one segment: never across the word blank, a stress mark or punctuation.
    """
    grouped: List[str] = []
    attachable = False
    for raw in items:
        item = unicodedata.normalize("NFC", raw)
        joinable = (attachable and (_is_mark(item) or grouped[-1][-1] in TIE_BARS)
                    and item != " " and item not in STRESS and item not in PUNCTUATION)
        if (joinable
                and len(phonematcher.segments(grouped[-1] + item)) == len(phonematcher.segments(grouped[-1]))):
            grouped[-1] += item
            continue
        grouped.append(item)
        attachable = item != " " and item not in STRESS and item not in PUNCTUATION
    return grouped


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


def phone_units(items: Sequence[str], joined: bool = False, dropped: Optional[Counter] = None) -> List[Unit]:
    """The units of the phone items of a dataset row.

    An item that is exactly ``" "`` is the word blank and one of ``, . ! ? : ;``
    is punctuation. Any other item is NFC-normalised and cut into segments, after
    its marks are joined to their base (:func:`group_items`). With *joined*, the
    items between two such separators are one IPA string: a phonemizer that gives
    one code point per item has its marks as items of their own. A segment that
    phonematcher cannot read is counted in *dropped*.
    """
    units: List[Unit] = []
    run: List[str] = []

    def flush() -> None:
        if run:
            units.extend(segment_units("".join(run), dropped))
            run.clear()

    for item in group_items(items):
        if item == " " or item in PUNCTUATION:
            flush()
            units.append((WORD, None) if item == " " else (PUNCTUATION[item], None))
        elif joined:
            run.append(item)
        else:
            units.extend(segment_units(item, dropped))
    flush()
    return units


def _number(value) -> float:
    if isinstance(value, bool):
        return 1.0 if value else -1.0
    return 0.0 if value is None else float(value)


def segment_vector(segment: str, names: Sequence[str]) -> List[float]:
    """The values of the features *names* of *segment*: True 1, False -1, None 0, a number as it is."""
    vector = phonematcher.vectorize_phones(segment)
    index = {name: i for i, name in enumerate(phonematcher.FEATURES)}
    return [_number(vector[index[name]]) for name in names]


def equal_vector_pairs(segments: Iterable[str], names: Sequence[str]) -> List[List[str]]:
    """The groups of segments that have one vector."""
    groups = defaultdict(list)
    for segment in segments:
        groups[tuple(segment_vector(segment, names))].append(segment)
    return [group for group in groups.values() if len(group) > 1]
