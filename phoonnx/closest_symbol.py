"""A phone that an IPA voice cannot say reads as the closest phone that the voice can say."""
from typing import Dict, List, Optional, Set

from phoonnx.util import LOG


def reads_ipa_phones(alphabet: str, phoneme_type: str) -> bool:
    """Whether the tokens of a voice are IPA phones: graphemes and misaki codes are not."""
    return (alphabet == "ipa" and phoneme_type not in ("graphemes", "unicode", "leokani")
            and not phoneme_type.startswith("misaki"))


def _id_list(ids) -> List[int]:
    return ids if isinstance(ids, list) else [ids]


def _is_phone(symbol: str) -> bool:
    """False for a mark, a modifier letter, a tone letter, punctuation and a diphthong."""
    from phonematcher import vectorize_phones
    try:
        vectorize_phones(symbol)
    except ValueError:
        return False
    return True


class ClosestSymbols:
    """The ids that stand in for the phones a voice cannot say, chosen once for each symbol.

    A voice cannot say a phone that its vocabulary lacks. When the vocabulary has training
    counts, it also cannot say a phone of :attr:`untrained`.
    """

    def __init__(self, vocabulary):
        self.vocabulary = vocabulary
        self.untrained: Set[str] = set()
        counts, char2idx = vocabulary.counts, vocabulary.char2idx
        if counts:
            # by id, not by key: a precomposed symbol that reads as its parts has no count of its own
            trained = {i for s in counts if s in char2idx for i in _id_list(char2idx[s])}
            self.untrained = {s for s, ids in char2idx.items()
                              if s not in counts and not trained.issuperset(_id_list(ids))}
        self._chosen: Dict[str, Optional[List[int]]] = {}
        self._phones: Optional[Dict[str, List[int]]] = None

    def ids(self, symbol: str) -> Optional[List[int]]:
        """The ids in place of *symbol*, or None when it is not a phone."""
        if symbol not in self._chosen:
            self._chosen[symbol] = self._choose(symbol)
        return self._chosen[symbol]

    def _choose(self, symbol: str) -> Optional[List[int]]:
        voc = self.vocabulary
        special = {voc.pad, voc.bos, voc.eos, voc.blank, voc.blank_word}
        if symbol in special or not _is_phone(symbol):
            return None
        if self._phones is None:
            self._phones = {s: _id_list(i) for s, i in voc.char2idx.items()
                            if s not in special and s not in self.untrained and i != [] and _is_phone(s)}
        if not self._phones:
            return None
        from phonematcher import feature_distance
        # a tie goes to the smaller id
        distance, _, closest = min((feature_distance(symbol, s), ids, s) for s, ids in self._phones.items())
        lack = "has no training count" if symbol in self.untrained else "not found in vocabulary"
        LOG.warning(f"Out-of-vocabulary phoneme {symbol!r} "
                    f"(codepoints: {[hex(ord(c)) for c in symbol]}) "
                    f"{lack}, reading it as {closest!r} (feature distance {distance:.3f})")
        return self._phones[closest]
