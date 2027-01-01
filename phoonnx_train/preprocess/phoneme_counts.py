"""``phoneme_counts`` of config.json: how often each symbol occurs in the rows of dataset.jsonl."""
from typing import Any, Dict, List, Mapping

from phoonnx.tokenizer import Vocabulary


def phoneme_counts(id_counts: Mapping[int, int], config: Dict[str, Any]) -> Dict[str, int]:
    """Symbol to its count, from the count of each phoneme id, as Piper counts them.

    The ids of the pad, blank, BOS and EOS tokens are left out. Symbols that share
    one id each get its count. A ``ValueError`` names the ids that the
    ``phoneme_id_map`` of *config* gives to no symbol.
    """
    vocabulary = Vocabulary.from_phoonnx_config(config)
    symbols: Dict[int, List[str]] = {}
    for symbol, i in vocabulary.char2idx.items():
        # a symbol with several ids, or none, is not the name of one id
        if isinstance(i, int):
            symbols.setdefault(i, []).append(symbol)
    unknown = sorted(set(id_counts) - set(symbols))
    if unknown:
        raise ValueError(f"phoneme_counts: the phoneme_id_map has no symbol for the ids {unknown}")
    special = {vocabulary.char2idx.get(token)
               for token in (vocabulary.pad, vocabulary.blank, vocabulary.bos, vocabulary.eos)}
    counts = {symbol: n for i, n in id_counts.items() if n and i not in special for symbol in symbols[i]}
    return dict(sorted(counts.items()))
