"""``phoneme_counts`` of config.json: how often each symbol occurs in the rows of dataset.jsonl."""
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from phoonnx.tokenizer import Vocabulary

_LOGGER = logging.getLogger("preprocess")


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


def counts_of_config(path: Path) -> Optional[Dict[str, int]]:
    """The ``phoneme_counts`` of the config.json at *path*, or None when it has none."""
    return json.loads(Path(path).read_text(encoding="utf-8")).get("phoneme_counts") or None


def add_counts(counts: Mapping[str, int], earlier: Mapping[str, int],
               phoneme_id_map: Mapping[str, Any]) -> Dict[str, int]:
    """*counts* plus the *earlier* counts of a voice with the same map, symbol by symbol."""
    unknown = sorted(set(earlier) - set(phoneme_id_map))
    if unknown:
        raise ValueError(f"phoneme_counts: the earlier counts have symbols that the phoneme_id_map "
                         f"does not hold: {unknown}")
    return dict(sorted((Counter(counts) + Counter(earlier)).items()))


def fine_tune_record(prev_config: Optional[Path], prior_config: Mapping[str, Any],
                     phoneme_id_map: Mapping[str, Any]) -> Dict[str, Any]:
    """``prev_phoneme_counts`` of a fine-tuned dataset, and nothing for another one.

    The value is None when the earlier voice has no counts. A resume takes it from
    *prior_config*, so that it needs no ``--prev-config`` and reads no count twice.
    """
    if not prev_config and "prev_phoneme_counts" not in prior_config:
        return {}
    earlier = prior_config.get("prev_phoneme_counts")
    if earlier is None and prev_config:
        earlier = counts_of_config(prev_config)
    add_counts({}, earlier or {}, phoneme_id_map)  # stop before a row is written
    return {"prev_phoneme_counts": earlier}


def record_counts(config: Dict[str, Any], id_counts: Mapping[int, int], prior_config: Mapping[str, Any]) -> None:
    """Set ``phoneme_counts`` of *config*: its rows, plus the earlier voice of a fine-tune.

    *prior_config* is the config.json of a resumed run, or empty.
    """
    if prior_config and "phoneme_counts" not in prior_config and "prev_phoneme_counts" not in config:
        # an unknown count is not a zero: the dataset may be a fine-tune with no record
        _LOGGER.warning("No phoneme_counts: the resumed config.json has none, so the dataset may be a fine-tune "
                        "and what its voice learned is unknown. For a fine-tune, resume with --prev-config. For "
                        "another dataset, add the key with scripts/backfill_phoneme_counts.py.")
        return
    counts = phoneme_counts(id_counts, config)
    if "prev_phoneme_counts" in config:
        earlier = config["prev_phoneme_counts"]
        if earlier is None:
            _LOGGER.warning("No phoneme_counts: the earlier voice has none, so what it learned is unknown. "
                            "Add the key to its config.json with scripts/backfill_phoneme_counts.py and its "
                            "dataset.jsonl, then to this one with --prev-config.")
            return
        counts = add_counts(counts, earlier, config["phoneme_id_map"])
    config["phoneme_counts"] = counts
