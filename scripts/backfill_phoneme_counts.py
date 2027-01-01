"""Write ``phoneme_counts`` into a voice ``config.json`` from its ``dataset.jsonl``.

    python scripts/backfill_phoneme_counts.py config.json dataset.jsonl           # write the key
    python scripts/backfill_phoneme_counts.py config.json dataset.jsonl --check   # exit 1 when it differs

A fine-tuned voice also learned the symbols of the earlier voice. A fine-tuned dataset
needs --prev-config, the config.json of that voice with its counts, unless its own
config.json records them in prev_phoneme_counts. Nothing else shows that a dataset is
a fine-tune: without --prev-config it gets the counts of its own rows only.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from phoonnx_train.preprocess.phoneme_counts import add_counts, counts_of_config, phoneme_counts
from phoonnx_train.preprocess.resume import _read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="the config.json of the voice")
    parser.add_argument("dataset", type=Path, help="the dataset.jsonl that the voice was trained on")
    parser.add_argument("--check", action="store_true", help="write nothing; exit 1 when the key is missing or differs")
    parser.add_argument("--prev-config", type=Path, help="the config.json of the voice that this one continued; a fine-tune needs it")
    args = parser.parse_args()
    try:
        backfill(args)
    except (OSError, ValueError) as error:
        sys.exit(str(error))


def backfill(args: argparse.Namespace) -> None:
    """Write, or with ``--check`` compare, the key of ``args.config``."""
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if "phoneme_id_map" not in config:
        sys.exit(f"{args.config} has no phoneme_id_map")
    id_counts: Counter = Counter()
    # a cut last row is left out with a warning, as preprocess --resume reads the file
    for row in _read_jsonl(args.dataset):
        id_counts.update(row["phoneme_ids"])
    # a config of preprocess --prev-config records the earlier counts
    earlier = config.get("prev_phoneme_counts")
    if args.prev_config:
        earlier = counts_of_config(args.prev_config)
        if earlier is None:
            sys.exit(f"{args.prev_config} has no phoneme_counts: backfill it first, from its dataset.jsonl")
    elif earlier is None and "prev_phoneme_counts" in config:
        sys.exit(f"{args.config} continued a voice with no counts: give its config.json as --prev-config")
    counts = phoneme_counts(id_counts, config)
    if earlier is not None:
        counts = add_counts(counts, earlier, config["phoneme_id_map"])

    if args.check:
        if config.get("phoneme_counts") != counts:
            state = "differs from" if "phoneme_counts" in config else "is missing for"
            sys.exit(f"{args.config}: phoneme_counts {state} {args.dataset}")
        return
    config["phoneme_counts"] = counts
    if "prev_phoneme_counts" in config:
        config["prev_phoneme_counts"] = earlier
    temp = args.config.with_name(args.config.name + ".tmp")
    temp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(args.config)
    print(f"{args.config}: phoneme_counts of {len(counts)} symbols, {sum(id_counts.values())} ids read")


if __name__ == "__main__":
    main()
