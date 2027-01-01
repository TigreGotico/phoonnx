"""Write ``phoneme_counts`` into a voice ``config.json`` from its ``dataset.jsonl``.

    python scripts/backfill_phoneme_counts.py config.json dataset.jsonl           # write the key
    python scripts/backfill_phoneme_counts.py config.json dataset.jsonl --check   # exit 1 when it differs
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from phoonnx_train.preprocess.phoneme_counts import phoneme_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="the config.json of the voice")
    parser.add_argument("dataset", type=Path, help="the dataset.jsonl that the voice was trained on")
    parser.add_argument("--check", action="store_true", help="write nothing; exit 1 when the key is missing or differs")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if "phoneme_id_map" not in config:
        sys.exit(f"{args.config} has no phoneme_id_map")
    id_counts: Counter = Counter()
    with open(args.dataset, encoding="utf-8") as dataset:
        for line in dataset:
            if line.strip():
                id_counts.update(json.loads(line)["phoneme_ids"])
    try:
        counts = phoneme_counts(id_counts, config)
    except ValueError as error:
        sys.exit(str(error))

    if args.check:
        if config.get("phoneme_counts") != counts:
            state = "differs from" if "phoneme_counts" in config else "is missing for"
            sys.exit(f"{args.config}: phoneme_counts {state} {args.dataset}")
        return
    config["phoneme_counts"] = counts
    temp = args.config.with_name(args.config.name + ".tmp")
    temp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(args.config)
    print(f"{args.config}: phoneme_counts of {len(counts)} symbols, {sum(id_counts.values())} ids read")


if __name__ == "__main__":
    main()
