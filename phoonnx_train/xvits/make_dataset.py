"""Ported from x-vits by Flavio De Melo (MIT, https://github.com/femelo/x-vits, commit ae1afdf).

Build a training dataset dir with per-token prosody features inline.

    python -m phoonnx_train.xvits.make_dataset \
        --dataset-dir data/ljspeech \
        --exclude data/ljspeech-medium/eval_set.jsonl \
        --out-dir data/ljspeech_prosody

Audio/spec cache paths keep pointing at the source dataset (nothing is copied).
The prosody stats are added to config.json under "prosody".
"""

import json
from pathlib import Path
from types import SimpleNamespace

import click
import torch

from ..torch_compat import allowing_numpy_arrays
from .features import feature_matrix, n_channels


@click.command()
@click.option("--dataset-dir", type=click.Path(path_type=Path), required=True)
@click.option("--prosody", type=click.Path(path_type=Path), help="default: <dataset-dir>/prosody.pt")
@click.option("--exclude", type=click.Path(path_type=Path), multiple=True, help="jsonl with 'utt' ids to hold out")
@click.option("--out-dir", type=click.Path(path_type=Path), required=True)
def main(**options):
    """Build a dataset directory with per-token prosody features."""
    a = SimpleNamespace(**options)

    with allowing_numpy_arrays():
        pros = torch.load(a.prosody or a.dataset_dir / "prosody.pt", weights_only=True)
    stats = pros["stats"]
    held = {json.loads(l)["utt"] for f in a.exclude for l in open(f, encoding="utf-8") if l.strip()}

    a.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((a.dataset_dir / "config.json").read_text(encoding="utf-8"))
    cfg["prosody"] = {**stats, "channels": n_channels(stats)}
    (a.out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=4), encoding="utf-8")

    n = skipped = 0
    with open(a.out_dir / "dataset.jsonl", "w", encoding="utf-8") as out:
        for line in open(a.dataset_dir / "dataset.jsonl", encoding="utf-8"):
            row = json.loads(line)
            stem = Path(row["audio_path"]).stem
            utt = pros["utts"].get(stem)
            if stem in held or utt is None or len(utt["dur"]) != len(row["phoneme_ids"]):
                skipped += 1
                continue
            row["prosody"] = [[round(float(v), 3) for v in r] for r in feature_matrix(utt, stats)]
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} utterances to {a.out_dir} ({skipped} held out or skipped, {len(held)} in exclude lists)")


if __name__ == "__main__":
    main()
