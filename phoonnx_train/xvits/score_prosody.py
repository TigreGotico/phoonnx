"""Prosody agreement between synthesized audio and the real recording of the same text.

Ported from x-vits by Flavio De Melo (MIT, https://github.com/femelo/x-vits, commit ae1afdf,
``src/piper_train/eval/score_prosody.py``).

Both sides are aligned with the same VITS aligner and pitch-tracked the same way
(``phoonnx_train.xvits.extract``), so this works for any system that produces wavs.
Tokens are grouped into units (phoneme + its trailing pad).

    python -m phoonnx_train.xvits.score_prosody --wav-dir out/baseline \\
        --eval-set dev_set.jsonl --prosody prosody_all.pt --checkpoint voice.ckpt

Reports (mean over utterances): duration correlation and error, pause agreement,
pitch-contour correlation and error in semitones, pitch-range ratio, energy correlation.
"""

import json
from pathlib import Path
from typing import Optional

import click
import numpy as np
import torch

from phoonnx.tokenizer import TTSTokenizer

from ..torch_compat import allowing_numpy_arrays
from ..vits import wavfile
from . import extract as ex
from .synthesize import load_model

PAUSE_SYMBOLS = " ,.;:!?—…\"()"


def units(feats, hop_s):
    """Group tokens pairwise: (BOS,pad), (p1,pad), ..., (EOS)."""
    dur, lf0, vf, en = (feats[k].astype(np.float64) for k in ("dur", "lf0", "vfrac", "energy"))
    n = (len(dur) + 1) // 2
    out = {"dur": np.zeros(n), "lf0": np.full(n, np.nan), "energy": np.zeros(n)}
    for i in range(n):
        sl = slice(2 * i, 2 * i + 2)
        d = dur[sl]
        out["dur"][i] = d.sum() * hop_s
        w = d * vf[sl]
        ok = ~np.isnan(lf0[sl]) & (w > 0)
        if ok.any() and w[ok].sum() >= 0.5 * d.sum():  # mostly voiced
            out["lf0"][i] = (lf0[sl][ok] * w[ok]).sum() / w[ok].sum()
        out["energy"][i] = (en[sl] * np.maximum(d, 1e-3)).sum() / np.maximum(d, 1e-3).sum()
    return out


def semitones(lf0):
    return 12.0 / np.log(2.0) * (lf0 - np.nanmedian(lf0))


def corr(a, b):
    if len(a) < 3 or a.std() < 1e-8 or b.std() < 1e-8:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def compare(ref, syn, ids, pause_ids, hop_s):
    r, s = units(ref, hop_s), units(syn, hop_s)
    unit_ids = np.array(ids[::2])
    inner = np.ones(len(unit_ids), bool)
    inner[[0, -1]] = False  # BOS / EOS absorb leading / trailing silence
    is_pause = np.isin(unit_ids, pause_ids) & inner
    speech = inner & ~is_pause
    m = {}
    m["dur_corr"] = corr(np.log(r["dur"][speech] + 0.005), np.log(s["dur"][speech] + 0.005))
    m["dur_mae_ms"] = float(np.abs(r["dur"][speech] - s["dur"][speech]).mean() * 1000)
    m["rate_ratio"] = float(r["dur"][inner].sum() / s["dur"][inner].sum())  # >1: synth faster
    if is_pause.sum() >= 3:
        m["pause_corr"] = corr(r["dur"][is_pause], s["dur"][is_pause])
    m["pause_ratio"] = float(s["dur"][is_pause].sum() / max(r["dur"][is_pause].sum(), 1e-6))
    rs, ss = semitones(r["lf0"]), semitones(s["lf0"])
    both = speech & ~np.isnan(rs) & ~np.isnan(ss)
    m["f0_corr"] = corr(rs[both], ss[both])
    m["f0_rmse_st"] = float(np.sqrt(((rs[both] - ss[both]) ** 2).mean())) if both.sum() else np.nan
    fr, fs = (f["f0"].astype(np.float64) for f in (ref, syn))
    sd = lambda f: (12 * np.log2(f[f > 0] / np.median(f[f > 0]))).std()
    m["f0_std_ratio"] = float(sd(fs) / sd(fr))  # <1: synth flatter
    m["energy_corr"] = corr(r["energy"][speech], s["energy"][speech])
    return m


@click.command()
@click.option("--wav-dir", type=click.Path(path_type=Path), required=True)
@click.option("--eval-set", type=click.Path(path_type=Path), required=True, help="jsonl with id, utt, phoneme_ids")
@click.option("--prosody", type=click.Path(path_type=Path), required=True, help="reference prosody.pt")
@click.option("--checkpoint", type=click.Path(path_type=Path), required=True, help="aligner checkpoint")
@click.option("--config", type=click.Path(path_type=Path), help="default: <eval-set dir>/config.json")
@click.option("--out", type=click.Path(path_type=Path), help="default: <wav-dir>/prosody.json")
def main(wav_dir: Path, eval_set: Path, prosody: Path, checkpoint: Path, config: Optional[Path],
         out: Optional[Path]):
    """Score the prosody of the wavs of an eval set against the recordings."""
    torch.set_num_threads(4)
    with allowing_numpy_arrays():
        ref = torch.load(prosody, weights_only=True)
    st = ref["stats"]
    ex._STATE["fmin"], ex._STATE["fmax"] = st["f0_range"]
    hop_s = st["hop"] / st["sample_rate"]
    cfg = json.loads((config or eval_set.parent / "config.json").read_text(encoding="utf-8"))
    symbols = TTSTokenizer.from_phoonnx_config(cfg).vocabulary.idx2char
    pause_ids = [i for i, symbol in symbols.items() if symbol in PAUSE_SYMBOLS]
    model = load_model(checkpoint).model_g

    per_file = {}
    for line in open(eval_set, encoding="utf-8"):
        e = json.loads(line)
        wav = wav_dir / f"{e['id']}.wav"
        if not wav.exists() or e.get("utt") not in ref["utts"]:
            continue
        r = ref["utts"][e["utt"]]
        if len(r["dur"]) != len(e["phoneme_ids"]):
            continue
        sr, audio = wavfile.read(wav)  # mono int16, as synthesize writes it
        assert sr == st["sample_rate"], sr
        syn = ex.extract(model, e["phoneme_ids"], torch.from_numpy(audio.astype(np.float32) / 32768), sr)
        per_file[wav.name] = compare(r, syn, e["phoneme_ids"], pause_ids, hop_s)

    keys = sorted({k for m in per_file.values() for k in m})
    summary = {k: float(np.nanmean([m.get(k, np.nan) for m in per_file.values()])) for k in keys}
    summary["n"] = len(per_file)
    out = out or wav_dir / "prosody.json"
    out.write_text(json.dumps({**summary, "per_file": per_file}, indent=1))
    print("  ".join(f"{k} {v:.3f}" for k, v in summary.items()))


if __name__ == "__main__":
    main()
