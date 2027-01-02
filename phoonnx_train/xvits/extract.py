"""Ported from x-vits by Flavio De Melo (MIT, https://github.com/femelo/x-vits, commit ae1afdf).

Stage 1: per-token prosody targets (duration, pitch, energy) for a dataset.

Uses the pretrained VITS model itself as the aligner (posterior encoder + flow +
monotonic alignment search), so durations are on the checkpoint's own token grid
(one duration for each id of ``phoneme_ids``).  Pitch comes from
``librosa.pyin`` on the same frame grid as the spectrogram.

    NUMBA_CPU_NAME=generic python -m phoonnx_train.xvits.extract \
        --dataset-dir data/ljspeech \
        --checkpoint ljspeech.ckpt --max-workers 6

Writes ``<dataset-dir>/prosody.pt``: {"utts": {stem: {...}}, "stats": {...}}.
Per utterance: dur [n_tok] int16 (frames), lf0 [n_tok] float32 (mean log-Hz over
voiced frames, NaN if none), vfrac [n_tok], energy [n_tok] (mean log spectral
norm), tilt [n_tok] (vocal effort: log 2-5 kHz / 50 Hz-1 kHz power), f0
[n_frames] float16 (Hz, 0 = unvoiced).
"""

import json
import logging
import multiprocessing
import os
import threading
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("NUMBA_CPU_NAME", "generic")  # pyin can segfault without it

import click
import numpy as np
import torch

from ..vits.mel_processing import spectrogram_torch
from ..vits.models import maximum_path_attn
from .synthesize import load_model

_LOGGER = logging.getLogger("prosody.extract")
HOP, WIN = 256, 1024
FMIN, FMAX = 70.0, 500.0
_STATE = {}


def frame_f0(audio: np.ndarray, sr: int, n_frames: int) -> np.ndarray:
    """F0 in Hz per spectrogram frame (0 = unvoiced).

    The spectrogram (center=False, reflect pad (WIN-HOP)/2) has frame i centred at
    sample i*HOP + HOP/2; pyin(center=True) centres frame i at i*HOP, so shift.
    """
    import librosa

    f0, voiced, _ = librosa.pyin(
        audio[HOP // 2 :],
        fmin=_STATE.get("fmin", FMIN),
        fmax=_STATE.get("fmax", FMAX),
        sr=sr,
        frame_length=WIN,
        hop_length=HOP,
    )
    f0 = np.where(voiced & ~np.isnan(f0), f0, 0.0).astype(np.float32)
    if len(f0) < n_frames:
        f0 = np.pad(f0, (0, n_frames - len(f0)))
    return f0[:n_frames]


@torch.no_grad()
def align(model, phoneme_ids, spec):
    """Token durations (frames) from MAS under the pretrained flow prior."""
    x = torch.LongTensor(phoneme_ids).unsqueeze(0)
    x_len = torch.LongTensor([x.size(1)])
    y = spec.unsqueeze(0)
    y_len = torch.LongTensor([y.size(2)])
    _, m_p, logs_p, x_mask = model.enc_p(x, x_len)
    z, _, _, y_mask = model.enc_q(y, y_len, g=None)
    z_p = model.flow(z, y_mask, g=None)
    attn = maximum_path_attn(z_p, m_p, logs_p, x_mask, y_mask)  # [1, 1, t_y, t_x]
    return attn[0, 0].sum(0).long().numpy()


TILT_LOW, TILT_HIGH = (50.0, 1000.0), (2000.0, 5000.0)  # Hz


def band_powers(spec, sr):
    """Linear magnitude spectrogram [n_bins, frames] -> (low, high) band power per frame."""
    p = spec.double().pow(2).numpy()
    f = np.linspace(0, sr / 2, p.shape[0])
    lo = p[(f >= TILT_LOW[0]) & (f < TILT_LOW[1])].sum(0)
    hi = p[(f >= TILT_HIGH[0]) & (f < TILT_HIGH[1])].sum(0)
    return lo, hi


def token_features(dur, f0, spec, sr=22050):
    """Aggregate frame-level f0 / energy / spectral tilt to tokens.

    tilt: log of the token's 2-5 kHz power over its 50 Hz-1 kHz power (power
    summed over the token's frames, so quiet frames weigh little).  It rises
    with vocal effort (shouting, pressed voice) independently of the overall
    level, which per-file loudness normalisation removes."""
    energy_f = torch.log(spec.norm(dim=0).clamp_min(1e-5)).numpy()
    lo_f, hi_f = band_powers(spec, sr)
    n = len(dur)
    lf0 = np.full(n, np.nan, np.float32)
    vfrac = np.zeros(n, np.float32)
    energy = np.zeros(n, np.float32)
    tilt = np.zeros(n, np.float32)
    ends = np.cumsum(dur)
    for i, (s, e) in enumerate(zip(ends - dur, ends)):
        if e <= s:  # token without frames: the nearest frame
            j = min(s, len(energy_f) - 1)
            energy[i] = energy_f[j]
            tilt[i] = np.log((hi_f[j] + 1e-9) / (lo_f[j] + 1e-9))
            continue
        seg = f0[s:e]
        v = seg > 0
        vfrac[i] = v.mean()
        if v.any():
            lf0[i] = np.log(seg[v]).mean()
        energy[i] = energy_f[s:e].mean()
        tilt[i] = np.log((hi_f[s:e].sum() + 1e-9) / (lo_f[s:e].sum() + 1e-9))
    return lf0, vfrac, energy, tilt


def extract(model, phoneme_ids, audio: torch.Tensor, sr: int, spec=None):
    """audio: [T] float in [-1, 1].  Returns the per-utterance feature dict."""
    if spec is None:
        spec = spectrogram_torch(
            y=audio.unsqueeze(0), n_fft=WIN, sampling_rate=sr, hop_size=HOP, win_size=WIN, center=False
        ).squeeze(0)
    dur = align(model, phoneme_ids, spec)
    assert dur.sum() == spec.size(1) and len(dur) == len(phoneme_ids), (dur.sum(), spec.size(1), len(dur))
    f0 = frame_f0(audio.numpy(), sr, spec.size(1))
    lf0, vfrac, energy, tilt = token_features(dur, f0, spec, sr)
    return {
        "dur": dur.astype(np.int16),
        "lf0": lf0,
        "vfrac": vfrac,
        "energy": energy,
        "tilt": tilt,
        "f0": f0.astype(np.float16),
    }


def speaker_f0_range(rows, sr, n=160, seed=0):
    """Narrow the pitch search to the speaker (cuts octave errors): one pass with
    the wide range on a sample, then [median / 2.2, upper], where upper is
    median * 1.9 raised to cover high styles (shouting, excitement): 1.15 x the
    95th percentile over utterances of each utterance's 95th-percentile pitch,
    capped at FMAX. A fixed median * 1.9 clipped shouted speech (Thorsten angry
    sits at ~1.5x the median, with peaks above 1.9x)."""
    rng = np.random.default_rng(seed)
    med, high = [], []
    for i in rng.choice(len(rows), size=min(n, len(rows)), replace=False):
        audio = torch.load(rows[i]["audio_norm_path"], weights_only=True).squeeze(0).numpy()
        f0 = frame_f0(audio, sr, len(audio) // HOP)
        if (f0 > 0).any():
            med.append(np.median(f0[f0 > 0]))
            high.append(np.percentile(f0[f0 > 0], 95))
    m = float(np.median(med))
    upper = max(m * 1.9, min(FMAX, 1.15 * float(np.percentile(high, 95))))
    return m / 2.2, upper


def _end_with_parent():
    multiprocessing.parent_process().join()
    os._exit(1)


def _init(checkpoint, sr, f0_range=None):
    # a worker of ProcessPoolExecutor waits for work without end when its parent is killed
    threading.Thread(target=_end_with_parent, daemon=True).start()
    torch.set_num_threads(1)
    if f0_range:
        _STATE["fmin"], _STATE["fmax"] = f0_range
    _STATE["model"] = load_model(checkpoint).model_g
    _STATE["sr"] = sr


def _work(row):
    try:
        audio = torch.load(row["audio_norm_path"], weights_only=True).squeeze(0)
        spec = torch.load(row["audio_spec_path"], weights_only=True)
        feats = extract(_STATE["model"], row["phoneme_ids"], audio, _STATE["sr"], spec=spec)
        return Path(row["audio_path"]).stem, feats
    except Exception:
        _LOGGER.exception("failed: %s", row.get("audio_path"))
        return Path(row["audio_path"]).stem, None


@click.command()
@click.option("--dataset-dir", type=click.Path(path_type=Path), required=True)
@click.option("--checkpoint", type=click.Path(path_type=Path), required=True)
@click.option("--max-workers", type=int, default=6)
@click.option("--limit", type=int)
@click.option("--out", type=click.Path(path_type=Path), help="default: <dataset-dir>/prosody.pt")
def main(**options):
    """Write the per-token prosody targets of a preprocessed dataset."""
    a = SimpleNamespace(**options)
    logging.basicConfig(level=logging.INFO)

    sr = json.loads((a.dataset_dir / "config.json").read_text())["audio"]["sample_rate"]
    rows = [json.loads(l) for l in open(a.dataset_dir / "dataset.jsonl", encoding="utf-8")]
    if a.limit:
        rows = rows[: a.limit]
    # the utterance name is the key of every later stage
    stems = Counter(Path(r["audio_path"]).stem for r in rows)
    if repeated := [stem for stem, n in stems.items() if n > 1]:
        raise click.ClickException(f"{len(repeated)} audio file names are in more than one row, "
                                   f"the first is {repeated[0]!r}: each row needs its own name")
    f0_range = speaker_f0_range(rows, sr)
    _LOGGER.info("speaker pitch search range: %.0f-%.0f Hz", *f0_range)
    utts, bad = {}, 0
    with ProcessPoolExecutor(a.max_workers, initializer=_init, initargs=(a.checkpoint, sr, f0_range)) as pool:
        try:
            for i, (stem, feats) in enumerate(pool.map(_work, rows, chunksize=8), 1):
                if feats is None:
                    bad += 1
                else:
                    utts[stem] = feats
                if i % 1000 == 0:
                    _LOGGER.info("%d / %d", i, len(rows))
        except BrokenProcessPool as e:
            raise click.ClickException(f"a worker of the extract step ended (checkpoint {a.checkpoint}): {e}") from e

    lf0 = np.concatenate([u["lf0"][~np.isnan(u["lf0"])] for u in utts.values()])
    en = np.concatenate([u["energy"] for u in utts.values()])
    # effort statistics over voiced tokens only (consonants and silence would set the scale)
    ti = np.concatenate([u["tilt"][u["vfrac"] > 0.5] for u in utts.values()])
    stats = {
        "lf0_mean": float(lf0.mean()),
        "lf0_std": float(lf0.std()),
        "energy_mean": float(en.mean()),
        "energy_std": float(en.std()),
        "tilt_mean": float(ti.mean()),
        "tilt_std": float(ti.std()),
        "tilt_voiced": True,  # features use voiced_effort()
        "f0_range": list(f0_range),
        "sample_rate": sr,
        "hop": HOP,
        "n_utts": len(utts),
    }
    out = a.out or a.dataset_dir / "prosody.pt"
    torch.save({"utts": utts, "stats": stats}, out)
    _LOGGER.info("wrote %s: %d utterances (%d failed); stats %s", out, len(utts), bad, stats)


if __name__ == "__main__":
    main()
