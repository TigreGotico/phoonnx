"""Ported from x-vits by Flavio De Melo (MIT, https://github.com/femelo/x-vits, commit ae1afdf).

Fit the stress-anchored emphasis template (stage 4a/4b) on training recordings.

For every emphasised word, pitch and log duration are measured per token as a
function of the signed token offset from the word's stressed vowel, relative to
the same measurements on non-emphasised words of the same sentences.  A small
parametric shape is fitted to the difference (see ``emphasis.shape_pitch`` /
``emphasis.shape_logdur``): one pooled shape, plus per-style strengths when a
style regex is given and the style has enough words.

Which words count as "emphasised":
  * with ``--marked`` files (``id|...|text with *marks*``): the marked words;
  * otherwise: words whose acoustic prominence (``prominence.word_prominence``)
    is >= ``--z-thr``, which works for any voice without annotation.

    python -m phoonnx_train.xvits.fit_template \\
        --prosody prosody_all.pt --dataset prosody_dataset/dataset.jsonl --config config.json \\
        [--marked metadata_marked.csv] [--style-regex '^ex\\d+_([a-z]+)_'] \\
        --out emphasis_template.json
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import click
import numpy as np
import torch
from scipy.optimize import least_squares

from phoonnx.engines.xvits import parse_marked, tonic_offsets

from ..torch_compat import allowing_numpy_arrays
from .emphasis import shape_energy, shape_logdur, shape_pitch
from .prominence import vowel_duration_means, word_prominence
from .text import VoiceText

K = np.arange(-8, 15)
MIN_COUNT = 15  # tokens that an offset needs to enter a fit
PITCH_NAMES = ["A", "mu", "s_l", "s_r", "R", "k_r", "tau"]
DUR_NAMES = ["C", "B", "mu", "s_l", "s_r"]
# smooth release (tau >= 1.5 tokens); duration rise only a few tokens wide
PITCH_X0, PITCH_LO, PITCH_HI = [2.5, 1, 1.5, 2.5, 1.5, 5, 2], [0, -3, 0.3, 0.3, 0, 0, 1.5], [8, 4, 6, 8, 5, 12, 4]
DUR_X0, DUR_LO, DUR_HI = [0.4, 0.2, -1, 1, 3], [-0.5, -1, -4, 0.3, 0.3], [1.5, 1.5, 4, 2.5, 10]
# energy in log-magnitude units (1.0 ~ 8.7 dB): word-wide C, bump B; smooth (s >= 1 token)
ENERGY_X0, ENERGY_LO, ENERGY_HI = [0.3, 0.3, 0, 2, 3], [-1, -1, -4, 1, 1], [2, 2, 4, 6, 10]


def _fit(y, n, fn, names, x0, lo, hi):
    ok = ~np.isnan(y) & (n >= MIN_COUNT)
    if ok.sum() < len(names):
        return None, float("nan")
    w = np.sqrt(n[ok])
    r = least_squares(lambda q: (fn(K[ok], dict(zip(names, q))) - y[ok]) * w, x0, bounds=(lo, hi))
    p = dict(zip(names, (float(v) for v in r.x)))
    rmse = float(np.sqrt(np.mean((fn(K[ok], p) - y[ok]) ** 2)))
    return {k: round(v, 3) for k, v in p.items()}, rmse


def collect(utts, rows, voice, marked=None, style_of=None, z_thr=1.0):
    """rows: [(utt, row)] -> {group: {emph?: {k: ([pitch], [logdur], [energy], [tilt])}}}  (tilt: diagnostics only)"""
    inv = voice.id_to_symbol
    vmeans = vowel_duration_means(utts, [(u, r["phoneme_ids"]) for u, r in rows], inv)
    data = {}
    for u, r in rows:
        if marked is not None:
            t = marked.get(u)
            if not t or "*" not in t:
                continue
            plain, flags = parse_marked(t)
            ids, tw = voice.read(plain)
            if ids != r["phoneme_ids"]:
                continue
        else:
            ids, tw = voice.read(r["text"])
            if ids != r["phoneme_ids"]:
                continue
            sc = word_prominence(utts[u], ids, tw, inv, vmeans)
            flags = [bool(s >= z_thr) for s in np.nan_to_num(sc, nan=-9)]
            if not any(flags):
                continue
        x = utts[u]
        st = 12 * np.nan_to_num(x["lf0"]) / np.log(2)
        v = x["vfrac"] > 0.5
        d = np.log(x["dur"].astype(float) + 0.5)
        en = np.asarray(x["energy"], float)  # log spectral magnitude per token
        ti = np.asarray(x["tilt"], float) if "tilt" in x else None  # vocal effort
        twa = np.array(tw)
        valid = twa >= 0
        if not (v & valid).any():
            continue
        med, dm = np.median(st[v & valid]), d[valid].mean()
        has = valid & (x["dur"] > 0)  # tokens with frames carry a measured energy
        em = en[has].mean() if has.any() else 0.0
        tm = ti[has].mean() if ti is not None and has.any() else 0.0
        off = tonic_offsets(ids, tw, inv, [True] * (max(tw) + 1))
        groups = ["all"] + ([style_of(u)] if style_of else [])
        for wi, f in enumerate(flags):
            for p in np.nonzero(twa == wi)[0]:
                k = int(off[p]) if not np.isnan(off[p]) else None
                if k is None or k < K[0] or k > K[-1]:
                    continue
                for g in groups:
                    e = data.setdefault(g, {m: {kk: ([], [], [], []) for kk in K} for m in (True, False)})
                    if v[p]:
                        e[bool(f)][k][0].append(st[p] - med)
                    e[bool(f)][k][1].append(d[p] - dm)
                    if has[p]:
                        e[bool(f)][k][2].append(en[p] - em)
                        if ti is not None:
                            e[bool(f)][k][3].append(ti[p] - tm)
    return data


def profiles(e):
    """Emphasised minus non-emphasised mean per offset: pitch, log duration, energy, tilt; counts."""
    mean = lambda a, fill: np.array([np.mean(a[k]) if len(a[k]) else fill for k in K])
    diff = lambda i: mean({k: e[True][k][i] for k in K}, np.nan) - mean({k: e[False][k][i] for k in K}, 0.0)
    n = np.array([len(e[True][k][1]) for k in K])
    return diff(0), diff(1), diff(2), diff(3), n


def fit_all(data, min_style_words=40):
    if "all" not in data:
        raise SystemExit("no emphasised words found: nothing to fit")
    dp, dd, de_, dt_, n = profiles(data["all"])
    pp, pe = _fit(dp, n, shape_pitch, PITCH_NAMES, PITCH_X0, PITCH_LO, PITCH_HI)
    pd, de = _fit(dd, n, shape_logdur, DUR_NAMES, DUR_X0, DUR_LO, DUR_HI)
    if pp is None or pd is None:
        raise SystemExit("too few emphasised words to fit a template")
    # energy (log magnitude): same form as duration, a word-wide offset plus a bump
    pen, ee = _fit(de_, n, shape_energy, DUR_NAMES, ENERGY_X0, ENERGY_LO, ENERGY_HI)
    # No vocal-effort (tilt) shape: on Thorsten it came out negative (stressed vowels
    # tend to be darker vowels, so it measures vowel quality, not effort) and had
    # no effect on intelligibility. Effort comes from the predictor instead.
    out = {"anchor": "stressed vowel, token offsets", "fit_range": [int(K[0]), int(K[-1])],
           "pitch": pp, "dur": pd, "n_words": int(n[K == 0][0]),
           "rmse_pitch_st": round(pe, 2), "rmse_logdur": round(de, 3), "styles": {}}
    if pen is not None:
        out["energy"], out["rmse_energy"] = pen, round(ee, 3)
    for g in sorted(k for k in data if k != "all"):
        dp, dd, de_s_, dt_s_, n = profiles(data[g])
        nw = int(n[K == 0][0])
        if nw < min_style_words:
            continue
        # per style: strengths only; positions and widths come from the pooled fit
        fp = lambda k, q: shape_pitch(k, dict(pp, A=q["A"], R=q["R"]))
        fd = lambda k, q: shape_logdur(k, dict(pd, C=q["C"], B=q["B"]))
        a, pe_s = _fit(dp, n, fp, ["A", "R"], [pp["A"], pp["R"]], [0, 0], [10, 5])
        b, de_s = _fit(dd, n, fd, ["C", "B"], [pd["C"], pd["B"]], [-0.5, -1], [1.5, 1.5])
        if a is None or b is None:
            continue
        entry = {"pitch": dict(pp, **a), "dur": dict(pd, **b), "n_words": nw,
                 "rmse_pitch_st": round(pe_s, 2), "rmse_logdur": round(de_s, 3)}
        if pen is not None:
            fe = lambda k, q: shape_energy(k, dict(pen, C=q["C"], B=q["B"]))
            c, ee_s = _fit(de_s_, n, fe, ["C", "B"], [pen["C"], pen["B"]], ENERGY_LO[:2], ENERGY_HI[:2])
            if c is not None:
                entry["energy"], entry["rmse_energy"] = dict(pen, **c), round(ee_s, 3)
        if entry["pitch"]["A"] < 0.5 * pp["A"]:  # the shared shape does not fit this style's pitch
            entry["pitch"] = dict(pp)
            entry["pitch_from"] = "pooled (style shape does not fit)"
        out["styles"][g] = entry
    return out


@click.command()
@click.option("--prosody", type=click.Path(path_type=Path), required=True)
@click.option("--dataset", type=click.Path(path_type=Path), required=True, help="training dataset.jsonl")
@click.option("--config", type=click.Path(path_type=Path), required=True)
@click.option("--marked", type=click.Path(path_type=Path), multiple=True)
@click.option("--style-regex")
@click.option("--z-thr", type=float, default=1.0)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(**options):
    """Fit the emphasis template on the training recordings."""
    a = SimpleNamespace(**options)

    voice = VoiceText(a.config)
    with allowing_numpy_arrays():
        utts = torch.load(a.prosody, weights_only=True)["utts"]
    rows = [(Path(r["audio_path"]).stem, r) for r in map(json.loads, open(a.dataset, encoding="utf-8")) if r]
    rows = [(u, r) for u, r in rows if u in utts]
    marked = None
    if a.marked:
        marked = {}
        for f in a.marked:
            for line in open(f, encoding="utf-8"):
                q = line.rstrip("\n").split("|")
                marked[q[0]] = q[-1]
    style_of = None
    if a.style_regex:
        rx = re.compile(a.style_regex)
        style_of = lambda u: (rx.search(u).group(1) if rx.search(u) else "default")
    out = fit_all(collect(utts, rows, voice, marked, style_of, a.z_thr))
    out["source"] = "human marks" if marked is not None else f"acoustic prominence (z >= {a.z_thr})"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    loud = (f", loudness {20 / np.log(10) * (out['energy']['C'] + out['energy']['B']):+.1f} dB at the peak"
            if "energy" in out else "")
    print(f"{out['source']}: {out['n_words']} words; pitch peak {out['pitch']['A']:+.2f} st, "
          f"stressed-syllable lengthening x{np.exp(out['dur']['B']):.2f}{loud}; styles: {list(out['styles'])}")


if __name__ == "__main__":
    main()
