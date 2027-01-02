"""Stage 4: word-level emphasis as a per-token feature, and the fitted shapes.

Ported from x-vits by Flavio De Melo (MIT, https://github.com/femelo/x-vits, commit ae1afdf).

Text uses ``*word*`` markup (Expresso's convention).
"""
from typing import List, Tuple

import numpy as np

from phoonnx.engines.xvits import parse_marked, tonic_offsets

from .text import VoiceText

N_EMPH_FEATS = 3


def emphasis_features(marked_text: str, voice: VoiceText) -> Tuple[List[int], np.ndarray]:
    """``*word*`` markup -> (token ids, features [3, T] float32), non-zero only
    inside emphasised words:

      0  emphasised (0/1)
      1  relative position inside the word, 0 at its first token -> 1 at its last
      2  at or after the word's primary stress mark (0/1)

    so the predictors can shape the emphasis along the word (build-up to the
    stressed syllable, then release) instead of applying a flat offset.
    """
    plain, flags = parse_marked(marked_text)
    ids, tok_w = voice.read(plain)
    f = np.zeros((N_EMPH_FEATS, len(ids)), np.float32)
    tw = np.array(tok_w)
    for wi, flag in enumerate(flags):
        if not flag:
            continue
        pos = np.nonzero(tw == wi)[0]
        if len(pos) == 0:
            continue
        f[0, pos] = 1.0
        f[1, pos] = np.linspace(0.0, 1.0, len(pos)) if len(pos) > 1 else 0.5
        stress = [p for p in pos if voice.id_to_symbol.get(ids[p]) == "ˈ"]
        start = stress[0] if stress else pos[0]
        f[2, pos[pos >= start]] = 1.0
    return ids, f


def emphasis_vector(marked_text: str, voice: VoiceText) -> Tuple[List[int], np.ndarray]:
    """``*word*`` markup -> (token ids, per-token emphasis 0/1 float32)."""
    plain, flags = parse_marked(marked_text)
    ids, tok_w = voice.read(plain)
    emph = np.array([1.0 if (w >= 0 and flags[w]) else 0.0 for w in tok_w], np.float32)
    return ids, emph


def tonic_features(marked_text: str, voice: VoiceText) -> Tuple[List[int], np.ndarray]:
    """``*word*`` markup -> (token ids, [3, T] float32): emphasised flag, signed
    offset from the word's stressed vowel / 12 (clipped to +-1), and a bump
    exp(-offset^2 / 8) near the stressed vowel.  Zero outside marked words.
    This is the input of the stress-anchored learned models."""
    plain, flags = parse_marked(marked_text)
    ids, tw = voice.read(plain)
    off = tonic_offsets(ids, tw, voice.id_to_symbol, flags)
    f = np.zeros((3, len(ids)), np.float32)
    on = ~np.isnan(off)
    f[0, on] = 1.0
    f[1, on] = np.clip(off[on], -12, 12) / 12
    f[2, on] = np.exp(-off[on] ** 2 / 8)
    return ids, f


def word_runs(flag: np.ndarray, pos: np.ndarray = None):
    """Relative position (0..1) of every emphasised token within its word.
    pos: precomputed position channel (emphasis_features[1]); otherwise each
    contiguous run of flagged tokens is treated as one word."""
    rel = np.full(len(flag), np.nan, np.float32)
    on = flag > 0.5
    if pos is not None:
        rel[on] = pos[on]
        return rel
    i = 0
    while i < len(flag):
        if on[i]:
            j = i
            while j + 1 < len(flag) and on[j + 1]:
                j += 1
            rel[i : j + 1] = np.linspace(0.0, 1.0, j - i + 1) if j > i else 0.5
            i = j + 1
        else:
            i += 1
    return rel


def apply_bin_template(rel, template, scale=1.0):
    """Per-token (pitch offset in semitones, duration multiplier) from a binned
    emphasis template {'bins', 'pitch_st', 'dur_mult'} at relative positions
    ``rel`` (NaN = not emphasised -> 0, 1)."""
    nb = template["bins"]
    centers = (np.arange(nb) + 0.5) / nb
    p = np.interp(np.nan_to_num(rel, nan=0.0), centers, template["pitch_st"])
    d = np.interp(np.nan_to_num(rel, nan=0.0), centers, template["dur_mult"])
    off = np.isnan(rel)
    p = np.where(off, 0.0, p * scale).astype(np.float32)
    d = np.where(off, 1.0, np.power(d, scale)).astype(np.float32)
    return p, d


def _asym_bump(k, mu, s_left, s_right):
    s = np.where(k < mu, s_left, s_right)
    return np.exp(-0.5 * ((k - mu) / np.maximum(s, 1e-3)) ** 2)


def shape_pitch(k, p):
    """Emphasis pitch offset (semitones) at token offsets k from the stressed
    vowel: asymmetric bump of height A at mu, minus a release of depth R that
    sets in around k_r (logistic, width tau)."""
    return p["A"] * _asym_bump(k, p["mu"], p["s_l"], p["s_r"]) - p["R"] / (1 + np.exp(-(k - p["k_r"]) / max(p["tau"], 1e-3)))


def shape_logdur(k, p):
    """Emphasis log-duration multiplier: word-wide C plus an asymmetric bump B."""
    return p["C"] + p["B"] * _asym_bump(k, p["mu"], p["s_l"], p["s_r"])


def shape_energy(k, p):
    """Emphasis log-energy offset: word-wide C plus an asymmetric bump B (same form as duration)."""
    return shape_logdur(k, p)
