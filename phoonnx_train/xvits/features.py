"""Per-token prosody feature matrix shared by training data and inference.

Ported from x-vits by Flavio De Melo (MIT, https://github.com/femelo/x-vits, commit ae1afdf).

Channels, one value for each phoneme id (BOS, pads and EOS included):
  0  log-F0, standardised with the dataset stats (0 where unvoiced)
  1  voiced fraction of the token's frames
  2  log spectral energy, standardised
  3  vocal effort: spectral tilt, log(2-5 kHz power / 50 Hz-1 kHz power),
     standardised with voiced-token statistics. It is bridged across unvoiced
     tokens when the stats say ``tilt_voiced``, and present when they carry
     ``tilt_mean``.
An all-zero matrix is the "no prosody given" input (also used for dropout).
"""
import numpy as np

from phoonnx.engines.xvits import voiced_effort


def n_channels(stats: dict) -> int:
    return 4 if "tilt_mean" in stats else 3


def feature_matrix(utt: dict, stats: dict) -> np.ndarray:
    """utt: one entry of prosody.pt['utts'] -> [n_tok, n_channels(stats)] float32."""
    lf0 = (utt["lf0"] - stats["lf0_mean"]) / stats["lf0_std"]
    lf0 = np.where(np.isnan(lf0), 0.0, lf0)
    en = (utt["energy"] - stats["energy_mean"]) / stats["energy_std"]
    cols = [lf0, utt["vfrac"], en]
    if n_channels(stats) == 4:
        tilt = voiced_effort(utt["tilt"], utt["vfrac"]) if stats.get("tilt_voiced") else utt["tilt"]
        cols.append((tilt - stats["tilt_mean"]) / stats["tilt_std"])
    return np.stack(cols, axis=1).astype(np.float32)
