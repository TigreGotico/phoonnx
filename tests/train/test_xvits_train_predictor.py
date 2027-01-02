"""Flow-matching prosody predictor, vocal effort channel and emphasis inputs.

Ported from x-vits by Flavio De Melo (MIT, https://github.com/femelo/x-vits, commit ae1afdf).
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from phoonnx_train.xvits.emphasis import apply_bin_template, shape_logdur, shape_pitch, word_runs  # noqa: E402
from phoonnx_train.xvits.extract import token_features  # noqa: E402
from phoonnx_train.xvits.features import feature_matrix, n_channels  # noqa: E402
from phoonnx_train.xvits.predictor import (N_TARGETS, ProsodyPredictor, fix_voiceless,  # noqa: E402
                                           shape_durations)
from phoonnx_train.xvits.train_dp_style import DpCond  # noqa: E402
from phoonnx_train.xvits.train_predictor import last_word_mask  # noqa: E402

STATS = {
    "lf0_mean": 5.3, "lf0_std": 0.22, "energy_mean": 2.6, "energy_std": 1.2,
    "logdur_mean": 1.17, "logdur_std": 0.47,
}


def _pred(**kw):
    return ProsodyPredictor(STATS, text_channels=16, hidden=32, n_wn_layers=2,
                            n_attn_layers=1, n_heads=2, **kw).eval()


def _plain_utt(n=7):
    rng = np.random.default_rng(0)
    lf0 = rng.normal(5.3, 0.2, n).astype(np.float32)
    lf0[[1, 4]] = np.nan  # unvoiced
    vfrac = np.ones(n, np.float32)
    vfrac[[1, 4]] = 0.0
    return {"dur": rng.integers(1, 20, n).astype(np.int16), "lf0": lf0,
            "vfrac": vfrac, "energy": rng.normal(2.6, 1.0, n).astype(np.float32)}


class PredictorTest(unittest.TestCase):
    def test_encode_decode_roundtrip(self):
        p, u = _pred(), _plain_utt()
        y = torch.from_numpy(p.encode_targets(u)).t().unsqueeze(0)
        self.assertEqual(tuple(y.shape), (1, N_TARGETS, 7))
        dur, pros = p.decode(y, torch.ones(1, 1, 7))
        self.assertTrue(torch.equal(dur[0], torch.from_numpy(u["dur"].astype(np.float32))))
        ref = torch.from_numpy(feature_matrix(u, STATS)).t()
        self.assertTrue(torch.allclose(pros[0], ref, atol=1e-5))

    def test_untrained_velocity_zero_and_masked(self):
        p = _pred()
        x = torch.randn(2, 16, 9)
        mask = torch.ones(2, 1, 9)
        mask[1, :, 5:] = 0
        v = p.cfm.estimator(torch.randn(2, N_TARGETS, 9), mask, x, torch.rand(2))
        self.assertEqual(torch.count_nonzero(v).item(), 0)
        y = p.sample(x, mask, n_steps=2)
        self.assertEqual(torch.count_nonzero(y[1, :, 5:]).item(), 0)
        dur, _ = p.decode(y, mask)
        self.assertTrue((dur[0] >= 1).all() and (dur[1, 5:] == 0).all())

    def test_loss_backprop_and_save_load(self):
        p = _pred().train()
        x, y = torch.randn(2, 16, 9), torch.randn(2, N_TARGETS, 9)
        p.loss(x, y, torch.ones(2, 1, 9)).backward()
        self.assertGreater(p.cfm.estimator.out.weight.grad.abs().sum().item(), 0)
        with tempfile.TemporaryDirectory() as d:
            p.save(Path(d) / "p.pt")
            q = ProsodyPredictor.load(Path(d) / "p.pt")
        self.assertEqual((q.kw, q.stats), (p.kw, p.stats))
        for a, b in zip(p.state_dict().values(), q.state_dict().values()):
            self.assertTrue(torch.equal(a, b))

    def test_style_conditioning(self):
        p = _pred(styles=["happy", "sad"]).train()
        self.assertEqual([p.style_index(n) for n in (None, "happy", "sad")], [0, 1, 2])
        with self.assertRaises(ValueError):
            p.style_index("angry")
        torch.nn.init.normal_(p.cfm.estimator.out.weight)  # zero-init blocks gradients/velocity
        x, y, m = torch.randn(2, 16, 9), torch.randn(2, N_TARGETS, 9), torch.ones(2, 1, 9)
        p.loss(x, y, m, style=torch.LongTensor([1, 0])).backward()
        self.assertGreater(p.cfm.estimator.style.weight.grad.abs().sum().item(), 0)
        p.eval()
        g = torch.LongTensor([1, 2])
        torch.manual_seed(0); a = p.sample(x, m, n_steps=2, style=g)
        torch.manual_seed(0); b = p.sample(x, m, n_steps=2, style=torch.LongTensor([2, 1]))
        torch.manual_seed(0); c = p.sample(x, m, n_steps=2, style=g, guidance=2.0)
        self.assertFalse(torch.allclose(a, b) or torch.allclose(a, c))
        with tempfile.TemporaryDirectory() as d:
            p.save(Path(d) / "p.pt")
            self.assertEqual(ProsodyPredictor.load(Path(d) / "p.pt").styles, ["happy", "sad"])

    def test_per_channel_guidance_and_shape_durations(self):
        p = _pred(styles=["happy"])
        torch.nn.init.normal_(p.cfm.estimator.out.weight)
        x, m, g = torch.randn(1, 16, 9), torch.ones(1, 1, 9), torch.LongTensor([1])
        torch.manual_seed(0); a = p.sample(x, m, n_steps=2, style=g)
        torch.manual_seed(0); b = p.sample(x, m, n_steps=2, style=g, guidance=[1.0, 2.0, 2.0, 2.0])
        self.assertFalse(torch.allclose(a[:, 1:], b[:, 1:]))
        # tokens: ^ _ a _ b _ " " _ c _ . _ $   (a, b, c phonemes)
        sym = ["^", "_", "a", "_", "b", "_", " ", "_", "c", "_", ".", "_", "$"]
        m2s = dict(enumerate(sym))
        dur = torch.full((1, len(sym)), 30.0)
        out = shape_durations(dur, [list(range(len(sym)))], m2s, max_frames=10, final_stretch=1.5)
        # capped: phonemes and in-word pads; kept: pads next to space/punct, punct, BOS/EOS
        self.assertEqual(out[0, [2, 3, 4]].tolist(), [10.0, 10.0, 10.0])
        self.assertEqual(out[0, [5, 6]].tolist(), [30.0, 30.0])
        # last word (tokens after the space): pause pads 30 -> 45, c capped to 10 then 15
        self.assertEqual(out[0, 7].item(), 45.0)
        self.assertEqual(out[0, 8].item(), 15.0)
        self.assertEqual(out[0, 9].item(), 45.0)

    def test_position_features(self):
        p = _pred(pos_features=True)
        torch.nn.init.normal_(p.cfm.estimator.out.weight)
        mask = torch.ones(2, 1, 9); mask[1, :, 6:] = 0
        pos = p.cfm.estimator._positions(mask)
        self.assertEqual(tuple(pos.shape), (2, 9, 64))
        # last valid token of the short row looks like the last token of the long row
        self.assertTrue(torch.allclose(pos[1, 5, 32:], pos[0, 8, 32:]))
        y = p.sample(torch.randn(2, 16, 9), mask, n_steps=2)
        self.assertEqual(torch.count_nonzero(y[1, :, 6:]).item(), 0)
        with tempfile.TemporaryDirectory() as d:
            p.save(Path(d) / "p.pt")
            self.assertIsNotNone(ProsodyPredictor.load(Path(d) / "p.pt").cfm.estimator.pos_proj)

    def test_weighted_loss_and_last_word_mask(self):
        # ^ _ a _ " " _ b _ c _ ? _ $   -> last word = "_ b _ c" (indices 5..8)
        pid = [1, 0, 20, 0, 3, 0, 21, 0, 22, 0, 13, 0, 2]
        m = last_word_mask(pid, 3, {13, 0, 2})
        self.assertEqual(np.nonzero(m)[0].tolist(), [5, 6, 7, 8])
        p = _pred().train()
        torch.nn.init.normal_(p.cfm.estimator.out.weight)
        x, y, mk = torch.randn(2, 16, 9), torch.randn(2, N_TARGETS, 9), torch.ones(2, 1, 9)
        torch.manual_seed(0); a = p.loss(x, y, mk)
        torch.manual_seed(0); b = p.loss(x, y, mk, weight=torch.ones(2, 1, 9))
        self.assertTrue(torch.allclose(a, b))  # unit weights = plain loss
        b.backward()

    def test_fix_voiceless(self):
        pros = torch.ones(1, 3, 4)  # lf0, vfrac, energy
        out = fix_voiceless(pros, [[0, 1, 2, 3]], {0: "f", 1: "i", 2: "s", 3: "v"})
        self.assertEqual(out[0, 0].tolist(), [0.0, 1.0, 0.0, 1.0])
        self.assertTrue(torch.allclose(out[0, 1], torch.tensor([0.4, 1.0, 0.4, 1.0])))
        self.assertEqual(out[0, 2].tolist(), [1.0] * 4)


STATS3 = {"lf0_mean": 5.3, "lf0_std": 0.22, "energy_mean": 2.6, "energy_std": 1.2,
          "logdur_mean": 1.17, "logdur_std": 0.47}
STATS4 = dict(STATS3, tilt_mean=-4.0, tilt_std=1.5)


def _utt(n=6):
    rng = np.random.default_rng(1)
    return {"dur": rng.integers(1, 9, n).astype(np.int16), "lf0": rng.normal(5.3, 0.2, n).astype(np.float32),
            "vfrac": np.ones(n, np.float32), "energy": rng.normal(2.6, 1, n).astype(np.float32),
            "tilt": rng.normal(-4, 1.5, n).astype(np.float32)}


class EffortTest(unittest.TestCase):
    def test_tilt_tracks_brightness(self):
        sr, n_bins, frames = 22050, 513, 20
        f = np.linspace(0, sr / 2, n_bins)
        dull = np.exp(-f / 500.0)                    # energy mostly below 1 kHz
        bright = dull + 0.3 * ((f > 2000) & (f < 5000))
        spec = torch.from_numpy(np.stack([dull] * 10 + [bright] * 10, 1)).float()
        dur = np.array([10, 10])
        _, _, _, tilt = token_features(dur, np.zeros(frames), spec, sr)
        self.assertGreater(tilt[1], tilt[0] + 2.0)

    def test_feature_channels(self):
        u = _utt()
        self.assertEqual(n_channels(STATS3), 3)
        self.assertEqual(feature_matrix(u, STATS3).shape, (6, 3))  # older extractions unchanged
        self.assertEqual(n_channels(STATS4), 4)
        m = feature_matrix(u, STATS4)
        self.assertEqual(m.shape, (6, 4))
        np.testing.assert_allclose(m[:, 3], (u["tilt"] + 4.0) / 1.5, rtol=1e-5)

    def test_effort_is_bridged_across_unvoiced_tokens(self):
        u = _utt()
        u["vfrac"][2] = 0.0
        m = feature_matrix(u, dict(STATS4, tilt_voiced=True))
        np.testing.assert_allclose(m[2, 3], (np.mean(u["tilt"][[1, 3]]) + 4.0) / 1.5, rtol=1e-5)

    def test_predictor_width(self):
        kw = dict(text_channels=16, hidden=32, n_wn_layers=2, n_attn_layers=1, n_heads=2)
        self.assertEqual(ProsodyPredictor(STATS3, **kw).n_targets, 4)
        p = ProsodyPredictor(STATS4, **kw).eval()
        self.assertEqual(p.n_targets, 5)
        x, m = torch.randn(1, 16, 6), torch.ones(1, 1, 6)
        y = p.sample(x, m, n_steps=2)
        self.assertEqual(tuple(y.shape), (1, 5, 6))
        dur, pros = p.decode(y, m)
        self.assertEqual(tuple(pros.shape), (1, 4, 6))  # lf0, vfrac, energy, effort
        t = torch.from_numpy(p.encode_targets(_utt())).t().unsqueeze(0)
        self.assertEqual(tuple(t.shape), (1, 5, 6))
        p.train().loss(x, t, m).backward()


class EmphasisTest(unittest.TestCase):
    def test_predictor_token_feats(self):
        p = ProsodyPredictor(STATS, ["a"], 1, text_channels=16, hidden=32, n_wn_layers=2,
                             n_attn_layers=1, n_heads=2).eval()
        torch.nn.init.normal_(p.cfm.estimator.out.weight)
        x, m = torch.randn(1, 16, 9), torch.ones(1, 1, 9)
        f = torch.zeros(1, 1, 9); f[0, 0, 3:6] = 1
        torch.manual_seed(0); a = p.sample(x, m, n_steps=2)
        torch.manual_seed(0); b = p.sample(x, m, n_steps=2, feats=torch.zeros(1, 1, 9))
        torch.manual_seed(0); c = p.sample(x, m, n_steps=2, feats=f)
        self.assertTrue(torch.allclose(a, b))  # missing feats == zeros
        self.assertFalse(torch.allclose(a, c))
        p.train().loss(x, torch.randn(1, N_TARGETS, 9), m, feats=f).backward()
        with tempfile.TemporaryDirectory() as d:
            p.save(Path(d) / "p.pt")
            self.assertEqual(ProsodyPredictor.load(Path(d) / "p.pt").token_feats, 1)

    def test_dp_cond(self):
        c = DpCond(3, 8, emphasis=True)
        g = torch.LongTensor([1])
        self.assertEqual(tuple(c(g).shape), (1, 8, 1))
        self.assertEqual(tuple(c(g, torch.ones(1, 1, 5)).shape), (1, 8, 5))
        self.assertEqual(torch.count_nonzero(c(g, torch.ones(1, 1, 5))).item(), 0)  # zero init

    def test_feature_guidance_and_multichannel_dp_cond(self):
        p = ProsodyPredictor(STATS, ["a"], 3, text_channels=16, hidden=32, n_wn_layers=2,
                             n_attn_layers=1, n_heads=2).eval()
        torch.nn.init.normal_(p.cfm.estimator.out.weight)
        x, m = torch.randn(1, 16, 9), torch.ones(1, 1, 9)
        f = torch.zeros(1, 3, 9); f[0, :, 3:6] = 1
        g = torch.LongTensor([1])
        torch.manual_seed(0); a = p.sample(x, m, n_steps=2, style=g, feats=f)
        torch.manual_seed(0); b = p.sample(x, m, n_steps=2, style=g, feats=f, feats_guidance=1.0)
        torch.manual_seed(0); c = p.sample(x, m, n_steps=2, style=g, feats=f, feats_guidance=2.0)
        self.assertTrue(torch.allclose(a, b))
        self.assertFalse(torch.allclose(a, c))
        d = DpCond(3, 8, emphasis=3)
        self.assertEqual(tuple(d(g, torch.ones(1, 3, 5)).shape), (1, 8, 5))

    def test_template(self):
        rel = word_runs(np.array([0, 1, 1, 1, 0, 1], np.float32))
        self.assertTrue(np.isnan(rel[0]) and np.isnan(rel[4]))
        self.assertEqual(rel[1:4].tolist(), [0.0, 0.5, 1.0])
        self.assertEqual(rel[5], 0.5)
        tpl = {"bins": 2, "pitch_st": [2.0, 0.0], "dur_mult": [1.5, 1.0]}
        p, d = apply_bin_template(rel, tpl, scale=1.0)
        self.assertEqual((p[0], d[0]), (0.0, 1.0))
        self.assertAlmostEqual(float(p[1]), 2.0); self.assertAlmostEqual(float(d[1]), 1.5)
        p2, d2 = apply_bin_template(rel, tpl, scale=2.0)
        self.assertAlmostEqual(float(p2[1]), 4.0); self.assertAlmostEqual(float(d2[1]), 2.25)

    def test_shapes(self):
        k = np.array([0.0, 2.0])
        p = {"A": 2.0, "mu": 0.0, "s_l": 1.0, "s_r": 2.0, "R": 0.0, "k_r": 5.0, "tau": 1.0}
        np.testing.assert_allclose(shape_pitch(k, p), [2.0, 2.0 * np.exp(-0.5)])
        d = {"C": 0.1, "B": 0.4, "mu": 0.0, "s_l": 1.0, "s_r": 2.0}
        np.testing.assert_allclose(shape_logdur(k, d), [0.5, 0.1 + 0.4 * np.exp(-0.5)])
