"""OT-CFM estimator and sampler of the x-vits prosody predictor.

Ported from x-vits by Flavio De Melo (MIT, https://github.com/femelo/x-vits, commit ae1afdf).
"""
import unittest

import pytest

torch = pytest.importorskip("torch")

from phoonnx_train.vits import monotonic_align  # noqa: E402
from phoonnx_train.vits.models import maximum_path_attn  # noqa: E402
from phoonnx_train.xvits.cfm import CFMEstimator, OTCFM, sinusoidal_embedding  # noqa: E402


class TestEstimator(unittest.TestCase):
    def test_time_embedding_shape(self):
        self.assertEqual(sinusoidal_embedding(torch.rand(3), 64).shape, (3, 64))
        self.assertEqual(sinusoidal_embedding(torch.rand(3), 63).shape, (3, 63))

    def test_zero_init_and_mask(self):
        est = CFMEstimator(16, hidden_channels=32, n_layers=3, gin_channels=8)
        x, mu = torch.randn(2, 16, 20), torch.randn(2, 16, 20)
        mask = torch.ones(2, 1, 20)
        mask[1, :, 12:] = 0
        v = est(x, mask, mu, torch.rand(2), g=torch.randn(2, 8, 1))
        self.assertEqual(v.shape, x.shape)
        self.assertTrue(torch.all(v == 0), "zero-initialised output projection")
        est.proj.weight.data.normal_()
        v = est(x, mask, mu, torch.rand(2), g=torch.randn(2, 8, 1))
        self.assertTrue(torch.all(v[1, :, 12:] == 0), "padding must be masked")

    def test_time_and_speaker_conditioning_matter(self):
        est = CFMEstimator(16, hidden_channels=32, n_layers=3, gin_channels=8)
        est.proj.weight.data.normal_()
        x, mu, mask = torch.randn(1, 16, 20), torch.randn(1, 16, 20), torch.ones(1, 1, 20)
        g = torch.randn(1, 8, 1)
        a = est(x, mask, mu, torch.tensor([0.1]), g=g)
        b = est(x, mask, mu, torch.tensor([0.9]), g=g)
        c = est(x, mask, mu, torch.tensor([0.1]), g=g + 1)
        self.assertFalse(torch.allclose(a, b))
        self.assertFalse(torch.allclose(a, c))


class TestOTCFM(unittest.TestCase):
    def test_path_and_target(self):
        """At t=0 x_t is the noise, at t=1 it is the data (up to sigma_min)."""
        cfm = OTCFM(CFMEstimator(4, 16, 2), sigma_min=1e-4)
        x1 = torch.randn(2, 4, 10)
        mask = torch.ones(2, 1, 10)
        torch.manual_seed(0)
        _, x_t1 = cfm.compute_loss(x1, mask, x1, t=torch.ones(2))
        self.assertTrue(torch.allclose(x_t1, x1, atol=1e-3))
        torch.manual_seed(0)
        _, x_t0 = cfm.compute_loss(x1, mask, x1, t=torch.zeros(2))
        torch.manual_seed(0)
        self.assertTrue(torch.allclose(x_t0, torch.randn_like(x1)))

    def test_loss_ignores_padding(self):
        cfm = OTCFM(CFMEstimator(4, 16, 2))
        cfm.estimator.proj.weight.data.normal_()
        x1 = torch.randn(1, 4, 10)
        mask = torch.ones(1, 1, 10)
        mask[..., 6:] = 0
        t = torch.tensor([0.5])
        torch.manual_seed(1)
        l1, _ = cfm.compute_loss(x1, mask, x1, t=t)
        x1b = x1.clone()
        x1b[..., 6:] = 100.0
        torch.manual_seed(1)
        l2, _ = cfm.compute_loss(x1b, mask, x1, t=t)
        # padded region changes x_t only there; valid-frame loss must agree up to
        # receptive-field leakage, which the masks in WN block.
        self.assertAlmostEqual(l1.item(), l2.item(), places=4)

    def test_learns_toy_distribution(self):
        """Estimator fits a conditional target: z = 2*mu + 1 (deterministic given mu)."""
        torch.manual_seed(0)
        cfm = OTCFM(CFMEstimator(4, 64, 4, kernel_size=3, dilation_rate=2))
        opt = torch.optim.Adam(cfm.parameters(), lr=3e-3)
        mask = torch.ones(8, 1, 16)
        first = last = None
        for step in range(150):
            mu = torch.randn(8, 4, 16)
            loss, _ = cfm.compute_loss(2 * mu + 1, mask, mu)
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = first if first is not None else loss.item()
            last = loss.item()
        self.assertLess(last, 0.6 * first)
        mu = torch.randn(4, 4, 16)
        z = cfm.sample(mu, torch.ones(4, 1, 16), n_steps=8, temperature=0.0)
        err = (z - (2 * mu + 1)).abs().mean().item()
        self.assertLess(err, 0.5)

    def test_sample_shape_mask_and_determinism(self):
        cfm = OTCFM(CFMEstimator(4, 16, 2, gin_channels=3))
        cfm.estimator.proj.weight.data.normal_()
        mu = torch.randn(2, 4, 10)
        mask = torch.ones(2, 1, 10)
        mask[1, :, 7:] = 0
        g = torch.randn(2, 3, 1)
        noise = torch.randn_like(mu)
        a = cfm.sample(mu, mask, g=g, n_steps=3, noise=noise)
        b = cfm.sample(mu, mask, g=g, n_steps=3, noise=noise)
        self.assertEqual(a.shape, mu.shape)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.all(a[1, :, 7:] == 0))


class TestMAS(unittest.TestCase):
    def test_mas_recovers_known_alignment(self):
        """The aligner of the extraction finds the durations that made the frames."""
        torch.manual_seed(0)
        durs = [3, 5, 2, 6, 4]
        mu = torch.randn(1, 16, len(durs)) * 3
        z = torch.cat([mu[:, :, i : i + 1].expand(-1, -1, d) for i, d in enumerate(durs)], 2)
        z = z + 0.1 * torch.randn_like(z)
        path = maximum_path_attn(z, mu, torch.zeros_like(mu), torch.ones(1, 1, len(durs)), torch.ones(1, 1, z.size(2)))
        self.assertEqual(path[0, 0].sum(0).long().tolist(), durs)

    def test_path_is_monotonic_and_complete(self):
        neg = torch.randn(1, 12, 5)
        path = monotonic_align.maximum_path(neg, torch.ones(1, 12, 5))[0]
        self.assertTrue((path.sum(1) == 1).all())  # one token per frame
        tok = path.argmax(1)
        self.assertTrue((tok.diff() >= 0).all() and tok[0] == 0 and tok[-1] == 4)
