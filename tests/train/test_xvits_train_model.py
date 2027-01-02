"""Prosody conditioning of the phoonnx VITS model, its dataset and its trainer.

Ported from x-vits by Flavio De Melo (MIT, https://github.com/femelo/x-vits, commit ae1afdf).
"""
import json
import tempfile
import unittest
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")

from phoonnx_train.engines.vits import VitsTrainingEngine  # noqa: E402
from phoonnx_train.vits.dataset import PhoonnxDataset, UtteranceCollate, UtteranceTensors  # noqa: E402
from phoonnx_train.vits.lightning import VitsModel  # noqa: E402
from phoonnx_train.vits.models import (StochasticDurationPredictor, SynthesizerTrn,  # noqa: E402
                                       interp_prosody_frames)

KW = dict(
    n_vocab=20, spec_channels=33, segment_size=8, inter_channels=16, hidden_channels=16,
    filter_channels=32, n_heads=2, n_layers=1, kernel_size=3, p_dropout=0.0, resblock="2",
    resblock_kernel_sizes=(3,), resblock_dilation_sizes=((1, 3),), upsample_rates=(4, 4),
    upsample_initial_channel=16, upsample_kernel_sizes=(8, 8),
)


class TestProsodyConditioning(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.base = SynthesizerTrn(**KW).eval()
        self.pros = SynthesizerTrn(**KW, prosody_channels=3).eval()
        missing = self.pros.load_state_dict(self.base.state_dict(), strict=False).missing_keys
        self.assertTrue(missing and all(k.startswith("prosody_enc.") for k in missing))
        self.x = torch.randint(1, 20, (2, 7))
        self.xl = torch.LongTensor([7, 5])

    def test_zero_init_matches_pretrained(self):
        p = torch.randn(2, 3, 7)
        dur = torch.randint(1, 4, (2, 7)).float()
        torch.manual_seed(1)
        a = self.base.infer(self.x, self.xl, durations=dur, noise_scale=0.0)[0]
        torch.manual_seed(1)
        b = self.pros.infer(self.x, self.xl, durations=dur, noise_scale=0.0, prosody=p)[0]
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_prosody_changes_output_once_trained(self):
        torch.nn.init.normal_(self.pros.prosody_enc[-1].weight, std=0.5)
        dur = torch.full((2, 7), 2.0)
        a = self.pros.infer(self.x, self.xl, durations=dur, noise_scale=0.0)[0]
        b = self.pros.infer(self.x, self.xl, durations=dur, noise_scale=0.0, prosody=torch.randn(2, 3, 7))[0]
        self.assertFalse(torch.allclose(a, b))

    def test_gt_durations_set_length(self):
        dur = torch.tensor([[1, 2, 3, 1, 1, 2, 2], [2, 2, 2, 2, 2, 0, 0]]).float()
        _, attn, y_mask, _ = self.pros.infer(self.x, self.xl, durations=dur)
        self.assertEqual(y_mask.sum(-1).squeeze(1).tolist(), [12, 10])

    def test_training_forward(self):
        self.pros.train()
        y = torch.randn(2, 33, 20)
        yl = torch.LongTensor([20, 16])
        out = self.pros(self.x, self.xl, y, yl, prosody=torch.randn(2, 3, 7))
        m_p, logs_p = out[6][2], out[6][3]
        (m_p.sum() + logs_p.sum()).backward()  # the KL path
        g = self.pros.prosody_enc[-1].weight.grad
        self.assertIsNotNone(g)
        self.assertGreater(g.abs().sum().item(), 0)


    def test_off_by_default(self):
        """Without prosody channels there is no new weight, and the argument is not read."""
        self.assertFalse([k for k in self.base.state_dict() if k.startswith("prosody")])
        self.assertEqual({k for k in self.pros.state_dict() if k not in self.base.state_dict()},
                         {f"prosody_enc.{i}.{n}" for i in (0, 2) for n in ("weight", "bias")})
        outputs = []
        for prosody in (None, torch.randn(2, 3, 7)):
            torch.manual_seed(1)
            outputs.append(self.base.infer(self.x, self.xl, prosody=prosody)[0])
        self.assertTrue(torch.equal(*outputs))

    def test_checkpoint_without_prosody_gives_the_same_audio(self):
        framed = SynthesizerTrn(**KW, prosody_channels=3, prosody_frame=True).eval()
        missing = framed.load_state_dict(self.base.state_dict(), strict=False).missing_keys
        self.assertEqual({k.split(".")[0] for k in missing}, {"prosody_enc", "prosody_frame"})
        outputs = []
        for model, prosody in ((self.base, None), (framed, None), (framed, torch.zeros(2, 3, 7))):
            torch.manual_seed(1)
            outputs.append(model.infer(self.x, self.xl, prosody=prosody)[0])
        self.assertTrue(torch.equal(outputs[0], outputs[1]))
        self.assertTrue(torch.equal(outputs[0], outputs[2]))

    def test_dp_cond_reaches_the_duration_predictor(self):
        with torch.no_grad():
            for p in self.base.dp.parameters():
                p.add_(0.05 * torch.randn_like(p))
        cond = 3 * torch.randn(1, 16, 1)
        x, _, _, x_mask = self.base.enc_p(self.x, self.xl)
        durations = {}
        for h_add in (None, cond):
            torch.manual_seed(1)
            logw = self.base.dp(x, x_mask, reverse=True, noise_scale=0.8, h_add=h_add)
            durations[h_add is None] = (torch.ceil(torch.exp(logw) * x_mask * 4)).sum((1, 2)).long()
        self.assertNotEqual(durations[True].tolist(), durations[False].tolist())
        torch.manual_seed(1)
        y_mask = self.base.infer(self.x, self.xl, length_scale=4, dp_cond=cond)[2]
        self.assertEqual(y_mask.sum((1, 2)).long().tolist(), durations[False].tolist())


class TestCollateProsody(unittest.TestCase):
    def test_padding_and_sort_order(self):
        def utt(n_tok, n_frames, v):
            return UtteranceTensors(
                phoneme_ids=torch.ones(n_tok, dtype=torch.long),
                spectrogram=torch.zeros(5, n_frames),
                audio_norm=torch.zeros(1, n_frames * 4),
                prosody=torch.full((3, n_tok), float(v)),
            )
        b = UtteranceCollate(False, 16)([utt(3, 4, 1), utt(5, 9, 2)])
        self.assertEqual(tuple(b.prosody.shape), (2, 3, 5))
        self.assertTrue(torch.all(b.prosody[0] == 2))  # longest spectrogram first
        self.assertTrue(torch.all(b.prosody[1, :, :3] == 1) and torch.all(b.prosody[1, :, 3:] == 0))


class FrameProsodyTest(unittest.TestCase):
    def test_piecewise_linear_between_voiced_centres(self):
        # 3 tokens, 2 frames each; middle token unvoiced
        pros = torch.tensor([[[1.0, 0.0, 3.0], [1.0, 0.0, 1.0], [0.0, 2.0, 4.0]]])
        w = torch.tensor([[[2.0, 2.0, 2.0]]])
        f = interp_prosody_frames(pros, w, 6)[0]
        # lf0 knots at centres 1 (1.0) and 5 (3.0); frames at 0.5..5.5
        self.assertTrue(torch.allclose(f[0], torch.tensor([1.0, 1.25, 1.75, 2.25, 2.75, 3.0])))
        # energy uses every token: knots at 1, 3, 5 with values 0, 2, 4
        self.assertTrue(torch.allclose(f[2], torch.tensor([0.0, 0.5, 1.5, 2.5, 3.5, 4.0])))

    def test_zero_duration_tokens_are_skipped(self):
        pros = torch.tensor([[[1.0, 9.0, 3.0], [1.0, 1.0, 1.0]]])
        w = torch.tensor([[[2.0, 0.0, 2.0]]])
        f = interp_prosody_frames(pros, w, 4)[0]
        self.assertTrue(torch.allclose(f[0], torch.tensor([1.0, 1.5, 2.5, 3.0])))


class DpStyleTest(unittest.TestCase):
    def test_h_add_zero_is_identity_and_nonzero_changes_output(self):
        torch.manual_seed(0)
        dp = StochasticDurationPredictor(16, 16, 3, 0.0, 4).eval()
        with torch.no_grad():  # flows start as identities, which would ignore x
            for q in dp.parameters():
                q.add_(0.05 * torch.randn_like(q))
        x, m = torch.randn(1, 16, 7), torch.ones(1, 1, 7)
        w = torch.randint(1, 6, (1, 1, 7)).float()
        torch.manual_seed(1); a = dp(x, m, w)
        torch.manual_seed(1); b = dp(x, m, w, h_add=torch.zeros(1, 16, 1))
        self.assertTrue(torch.allclose(a, b))
        torch.manual_seed(1); c = dp(x, m, w, h_add=torch.randn(1, 16, 1, generator=torch.Generator().manual_seed(5)))
        self.assertFalse(torch.allclose(a, c))
        torch.manual_seed(2); r0 = dp(x, m, reverse=True, noise_scale=0.0)
        torch.manual_seed(2); r1 = dp(x, m, reverse=True, noise_scale=0.0, h_add=torch.randn(1, 16, 1, generator=torch.Generator().manual_seed(5)))
        self.assertFalse(torch.allclose(r0, r1))


SMALL = dict(num_symbols=40, hidden_channels=32, inter_channels=32, filter_channels=64, n_layers=1,
             upsample_initial_channel=32, segment_size=2048, batch_size=2, num_workers=0,
             validation_split=0.2, num_test_examples=1)


def _write_dataset(root, channels, n=6):
    rows = []
    g = torch.Generator().manual_seed(0)
    for i in range(n):
        frames = 48 + 4 * i
        torch.save(torch.rand(513, frames, generator=g), root / f"{i}.spec.pt")
        torch.save(torch.randn(1, frames * 256, generator=g) * 0.1, root / f"{i}.audio.pt")
        ids = torch.randint(1, 40, (10 + i,), generator=g).tolist()
        rows.append({"phoneme_ids": ids, "audio_norm_path": str(root / f"{i}.audio.pt"),
                     "audio_spec_path": str(root / f"{i}.spec.pt"),
                     "prosody": torch.randn(len(ids), channels, generator=g).tolist()})
    path = root / "dataset.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


class TrainingTest(unittest.TestCase):
    def test_dataset_reads_prosody_as_channels_by_tokens(self):
        with tempfile.TemporaryDirectory() as d:
            path = _write_dataset(Path(d), 4)
            row = json.loads(path.read_text().splitlines()[0])
            item = PhoonnxDataset([path])[0]
        self.assertEqual(tuple(item.prosody.shape), (4, len(row["phoneme_ids"])))
        self.assertEqual(item.prosody[:, 2].tolist(), torch.tensor(row["prosody"][2]).tolist())

    def test_prosody_layers_train(self):
        with tempfile.TemporaryDirectory() as d:
            model = VitsModel(num_speakers=1, dataset=[_write_dataset(Path(d), 4)], prosody_channels=4,
                              prosody_frame=True, prosody_dropout=0.0, **SMALL)
            pl.Trainer(fast_dev_run=2, accelerator="cpu", logger=False, enable_checkpointing=False,
                       enable_progress_bar=False).fit(model)
        for module in (model.model_g.prosody_enc, model.model_g.prosody_frame):
            self.assertGreater(module[-1].weight.abs().sum().item(), 0)

    def test_dropout_zeroes_whole_utterances_in_training_only(self):
        model = VitsModel(num_speakers=1, prosody_channels=3, prosody_dropout=0.5, **SMALL)
        batch = UtteranceCollate(False, 16)([
            UtteranceTensors(phoneme_ids=torch.ones(3, dtype=torch.long), spectrogram=torch.zeros(5, 4),
                             audio_norm=torch.zeros(1, 16), prosody=torch.ones(3, 3))
            for _ in range(64)])
        torch.manual_seed(0)
        per_utterance = model.train()._prosody_input(batch).sum((1, 2))
        self.assertEqual(set(per_utterance.tolist()), {0.0, 9.0})
        self.assertTrue(torch.equal(model.eval()._prosody_input(batch), batch.prosody))


def _trained_like(**kwargs):
    """A model whose zero-initialised layers hold non-zero values, as after training."""
    torch.manual_seed(0)
    model = VitsModel(**{**SMALL, **kwargs})
    with torch.no_grad():
        for p in model.model_g.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return model.eval()


def _save(model, path):
    torch.save({"hyper_parameters": dict(model.hparams), "state_dict": model.state_dict()}, path)


class CheckpointTest(unittest.TestCase):
    def test_zero_started_speaker_conditioning_keeps_the_single_speaker_voice(self):
        single = _trained_like(num_speakers=1)
        x, xl = torch.randint(1, 40, (1, 9)), torch.LongTensor([9])
        torch.manual_seed(1)
        expected = single.model_g.infer(x, xl)[0]
        with tempfile.TemporaryDirectory() as d:
            _save(single, Path(d) / "single.ckpt")
            torch.save({**torch.load(Path(d) / "single.ckpt", weights_only=False),
                        "pytorch-lightning_version": pl.__version__}, Path(d) / "single.ckpt")
            for zero in (False, True):
                torch.manual_seed(2)
                multi = VitsModel(num_speakers=2, gin_channels=16, **SMALL)
                VitsTrainingEngine().load_checkpoint(multi, Path(d) / "single.ckpt",
                                                     resume_from_single_speaker_checkpoint=True,
                                                     zero_init_speaker_cond=zero)
                torch.manual_seed(1)
                audio = multi.eval().model_g.infer(x, xl, sid=torch.LongTensor([1]))[0]
                same = audio.shape == expected.shape and torch.allclose(audio, expected, atol=1e-5)
                self.assertEqual(same, zero)

    def test_prosody_model_takes_the_weights_of_a_voice_without_it(self):
        voice = _trained_like(num_speakers=1)
        model = VitsModel(num_speakers=1, prosody_channels=4, **SMALL)
        engine = VitsTrainingEngine()
        self.assertFalse(engine.resumes_training_state(model, {"state_dict": voice.state_dict()}))
        self.assertTrue(engine.resumes_training_state(model, {"state_dict": model.state_dict()}))
        with tempfile.TemporaryDirectory() as d:
            _save(voice, Path(d) / "voice.ckpt")
            engine.load_checkpoint(model, Path(d) / "voice.ckpt")
        self.assertTrue(torch.equal(model.model_g.dec.conv_pre.weight, voice.model_g.dec.conv_pre.weight))
        self.assertEqual(model.model_g.prosody_enc[-1].weight.abs().sum().item(), 0)
