"""Regression tests for the training-stack audit fixes.

Each test class targets one audit finding:

  * ``TestCompileResumeMatrix`` — VitsModel checkpoint key reconciliation across
    the full compiled/uncompiled save x compiled/uncompiled load matrix
    (on_save_checkpoint always cleans; on_load_checkpoint adapts to the CURRENT
    model, including the reverse clean-checkpoint -> compiled-model case).
  * ``TestGuardedCompile`` — a failing torch.compile warns and continues
    uncompiled instead of aborting the run.
  * ``TestEvalWithoutSynthesizeGuard`` — enabling in-training eval on an engine
    with no eval_synthesize fails loudly at startup.
  * ``TestOptiSpeechEvalTokenization`` — the OptiSpeech eval hook tokenizes
    differently from the generic phoonnx pipeline (proving the bug), and the
    scorer prefers the hook.
  * ``TestSizeStableFast`` — a fully-written file is judged stable quickly.
  * ``TestScorePendingCheckpoints`` — every unscored on-disk checkpoint is
    scored on a gated firing, not only the newest.
  * ``TestMelBasisCacheKeys`` — mel_basis caches key on the full parameter set.
"""
import contextlib
import io
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytorch_lightning as pl
import torch
from click.testing import CliRunner
from pytorch_lightning.callbacks import ModelCheckpoint

from phoonnx_train import train as train_module
from phoonnx_train import train_vocos
from phoonnx_train.mosstts import train as moss_train
from phoonnx_train.vits.lightning import VitsModel


# ---------------------------------------------------------------------------
# #1 compile x resume matrix
# ---------------------------------------------------------------------------
class _CompiledWrapper(torch.nn.Module):
    """Stand-in for torch._dynamo OptimizedModule: exposes ``_orig_mod`` and
    prefixes its state-dict keys with ``_orig_mod.`` exactly like the real one.
    Used because torch.compile cannot dynamo-compile on this py/torch combo."""

    def __init__(self, orig: torch.nn.Module):
        super().__init__()
        self._orig_mod = orig


def _bare_model():
    """A tiny VitsModel built through its real ``__init__``, with no dataset."""
    return VitsModel(num_symbols=8, num_speakers=1, inter_channels=8, hidden_channels=8,
                     filter_channels=16, n_layers=1, resblock_kernel_sizes=(3,),
                     resblock_dilation_sizes=((1, 3),), upsample_initial_channel=8)


def _compile(model):
    model.model_g = _CompiledWrapper(model.model_g)
    model.model_d = _CompiledWrapper(model.model_d)
    return model


class TestCompileResumeMatrix(unittest.TestCase):
    CLEAN = {
        "model_g.enc.weight": torch.tensor([1.0]),
        "model_d.disc.bias": torch.tensor([2.0]),
        "unrelated": torch.tensor([3.0]),
    }
    COMPILED = {
        "model_g._orig_mod.enc.weight": torch.tensor([1.0]),
        "model_d._orig_mod.disc.bias": torch.tensor([2.0]),
        "unrelated": torch.tensor([3.0]),
    }

    def _save(self, model, state):
        ckpt = {"state_dict": dict(state)}
        model.on_save_checkpoint(ckpt)
        return set(ckpt["state_dict"])

    def _load(self, model, state):
        ckpt = {"state_dict": dict(state)}
        model.on_load_checkpoint(ckpt)
        return set(ckpt["state_dict"])

    # on_save always produces clean keys, regardless of compile state
    def test_save_uncompiled_is_clean(self):
        self.assertEqual(self._save(_bare_model(), self.CLEAN), set(self.CLEAN))

    def test_save_compiled_strips_to_clean(self):
        self.assertEqual(
            self._save(_compile(_bare_model()), self.COMPILED), set(self.CLEAN)
        )

    # on_load adapts to the CURRENT model — the four cells
    def test_load_clean_into_uncompiled(self):
        self.assertEqual(self._load(_bare_model(), self.CLEAN), set(self.CLEAN))

    def test_load_compiled_into_uncompiled(self):
        # compiled checkpoint, uncompiled model -> strip (old behaviour)
        self.assertEqual(self._load(_bare_model(), self.COMPILED), set(self.CLEAN))

    def test_load_compiled_into_compiled(self):
        self.assertEqual(
            self._load(_compile(_bare_model()), self.COMPILED), set(self.COMPILED)
        )

    def test_load_clean_into_compiled(self):
        # THE reverse-direction bug: clean checkpoint must gain the _orig_mod
        # prefix so a --compile resume's strict restore does not crash.
        self.assertEqual(
            self._load(_compile(_bare_model()), self.CLEAN), set(self.COMPILED)
        )

    def test_loaded_state_actually_restores_into_compiled_model(self):
        # End-to-end: a clean checkpoint loads via load_state_dict into a
        # compiled model without missing/unexpected keys.
        model = _bare_model()
        clean = {f"model_g.{k}": v for k, v in model.model_g.state_dict().items()}
        clean.update({f"model_d.{k}": v for k, v in model.model_d.state_dict().items()})
        model = _compile(model)
        ckpt = {"state_dict": clean}
        model.on_load_checkpoint(ckpt)
        combined = torch.nn.Module()
        combined.model_g = model.model_g
        combined.model_d = model.model_d
        missing, unexpected = combined.load_state_dict(
            ckpt["state_dict"], strict=False
        )
        self.assertEqual(list(missing), [])
        self.assertEqual(list(unexpected), [])

    def test_missing_state_dict_is_noop(self):
        # The compile-key rewrite must not invent a state_dict where there is
        # none, which is what this guards. Saving does add the random state:
        # that is unconditional by design, since every checkpoint has to carry
        # it for a resume to continue the shuffle sequence, and making it
        # depend on a state_dict being present would condition the library on
        # this fixture. The key set is asserted exactly so a third key still
        # turns this red.
        ckpt = {}
        _bare_model().on_load_checkpoint(ckpt)
        _bare_model().on_save_checkpoint(ckpt)
        self.assertNotIn("state_dict", ckpt)
        self.assertEqual(set(ckpt), {"rng_state"})


# ---------------------------------------------------------------------------
# #2 guarded torch.compile
# ---------------------------------------------------------------------------
class _FakeEngine:
    def __init__(self, with_model_g_d=True):
        self.with_model_g_d = with_model_g_d

    def quality_presets(self):
        return {"medium": {}}

    def trainer_kwargs(self):
        return {}

    def create_model(self, config, dataset_paths, **kwargs):
        m = SimpleNamespace()
        if self.with_model_g_d:
            m.model_g = torch.nn.Linear(2, 2)
            m.model_d = torch.nn.Linear(2, 2)
        return m

    def load_checkpoint(self, model, path, **kwargs):
        return model


class _FakeTrainer:
    instances = []

    def __init__(self, *a, **k):
        self.fit_calls = []
        _FakeTrainer.instances.append(self)

    def fit(self, model, ckpt_path=None):
        self.fit_calls.append((model, ckpt_path))


def _invoke_main(tmp_dir, extra_args, engine):
    _FakeTrainer.instances = []
    with mock.patch.object(train_module, "get_engine", return_value=engine), \
         mock.patch.object(train_module, "Trainer", _FakeTrainer):
        return CliRunner().invoke(
            train_module.main,
            ["--dataset-dir", tmp_dir, "--engine", "vits",
             "--max-epochs", "1", *extra_args],
        )


class TestGuardedCompile(unittest.TestCase):
    def test_compile_failure_warns_and_continues(self):
        def boom(m, mode):
            raise RuntimeError("dynamo has no CPython 3.12 backend")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with mock.patch.object(train_module.torch, "compile", side_effect=boom), \
                 self.assertLogs(train_module._LOGGER, level="WARNING") as logs:
                result = _invoke_main(tmp_dir, ["--compile"], _FakeEngine())
            self.assertEqual(result.exit_code, 0, result.output)
            # Training still ran uncompiled instead of aborting.
            self.assertEqual(len(_FakeTrainer.instances), 1)
            self.assertEqual(len(_FakeTrainer.instances[0].fit_calls), 1)
            self.assertTrue(
                any("torch.compile unavailable" in m for m in logs.output)
            )


# ---------------------------------------------------------------------------
# #3 eval-every on an engine without eval_synthesize
# ---------------------------------------------------------------------------
class TestEvalWithoutSynthesizeGuard(unittest.TestCase):
    def test_usage_error_when_engine_lacks_eval_synthesize(self):
        from phoonnx_train.engines.base import BaseTrainingEngine

        # _FakeEngine does not implement eval_synthesize; patch the base check
        # to see it as unsupported (it is not a BaseTrainingEngine subclass).
        engine = _FakeEngine()
        with tempfile.TemporaryDirectory() as tmp_dir:
            sents = Path(tmp_dir) / "s.txt"
            sents.write_text("hello\n", encoding="utf-8")
            # Make the engine look like it inherits the base (unimplemented)
            # eval_synthesize by giving type(engine) the base method.
            with mock.patch.object(
                type(engine), "eval_synthesize",
                BaseTrainingEngine.eval_synthesize, create=True
            ):
                result = _invoke_main(
                    tmp_dir,
                    ["--eval-sentences", str(sents), "--eval-every", "1"],
                    engine,
                )
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("does not support in-training evaluation", result.output)


# ---------------------------------------------------------------------------
# #4 OptiSpeech eval tokenization
# ---------------------------------------------------------------------------
class TestOptiSpeechEvalTokenization(unittest.TestCase):
    CONFIG = {
        "num_symbols": 178,
        "num_speakers": 1,
        "audio": {"sample_rate": 22050},
        "lang_code": "en-us",
        "phoneme_type": "espeak",
        "alphabet": "ipa",
        "phoneme_id_map": {"a": 1, "b": 2},
        "engine_params": {"languages": ["en-us"]},
    }

    def test_engine_hook_differs_from_phoonnx_pipeline(self):
        # The OptiSpeech IPA tokenizer phonemizes through phoonnx's espeak layer
        # (espeak-ng subprocess wrapper with an espyak fallback) — no
        # piper_phonemize needed, so no skip guard.
        from phoonnx_train.engines.optispeech import OptiSpeechTrainingEngine

        engine = OptiSpeechTrainingEngine()
        hook_ids = engine.eval_text_to_ids("hello world", self.CONFIG)
        self.assertIsInstance(hook_ids, list)
        self.assertTrue(all(isinstance(i, int) for i in hook_ids))

        # The generic phoonnx pipeline produces a DIFFERENT id sequence for the
        # same sentence (different phoneme set / blank / BOS-EOS handling) —
        # feeding those to an OptiSpeech-trained model scores garbage.
        from phoonnx_train.evaluation import scorer as scorer_mod
        try:
            ph, tok, lang, _sr, _sc = scorer_mod.build_encoder(self.CONFIG)
            _, generic_ids = scorer_mod.text_to_ids("hello world", ph, tok, lang)
        except Exception:
            self.skipTest("generic phoonnx pipeline unavailable in this env")
        self.assertNotEqual(hook_ids, generic_ids)

    def test_scorer_prefers_engine_hook(self):
        from phoonnx_train.evaluation import scorer as scorer_mod
        from phoonnx_train.engines.base import BaseTrainingEngine

        sentinel = [7, 7, 7]

        class HookEngine(BaseTrainingEngine):
            def create_model(self, *a, **k):
                raise NotImplementedError

            def export_onnx(self, *a, **k):
                raise NotImplementedError

            def quality_presets(self):
                return {}

            def eval_text_to_ids(self, text, config):
                return list(sentinel)

        s = scorer_mod.CheckpointScorer.__new__(scorer_mod.CheckpointScorer)
        s.engine = HookEngine()
        s.config = self.CONFIG
        base = BaseTrainingEngine.eval_text_to_ids
        s._uses_engine_tokenizer = (
            getattr(type(s.engine), "eval_text_to_ids", base) is not base
        )
        self.assertTrue(s._uses_engine_tokenizer)
        self.assertEqual(s._text_to_ids("anything"), sentinel)

    def test_scorer_falls_back_without_hook(self):
        from phoonnx_train.evaluation import scorer as scorer_mod
        from phoonnx_train.engines.base import BaseTrainingEngine

        class PlainEngine(BaseTrainingEngine):
            def create_model(self, *a, **k):
                raise NotImplementedError

            def export_onnx(self, *a, **k):
                raise NotImplementedError

            def quality_presets(self):
                return {}

        s = scorer_mod.CheckpointScorer.__new__(scorer_mod.CheckpointScorer)
        s.engine = PlainEngine()
        base = BaseTrainingEngine.eval_text_to_ids
        s._uses_engine_tokenizer = (
            getattr(type(s.engine), "eval_text_to_ids", base) is not base
        )
        s.ph = s.tokenizer = None
        s.lang = ""
        self.assertFalse(s._uses_engine_tokenizer)
        with mock.patch.object(scorer_mod, "text_to_ids",
                               return_value=(["p"], [9, 9])):
            self.assertEqual(s._text_to_ids("x"), [9, 9])


# ---------------------------------------------------------------------------
# #5 size_stable fast path
# ---------------------------------------------------------------------------
class TestSizeStableFast(unittest.TestCase):
    def test_static_file_stable_under_two_seconds(self):
        from phoonnx_train import eval_utils

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ckpt"
            p.write_bytes(b"complete-checkpoint-bytes")
            start = time.monotonic()
            # Real sleep, default wait — must not stall multiple seconds.
            stable = eval_utils.size_stable(p)
            elapsed = time.monotonic() - start
        self.assertTrue(stable)
        self.assertLess(elapsed, 2.0)


# ---------------------------------------------------------------------------
# #6 score every pending checkpoint on a gated firing
# ---------------------------------------------------------------------------
class TestScorePendingCheckpoints(unittest.TestCase):
    def _make_row(self, epoch, mean):
        from phoonnx_train.evaluation.scorer import EvalRow

        return EvalRow(
            epoch=epoch, step=epoch, checkpoint=f"epoch={epoch}.ckpt",
            n_sentences=1, aggregates={"utmos_mean": mean, "utmos_std": 0.0,
                                       "utmos_min": mean, "utmos_max": mean},
            perutt=[("s", {"utmos": mean}, None)],
        )

    def test_all_unscored_epochs_scored_in_one_firing(self):
        from phoonnx_train.evaluation.callbacks import EvalScoreboardCallback
        from phoonnx_train.evaluation.selection import SelectionPolicy
        from phoonnx_train.evaluation.tracker import MetricsTracker

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            ckpt_dir = d / "ck"
            ckpt_dir.mkdir()
            # --checkpoint-epochs 2 style: epochs 1, 3, 5 on disk.
            for e in (1, 3, 5):
                (ckpt_dir / f"epoch={e}-step={e}.ckpt").write_bytes(b"w")

            scored = []

            scorer = SimpleNamespace(metrics=["utmos"])
            scorer.score = lambda ckpt, epoch, work_dir=None: (
                scored.append(epoch) or self._make_row(epoch, 3.0 + epoch)
            )

            out = d / "eval"
            tracker = MetricsTracker(out)
            selection = SelectionPolicy(metric="utmos_mean")
            cb = EvalScoreboardCallback(
                scorer, tracker, selection, out,
                every_n_epochs=2, checkpoint_dir=ckpt_dir,
            )
            trainer = SimpleNamespace(current_epoch=5, should_stop=False,
                                      checkpoint_callback=None)
            with mock.patch(
                "phoonnx_train.evaluation.callbacks.size_stable",
                return_value=True,
            ):
                cb.on_train_epoch_end(trainer, None)

            self.assertEqual(sorted(scored), [1, 3, 5])
            self.assertEqual(tracker.done_epochs(), {1, 3, 5})


# ---------------------------------------------------------------------------
# #7 mel_basis cache keyed on the full parameter set
# ---------------------------------------------------------------------------
class TestMelBasisCacheKeys(unittest.TestCase):
    def test_vits_same_fmax_different_n_mels(self):
        from phoonnx_train.vits import mel_processing as mp

        mp.mel_basis.clear()
        y = torch.zeros(1, 4096)
        a = mp.mel_spectrogram_torch(y, 1024, 80, 22050, 256, 1024, 0.0, 8000.0)
        b = mp.mel_spectrogram_torch(y, 1024, 40, 22050, 256, 1024, 0.0, 8000.0)
        # Same fmax (8000) but different n_mels -> distinct filterbanks and
        # distinct mel-channel dims, not aliased to one cached bank.
        self.assertEqual(a.shape[1], 80)
        self.assertEqual(b.shape[1], 40)
        self.assertEqual(len(mp.mel_basis), 2)

    def test_matcha_same_fmax_different_n_mels(self):
        from phoonnx_train.matcha import audio as ma

        ma.mel_basis.clear()
        ma.hann_window.clear()
        y = torch.zeros(1, 4096)
        a = ma.mel_spectrogram(y, 1024, 80, 22050, 256, 1024, 0.0, 8000.0)
        b = ma.mel_spectrogram(y, 1024, 40, 22050, 256, 1024, 0.0, 8000.0)
        self.assertEqual(a.shape[1], 80)
        self.assertEqual(b.shape[1], 40)
        self.assertEqual(len(ma.mel_basis), 2)

    def test_eps_constants_named(self):
        from phoonnx_train.vits import mel_processing as mp
        from phoonnx_train.matcha import audio as ma

        self.assertEqual(mp.VITS_STFT_EPS, 1e-6)
        self.assertEqual(ma.MEL_STFT_EPS, 1e-9)


# ---------------------------------------------------------------------------
# --keep-checkpoints
# ---------------------------------------------------------------------------
class TestKeepCheckpoints(unittest.TestCase):
    def _checkpoint_kwargs(self, extra_args):
        with tempfile.TemporaryDirectory() as tmp_dir, \
             mock.patch.object(train_module, "ModelCheckpoint") as checkpoint_cls:
            result = _invoke_main(tmp_dir, extra_args, _FakeEngine())
        self.assertEqual(result.exit_code, 0, result.output)
        return checkpoint_cls.call_args.kwargs

    def test_default_keeps_newest_three(self):
        kwargs = self._checkpoint_kwargs([])
        self.assertEqual(kwargs["save_top_k"], 3)
        self.assertEqual(kwargs["monitor"], "step")
        self.assertEqual(kwargs["mode"], "max")
        self.assertNotIn("save_last", kwargs)

    def test_explicit_count(self):
        self.assertEqual(self._checkpoint_kwargs(["--keep-checkpoints", "5"])["save_top_k"], 5)

    def test_minus_one_keeps_every_checkpoint(self):
        self.assertEqual(self._checkpoint_kwargs(["--keep-checkpoints", "-1"])["save_top_k"], -1)

    def test_zero_is_a_usage_error(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            result = _invoke_main(tmp_dir, ["--keep-checkpoints", "0"], _FakeEngine())
        self.assertEqual(result.exit_code, 2)
        self.assertIn("must be 1 or more", result.output)


class _TwoOptimizerModule(pl.LightningModule):
    """Two optimizers stepped per batch, as the VITS GAN module does."""

    def __init__(self):
        super().__init__()
        self.automatic_optimization = False
        self.a = torch.nn.Linear(2, 1)
        self.b = torch.nn.Linear(2, 1)

    def training_step(self, batch, batch_idx):
        for net, opt in zip((self.a, self.b), self.optimizers()):
            opt.zero_grad()
            self.manual_backward(net(batch[0]).sum())
            opt.step()

    def configure_optimizers(self):
        return [torch.optim.SGD(self.a.parameters(), lr=0.1),
                torch.optim.SGD(self.b.parameters(), lr=0.1)]


class TestRealCheckpointPruning(unittest.TestCase):
    def _checkpoint_names(self, keep_checkpoints):
        loader = torch.utils.data.DataLoader(torch.zeros(2, 1, 2), batch_size=1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = pl.Trainer(
                max_epochs=6, default_root_dir=tmp_dir, enable_progress_bar=False,
                logger=False, accelerator="cpu", enable_model_summary=False,
                callbacks=[train_module.periodic_checkpoint_callback(1, keep_checkpoints)])
            trainer.fit(_TwoOptimizerModule(), loader)
            return sorted(p.name for p in Path(tmp_dir).rglob("*.ckpt"))

    def test_keeps_the_newest_three(self):
        # 2 batches x 2 optimizer steps = 4 global steps per epoch.
        self.assertEqual(self._checkpoint_names(3),
                         ["epoch=3-step=16.ckpt", "epoch=4-step=20.ckpt", "epoch=5-step=24.ckpt"])

    def test_minus_one_keeps_all_six(self):
        self.assertEqual(self._checkpoint_names(-1),
                         [f"epoch={e}-step={4 * (e + 1)}.ckpt" for e in range(6)])


class TestVocosKeepCheckpoints(unittest.TestCase):
    def _invoke(self, extra_args):
        with tempfile.TemporaryDirectory() as audio_dir, \
             mock.patch.object(train_vocos, "find_audio_files", return_value=[]), \
             mock.patch.object(train_vocos, "VocosTrainingModule"), \
             mock.patch.object(train_vocos, "Trainer") as trainer_cls, \
             mock.patch.object(train_vocos, "ModelCheckpoint") as checkpoint_cls:
            trainer_cls.return_value.default_root_dir = audio_dir
            result = CliRunner().invoke(
                train_vocos.main, ["--audio-dir", audio_dir, "--max-epochs", "1", *extra_args])
        return result, checkpoint_cls

    def _checkpoint_kwargs(self, extra_args):
        result, checkpoint_cls = self._invoke(extra_args)
        self.assertEqual(result.exit_code, 0, result.output)
        return checkpoint_cls.call_args.kwargs

    def test_default_keeps_newest_three(self):
        kwargs = self._checkpoint_kwargs([])
        self.assertEqual(kwargs["save_top_k"], 3)
        self.assertEqual(kwargs["monitor"], "step")
        self.assertEqual(kwargs["mode"], "max")
        self.assertEqual(kwargs["every_n_epochs"], 1)
        self.assertNotIn("save_last", kwargs)

    def test_minus_one_keeps_every_checkpoint(self):
        self.assertEqual(self._checkpoint_kwargs(["--keep-checkpoints", "-1"])["save_top_k"], -1)

    def test_zero_is_a_usage_error(self):
        result, _ = self._invoke(["--keep-checkpoints", "0"])
        self.assertEqual(result.exit_code, 2)
        self.assertIn("must be 1 or more", result.output)

    def test_below_minus_one_is_a_usage_error(self):
        result, _ = self._invoke(["--keep-checkpoints", "-2"])
        self.assertEqual(result.exit_code, 2)
        self.assertIn("-2 is not in the range x>=-1", result.output)


class TestMossKeepCheckpoints(unittest.TestCase):
    def _run(self, extra_args):
        with tempfile.TemporaryDirectory() as out_dir, \
             mock.patch.object(moss_train, "SentencePieceTextTokenizer"), \
             mock.patch.object(moss_train, "MossTTSNanoDataset"), \
             mock.patch.object(moss_train, "MossTTSNanoCollator"), \
             mock.patch.object(moss_train, "DataLoader"), \
             mock.patch.object(moss_train, "MossTTSNanoModule"), \
             mock.patch.object(moss_train.pl, "Trainer"), \
             mock.patch.object(moss_train, "ModelCheckpoint") as checkpoint_cls:
            moss_train.main(["--train-jsonl", "train.jsonl", "--tokenizer-model", "tok.model",
                             "--output-dir", out_dir, "--save-every-n-steps", "10", *extra_args])
        return checkpoint_cls

    def _checkpoint_kwargs(self, extra_args):
        return self._run(extra_args).call_args.kwargs

    def test_default_keeps_newest_three_by_step(self):
        kwargs = self._checkpoint_kwargs([])
        self.assertEqual(kwargs["save_top_k"], 3)
        self.assertEqual(kwargs["monitor"], "step")
        self.assertEqual(kwargs["mode"], "max")
        self.assertEqual(kwargs["every_n_train_steps"], 10)
        self.assertIs(kwargs["save_last"], True)
        self.assertEqual(kwargs["filename"], "moss-tts-nano-{step:07d}")
        self.assertIs(kwargs["enable_version_counter"], False)

    def test_minus_one_keeps_every_checkpoint(self):
        self.assertEqual(self._checkpoint_kwargs(["--keep-checkpoints", "-1"])["save_top_k"], -1)

    def test_zero_and_below_minus_one_are_usage_errors(self):
        for value in ("0", "-2"):
            with self.subTest(value=value), self.assertRaises(SystemExit) as raised, \
                 contextlib.redirect_stderr(io.StringIO()) as stderr:
                self._run(["--keep-checkpoints", value])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("--keep-checkpoints must be 1 or more, or -1", stderr.getvalue())


class _OneOptimizerModule(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)

    def training_step(self, batch, batch_idx):
        return self.layer(batch[0]).sum()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


class TestRealStepCheckpointPruning(unittest.TestCase):
    """The MOSS-TTS form: save every step, keep the newest N by ``monitor="step"``."""

    def _checkpoint_names(self, keep_checkpoints):
        loader = torch.utils.data.DataLoader(torch.zeros(6, 1, 2), batch_size=1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            callback = ModelCheckpoint(
                dirpath=tmp_dir, filename="moss-tts-nano-{step:07d}", save_last=True,
                save_top_k=keep_checkpoints, every_n_train_steps=1, monitor="step", mode="max")
            trainer = pl.Trainer(
                max_epochs=1, default_root_dir=tmp_dir, enable_progress_bar=False,
                logger=False, accelerator="cpu", enable_model_summary=False,
                callbacks=[callback])
            trainer.fit(_OneOptimizerModule(), loader)
            return sorted(p.name for p in Path(tmp_dir).rglob("*.ckpt"))

    def test_keeps_the_newest_three_and_last(self):
        self.assertEqual(
            self._checkpoint_names(3),
            ["last.ckpt", "moss-tts-nano-step=0000004.ckpt",
             "moss-tts-nano-step=0000005.ckpt", "moss-tts-nano-step=0000006.ckpt"])

    def test_minus_one_keeps_all_six_and_last(self):
        self.assertEqual(
            self._checkpoint_names(-1),
            ["last.ckpt", *[f"moss-tts-nano-step={n:07d}.ckpt" for n in range(1, 7)]])

    def test_resume_from_the_earlier_trainer_overwrites_last(self):
        # The earlier trainer saved every step with no monitor. Its callback state
        # does not load into the present callback, so the version counter would
        # write last-v1.ckpt and leave last.ckpt at the old step.
        loader = torch.utils.data.DataLoader(torch.zeros(6, 1, 2), batch_size=1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            def fit(callback, max_epochs, ckpt_path=None):
                trainer = pl.Trainer(
                    max_epochs=max_epochs, default_root_dir=tmp_dir, enable_progress_bar=False,
                    logger=False, accelerator="cpu", enable_model_summary=False,
                    callbacks=[callback])
                trainer.fit(_OneOptimizerModule(), loader, ckpt_path=ckpt_path)

            fit(ModelCheckpoint(
                dirpath=tmp_dir, filename="moss-tts-nano-{step:07d}", save_last=True,
                save_top_k=-1, every_n_train_steps=1), max_epochs=1)
            fit(ModelCheckpoint(
                dirpath=tmp_dir, filename="moss-tts-nano-{step:07d}", save_last=True,
                save_top_k=3, monitor="step", mode="max", every_n_train_steps=1),
                max_epochs=2, ckpt_path=str(Path(tmp_dir) / "last.ckpt"))
            last = torch.load(Path(tmp_dir) / "last.ckpt", weights_only=False)
            self.assertEqual(last["global_step"], 12)
            self.assertFalse((Path(tmp_dir) / "last-v1.ckpt").exists())


if __name__ == "__main__":
    unittest.main()
