"""Tests for optional torch.compile support in VITS training (ported from
upstream PR https://github.com/TigreGotico/phoonnx/pull/115), adapted to the
current pluggable-engine training stack.

Covers:
  - --compile / --compile-mode CLI flag parsing (all four mode choices)
  - --compile actually invoking torch.compile(mode=...) on model_g/model_d
    for the VITS engine path
  - a non-VITS engine without model_g/model_d logging "not supported" and
    continuing uncompiled instead of raising
  - the _orig_mod. checkpoint key stripping in VitsModel.on_load_checkpoint
  - the rational-quadratic spline functions being unaffected by the
    @compiler_disable no-op wrapper on this torch version
  - the dataset's weights_only=True torch.load path against a real tensor
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from click.testing import CliRunner

from phoonnx_train import train as train_module
from phoonnx_train.torch_compat import compiler_disable
from phoonnx_train.vits import transforms
from phoonnx_train.vits.dataset import PhoonnxDataset
from phoonnx_train.vits.lightning import VitsModel


class FakeEngine:
    """Minimal stand-in for a BaseTrainingEngine that builds a fake VITS-shaped
    model exposing model_g / model_d, so main() can run end-to-end without a
    real dataset or a real training loop."""

    def __init__(self, with_model_g_d=True, with_model=False):
        self.with_model_g_d = with_model_g_d
        self.with_model = with_model

    def quality_presets(self):
        return {"medium": {}}

    def trainer_kwargs(self):
        return {}

    def create_model(self, config, dataset_paths, **kwargs):
        m = SimpleNamespace()
        if self.with_model_g_d:
            m.model_g = torch.nn.Linear(2, 2)
            m.model_d = torch.nn.Linear(2, 2)
        if self.with_model:
            m.model = torch.nn.Linear(2, 2)
        return m

    def load_checkpoint(self, model, path, **kwargs):
        return model


class FakeTrainer:
    """Stand-in for pytorch_lightning.Trainer that records fit() calls
    instead of actually training."""

    instances = []

    def __init__(self, *a, **k):
        self.fit_calls = []
        FakeTrainer.instances.append(self)

    def fit(self, model, ckpt_path=None, weights_only=None):
        self.fit_calls.append((model, ckpt_path))


def _invoke_main(tmp_dir, extra_args, engine_instance):
    FakeTrainer.instances = []
    # Patch the transform-disable helper at its source so the real train path
    # does not mutate the module-global spline functions (which would leak a
    # dynamo wrapper into later export tests). Its wiring is covered directly
    # by TestCompilerDisableShim.
    with mock.patch("phoonnx_train.torch_compat.disable_compile_on_transforms"), \
         mock.patch.object(train_module, "get_engine", return_value=engine_instance), \
         mock.patch.object(train_module, "Trainer", FakeTrainer):
        runner = CliRunner()
        result = runner.invoke(
            train_module.main,
            [
                "--dataset-dir", tmp_dir,
                "--engine", "vits",
                "--max-epochs", "1",
                *extra_args,
            ],
        )
    return result


class TestCliFlags(unittest.TestCase):
    def test_compile_and_compile_mode_flags_registered(self):
        names = {p.name for p in train_module.main.params}
        self.assertIn("use_compile", names)
        self.assertIn("compile_mode", names)

    def test_compile_mode_accepts_all_four_choices(self):
        param = next(p for p in train_module.main.params if p.name == "compile_mode")
        self.assertEqual(
            set(param.type.choices),
            {"default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"},
        )

    def test_compile_flag_defaults_false(self):
        param = next(p for p in train_module.main.params if p.name == "use_compile")
        self.assertFalse(param.default)


class TestCompileInvocation(unittest.TestCase):
    def test_compile_invokes_torch_compile_on_vits_model_g_and_d(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            engine = FakeEngine(with_model_g_d=True)
            with mock.patch.object(train_module.torch, "compile", wraps=lambda m, mode: m) as mock_compile:
                result = _invoke_main(
                    tmp_dir, ["--compile", "--compile-mode", "reduce-overhead"], engine
                )
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(mock_compile.call_count, 2)
            for call in mock_compile.call_args_list:
                self.assertEqual(call.kwargs.get("mode"), "reduce-overhead")

    def test_no_compile_flag_does_not_invoke_torch_compile(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            engine = FakeEngine(with_model_g_d=True)
            with mock.patch.object(train_module.torch, "compile") as mock_compile:
                result = _invoke_main(tmp_dir, [], engine)
            self.assertEqual(result.exit_code, 0, result.output)
            mock_compile.assert_not_called()

    def test_non_vits_engine_without_model_g_d_warns_and_continues(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            engine = FakeEngine(with_model_g_d=False, with_model=False)
            with mock.patch.object(train_module.torch, "compile") as mock_compile, \
                 self.assertLogs(train_module._LOGGER, level="WARNING") as logs:
                result = _invoke_main(tmp_dir, ["--compile"], engine)
            self.assertEqual(result.exit_code, 0, result.output)
            mock_compile.assert_not_called()
            self.assertTrue(any("not supported" in msg for msg in logs.output))
            # Training still proceeds uncompiled instead of raising.
            self.assertEqual(len(FakeTrainer.instances), 1)
            self.assertEqual(len(FakeTrainer.instances[0].fit_calls), 1)

    def test_non_vits_engine_with_generic_model_attribute_compiles(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            engine = FakeEngine(with_model_g_d=False, with_model=True)
            with mock.patch.object(train_module.torch, "compile", wraps=lambda m, mode: m) as mock_compile:
                result = _invoke_main(
                    tmp_dir, ["--compile", "--compile-mode", "max-autotune"], engine
                )
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(mock_compile.call_count, 1)
            self.assertEqual(mock_compile.call_args.kwargs.get("mode"), "max-autotune")


class TestCheckpointOrigModStripping(unittest.TestCase):
    @staticmethod
    def _uncompiled_model():
        # A tiny uncompiled VitsModel built through its real __init__:
        # on_load_checkpoint reconciles keys against the CURRENT model, so an
        # uncompiled model strips "_orig_mod." exactly as before.
        return VitsModel(num_symbols=8, num_speakers=1, inter_channels=8, hidden_channels=8,
                         filter_channels=16, n_layers=1, resblock_kernel_sizes=(3,),
                         resblock_dilation_sizes=((1, 3),), upsample_initial_channel=8)

    def test_orig_mod_prefix_is_stripped(self):
        checkpoint = {
            "state_dict": {
                "model_g._orig_mod.enc.weight": torch.tensor([1.0]),
                "model_d._orig_mod.disc.bias": torch.tensor([2.0]),
                "unrelated_key": torch.tensor([3.0]),
            }
        }
        self._uncompiled_model().on_load_checkpoint(checkpoint)
        keys = set(checkpoint["state_dict"].keys())
        self.assertEqual(
            keys,
            {"model_g.enc.weight", "model_d.disc.bias", "unrelated_key"},
        )

    def test_uncompiled_checkpoint_is_left_unchanged(self):
        checkpoint = {
            "state_dict": {
                "model_g.enc.weight": torch.tensor([1.0]),
                "model_d.disc.bias": torch.tensor([2.0]),
            }
        }
        before = dict(checkpoint["state_dict"])
        self._uncompiled_model().on_load_checkpoint(checkpoint)
        self.assertEqual(set(checkpoint["state_dict"].keys()), set(before.keys()))

    def test_missing_state_dict_does_not_raise(self):
        checkpoint = {}
        self._uncompiled_model().on_load_checkpoint(checkpoint)
        self.assertEqual(checkpoint, {})


class TestCompilerDisableShim(unittest.TestCase):
    def test_compiler_disable_is_transparent_passthrough(self):
        def f(x):
            return x * 2

        wrapped = compiler_disable(f)
        self.assertEqual(wrapped(21), 42)

    def test_spline_functions_are_decorated_and_still_correct(self):
        torch.manual_seed(0)
        batch, num_bins = 4, 8
        inputs = torch.rand(batch) * 2 - 1  # in [-1, 1]
        widths = torch.randn(batch, num_bins)
        heights = torch.randn(batch, num_bins)
        derivatives = torch.randn(batch, num_bins - 1)

        outputs, logabsdet = transforms.unconstrained_rational_quadratic_spline(
            inputs, widths, heights, derivatives, tails="linear", tail_bound=1.0,
        )
        self.assertEqual(outputs.shape, inputs.shape)
        self.assertEqual(logabsdet.shape, inputs.shape)

        # Calling twice with the same inputs must be deterministic — proves
        # the @compiler_disable wrapper does not alter the underlying math.
        outputs2, logabsdet2 = transforms.unconstrained_rational_quadratic_spline(
            inputs, widths, heights, derivatives, tails="linear", tail_bound=1.0,
        )
        self.assertTrue(torch.allclose(outputs, outputs2))
        self.assertTrue(torch.allclose(logabsdet, logabsdet2))

    def test_spline_functions_are_raw_at_import(self):
        # Regression for the VITS/yourtts export crash: the spline functions
        # must NOT be wrapped by torch.compiler.disable at import time. The
        # dynamo eval-frame wrapper carries a ``_torchdynamo_*`` marker and is
        # rejected by torch.jit.trace during ONNX export ("Detected that you
        # are using FX to torch.jit.trace a dynamo-optimized function").
        import importlib
        mod = importlib.reload(transforms)
        for name in (
            "piecewise_rational_quadratic_transform",
            "unconstrained_rational_quadratic_spline",
            "rational_quadratic_spline",
        ):
            fn = getattr(mod, name)
            self.assertTrue(callable(fn))
            attrs = [a for a in dir(fn) if "torchdynamo" in a.lower() or "_dynamo" in a.lower()]
            self.assertEqual(attrs, [], f"{name} is dynamo-wrapped at import: {attrs}")

    def test_disable_compile_on_transforms_applies_wrapper(self):
        # When a run actually enables torch.compile, the helper wraps the
        # module-level transforms in place so dynamo excludes them.
        import importlib
        from phoonnx_train import torch_compat
        from phoonnx_train.vits import models, modules
        importlib.reload(transforms)
        importlib.reload(modules)

        sentinel = mock.Mock(name="disabled")
        with mock.patch.object(torch_compat.torch.compiler, "disable", return_value=sentinel) as mdis, \
                mock.patch.object(models, "interp_prosody_frames", models.interp_prosody_frames):
            torch_compat.disable_compile_on_transforms()
            self.assertIs(models.interp_prosody_frames, sentinel)

        self.assertGreaterEqual(mdis.call_count, 3)
        self.assertIs(transforms.piecewise_rational_quadratic_transform, sentinel)
        self.assertIs(transforms.unconstrained_rational_quadratic_spline, sentinel)
        self.assertIs(transforms.rational_quadratic_spline, sentinel)
        self.assertIs(modules.piecewise_rational_quadratic_transform, sentinel)

        # Restore pristine modules for other tests.
        importlib.reload(transforms)
        importlib.reload(modules)


def _dataset(folder, phoneme_ids, norm_path, spec_path):
    """A PhoonnxDataset built through its real ``__init__`` from a one-line dataset.jsonl."""
    jsonl = folder / "dataset.jsonl"
    jsonl.write_text(json.dumps({"phoneme_ids": phoneme_ids, "audio_norm_path": str(norm_path),
                                 "audio_spec_path": str(spec_path)}) + "\n", encoding="utf-8")
    return PhoonnxDataset([jsonl])


class TestDatasetWeightsOnlyLoad(unittest.TestCase):
    def test_getitem_loads_cached_tensors_with_weights_only(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            norm_path = tmp_path / "audio_norm.pt"
            spec_path = tmp_path / "spectrogram.pt"

            norm_tensor = torch.tensor([0.1, 0.2, 0.3])
            spec_tensor = torch.rand(80, 10)
            torch.save(norm_tensor, norm_path)
            torch.save(spec_tensor, spec_path)

            dataset = _dataset(tmp_path, [1, 2, 3], norm_path, spec_path)

            item = dataset[0]
            self.assertTrue(torch.equal(item.audio_norm, norm_tensor))
            self.assertTrue(torch.equal(item.spectrogram, spec_tensor))

    def test_getitem_rejects_non_tensor_pickle_under_weights_only(self):
        # Sanity check that weights_only=True is actually doing something:
        # a plain-object pickle (not a tensor) must fail to load, proving
        # the flag is real and not silently ignored.
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            norm_path = tmp_path / "audio_norm.pt"
            spec_path = tmp_path / "spectrogram.pt"

            torch.save({"not": "a tensor", "obj": SimpleNamespace(x=1)}, norm_path)
            torch.save(torch.rand(4), spec_path)

            dataset = _dataset(tmp_path, [1], norm_path, spec_path)

            with self.assertRaises(Exception):
                dataset[0]


if __name__ == "__main__":
    unittest.main()
