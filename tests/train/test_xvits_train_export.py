"""The x-vits recipe on a tiny synthetic dataset, through export, loaded and run by ``TTSVoice``.

The text and ids are those of ``phoonnx_train.preprocess``; the audio is a synthetic tone.
``BundleTest``, the style gain test and ``InterpTest`` are ported from ``tests/test_xvits.py``
of x-vits (MIT, commit ae1afdf).
"""
import importlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import onnxruntime
import pytest

torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")
pytest.importorskip("librosa")
pytest.importorskip("onnx")

from click.testing import CliRunner  # noqa: E402

from phoonnx.config import SynthesisConfig  # noqa: E402
from phoonnx.engines.xvits import XVitsAdapter  # noqa: E402
from phoonnx.voice import TTSVoice  # noqa: E402
from phoonnx_train import export_onnx  # noqa: E402
from phoonnx_train.vits import wavfile  # noqa: E402
from phoonnx_train.vits.models import interp_prosody_frames  # noqa: E402
from phoonnx_train.xvits import fit_template, recipe, train_dp_style, train_predictor  # noqa: E402
from phoonnx_train.xvits.bundle import Bundle  # noqa: E402
from phoonnx_train.xvits.export import interp_prosody_frames_onnx, verify_export  # noqa: E402
from tests.train.test_xvits_train_stages import SMALL, _add_audio, _preprocess, _tone, _voice  # noqa: E402

WORDS = ["banana", "tomato", "computer", "tomorrow"]
STYLES = ["happy", "neutral"]
STEMS = [f"{STYLES[i % 2]}_{i:02d}" for i in range(16)]
SENTENCES = [f"We *saw* a *{WORDS[i % 4]}* near the *house* today." for i in range(16)]


class BundleTest(unittest.TestCase):
    def test_roundtrip_and_synth_args(self):
        with tempfile.TemporaryDirectory() as d:
            b = Bundle(name="v", config="c.json", voice="v.ckpt", predictor="p.pt", durations="d.pt",
                       prominence="s.pt", template="t.json", styles=["happy", "sad"])
            q = Bundle.load(b.save(Path(d) / "xvits.json"))
            self.assertEqual(q.styles, ["happy", "sad"])
            self.assertTrue(Path(q.voice).is_absolute())  # relative paths resolve next to xvits.json
            a = q.synth_args(style="happy", emphasis="predicted")
            self.assertIn("--prominence-student", a)
            self.assertEqual(a[a.index("--pp-temperature") + 1], "0.8,0.9,1.0")  # per-style temperature
            self.assertEqual(a[a.index("--noise-scale-w") + 1], "0.4")           # style SDP defaults
            self.assertNotIn("--pp-unvoiced-styles", a)
            self.assertNotIn("--prominence-student", q.synth_args(emphasis="marked"))
            self.assertNotIn("--emphasis-template", q.synth_args(emphasis="none"))
            w = Bundle(name="v", config="c", voice="v", predictor="p", styles=["whisper"],
                       defaults={"unvoiced_styles": ["whisper"]}).synth_args(style="label")
            self.assertEqual(w[w.index("--pp-unvoiced-styles") + 1], "whisper")

    def test_style_gain_and_speakers(self):
        self.assertEqual(recipe.parse_style_gain("whisper=-16, sleepy=-4"), {"whisper": -16.0, "sleepy": -4.0})
        b = Bundle(name="v", config="c", voice="v", predictor="p", styles=["angry", "whisper"],
                   speakers=["angry", "whisper"], defaults={"style_gain_db": {"whisper": -16.0}})
        a = b.synth_args(style="label")
        self.assertEqual(a[a.index("--style-speakers") + 1], "angry,whisper")
        self.assertEqual(a[a.index("--style-gain") + 1], "whisper=-16.0")


class InterpTest(unittest.TestCase):
    def test_vectorised_matches_reference(self):
        g = torch.Generator().manual_seed(0)
        for _ in range(5):
            t = int(torch.randint(2, 30, (1,), generator=g))
            pros = torch.randn(1, 3, t, generator=g)
            pros[:, 1] = (torch.rand(1, t, generator=g) > 0.4).float()
            w = torch.randint(0, 5, (1, 1, t), generator=g).float()
            nf = max(1, int(w.sum()))
            self.assertTrue(torch.allclose(interp_prosody_frames(pros, w, nf),
                                           interp_prosody_frames_onnx(pros, w, nf), atol=1e-5))


def _audio(voice, text, **extra):
    chunks = voice.synthesize(text, SynthesisConfig(extra=extra))
    return np.concatenate([c.audio_float_array for c in chunks])


def _in_process(run, stage, module, *args):
    imported = importlib.import_module(module)
    command = imported.cli if module == "phoonnx_train.preprocess" else imported.main
    result = CliRunner().invoke(command, [str(a) for a in args], catch_exceptions=False)
    assert result.exit_code == 0, f"[{stage}] {module}: {result.output}"


class RecipeExportTest(unittest.TestCase):
    """One run of every stage: two styles, each also a speaker of the voice."""

    def _run(self, command, *args):
        result = CliRunner().invoke(command, [str(a) for a in args], catch_exceptions=False)
        self.assertEqual(result.exit_code, 0, result.output)
        return result

    def test_recipe_to_loaded_voice(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dataset = root / "dataset"
            (dataset / "wavs").mkdir(parents=True)
            noise = np.random.default_rng(0)
            for i, stem in enumerate(STEMS):
                # with this level and noise floor, preprocessing's silence detector keeps the whole tone
                audio = _tone(150 + i)[0].numpy() * 1.5
                audio = np.clip(audio + 0.0005 * noise.standard_normal(len(audio)), -1, 1)
                wavfile.write(dataset / "wavs" / f"{stem}.wav", 22050, (audio * 32767).astype(np.int16))
            (dataset / "metadata.csv").write_text(
                "".join(f"{s}|{t}\n" for s, t in zip(STEMS, SENTENCES)), encoding="utf-8")
            dev = root / "dev.txt"
            dev.write_text("\n".join(STEMS[:4]), encoding="utf-8")

            # the base voice: a VITS checkpoint and the config of its symbols
            base_data, rows = _preprocess(root / "base", [s.replace("*", "") for s in SENTENCES[:8]])
            _add_audio(rows)
            (base_data / "dataset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            base_config = base_data / "config.json"
            num_symbols = json.loads(base_config.read_text(encoding="utf-8"))["num_symbols"]
            base = _voice(base_data / "dataset.jsonl", num_symbols, root / "base.ckpt")

            out = root / "run"
            args = ["--dataset", dataset, "--base-ckpt", base, "--base-config", base_config, "--out", out,
                    "--name", "tiny", "--style-regex", r"^([a-z]+)_", "--emotion-speakers", "--dev-list", dev,
                    "--style-gain", "happy=-6", "--ft-epochs", 1, "--voice-epochs", 1, "--predictor-steps", 2,
                    "--durations-steps", 20, "--prominence-steps", 2, "--batch-size", 12, "--quality", "x-low",
                    "--cpu", "--num-workers", 0, "--cpu-workers", 1, "--no-mos", "--export"]
            self._run(recipe.main, *args, "--until", "data")
            # the recipe trains the quality presets; a test voice is far smaller
            train_config = out / "00_data" / "train" / "config.json"
            config = json.loads(train_config.read_text(encoding="utf-8"))
            config["engine_params"] = {k: v for k, v in SMALL.items() if k not in ("batch_size", "num_workers")}
            train_config.write_text(json.dumps(config), encoding="utf-8")
            # the data stage ran the recipe's own processes; the other stages run in this one, to
            # spare a dozen imports of torch
            with mock.patch.object(recipe.Run, "sh", _in_process):
                self._run(recipe.main, *args)

            report = json.loads((out / "09_eval" / "done.json").read_text())
            self.assertEqual(sorted(k for k in report if k != "report"), ["baseline", "x-vits"])
            bundle = Bundle.load(out / "08_bundle" / "xvits.json")
            self.assertEqual((bundle.styles, bundle.speakers), (STYLES, STYLES))

            folder = out / "10_export" / "onnx"
            self.assertEqual(
                sorted(p.name for p in folder.iterdir()),
                sorted(["encoder.onnx", "acoustic.onnx", "predictor.onnx", "durations.onnx", "prominence.onnx",
                        "dp_cond.npz", "speakers.npz", "emphasis_template.json", "runtime.json", "config.json"]))
            runtime = json.loads((folder / "runtime.json").read_text())
            self.assertEqual((runtime["speakers"], runtime["durations_styles"], runtime["sample_rate"]),
                             (STYLES, STYLES, 22050))
            self.assertEqual(runtime["defaults"]["style_gain_db"], {"happy": -6.0})
            # the keys and the graph inputs of the published voices (hf.co/fdemelo/x-vits)
            self.assertEqual(sorted(runtime), [
                "config", "defaults", "durations_styles", "files", "frame_prosody", "hop_length",
                "inter_channels", "name", "predictor", "sample_rate", "speakers", "text_channels"])
            self.assertEqual(sorted(runtime["predictor"]), ["n_targets", "stats", "styles", "token_feats"])
            self.assertEqual(runtime["hop_length"], 256)
            self.assertEqual(runtime["files"], {
                "encoder": "encoder.onnx", "durations": "durations.onnx", "acoustic": "acoustic.onnx",
                "predictor": "predictor.onnx", "prominence": "prominence.onnx", "dp_cond": "dp_cond.npz",
                "speakers": "speakers.npz", "template": "emphasis_template.json"})
            for graph, (inputs, outputs) in {
                    "encoder": (["ids", "lengths"], ["x", "x_mask"]),
                    "predictor": (["x_t", "mask", "cond", "t", "style"], ["v"]),
                    "durations": (["x", "x_mask", "z", "h_add"], ["logw"]),
                    "acoustic": (["x", "x_mask", "prosody", "w_ceil", "noise", "spk"], ["audio"]),
                    "prominence": (["x", "x_mask"], ["logits"])}.items():
                session = onnxruntime.InferenceSession(str(folder / f"{graph}.onnx"),
                                                       providers=["CPUExecutionProvider"])
                self.assertEqual(([i.name for i in session.get_inputs()], [o.name for o in session.get_outputs()]),
                                 (inputs, outputs), graph)

            voice = TTSVoice.load(folder / "encoder.onnx", folder / "config.json")
            self.assertIsInstance(voice.adapter, XVitsAdapter)
            self.assertEqual(voice.config.sample_rate, 22050)
            for text, extra in (("We saw a tomato today.", {"style": "happy"}),
                                ("We saw a *tomato* today.", {})):
                first, second = (_audio(voice, text, seed=7, **extra) for _ in range(2))
                self.assertGreater(len(first), 0)
                self.assertTrue(np.isfinite(first).all())
                np.testing.assert_array_equal(first, second)

            # the ONNX voice against PyTorch, with upstream's tolerance of 5e-2
            verify_export(folder, bundle, "Hello there, this is a test.", tol=5e-2)

    def test_voice_without_styles_exports_through_the_engine(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sentences = [s.replace("*", "") for s in SENTENCES[:8]]
            data, rows = _preprocess(root, sentences)
            _add_audio(rows)
            for row in rows:
                row["prosody"] = [[0.0, 1.0, 0.0, 0.0]] * len(row["phoneme_ids"])
            (data / "dataset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            config = data / "config.json"
            num_symbols = json.loads(config.read_text(encoding="utf-8"))["num_symbols"]
            checkpoint = _voice(data / "dataset.jsonl", num_symbols, root / "voice.ckpt",
                                prosody_channels=4, prosody_frame=True)

            prosody = root / "prosody.pt"
            utts = {}
            for row in rows:
                n = len(row["phoneme_ids"])
                ramp = np.linspace(-0.1, 0.1, n).astype(np.float32)
                utts[Path(row["audio_path"]).stem] = {
                    "dur": np.full(n, 4, np.int16), "lf0": 5.0 + ramp, "vfrac": np.ones(n, np.float32),
                    "energy": ramp, "tilt": ramp}
            torch.save({"utts": utts, "stats": {
                "lf0_mean": 5.0, "lf0_std": 0.2, "energy_mean": 0.0, "energy_std": 1.0, "tilt_mean": 0.0,
                "tilt_std": 1.0, "tilt_voiced": True, "sample_rate": 22050, "hop": 256}}, prosody)
            held = root / "eval.jsonl"
            held.write_text(json.dumps({"utt": "u00", "phoneme_ids": rows[0]["phoneme_ids"]}) + "\n")
            train = root / "train.jsonl"
            train.write_text("".join(json.dumps(r) + "\n" for r in rows[1:]), encoding="utf-8")
            self._run(train_predictor.main, "--checkpoint", checkpoint, "--prosody", prosody, "--dataset", train,
                      "--eval-set", held, "--out-dir", root / "predictor", "--steps", 1, "--batch-size", 4,
                      "--hidden", 32, "--wn-layers", 2, "--attn-layers", 1, "--device", "cpu")
            template = root / "template.json"
            marked = root / "marked.csv"
            marked.write_text("".join(Path(r["audio_path"]).stem + "|" + re.sub(r"(\w+)", r"*\1*", s) + "\n"
                                      for r, s in zip(rows, sentences)), encoding="utf-8")
            self._run(fit_template.main, "--prosody", prosody, "--dataset", data / "dataset.jsonl",
                      "--config", config, "--marked", marked, "--out", template)
            bundle = Bundle(name="plain", config=str(config), voice=str(checkpoint),
                            predictor=str(root / "predictor" / "best.pt"), template=str(template)
                            ).save(root / "xvits.json")

            folder = root / "export"
            self._run(export_onnx.cli, checkpoint, "--config", config, "--engine", "xvits",
                      "--output-dir", folder, "--bundle", bundle)
            self.assertFalse((folder / "speakers.npz").exists() or (folder / "dp_cond.npz").exists())
            voice = TTSVoice.load(folder / "encoder.onnx", folder / "config.json")
            audio = _audio(voice, "We saw a *tomato* today.", seed=1)
            self.assertTrue(len(audio) > 0 and np.isfinite(audio).all())
            verify_export(folder, Bundle.load(bundle), "Hello there, this is a test.")

    def _styled_export(self, root, speakers, emphasis=False):
        """A voice with eight styles, one for each clip, exported; *speakers* gives each style an embedding
        and *emphasis* gives the duration predictor its emphasis input."""
        data, rows = _preprocess(root, [s.replace("*", "") for s in SENTENCES[:8]])
        _add_audio(rows)
        utts = {}
        for i, row in enumerate(rows):
            n = len(row["phoneme_ids"])
            row["prosody"] = [[0.0, 1.0, 0.0, 0.0]] * n
            if speakers:
                row["speaker_id"] = i
            ramp = np.linspace(-0.1, 0.1, n).astype(np.float32)
            utts[Path(row["audio_path"]).stem] = {
                "dur": np.full(n, 4, np.int16), "lf0": 5.0 + ramp, "vfrac": np.ones(n, np.float32),
                "energy": ramp, "tilt": ramp}
        (data / "dataset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        config = data / "config.json"
        num_symbols = json.loads(config.read_text(encoding="utf-8"))["num_symbols"]
        checkpoint = _voice(data / "dataset.jsonl", num_symbols, root / "voice.ckpt", prosody_channels=4,
                            prosody_frame=True, **(dict(num_speakers=8, gin_channels=16) if speakers else {}))
        prosody = root / "prosody.pt"
        torch.save({"utts": utts, "stats": {
            "lf0_mean": 5.0, "lf0_std": 0.2, "energy_mean": 0.0, "energy_std": 1.0, "tilt_mean": 0.0,
            "tilt_std": 1.0, "tilt_voiced": True, "sample_rate": 22050, "hop": 256}}, prosody)
        held = root / "eval.jsonl"
        held.write_text(json.dumps({"utt": "u00", "phoneme_ids": rows[0]["phoneme_ids"]}) + "\n")
        train = root / "train.jsonl"
        train.write_text("".join(json.dumps(r) + "\n" for r in rows[1:]), encoding="utf-8")
        names = ",".join(str(i) for i in range(8))
        common = ["--checkpoint", checkpoint, "--prosody", prosody, "--dataset", train, "--eval-set", held,
                  "--batch-size", 4, "--device", "cpu", "--style-regex", r"(\d)$", "--steps", 1]
        self._run(train_predictor.main, *common, "--out-dir", root / "predictor", "--hidden", 32,
                  "--wn-layers", 2, "--attn-layers", 1)
        extra = []
        if emphasis:
            torch.save({"emphasis": {utt: np.zeros((3, len(v["dur"])), np.float32) for utt, v in utts.items()}},
                       root / "emphasis.pt")
            extra = ["--emphasis", root / "emphasis.pt"]
        self._run(train_dp_style.main, *common, "--out-dir", root / "durations", "--val-every", 1, *extra,
                  *(["--style-speakers", names] if speakers else []))
        # the style duration predictor gets a speaker layer that is not the voice's own
        durations = root / "durations" / "last.pt"
        trained = torch.load(durations, weights_only=True)
        if speakers:
            trained["dp"]["cond.weight"] += 0.01
            torch.save(trained, durations)
        bundle = Bundle(name="styled", config=str(config), voice=str(checkpoint),
                        predictor=str(root / "predictor" / "best.pt"), durations=str(durations),
                        styles=names.split(","), speakers=names.split(",") if speakers else None
                        ).save(root / "xvits.json")
        folder = root / "export"
        self._run(export_onnx.cli, checkpoint, "--config", config, "--engine", "xvits",
                  "--output-dir", folder, "--bundle", bundle)
        return folder, Bundle.load(bundle), checkpoint, trained

    def test_a_voice_with_styles_and_no_style_speakers_has_no_speakers_file(self):
        with tempfile.TemporaryDirectory() as d:
            folder, *_ = self._styled_export(Path(d), speakers=False)
            self.assertTrue((folder / "dp_cond.npz").exists())
            self.assertFalse((folder / "speakers.npz").exists())

    def test_verify_compares_the_arrays_with_the_checkpoints(self):
        with tempfile.TemporaryDirectory() as d:
            folder, bundle, checkpoint, trained = self._styled_export(Path(d), speakers=True)
            voice = torch.load(checkpoint, weights_only=False)["state_dict"]
            emb = voice["model_g.emb_g.weight"].numpy()
            weight, bias = (trained["dp"][f"cond.{k}"].numpy() for k in ("weight", "bias"))
            with np.load(folder / "speakers.npz") as speakers, np.load(folder / "dp_cond.npz") as cond:
                np.testing.assert_allclose(speakers["g"], emb, atol=1e-6)
                # the speaker embedding through the speaker layer of the style duration predictor
                np.testing.assert_allclose(speakers["dp_g"], emb @ weight[:, :, 0].T + bias, atol=1e-5)
                np.testing.assert_allclose(cond["style"], trained["style"]["style.weight"].numpy(), atol=1e-6)
            verify_export(folder, bundle, "Hello there, this is a test.")
            for file, name in (("speakers.npz", "g"), ("speakers.npz", "dp_g"), ("dp_cond.npz", "style")):
                right = (folder / file).read_bytes()
                with np.load(folder / file) as arrays:
                    wrong = dict(arrays)
                wrong[name] = wrong[name][::-1]
                np.savez(folder / file, **wrong)
                with self.assertRaisesRegex(AssertionError, f"{file}: {name} does not match"):
                    verify_export(folder, bundle, "Hello there, this is a test.")
                (folder / file).write_bytes(right)

    def test_verify_compares_the_emphasis_arrays_with_the_checkpoints(self):
        with tempfile.TemporaryDirectory() as d:
            folder, bundle, *_ = self._styled_export(Path(d), speakers=False, emphasis=True)
            verify_export(folder, bundle, "Hello there, this is a test.")
            right = (folder / "dp_cond.npz").read_bytes()
            for name in ("emph_w", "emph_b"):
                with self.subTest(name):
                    with np.load(folder / "dp_cond.npz") as arrays:
                        wrong = dict(arrays)
                    wrong[name] = wrong[name] + 1e-3
                    np.savez(folder / "dp_cond.npz", **wrong)
                    with self.assertRaisesRegex(AssertionError, f"dp_cond.npz: {name} does not match"):
                        verify_export(folder, bundle, "Hello there, this is a test.")
                    (folder / "dp_cond.npz").write_bytes(right)

    def test_export_without_a_bundle_names_the_stage(self):
        with tempfile.TemporaryDirectory() as d:
            checkpoint = Path(d) / "voice.ckpt"
            checkpoint.touch()
            result = CliRunner().invoke(export_onnx.cli, [str(checkpoint), "--config", str(checkpoint),
                                                          "--engine", "xvits", "--output-dir", d])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("'bundle' stage", result.output)


if __name__ == "__main__":
    unittest.main()
