"""The parts of the x-vits recipe, its training engine and its scores that need no training run."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")
pytest.importorskip("librosa")

from click.testing import CliRunner  # noqa: E402

from phoonnx_train import quality_filter, train  # noqa: E402
from phoonnx_train.engines import get_engine  # noqa: E402
from phoonnx_train.engines.base import TrainingEngineConfig  # noqa: E402
from phoonnx_train.vits import wavfile  # noqa: E402
from phoonnx_train.xvits import fit_template, recipe  # noqa: E402
from phoonnx_train.xvits.score_prosody import compare  # noqa: E402
from tests.test_xvits_train_stages import SMALL  # noqa: E402


def _utt(dur, f0):
    """An alignment with one voiced pitch for each token and frame."""
    n = len(dur)
    return {"dur": np.array(dur), "lf0": np.log(f0), "vfrac": np.ones(n), "energy": np.arange(n, dtype=float),
            "f0": np.repeat(f0, dur)}


class ScoreTest(unittest.TestCase):
    def test_prosody_of_a_recording_against_itself_and_at_double_length(self):
        dur = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        f0 = np.linspace(100.0, 200.0, len(dur))
        ids = list(range(len(dur)))
        same = compare(_utt(dur, f0), _utt(dur, f0), ids, [], 0.01)
        self.assertAlmostEqual(same["dur_corr"], 1.0)
        self.assertAlmostEqual(same["f0_corr"], 1.0)
        self.assertEqual((same["dur_mae_ms"], same["f0_rmse_st"], same["rate_ratio"]), (0.0, 0.0, 1.0))
        slow = compare(_utt(dur, f0), _utt([2 * d for d in dur], f0), ids, [], 0.01)
        self.assertAlmostEqual(slow["rate_ratio"], 0.5)

    def _wavs(self, d):
        for name in ("a", "b"):
            wavfile.write(Path(d) / f"{name}.wav", 16000, np.zeros(1600, np.int16))

    def test_quality_scores_are_the_mean_mos_and_the_word_error_rate_over_all_words(self):
        heard = iter(["The cat sat town!", "no"])
        mos = iter([3.0, 4.0])
        with tempfile.TemporaryDirectory() as d, \
                mock.patch("importlib.util.find_spec", return_value=object()), \
                mock.patch.object(quality_filter, "utmos_score", lambda *a: next(mos)), \
                mock.patch.object(quality_filter, "get_asr_model",
                                  lambda: mock.Mock(recognize=lambda *a, **k: next(heard))):
            self._wavs(d)
            scores = recipe.score_quality(Path(d), {"a": "the cat sat down", "b": "No."})
        self.assertAlmostEqual(scores["utmos"], 3.5)
        self.assertAlmostEqual(scores["wer"], 1 / 5)  # one wrong word of five

    def test_missing_scorers_are_skipped_with_one_line(self):
        with tempfile.TemporaryDirectory() as d, mock.patch("importlib.util.find_spec", return_value=None), \
                self.assertLogs("xvits.recipe", "WARNING") as logs:
            self._wavs(d)
            self.assertEqual(recipe.score_quality(Path(d), {"a": "one"}), {})
        self.assertEqual(len(logs.output), 1)


class RecipeTest(unittest.TestCase):
    def test_preprocess_reads_text_as_the_base_voice_did(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "config.json"
            config.write_text(json.dumps({"audio": {"sample_rate": 16000}, "espeak": {"voice": "en-us"},
                                          "phoneme_id_map": {}}))
            args = recipe.preprocess_args(config)
        for option, value in (("--language", "en-us"), ("--phoneme-type", "espeak"), ("--sample-rate", 16000),
                              ("--prev-config", config)):
            self.assertEqual(args[args.index(option) + 1], value)
        self.assertIn("--keep-punctuation", args)  # a Piper config records nothing, and Piper keeps it

    def test_styles_become_speakers_in_name_order(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src"
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"num_speakers": 1}))
            (src / "dataset.jsonl").write_text("".join(
                json.dumps({"audio_path": f"/x/{stem}.wav"}) + "\n" for stem in ("sad_1", "happy_2")))
            dst, speakers = recipe.emotion_speaker_dataset(src, Path(d) / "dst", r"^([a-z]+)_")
            rows = [json.loads(line) for line in (Path(dst) / "dataset.jsonl").read_text().splitlines()]
            config = json.loads((Path(dst) / "config.json").read_text())
        self.assertEqual(speakers, ["happy", "sad"])
        self.assertEqual([r["speaker_id"] for r in rows], [1, 0])
        self.assertEqual((config["num_speakers"], config["speaker_id_map"]), (2, {"happy": 0, "sad": 1}))

    def test_a_whispered_style_is_unvoiced(self):
        utts = {f"{style}_{i}": {"dur": np.array([10, 10], np.int16), "vfrac": np.full(2, voiced, np.float32)}
                for style, voiced in (("happy", 0.8), ("neutral", 0.7), ("whisper", 0.05)) for i in range(2)}
        with tempfile.TemporaryDirectory() as d:
            torch.save({"utts": utts}, Path(d) / "p.pt")
            self.assertEqual(recipe.unvoiced_styles(str(Path(d) / "p.pt"), r"^([a-z]+)_"), ["whisper"])


class SharedNamesTest(unittest.TestCase):
    def test_the_names_that_modules_share_are_public(self):
        from phoonnx.engines.xvits import VOICELESS, VOWELS
        from phoonnx_train.engines.vits import VitsTrainingEngine, read_config_beside

        self.assertIn("a", VOWELS)
        self.assertIn("p", VOICELESS)
        for shared in (read_config_beside, VitsTrainingEngine.checkpoint_model, quality_filter.get_asr_model,
                       quality_filter.word_error_rate):
            self.assertFalse(shared.__name__.startswith("_"), shared.__name__)


class DataStageTest(unittest.TestCase):
    def _data_stage(self, d, lines, *options):
        """The recipe's data stage on a dataset of empty clips; returns the result and the processes it ran."""
        root = Path(d)
        (root / "dataset" / "wavs").mkdir(parents=True)
        for i in range(len(lines)):
            (root / "dataset" / "wavs" / f"u{i:02d}.wav").touch()
        (root / "dataset" / "metadata.csv").write_text("".join(f"u{i:02d}|{t}\n" for i, t in enumerate(lines)))
        (root / "base.ckpt").touch()
        (root / "config.json").write_text(json.dumps({"audio": {"sample_rate": 16000}, "espeak": {"voice": "en-us"}}))

        def preprocess(stage, module, *args):
            out = args[args.index("--output-dir") + 1]
            out.mkdir()
            (out / "dataset.jsonl").write_text("")
            (out / "config.json").write_text("{}")

        with mock.patch.object(recipe.Run, "sh", side_effect=preprocess) as sh:
            result = CliRunner().invoke(recipe.main, [
                "--dataset", str(root / "dataset"), "--base-ckpt", str(root / "base.ckpt"),
                "--out", str(root / "run"), "--until", "data", *options])
        return result, sh

    def test_a_dataset_smaller_than_the_held_out_set_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            result, sh = self._data_stage(d, ["a word"] * 19)
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("19 clips and the recipe holds out 20", result.output)
        sh.assert_not_called()

    def test_too_few_marked_words_are_refused_before_any_training(self):
        # 2 of the 6 training clips and the held-out clip have marks: 14 marked words to train on
        lines = ["*a a a a a a a*"] * 2 + ["a"] * 4 + ["*a a a*"]
        with tempfile.TemporaryDirectory() as d:
            dev = Path(d) / "dev.txt"
            dev.write_text("u06\n")
            result, sh = self._data_stage(d, lines, "--dev-list", str(dev))
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("14 marked words", result.output)
        self.assertIn("mark more words, or train with no marks: no --marked file, and no *word* marks "
                      "in metadata.csv", result.output)
        sh.assert_not_called()

    def test_a_dataset_as_large_as_the_held_out_set_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            result, sh = self._data_stage(d, ["a word"] * 20)
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("20 clips and the recipe holds out 20", result.output)
        sh.assert_not_called()

    def test_the_marked_word_limit_is_min_count(self):
        self.assertEqual(fit_template.MIN_COUNT, 15)
        for n_words, exit_code in ((fit_template.MIN_COUNT - 1, 2), (fit_template.MIN_COUNT, 0)):
            with self.subTest(n_words), tempfile.TemporaryDirectory() as d:
                dev = Path(d) / "dev.txt"
                dev.write_text("u01\n")
                marked = "*" + " ".join(["a"] * n_words) + "*"
                result, sh = self._data_stage(d, [marked, "a"], "--dev-list", str(dev))
                self.assertEqual(result.exit_code, exit_code, f"{result.output}{result.exception!r}")
                self.assertEqual(sh.called, exit_code == 0)


class StageInputTest(unittest.TestCase):
    def test_the_emphasis_features_follow_a_change_of_the_marks(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for split, name in (("train", "a"), ("dev", "b")):
                (root / split).mkdir()
                (root / split / "dataset.jsonl").write_text(
                    json.dumps({"audio_path": f"/x/{name}.wav", "phoneme_ids": [1, 2]}) + "\n")
            data = {"marks": str(root / "marks.csv"), "config": "config.json",
                    "train": str(root / "train"), "dev": str(root / "dev")}
            run = mock.Mock(d=lambda stage: root)
            features = lambda text, voice: ([1, 2], np.full((3, 2), text.count("*"), np.float32))
            with mock.patch.object(recipe, "VoiceText"), mock.patch.object(recipe, "tonic_features", features):
                for marked, expected in (("*one* two", 2), ("*one* *two*", 4)):
                    (root / "marks.csv").write_text(f"a|{marked}\n")
                    saved = torch.load(recipe.build_emphasis_db(run, data), weights_only=False)
                    self.assertEqual(saved["emphasis"]["a"][0, 0], expected)

    def test_the_voice_stage_writes_the_frame_prosody_choice_into_the_dataset_config(self):
        for flag in (True, False):
            with self.subTest(flag), tempfile.TemporaryDirectory() as d:
                (Path(d) / "config.json").write_text("{}")
                run = mock.Mock()
                run.done.return_value = None
                run.a = SimpleNamespace(emotion_speakers=False, frame_prosody=flag, voice_epochs=1)
                with mock.patch.object(recipe, "last_ckpt", return_value="voice.ckpt"):
                    recipe.stage_voice(run, {"train_dataset": d}, {"ckpt": "base.ckpt"})
                config = json.loads((Path(d) / "config.json").read_text())
                self.assertIs(config["engine_params"]["prosody_frame"], flag)


def _dataset(d, **config):
    (Path(d) / "config.json").write_text(json.dumps(config))
    (Path(d) / "dataset.jsonl").write_text(json.dumps(
        {"phoneme_ids": [1, 2], "audio_norm_path": "a", "audio_spec_path": "b"}) + "\n")


def _save(model, path):
    """A checkpoint as Lightning writes it."""
    torch.save({"pytorch-lightning_version": pl.__version__, "hyper_parameters": dict(model.hparams),
                "state_dict": model.state_dict()}, path)
    return path


class EngineTest(unittest.TestCase):
    def _model(self, prosody, num_speakers=1, **extra):
        with tempfile.TemporaryDirectory() as d:
            _dataset(d, **({"prosody": prosody} if prosody else {}))
            config = TrainingEngineConfig(num_symbols=10, num_speakers=num_speakers, extra={**SMALL, **extra})
            return get_engine("xvits").create_model(config, [Path(d)])

    def test_the_prosody_channels_of_the_dataset_condition_the_model(self):
        model = self._model({"channels": 4})
        self.assertEqual(model.model_g.prosody_enc[0].in_channels, 4)
        self.assertIsNotNone(model.model_g.prosody_frame)
        self.assertIsNone(self._model({"channels": 3}, prosody_frame=False).model_g.prosody_frame)

    def test_speakers_start_from_the_single_speaker_voice_with_zero_conditioning(self):
        single = self._model({"channels": 4})
        multi = self._model({"channels": 4}, num_speakers=2, gin_channels=16)
        self.assertTrue(multi.model_g.dp.cond.weight.abs().sum() > 0)
        with tempfile.TemporaryDirectory() as d:
            get_engine("xvits").load_checkpoint(multi, _save(single, Path(d) / "single.ckpt"),
                                                resume_from_single_speaker_checkpoint=True)
        for layer in (multi.model_g.dp.cond, multi.model_g.dec.cond):
            self.assertEqual(float(layer.weight.abs().sum()), 0.0)
        torch.testing.assert_close(multi.model_g.enc_p.emb.weight, single.model_g.enc_p.emb.weight)

    def test_a_dataset_without_prosody_is_refused(self):
        with self.assertRaisesRegex(ValueError, "make_dataset"):
            self._model(None)


class WeightsOnlyTest(unittest.TestCase):
    def test_weights_only_without_a_checkpoint_says_that_it_has_no_effect(self):
        with tempfile.TemporaryDirectory() as d:
            _dataset(d, num_symbols=10, engine_params={k: v for k, v in SMALL.items() if k != "batch_size"})
            with mock.patch.object(train, "Trainer"), self.assertLogs("phoonnx_train", "WARNING") as logs:
                result = CliRunner().invoke(train.main, ["--dataset-dir", d, "--default-root-dir", d,
                                                         "--weights-only"], catch_exceptions=False)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("--weights-only has no effect without --resume-from-checkpoint", "\n".join(logs.output))

    def test_weights_only_starts_the_training_state_again(self):
        with tempfile.TemporaryDirectory() as d:
            _dataset(d, num_symbols=10, engine_params={k: v for k, v in SMALL.items() if k != "batch_size"})
            checkpoint = str(Path(d) / "base.ckpt")
            _save(get_engine("vits").create_model(TrainingEngineConfig(num_symbols=10, extra=dict(SMALL)),
                                                  [Path(d)]), checkpoint)
            for flags, resumed in (([], checkpoint), (["--weights-only"], None)):
                with mock.patch.object(train, "Trainer") as trainer, \
                        self.assertLogs("phoonnx_train", "INFO") as logs:
                    result = CliRunner().invoke(train.main, ["--dataset-dir", d, "--default-root-dir", d,
                                                             "--resume-from-checkpoint", checkpoint, *flags],
                                                catch_exceptions=False)
                self.assertNotIn("has no effect", "\n".join(logs.output))
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(trainer.return_value.fit.call_args.kwargs["ckpt_path"], resumed)


if __name__ == "__main__":
    unittest.main()
