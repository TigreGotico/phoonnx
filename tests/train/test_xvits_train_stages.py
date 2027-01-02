"""The x-vits stages on a dataset that phoonnx preprocessing wrote.

The text and ids are those of ``phoonnx_train.preprocess``; the audio is a synthetic tone.
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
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

from phoonnx_train import preprocess  # noqa: E402
from phoonnx_train.vits import wavfile  # noqa: E402
from phoonnx_train.vits.lightning import VitsModel  # noqa: E402
from phoonnx_train.vits.mel_processing import spectrogram_torch  # noqa: E402
from phoonnx_train.xvits import (extract, fit_template, make_dataset, synthesize, train_dp_style,  # noqa: E402
                                 train_predictor, train_prominence)
from phoonnx_train.xvits.emphasis import emphasis_features, emphasis_vector, tonic_features  # noqa: E402
from phoonnx_train.xvits.text import VoiceText  # noqa: E402

SENTENCES = ["Hello there, how are you in the morning?", "We walked to the market in the city."]


def _preprocess(root, sentences, *options):
    """``phoonnx_train.preprocess`` over an LJSpeech folder, without audio."""
    source = root / "source"
    (source / "wavs").mkdir(parents=True)
    lines = []
    for i, text in enumerate(sentences):
        (source / "wavs" / f"u{i:02d}.wav").touch()
        lines.append(f"u{i:02d}|{text}")
    (source / "metadata.csv").write_text("\n".join(lines), encoding="utf-8")
    result = CliRunner().invoke(preprocess.cli, [
        "-i", str(source), "-o", str(root / "data"), "-l", "en-us", "--phoneme-type", "espeak",
        "--sample-rate", "22050", "--single-speaker", "--skip-audio", "--max-workers", "1", *options])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in (root / "data" / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    return root / "data", sorted(rows, key=lambda r: Path(r["audio_path"]).stem)


ROOT = Path(__file__).resolve().parents[2]


def _start_extract(root, program, rows=1):
    """The extract step over ``rows`` rows of one tone, in a process group of its own.

    ``program`` is what the interpreter runs. The output goes to ``root/log``.
    """
    torch.save(_tone(100), root / "a.pt")
    (root / "config.json").write_text(json.dumps({"audio": {"sample_rate": 22050}}))
    (root / "dataset.jsonl").write_text("".join(
        json.dumps({"audio_path": f"/x/{i}.wav", "audio_norm_path": str(root / "a.pt")}) + "\n" for i in range(rows)))
    command = [sys.executable, *program, "--dataset-dir", str(root), "--checkpoint", str(root / "none.ckpt"),
               "--max-workers", "2"]
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    with open(root / "log", "w") as log:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": path},
                                start_new_session=True)


def _extract_in_a_subprocess(root, program):
    """Exit code and output of the extract step; the test fails after 60 s."""
    process = _start_extract(root, program)
    try:
        code = process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise AssertionError("the extract step did not end in 60 s") from None
    return code, (root / "log").read_text()


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# a worker that the system kills during a row, as the out-of-memory killer does
KILLED_WORKER = """
import os
import signal
import sys

from phoonnx_train.xvits import extract


def no_model(checkpoint, sr, f0_range):
    pass


def killed(row):
    os.kill(os.getpid(), signal.SIGKILL)


if __name__ == "__main__":
    extract._init, extract._work = no_model, killed
    extract.main(sys.argv[1:])
"""


# workers that stay in a row; the model is not loaded, so the real initializer runs
SLOW_WORKER = """
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from phoonnx_train.xvits import extract

extract.load_model = lambda checkpoint: SimpleNamespace(model_g=None)


def slow(row):
    (Path(__file__).parent / f"worker-{os.getpid()}").touch()
    time.sleep(600)


if __name__ == "__main__":
    extract._work = slow
    extract.main(sys.argv[1:])
"""


class TextTest(unittest.TestCase):
    def test_ids_are_those_of_preprocessing(self):
        for casing in ("ignore", "upper"):
            with self.subTest(casing), tempfile.TemporaryDirectory() as d:
                data, rows = _preprocess(Path(d), SENTENCES, "--text-casing", casing)
                voice = VoiceText(data / "config.json")
                for row in rows:
                    self.assertEqual(voice.ids(row["text"]), row["phoneme_ids"])
                    self.assertEqual(voice.read(row["text"])[0], row["phoneme_ids"])

    def test_held_out_ids_are_those_of_preprocessing_after_a_fine_tune(self):
        """As the recipe: two runs with the base voice; a held-out phone is in neither set."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base, _ = _preprocess(root / "base", SENTENCES)
            train, _ = _preprocess(root / "train", SENTENCES, "--prev-config", str(base / "config.json"))
            dev, rows = _preprocess(root / "dev", ["go in the car"], "--prev-config", str(base / "config.json"))
            config = train / "config.json"
            written = config.read_bytes()
            self.assertNotIn("ɡ", json.loads(written)["phoneme_counts"])
            voice = VoiceText(config)
            ids, words = voice.read(rows[0]["text"])
            self.assertEqual(config.read_bytes(), written)
        self.assertEqual([voice.id_to_symbol[i] for i, w in zip(ids, words) if w == 0 and i != voice.pad_id][0], "ɡ")
        self.assertEqual(ids, rows[0]["phoneme_ids"])

    def test_a_phone_outside_the_map_is_left_out_as_preprocessing_leaves_it(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base, _ = _preprocess(root / "base", SENTENCES)
            config = json.loads((base / "config.json").read_text(encoding="utf-8"))
            del config["phoneme_id_map"]["ɡ"]
            (base / "config.json").write_text(json.dumps(config), encoding="utf-8")
            data, rows = _preprocess(root / "dev", ["go in the car"], "--prev-config", str(base / "config.json"))
            voice = VoiceText(data / "config.json")
        self.assertEqual(voice.read(rows[0]["text"])[0], rows[0]["phoneme_ids"])

    def test_each_token_has_the_word_it_came_from(self):
        with tempfile.TemporaryDirectory() as d:
            data, _ = _preprocess(Path(d), SENTENCES)
            voice = VoiceText(data / "config.json")
        ids, words = voice.read("go in the car")
        self.assertEqual(len(ids), len(words))
        self.assertEqual((words[0], words[-1]), (-1, -1))  # BOS and EOS
        self.assertEqual(sorted(set(words) - {-1}), [0, 1, 2, 3])
        symbols_of = [[voice.id_to_symbol[i] for i, w in zip(ids, words) if w == word and i != voice.pad_id]
                      for word in range(4)]
        self.assertEqual(symbols_of[3][0], "k")  # "car", after the merged "in the"
        self.assertEqual(symbols_of[0][0], "ɡ")

    def test_emphasis_features_cover_the_marked_word(self):
        with tempfile.TemporaryDirectory() as d:
            data, _ = _preprocess(Path(d), SENTENCES)
            voice = VoiceText(data / "config.json")
        text = "go *to* the car"
        ids, words = voice.read("go to the car")
        inside = np.array(words) == 1
        for features in (emphasis_vector, emphasis_features, tonic_features):
            got_ids, f = features(text, voice)
            self.assertEqual(got_ids, ids)
            on = np.atleast_2d(f)[0]
            np.testing.assert_array_equal(on, inside.astype(np.float32))


def _tone(frames):
    t = np.arange(frames * 256) / 22050
    phase = 2 * np.pi * np.cumsum(150 + 30 * np.sin(2 * np.pi * 1.3 * t)) / 22050
    wave = sum(np.sin(k * phase) / k for k in range(1, 20))
    return torch.from_numpy((0.2 * wave).astype(np.float32)).unsqueeze(0)


def _add_audio(rows):
    for i, row in enumerate(rows):
        frames = 4 * len(row["phoneme_ids"]) + i
        norm = Path(row["audio_path"]).with_suffix(".pt")
        spec = norm.with_suffix(".spec.pt")
        audio = _tone(frames)
        torch.save(audio, norm)
        torch.save(spectrogram_torch(audio, 1024, 22050, 256, 1024, center=False).squeeze(0), spec)
        row.update(audio_norm_path=str(norm), audio_spec_path=str(spec))


SMALL = dict(hidden_channels=32, inter_channels=32, filter_channels=64, n_layers=1, upsample_initial_channel=32,
             segment_size=8192, batch_size=2, num_workers=0, validation_split=0.0, num_test_examples=1)


def _voice(dataset, num_symbols, path, num_speakers=1, **kwargs):
    """A tiny voice trained for one step, saved as Lightning saves it."""
    torch.manual_seed(0)
    model = VitsModel(num_symbols=num_symbols, num_speakers=num_speakers, dataset=[dataset], sample_rate=22050,
                      **SMALL, **kwargs)
    trainer = pl.Trainer(max_steps=2, accelerator="cpu", logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, limit_train_batches=1)
    trainer.fit(model)
    trainer.save_checkpoint(path)
    return path


def _model():
    """A tiny untrained voice with both prosody inputs, and weights that are not zero."""
    torch.manual_seed(0)
    model = VitsModel(num_symbols=10, num_speakers=1, dataset=None, sample_rate=22050, prosody_channels=3,
                      prosody_frame=True, **SMALL)
    for layer in (model.model_g.prosody_enc[-1], model.model_g.prosody_frame[-1]):
        torch.nn.init.normal_(layer.weight)
        torch.nn.init.ones_(layer.bias)
    return model.eval()


class ProsodyInputTest(unittest.TestCase):
    @torch.no_grad()
    def test_the_prosody_prior_is_zero_outside_the_mask(self):
        g = _model().model_g
        x, mask = torch.randn(1, 32, 6), torch.ones(1, 1, 6)
        mask[..., 4:] = 0
        for stats in g._prosody_prior(x, x, x, mask, torch.randn(1, 3, 6)):
            self.assertEqual(float(stats[..., 4:].abs().max()), 0.0)
            self.assertGreater(float(stats[..., :4].abs().max()), 0.0)

    @torch.no_grad()
    def test_frame_prosody_does_not_reach_past_the_mask(self):
        g = _model().model_g
        prosody, w = torch.ones(1, 3, 3), torch.full((1, 1, 3), 3.0)
        m_p, mask = torch.zeros(1, 32, 14), torch.ones(1, 1, 14)
        mask[..., 9:] = 0
        padded = g._frame_prosody(m_p, prosody, w, mask)
        self.assertEqual(float(padded[..., 9:].abs().max()), 0.0)
        torch.testing.assert_close(padded[..., :9], g._frame_prosody(m_p[..., :9], prosody, w, mask[..., :9]))

    def test_training_drops_the_prosody_of_a_tenth_of_the_utterances(self):
        model = _model()
        batch = SimpleNamespace(prosody=torch.ones(2000, 3, 4))
        torch.testing.assert_close(model._prosody_input(batch), batch.prosody)
        model.train()
        prosody = model._prosody_input(batch)
        per_utterance = prosody.mean((1, 2))
        self.assertEqual(set(per_utterance.tolist()), {0.0, 1.0})
        self.assertAlmostEqual(float((per_utterance == 0).float().mean()), 0.1, delta=0.03)

    @torch.no_grad()
    def test_given_durations_are_rounded_to_the_nearest_frame(self):
        g = _model().model_g
        out = g.infer(torch.LongTensor([[1, 4, 2]]), torch.LongTensor([3]),
                      durations=torch.tensor([[2.4, 2.4, 2.4]]))
        self.assertEqual(out[0].size(-1), 6 * 256)


class ScriptTest(unittest.TestCase):
    def test_extract_refuses_two_rows_with_one_audio_name(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config.json").write_text(json.dumps({"audio": {"sample_rate": 22050}}))
            (Path(d) / "dataset.jsonl").write_text("".join(
                json.dumps({"audio_path": f"/{folder}/a.wav"}) + "\n" for folder in ("x", "y")))
            result = CliRunner().invoke(extract.main, ["--dataset-dir", d, "--checkpoint", "none.ckpt"])
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("each row needs its own name", result.output)

    def test_extract_stops_when_a_worker_cannot_load_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            code, output = _extract_in_a_subprocess(Path(d), ["-m", "phoonnx_train.xvits.extract"])
        self.assertEqual(code, 1, output)
        self.assertIn(f"a worker of the extract step ended (checkpoint {Path(d) / 'none.ckpt'})", output)

    def test_extract_stops_when_a_worker_is_killed(self):
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "killed_worker.py"
            script.write_text(KILLED_WORKER)
            code, output = _extract_in_a_subprocess(Path(d), [str(script)])
        self.assertEqual(code, 1, output)
        self.assertIn("a worker of the extract step ended", output)

    def test_extract_workers_end_when_the_step_is_killed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "slow_worker.py").write_text(SLOW_WORKER)
            # two chunks of 8 rows: one for each worker
            process = _start_extract(root, [str(root / "slow_worker.py")], rows=16)
            try:
                end = time.monotonic() + 60
                while len(started := list(root.glob("worker-*"))) < 2:
                    self.assertIsNone(process.poll(), (root / "log").read_text())
                    self.assertLess(time.monotonic(), end, "the workers did not start in 60 s")
                    time.sleep(0.1)
                workers = [int(f.name.removeprefix("worker-")) for f in started]
                process.kill()  # as subprocess.run does to the step after Ctrl-C on a recipe run
                process.wait()
                end = time.monotonic() + 20
                while any(map(_alive, workers)) and time.monotonic() < end:
                    time.sleep(0.1)
                self.assertEqual([pid for pid in workers if _alive(pid)], [], "workers alive 20 s after the step")
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)  # the step and each worker of it
                except ProcessLookupError:
                    pass
                process.wait()

    def test_synthesize_lowers_the_level_of_a_style_with_a_negative_gain(self):
        class Model:
            hparams = SimpleNamespace(sample_rate=16000)

            def __call__(self, ids, lengths, scales):
                return torch.full((1, 1, 100), 0.5)

        with tempfile.TemporaryDirectory() as d, mock.patch.object(synthesize, "load_model", return_value=Model()):
            rows = Path(d) / "eval.jsonl"
            rows.write_text(json.dumps({"id": "0", "text": "a", "phoneme_ids": [1, 2]}) + "\n")
            result = CliRunner().invoke(synthesize.main, [
                "--checkpoint", "none.ckpt", "--eval-set", str(rows), "--out-dir", d, "--pp-style", "whisper",
                "--style-gain", "whisper=-6"], catch_exceptions=False)
            self.assertEqual(result.exit_code, 0, result.output)
            _, audio = wavfile.read(Path(d) / "0.wav")
        self.assertEqual(int(audio[0]), int(0.5 * 10 ** (-6 / 20) * 32767))


class StagesTest(unittest.TestCase):
    def _run(self, command, *args):
        result = CliRunner().invoke(command, [str(a) for a in args], catch_exceptions=False)
        self.assertEqual(result.exit_code, 0, result.output)

    def test_extract_to_synthesis(self):
        words = ["banana", "tomato", "computer", "tomorrow"]
        sentences = [f"We saw a {words[i % 4]} near the house today." for i in range(24)]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, rows = _preprocess(root, sentences)
            _add_audio(rows)
            (data / "dataset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            config = data / "config.json"
            num_symbols = json.loads(config.read_text(encoding="utf-8"))["num_symbols"]
            voice = VoiceText(config)

            base = _voice(data / "dataset.jsonl", num_symbols, root / "base.ckpt")
            self._run(extract.main, "--dataset-dir", data, "--checkpoint", base, "--max-workers", 2)
            prosody = data / "prosody.pt"
            loaded = torch.load(prosody, weights_only=False)
            self.assertEqual(len(loaded["utts"]), 24)
            for row in rows:
                utt = loaded["utts"][Path(row["audio_path"]).stem]
                self.assertEqual(len(utt["dur"]), len(row["phoneme_ids"]))
                self.assertEqual(int(utt["dur"].sum()), torch.load(row["audio_spec_path"]).size(1))
            # the tone moves between 120 and 180 Hz
            self.assertTrue(120 < np.exp(loaded["stats"]["lf0_mean"]) < 180)

            held = root / "eval.jsonl"
            held.write_text("".join(json.dumps(
                {"id": f"{i}", "utt": f"u{i:02d}", "category": "0", "text": rows[i]["text"],
                 "phoneme_ids": rows[i]["phoneme_ids"],
                 "marked": rows[i]["text"].replace("house", "*house*")}) + "\n" for i in (0, 1)), encoding="utf-8")
            out = root / "prosody_data"
            self._run(make_dataset.main, "--dataset-dir", data, "--exclude", held, "--out-dir", out)
            built = [json.loads(line) for line in (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(built), 22)
            channels = json.loads((out / "config.json").read_text(encoding="utf-8"))["prosody"]["channels"]
            self.assertEqual((channels, len(built[0]["prosody"][0])), (4, 4))

            checkpoint = _voice(out / "dataset.jsonl", num_symbols, root / "voice.ckpt",
                                prosody_channels=4, prosody_frame=True)

            marked = root / "marked.csv"
            stems = [Path(r["audio_path"]).stem for r in rows]
            texts = [r["text"].replace(words[i % 4], f"*{words[i % 4]}*") for i, r in enumerate(rows)]
            marked.write_text("".join(f"{s}|{t}\n" for s, t in zip(stems, texts)), encoding="utf-8")
            emphasis = root / "emphasis.pt"
            torch.save({"emphasis": {s: tonic_features(t, voice)[1] for s, t in zip(stems, texts)}}, emphasis)
            # styles come from the utterance name: u00 -> 0, u10 -> 1
            common = ["--checkpoint", checkpoint, "--prosody", prosody, "--dataset", out / "dataset.jsonl",
                      "--eval-set", held, "--device", "cpu", "--batch-size", 4]
            self._run(train_predictor.main, *common, "--out-dir", root / "predictor", "--steps", 3,
                      "--val-every", 3, "--hidden", 32, "--wn-layers", 2, "--attn-layers", 1,
                      "--style-regex", r"^u(\d)", "--emphasis", emphasis, "--question-final-weight", 2.0,
                      "--emphasis-weight", 2.0)
            self._run(train_dp_style.main, *common, "--out-dir", root / "durations", "--steps", 2,
                      "--val-every", 2, "--style-regex", r"^u(\d)", "--emphasis", emphasis)
            self._run(train_prominence.main, "--checkpoint", checkpoint, "--prosody", prosody,
                      "--dataset", out / "dataset.jsonl", "--eval-set", held, "--config", config,
                      "--marked", marked, "--out-dir", root / "prominence", "--steps", 2,
                      "--batch-size", 4, "--device", "cpu")
            # a batch larger than the training set is refused: the step loop would find no batch
            for command, args in ((train_predictor.main, [*common, "--out-dir", root / "p2", "--steps", 1]),
                                  (train_dp_style.main, [*common, "--out-dir", root / "d2", "--steps", 1,
                                                         "--style-regex", r"^u(\d)"]),
                                  (train_prominence.main, ["--checkpoint", checkpoint, "--prosody", prosody,
                                                           "--dataset", out / "dataset.jsonl", "--eval-set", held,
                                                           "--config", config, "--out-dir", root / "m2",
                                                           "--steps", 1, "--device", "cpu"])):
                result = CliRunner().invoke(command, [str(a) for a in [*args, "--batch-size", 9999]])
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertRegex(result.output, r"--batch-size 9999 is more than the \d+ training utterances")
            template = root / "template.json"
            self._run(fit_template.main, "--prosody", prosody, "--dataset", out / "dataset.jsonl",
                      "--config", config, "--marked", marked, "--out", template)
            self.assertEqual(json.loads(template.read_text())["n_words"], 22)

            self._run(synthesize.main, "--checkpoint", checkpoint, "--eval-set", held, "--config", config,
                      "--out-dir", root / "wavs", "--prosody-predictor", root / "predictor" / "best.pt",
                      "--dp-style-ckpt", root / "durations" / "last.pt", "--pp-style", "label",
                      "--pp-steps", 2, "--pp-durations", "sdp", "--pp-voicing-fix",
                      "--emphasis-template", template, "--prominence-student", root / "prominence" / "best.pt",
                      "--prominence-threshold", 0.0, "--stress-max-frames", 6, "--pitch-ceiling", "0=2.0")
            manifest = [json.loads(line) for line in (root / "wavs" / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual([m["wav"] for m in manifest], ["0.wav", "1.wav"])
            self.assertTrue(all((root / "wavs" / m["wav"]).stat().st_size > 44 for m in manifest))


if __name__ == "__main__":
    unittest.main()
