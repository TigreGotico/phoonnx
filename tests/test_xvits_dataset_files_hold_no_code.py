"""A prosody or emphasis file of a dataset cannot run code in an x-vits training tool.

The writers are ``extract`` (the prosody file) and ``recipe.build_emphasis_db``
(the emphasis file). Each reader runs up to the first step that needs a trained
model, which is replaced by a stub.
"""
import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")
pytest.importorskip("librosa")

from click.testing import CliRunner  # noqa: E402

from phoonnx_train.xvits import (extract, fit_template, make_dataset, recipe, score_prosody,  # noqa: E402
                                 synthesize, train_dp_style, train_predictor, train_prominence)

STEMS = ("a_00", "b_01")  # the style is the part before "_"
IDS = [0, 1, 2, 3, 0]
WORDS = [-1, 0, 0, 0, -1]
STYLE = r"^([a-z])_"


class RunsCode:
    """Its pickle creates ``path`` when it is loaded."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return open, (self.path, "w")


class Reached(Exception):
    """A reader got past its loads."""


def _stop(*args, **kwargs):
    raise Reached


class Voice:
    id_to_symbol = {0: "_", 1: "b", 2: "ˈ", 3: "a"}

    def __init__(self, config_path):
        pass

    def read(self, text):
        return IDS, WORDS


class InProcess:
    """``multiprocessing.Pool`` in this process, so that the stubs reach the worker."""

    def __init__(self, workers, initializer, initargs):
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap_unordered(self, work, rows, chunksize=1):
        return map(work, rows)


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A dataset folder, with the files that the tools read beside the tensor files."""
    threads = torch.get_num_threads()
    config = {"audio": {"sample_rate": 22050}}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    rows = []
    for i, stem in enumerate(STEMS):
        audio = 0.5 * torch.sin(2 * np.pi * (120 + 40 * i) * torch.arange(11008) / 22050)
        torch.save(audio[None], tmp_path / f"{stem}.pt")
        torch.save(torch.rand(513, 43), tmp_path / f"{stem}.spec.pt")
        rows.append({"audio_path": f"{stem}.wav", "audio_norm_path": str(tmp_path / f"{stem}.pt"),
                     "audio_spec_path": str(tmp_path / f"{stem}.spec.pt"), "phoneme_ids": IDS, "text": "ba"})
    _jsonl(tmp_path / "dataset.jsonl", rows)
    _jsonl(tmp_path / "train.jsonl", rows[:1])
    _jsonl(tmp_path / "eval.jsonl", [dict(rows[1], utt=STEMS[1], id="0")])
    (tmp_path / "none.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(extract, "_STATE", {})
    yield tmp_path
    torch.set_num_threads(threads)


def _write_prosody(folder, monkeypatch):
    """``prosody.pt`` as ``extract`` writes it, with even durations in place of the aligner."""
    monkeypatch.setattr(extract, "Pool", InProcess)
    monkeypatch.setattr(extract, "load_model", lambda checkpoint: SimpleNamespace(model_g=None))
    monkeypatch.setattr(extract, "align", lambda model, ids, spec: np.diff(
        np.linspace(0, spec.size(1), len(ids) + 1).astype(np.int64)))
    result = CliRunner().invoke(extract.main, ["--dataset-dir", str(folder), "--checkpoint", "voice.ckpt"],
                                catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return folder / "prosody.pt"


def _write_emphasis(folder, monkeypatch):
    """The emphasis file as the recipe writes it, with one marked word."""
    monkeypatch.setattr(recipe, "VoiceText", Voice)
    (folder / "marks.csv").write_text(f"{STEMS[0]}|*ba*\n", encoding="utf-8")
    for split in ("train", "dev"):
        (folder / split).mkdir()
    _jsonl(folder / "train" / "dataset.jsonl", [{"audio_path": f"{STEMS[0]}.wav", "phoneme_ids": IDS}])
    _jsonl(folder / "dev" / "dataset.jsonl", [{"audio_path": f"{STEMS[1]}.wav", "phoneme_ids": IDS}])
    run = SimpleNamespace(d=lambda stage: folder)
    return recipe.build_emphasis_db(run, {"config": str(folder / "config.json"), "marks": str(folder / "marks.csv"),
                                          "train": str(folder / "train"), "dev": str(folder / "dev")})


def _cli(command, *args):
    result = CliRunner().invoke(command, [str(a) for a in args])
    if result.exception is not None:
        raise result.exception


def _make_dataset(folder, monkeypatch, prosody, emphasis):
    _cli(make_dataset.main, "--dataset-dir", folder, "--prosody", prosody, "--out-dir", folder / "out")


def _fit_template(folder, monkeypatch, prosody, emphasis):
    monkeypatch.setattr(fit_template, "VoiceText", Voice)
    monkeypatch.setattr(fit_template, "collect", _stop)
    _cli(fit_template.main, "--prosody", prosody, "--dataset", folder / "dataset.jsonl",
         "--config", folder / "config.json", "--out", folder / "template.json")


def _score_prosody(folder, monkeypatch, prosody, emphasis):
    monkeypatch.setattr(score_prosody, "TTSTokenizer", MagicMock())
    monkeypatch.setattr(score_prosody, "load_model", _stop)
    _cli(score_prosody.main, "--wav-dir", folder, "--eval-set", folder / "eval.jsonl",
         "--prosody", prosody, "--checkpoint", "voice.ckpt")


def _synthesize(folder, monkeypatch, *option):
    monkeypatch.setattr(synthesize, "load_model", lambda checkpoint, device: SimpleNamespace(
        hparams=SimpleNamespace(sample_rate=22050)))
    _cli(synthesize.main, "--checkpoint", "voice.ckpt", "--eval-set", folder / "none.jsonl",
         "--out-dir", folder / "wavs", *option)


def _style_tool(module, stop_at, folder, monkeypatch, prosody, *emphasis):
    monkeypatch.setattr(module, "load_model", lambda checkpoint, device: MagicMock())
    monkeypatch.setattr(module, stop_at, _stop)
    _cli(module.main, "--checkpoint", "voice.ckpt", "--prosody", prosody, "--dataset", folder / "train.jsonl",
         "--eval-set", folder / "eval.jsonl", "--out-dir", folder / "out", "--device", "cpu",
         "--style-regex", STYLE, *emphasis)


def _train_prominence(folder, monkeypatch, prosody, emphasis):
    monkeypatch.setattr(train_prominence, "load_model", lambda checkpoint, device: MagicMock())
    monkeypatch.setattr(train_prominence, "VoiceText", Voice)
    monkeypatch.setattr(train_prominence, "vowel_duration_means", _stop)
    _cli(train_prominence.main, "--checkpoint", "voice.ckpt", "--prosody", prosody,
         "--dataset", folder / "train.jsonl", "--eval-set", folder / "eval.jsonl",
         "--config", folder / "config.json", "--out-dir", folder / "out", "--device", "cpu")


def _stage_prosody(folder, split, source):
    """The ``prosody`` stage of the recipe over the two files of ``extract``; ``split`` gets ``source``."""
    stage = folder / "stage"
    stage.mkdir()
    data = torch.load(folder / "prosody.pt", weights_only=False)
    for name, stem in (("train", STEMS[0]), ("dev", STEMS[1])):
        torch.save({"utts": {stem: data["utts"][stem]}, "stats": data["stats"]}, stage / f"{name}.pt")
    if source is not None:
        source.replace(stage / f"{split}.pt")
    run = SimpleNamespace(a=SimpleNamespace(cpu_workers=1), done=lambda name: None, d=lambda name: stage,
                          sh=lambda *args: None, finish=lambda name, info: info)
    recipe.stage_prosody(run, {"train": str(folder), "dev": str(folder)}, {"ckpt": "voice.ckpt"})
    return stage


def _voice_limits(folder, monkeypatch, prosody, emphasis):
    monkeypatch.setattr(recipe, "VoiceText", Voice)
    limits = recipe.voice_limits(str(prosody), folder / "dataset.jsonl", "config.json", STYLE)
    assert limits["stress_max_frames"] > 0


PROSODY_READERS = {
    "make_dataset": _make_dataset,
    "fit_template": _fit_template,
    "score_prosody": _score_prosody,
    "synthesize": lambda folder, monkeypatch, prosody, emphasis: _synthesize(folder, monkeypatch,
                                                                             "--prosody", prosody),
    "train_dp_style": lambda folder, monkeypatch, prosody, emphasis: _style_tool(
        train_dp_style, "DpCond", folder, monkeypatch, prosody),
    "train_predictor": lambda folder, monkeypatch, prosody, emphasis: _style_tool(
        train_predictor, "ProsodyPredictor", folder, monkeypatch, prosody),
    "train_prominence": _train_prominence,
    "recipe.voice_limits": _voice_limits,
    "recipe.unvoiced_styles": lambda folder, monkeypatch, prosody, emphasis: recipe.unvoiced_styles(
        str(prosody), STYLE),
}

EMPHASIS_READERS = {
    "synthesize": lambda folder, monkeypatch, prosody, emphasis: _synthesize(folder, monkeypatch,
                                                                             "--emphasis", emphasis),
    "train_dp_style": lambda folder, monkeypatch, prosody, emphasis: _style_tool(
        train_dp_style, "DpCond", folder, monkeypatch, prosody, "--emphasis", emphasis),
    "train_predictor": lambda folder, monkeypatch, prosody, emphasis: _style_tool(
        train_predictor, "ProsodyPredictor", folder, monkeypatch, prosody, "--emphasis", emphasis),
}


def _refused(folder, read):
    try:
        with pytest.raises(pickle.UnpicklingError, match="open"):
            read()
    finally:
        assert not (folder / "ran").exists(), "the planted code ran"


@pytest.mark.parametrize("reader", PROSODY_READERS)
def test_a_planted_prosody_file_does_not_run(folder, monkeypatch, reader):
    planted = folder / "planted.pt"
    torch.save(RunsCode(folder / "ran"), planted)
    _refused(folder, lambda: PROSODY_READERS[reader](folder, monkeypatch, planted, None))


@pytest.mark.parametrize("reader", EMPHASIS_READERS)
def test_a_planted_emphasis_file_does_not_run(folder, monkeypatch, reader):
    prosody = _write_prosody(folder, monkeypatch)
    planted = folder / "planted.pt"
    torch.save(RunsCode(folder / "ran"), planted)
    _refused(folder, lambda: EMPHASIS_READERS[reader](folder, monkeypatch, prosody, planted))


@pytest.mark.parametrize("split", ["train", "dev"])
def test_a_planted_file_of_the_prosody_stage_does_not_run(folder, monkeypatch, split):
    _write_prosody(folder, monkeypatch)
    planted = folder / "planted.pt"
    torch.save(RunsCode(folder / "ran"), planted)
    _refused(folder, lambda: _stage_prosody(folder, split, planted))


@pytest.mark.parametrize("reader", PROSODY_READERS)
def test_the_prosody_file_of_extract_loads(folder, monkeypatch, reader):
    prosody = _write_prosody(folder, monkeypatch)
    try:
        PROSODY_READERS[reader](folder, monkeypatch, prosody, None)
    except Reached:
        pass


@pytest.mark.parametrize("reader", EMPHASIS_READERS)
def test_the_emphasis_file_of_the_recipe_loads(folder, monkeypatch, reader):
    prosody = _write_prosody(folder, monkeypatch)
    emphasis = _write_emphasis(folder, monkeypatch)
    try:
        EMPHASIS_READERS[reader](folder, monkeypatch, prosody, emphasis)
    except Reached:
        pass


def test_the_prosody_stage_joins_the_files_of_extract(folder, monkeypatch):
    _write_prosody(folder, monkeypatch)
    stage = _stage_prosody(folder, "train", None)
    joined = torch.load(stage / "prosody_all.pt", weights_only=False)
    assert set(joined["utts"]) == set(STEMS)
    assert joined["utts"][STEMS[0]]["dur"].dtype == np.int16
