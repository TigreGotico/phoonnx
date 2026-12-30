"""The files of a dataset folder cannot run code when an engine trains on it.

``train.py`` gives the ``engine_params`` of the dataset's ``config.json`` to the
engine, and those can name a checkpoint in the same folder. On SLURM, Lightning
resumes from an ``hpc_ckpt_<n>.ckpt`` that it finds in the root folder of the run.
"""
import hashlib
import json
import pickle
import sys
import types
import wave
from functools import partial

import numpy as np
import pytest
import torch
import yaml
from click.testing import CliRunner
from pytorch_lightning.loggers import CSVLogger

from phoonnx_train.styletts2.downloads import ALIGNER_SHA256, load_aligner_checkpoint
from phoonnx_train.styletts2.losses import WavLMLoss
from phoonnx_train.train import main
from phoonnx_train.vits.speaker_encoder import ResNetSpeakerEncoder, load_hasp_speaker_encoder

SLURM = {"SLURM_NTASKS": "1", "SLURM_JOB_NAME": "train", "SLURM_JOB_ID": "1",
         "SLURM_PROCID": "0", "SLURM_LOCALID": "0", "SLURM_NODEID": "0"}

ASR_CONFIG = {"model_params": {"input_dim": 80, "hidden_dim": 32, "n_token": 178, "n_layers": 1,
                               "token_embedding_dim": 32}}
PLBERT_CONFIG = {"model_params": {"vocab_size": 178, "hidden_size": 32, "num_attention_heads": 2,
                                  "intermediate_size": 64, "num_hidden_layers": 1,
                                  "max_position_embeddings": 64}}
STYLETTS2 = {"use_slm": False, "use_slm_adv": False}

# case: (engine, the file that holds code, engine_params that name it in a dataset folder)
CASES = {
    "vits-speaker-encoder": ("vits", "aux.pt", lambda d: {"speaker_encoder_checkpoint": f"{d}/aux.pt"}),
    "supertonic-text-to-latent": ("supertonic", "aux.pt",
                                  lambda d: {"stage": "text_to_latent", "ae_checkpoint": f"{d}/aux.pt"}),
    "supertonic-duration": ("supertonic", "aux.pt",
                            lambda d: {"stage": "duration_predictor", "ae_checkpoint": f"{d}/aux.pt"}),
    "styletts2-asr": ("styletts2", "aux.pt",
                      lambda d: {**STYLETTS2, "asr_path": f"{d}/aux.pt", "asr_config": f"{d}/asr.yml"}),
    "styletts2-f0": ("styletts2", "aux.pt", lambda d: {**STYLETTS2, "f0_path": f"{d}/aux.pt"}),
    "styletts2-plbert": ("styletts2", "step_1.t7", lambda d: {**STYLETTS2, "plbert_dir": str(d)}),
    "styletts2-first-stage": ("styletts2", "aux.pt",
                              lambda d: {**STYLETTS2, "stage": "second", "first_stage_path": f"{d}/aux.pt"}),
    "aligner-warm-start": ("styletts2-aligner", "aux.pt", lambda d: {"pretrained_path": f"{d}/aux.pt"}),
    "pitch-warm-start": ("styletts2-pitch", "aux.pt", lambda d: {"pretrained_path": f"{d}/aux.pt"}),
    "plbert-warm-start": ("styletts2-plbert", "step_1.t7", lambda d: {"pretrained_dir": str(d)}),
}


class RunsCode:
    """Its pickle creates ``path`` when it is loaded."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return open, (self.path, "w")


def _dataset(folder, engine_params):
    """A folder that each engine of ``CASES`` accepts as its dataset."""
    folder.mkdir()
    torch.save(torch.rand(1, 22050) - 0.5, folder / "a.pt")
    torch.save(torch.rand(513, 86), folder / "a.spec.pt")
    row = {"phoneme_ids": [1, 2, 3], "audio_norm_path": str(folder / "a.pt"),
           "audio_spec_path": str(folder / "a.spec.pt")}
    (folder / "dataset.jsonl").write_text((json.dumps(row) + "\n") * 12, encoding="utf-8")
    (folder / "data.jsonl").write_text(json.dumps({"phonemes": ["a"], "words": ["a"]}) + "\n", encoding="utf-8")
    (folder / "token_maps.json").write_text(json.dumps({"<sep>": 0, "<unk>": 1, "a": 2}), encoding="utf-8")
    with wave.open(str(folder / "a.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(24000)
        f.writeframes(np.zeros(24000, dtype=np.int16).tobytes())
    (folder / "train_list.txt").write_text("a.wav|a|0\n" * 4, encoding="utf-8")
    (folder / "asr.yml").write_text(yaml.safe_dump(ASR_CONFIG), encoding="utf-8")
    (folder / "config.yml").write_text(yaml.safe_dump(PLBERT_CONFIG), encoding="utf-8")
    config = {"phoneme_id_map": {"_": [0], "a": [1], "b": [2], "c": [3]}, "num_symbols": 178,
              "num_speakers": 1, "audio": {"sample_rate": 22050}, "engine_params": engine_params}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return folder


def _link_out_of(dataset):
    """An archive can hold a link in the dataset folder and the folder that it names."""
    (dataset.parent / "beside").mkdir()
    (dataset / "link").symlink_to("../beside")


def _train(dataset, root, engine="vits", *options):
    quality = {"vits": "x-low", "styletts2-pitch": "medium"}.get(engine, "low")
    return CliRunner().invoke(main, [
        "--dataset-dir", str(dataset), "--default-root-dir", str(root), "--engine", engine,
        "--quality", quality, "--batch-size", "2", "--num-workers", "0", "--max-epochs", "1",
        "--accelerator", "cpu", "--devices", "1", *options])


@pytest.mark.parametrize("case", CASES)
def test_training_does_not_run_the_code_in_a_file_that_the_dataset_config_names(tmp_path, case):
    engine, planted, engine_params = CASES[case]
    ran = tmp_path / "ran"
    dataset = _dataset(tmp_path / "data", engine_params(tmp_path / "data"))
    torch.save(RunsCode(ran), dataset / planted)

    result = _train(dataset, tmp_path / "runs", engine)

    assert not ran.exists()
    assert isinstance(result.exception, pickle.UnpicklingError)


def test_the_slm_that_the_dataset_config_names_brings_no_code(tmp_path, monkeypatch):
    """``slm.model`` can be a folder with Python files. transformers asks the user before it runs them."""
    ran = tmp_path / "ran"
    (tmp_path / "config.json").write_text(json.dumps(
        {"model_type": "planted", "auto_map": {"AutoConfig": "planted.Config", "AutoModel": "planted.Model"}}))
    (tmp_path / "planted.py").write_text(
        f"open({str(ran)!r}, 'w')\n"
        "from transformers import PretrainedConfig, PreTrainedModel\n"
        "class Config(PretrainedConfig):\n    model_type = 'planted'\n"
        "class Model(PreTrainedModel):\n    config_class = Config\n")
    monkeypatch.setattr("builtins.input", lambda prompt: "y")

    with pytest.raises((ValueError, OSError)):
        WavLMLoss(str(tmp_path), wd=None, model_sr=24000)

    assert not ran.exists()


def test_the_known_aligner_is_the_upstream_file():
    """The hash of Utils/ASR/epoch_00080.pth in yl4579/StyleTTS2. Another value refuses the file that
    ``download_aux`` fetches, or trusts a different one."""
    assert ALIGNER_SHA256 == "fedd55a1234b0c56e1e8b509c74edf3a5e2f27106a66038a4a946047a775bd6c"


def test_the_upstream_aligner_loads_its_objects(tmp_path, monkeypatch):
    """The aligner that ``download_aux`` fetches holds pickled objects. Its hash is known; a changed copy is refused."""
    checkpoint, ran = tmp_path / "epoch_00080.pth", tmp_path / "ran"
    torch.save({"model": {"weight": torch.ones(2)}, "scheduler": RunsCode(ran)}, checkpoint)

    with pytest.raises(pickle.UnpicklingError):
        load_aligner_checkpoint(checkpoint)
    assert not ran.exists()

    monkeypatch.setattr("phoonnx_train.styletts2.downloads.ALIGNER_SHA256",
                        hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    assert torch.equal(load_aligner_checkpoint(checkpoint)["model"]["weight"], torch.ones(2))
    assert ran.exists()


def test_the_speaker_encoder_loads_from_a_checkpoint_with_its_optimizer_state(tmp_path):
    """The layout of the released ``model_se.pth.tar``."""
    encoder = ResNetSpeakerEncoder()
    torch.save({"model": encoder.state_dict(), "optimizer": torch.optim.Adam(encoder.parameters()).state_dict(),
                "step": 1, "loss": 0.5, "date": "June 1, 2021"}, tmp_path / "model_se.pth.tar")

    loaded = load_hasp_speaker_encoder(str(tmp_path / "model_se.pth.tar"))

    assert all(torch.equal(v, encoder.state_dict()[k]) for k, v in loaded.state_dict().items())


@pytest.fixture
def slurm(monkeypatch):
    for name, value in SLURM.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("root", ["data", "data/runs", "data/link", "data/link/runs"])
def test_training_on_slurm_does_not_resume_from_a_file_of_the_dataset_folder(tmp_path, slurm, root):
    ran = tmp_path / "ran"
    dataset = _dataset(tmp_path / "data", {})
    _link_out_of(dataset)
    planted = tmp_path / root / "hpc_ckpt_1.ckpt"
    planted.parent.mkdir(exist_ok=True)
    torch.save(RunsCode(ran), planted)

    result = _train(dataset, tmp_path / root)

    assert not ran.exists()
    assert result.exit_code == 2
    assert "hpc_ckpt_1.ckpt" in result.output and "--resume-from-checkpoint" in result.output


@pytest.mark.parametrize("keyword", ["hpc", "last", "best", "registry", "registry:voice", "Registry:voice:version:1"])
def test_the_checkpoint_option_takes_no_lightning_keyword(tmp_path, slurm, keyword):
    """Lightning looks for a file by itself for these words, and finds one that is a part of the dataset."""
    ran = tmp_path / "ran"
    dataset = _dataset(tmp_path / "data", {})
    checkpoints = dataset / "lightning_logs" / f"version_{SLURM['SLURM_JOB_ID']}" / "checkpoints"
    checkpoints.mkdir(parents=True)
    for planted in (dataset / "hpc_ckpt_1.ckpt", checkpoints / "last.ckpt"):
        torch.save(RunsCode(ran), planted)

    result = _train(dataset, dataset, "vits", "--resume-from-checkpoint", keyword)

    assert not ran.exists()
    assert result.exit_code == 2
    assert "--resume-from-checkpoint" in result.output


@pytest.mark.parametrize("keyword", ["registry:voice", "Registry:voice"])
def test_a_registry_keyword_does_not_run_a_file_of_the_dataset_folder(tmp_path, monkeypatch, keyword):
    """With litmodels, Lightning loads ``<root folder>/<name>/*.ckpt`` for this word."""
    ran = tmp_path / "ran"
    dataset = _dataset(tmp_path / "data", {})
    (dataset / "voice").mkdir()
    torch.save(RunsCode(ran), dataset / "voice" / "a.ckpt")
    monkeypatch.setitem(sys.modules, "litmodels", types.SimpleNamespace(download_model=lambda *a, **k: []))
    for module in ("trainer.connectors.checkpoint_connector", "utilities.model_registry"):
        monkeypatch.setattr(f"pytorch_lightning.{module}.module_available", lambda name: True)

    result = _train(dataset, dataset, "vits", "--resume-from-checkpoint", keyword)

    assert not ran.exists()
    assert result.exit_code == 2


def test_training_on_slurm_finds_a_file_of_the_dataset_folder_below_the_home_folder(tmp_path, slurm, monkeypatch):
    """Lightning expands ``~`` in the root folder."""
    monkeypatch.setenv("HOME", str(tmp_path))
    dataset = _dataset(tmp_path / "data", {})
    torch.save(RunsCode(tmp_path / "ran"), dataset / "hpc_ckpt_1.ckpt")

    result = _train(dataset, "~/data")

    assert result.exit_code == 2
    assert "hpc_ckpt_1.ckpt" in result.output


def test_training_on_slurm_does_not_run_the_code_in_a_file_beside_the_dataset_folder(tmp_path, slurm):
    ran = tmp_path / "ran"
    dataset = _dataset(tmp_path / "data", {})
    torch.save(RunsCode(ran), tmp_path / "hpc_ckpt_1.ckpt")

    result = _train(dataset, tmp_path)

    assert not ran.exists()
    assert isinstance(result.exception, pickle.UnpicklingError)


def test_a_requeued_slurm_run_resumes_outside_the_dataset_folder(tmp_path, slurm, caplog):
    dataset = _dataset(tmp_path / "data", {})
    root = tmp_path / "runs"
    assert _train(dataset, root).exit_code == 0
    (checkpoint,) = root.rglob("epoch=0*.ckpt")
    checkpoint.rename(root / "hpc_ckpt_1.ckpt")

    assert _train(dataset, root).exit_code == 0

    assert f"Restored all states from the checkpoint at {root / 'hpc_ckpt_1.ckpt'}" in caplog.text


@pytest.fixture
def score(tmp_path, slurm, monkeypatch):
    """Train with an evaluation in a root folder that has two checkpoints, and return the files it scores.

    On SLURM, TensorBoardLogger names the folder of the run after the job, so a dataset can have files in it.
    """
    loaded = []

    class Scorer:
        def __init__(self, *args, **kwargs):
            pass

        def score(self, checkpoint_path, epoch, work_dir=None):
            loaded.append(checkpoint_path)
            raise RuntimeError("no score")

    monkeypatch.setattr("phoonnx_train.evaluation.CheckpointScorer", Scorer)
    # the logger without the tensorboard package, with the folder name that TensorBoardLogger has
    monkeypatch.setattr("pytorch_lightning.trainer.connectors.logger_connector.logger_connector.CSVLogger",
                        partial(CSVLogger, version=int(SLURM["SLURM_JOB_ID"])))
    (tmp_path / "sentences.txt").write_text("a b c\n", encoding="utf-8")

    def run(dataset, root):
        checkpoints = root / "lightning_logs" / f"version_{SLURM['SLURM_JOB_ID']}" / "checkpoints"
        checkpoints.mkdir(parents=True)
        for name in ("epoch=0-step=1.ckpt", "epoch=77-step=1.ckpt"):
            torch.save(RunsCode(tmp_path / "ran"), checkpoints / name)
        result = _train(dataset, root, "vits", "--eval-sentences", str(tmp_path / "sentences.txt"),
                        "--eval-every", "1", "--max-epochs", "2")
        assert result.exit_code == 0, result.output
        return [path.name for path in loaded]

    return run


@pytest.mark.parametrize("root", ["data", "data/runs", "data/link", "data/link/runs"])
def test_the_evaluation_in_training_does_not_load_a_checkpoint_that_the_dataset_folder_had(tmp_path, score, root):
    dataset = _dataset(tmp_path / "data", {})
    _link_out_of(dataset)

    # the first epoch of this run, which the planted file of the same epoch does not hide
    assert score(dataset, tmp_path / root) == ["epoch=0-step=6.ckpt"]


def test_the_evaluation_in_training_scores_the_earlier_checkpoints_of_another_folder(tmp_path, score):
    assert "epoch=77-step=1.ckpt" in score(_dataset(tmp_path / "data", {}), tmp_path / "runs")


def test_a_first_stage_file_without_its_weights_stops_the_training(tmp_path):
    dataset = _dataset(tmp_path / "data", {**STYLETTS2, "stage": "second",
                                           "first_stage_path": f"{tmp_path}/first.pth"})
    torch.save({"model": {}}, tmp_path / "first.pth")

    result = _train(dataset, tmp_path / "runs", "styletts2")

    assert isinstance(result.exception, KeyError) and "first.pth" in str(result.exception)


def test_a_checkpoint_on_the_command_line_can_hold_objects(tmp_path):
    """The user names this file, so its pickled hyper-parameters load."""
    dataset = _dataset(tmp_path / "data", {})
    root = tmp_path / "runs"
    assert _train(dataset, root).exit_code == 0
    (checkpoint,) = root.rglob("epoch=0*.ckpt")
    content = torch.load(checkpoint, weights_only=False)
    content["hyper_parameters"]["note"] = RunsCode(tmp_path / "ran")
    torch.save(content, checkpoint)

    result = _train(dataset, root, "vits", "--resume-from-checkpoint", str(checkpoint))

    assert result.exit_code == 0, result.output
    assert (tmp_path / "ran").exists()
