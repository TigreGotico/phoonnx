"""A one-speaker dataset trains, with and without the fixed id of ``--speaker-id``.

A model of one speaker has no speaker input, so the id in the rows must change nothing.
"""
import pytest
import torch

from phoonnx_train.engines import get_engine
from phoonnx_train.engines.base import TrainingEngineConfig
from phoonnx_train.engines.rapido import _QUALITY_PRESETS
from phoonnx_train.rapido.dataset import collate_rapido
from phoonnx_train.rapido.lightning import RapidoModule
from phoonnx_train.vits.dataset import PhoonnxDataset, UtteranceCollate
from tests.train import train_roundtrip as rt


@pytest.fixture(scope="module", params=[None, 0, 5], ids=["no-id", "id-0", "id-5"])
def dataset(request, tmp_path_factory):
    """The option and the toy dataset that preprocess made with it."""
    args = [] if request.param is None else ["--speaker-id", str(request.param)]
    return request.param, rt.preprocess(tmp_path_factory.mktemp("one-speaker") / "toy", 22050, extra_args=args)


def test_vits_collate_makes_a_batch_with_no_speakers(dataset):
    speaker_id, data = dataset
    config = rt.dataset_config(data)
    assert (config["num_speakers"], config["speaker_id_map"]) == (1, {})
    rows = PhoonnxDataset([data / "dataset.jsonl"])
    assert [utt.speaker_id for utt in rows.utterances] == [speaker_id] * len(rt.TEXTS)

    batch = UtteranceCollate(is_multispeaker=config["num_speakers"] > 1, segment_size=8192)(
        [rows[i] for i in range(len(rows))])

    assert batch.speaker_ids is None
    assert sorted(batch.phoneme_lengths.tolist()) == sorted(len(utt.phoneme_ids) for utt in rows.utterances)


def test_matcha_computes_its_losses(dataset):
    _, data = dataset
    config = rt.dataset_config(data)
    module = get_engine("matcha").create_model(TrainingEngineConfig(
        num_symbols=config["num_symbols"], num_speakers=config["num_speakers"],
        sample_rate=config["audio"]["sample_rate"],
        extra={"batch_size": 2, "num_workers": 0, "validation_split": 0.0,
               "encoder_channels": 16, "encoder_filter_channels": 32, "encoder_filter_channels_dp": 16,
               "encoder_n_heads": 2, "encoder_n_layers": 1, "decoder_channels": [16, 16],
               "decoder_num_heads": 1, "decoder_attention_head_dim": 8, "decoder_num_mid_blocks": 1}), [data])
    losses = module.get_losses(next(iter(module.train_dataloader())))
    assert all(torch.isfinite(loss) for loss in losses.values())


def test_rapido_reads_its_one_speaker_row():
    torch.manual_seed(0)
    module = RapidoModule(num_symbols=8, num_speakers=1, boundary_ids=[3], blank=0, sample_rate=22050,
                          phoneme_id_map={}, model_params=_QUALITY_PRESETS["low"]).eval()

    def flow_loss(speaker):
        batch = collate_rapido([{"ids": torch.LongTensor([4, 5, 3, 6]), "speaker": speaker,
                                 "latents": torch.ones(12, 64)}])
        torch.manual_seed(1)
        return module(batch, t=torch.tensor([0.5]))["flow_loss"].item()

    assert flow_loss(5) == flow_loss(0)
