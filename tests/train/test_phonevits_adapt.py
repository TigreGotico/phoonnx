"""PhoneVITS adaptation of a trained VITS checkpoint: frozen backbone, consistency teacher,
warm start of the input layer, and language ids. Every model is tiny and random, and runs on the CPU.
"""
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("pytorch_lightning")
pytest.importorskip("phonematcher")

import pytorch_lightning as pl  # noqa: E402

from phoonnx_train.engines import get_engine  # noqa: E402
from phoonnx_train.phonevits.lightning import PhoneVitsModel  # noqa: E402
from phoonnx_train.phonevits.sampler import IPA, PhoneVitsCollate  # noqa: E402
from phoonnx_train.phonevits.warmstart import attach_teacher, init_input_layer  # noqa: E402
from phoonnx_train.torch_compat import trusting_torch_load  # noqa: E402
from phoonnx_train.vits.lightning import VitsModel  # noqa: E402
from phoonnx_train.vits.models import maximum_path_attn  # noqa: E402
from tests.train.phonevits_support import (GRAPHEME_MAP, INVENTORY, NAMES, NUM_SYMBOLS, SEGMENT_FEATURES,  # noqa: E402
                                     TEACHER_MAP, TINY, batch_in_mode, build_model, engine_config, make_teacher,
                                     write_dataset)

pytestmark = pytest.mark.usefixtures("release_memory_each_test")

FROZEN = ("model_g.dec.", "model_g.flow.", "model_g.enc_q.", "model_d.")


def adapt_config(**extra):
    return engine_config(**extra)


def fit(model, steps=3, ckpt_path=None):
    trainer = pl.Trainer(logger=False, enable_checkpointing=False, accelerator="cpu", max_steps=steps,
                         enable_progress_bar=False, enable_model_summary=False, limit_val_batches=0)
    with trusting_torch_load():
        trainer.fit(model, ckpt_path=ckpt_path)
    return trainer


def snapshot(model, prefixes):
    return {k: v.clone() for k, v in model.state_dict().items() if k.startswith(prefixes)}


def changed(before, model):
    after = model.state_dict()
    return sorted(k for k, v in before.items() if not torch.equal(v, after[k]))


def _ipa_outputs(model):
    batch = batch_in_mode(IPA, teacher=True)
    outputs = model.model_g(batch.phone_ids, batch.phone_lengths, batch.spectrograms, batch.spectrogram_lengths,
                            features=model.segment_features(batch.phone_segments), segment_index=batch.phone_segments)
    _, _, _, _, _, y_mask, (_, z_p, m_p, logs_p, _, _) = outputs
    return batch, z_p, m_p, logs_p, y_mask


# --- frozen backbone ------------------------------------------------------------------

def test_a_frozen_backbone_trains_only_the_input_side(tmp_path):
    write_dataset(tmp_path, teacher=True)
    torch.manual_seed(0)
    model = get_engine("phonevits").create_model(adapt_config(freeze_backbone=True), [tmp_path])
    frozen = snapshot(model, FROZEN)
    trainable = snapshot(model, ("model_g.enc_p.", "model_g.dp.", "ipa_head."))
    decoder_calls = []
    model.model_g.dec.register_forward_hook(lambda *a: decoder_calls.append(1))
    discriminator_calls = []
    model.model_d.register_forward_hook(lambda *a: discriminator_calls.append(1))

    trainer = fit(model)

    assert trainer.global_step == 3
    assert len(trainer.optimizers) == 1, "one generator optimizer, no discriminator optimizer"
    assert all(p.requires_grad for group in trainer.optimizers[0].param_groups for p in group["params"])
    assert changed(frozen, model) == []
    assert changed({k: v for k, v in trainable.items() if k.startswith("model_g.enc_p.")}, model)
    assert any(k.startswith("model_g.dp.") for k in changed(trainable, model))
    assert any(k.startswith("ipa_head.") for k in changed(trainable, model))
    assert decoder_calls == [] and discriminator_calls == []
    assert not any(p.requires_grad for m in model._frozen_modules() for p in m.parameters())
    assert not any(m.training for m in model._frozen_modules()), "Lightning's train() keeps them in eval mode"
    for name in ("loss_kl", "loss_dur", "loss_ctc", "loss_cons", "loss_gen_all"):
        assert torch.isfinite(trainer.callback_metrics[name]), name
    assert "loss_disc_all" not in trainer.callback_metrics


def test_the_duration_loss_waits_for_its_start_step(tmp_path):
    write_dataset(tmp_path, teacher=True)
    torch.manual_seed(0)
    late = get_engine("phonevits").create_model(
        adapt_config(freeze_backbone=True, duration_start_step=100), [tmp_path])
    dp = snapshot(late, ("model_g.dp.",))
    fit(late)
    assert changed(dp, late) == []
    torch.manual_seed(0)
    now = get_engine("phonevits").create_model(adapt_config(freeze_backbone=True), [tmp_path])
    dp = snapshot(now, ("model_g.dp.",))
    fit(now)
    assert changed(dp, now) != []


def test_the_unfrozen_model_still_trains_both_optimizers(tmp_path):
    write_dataset(tmp_path, teacher=True)
    torch.manual_seed(0)
    model = get_engine("phonevits").create_model(adapt_config(), [tmp_path])
    decoder = snapshot(model, ("model_g.dec.", "model_d."))
    trainer = fit(model, steps=2)
    assert len(trainer.optimizers) == 2
    assert len(changed(decoder, model)) > 0


def test_duration_start_step_needs_the_frozen_backbone():
    with pytest.raises(ValueError, match="needs freeze_backbone"):
        build_model(duration_start_step=5)


# --- the warm start ---------------------------------------------------------------------

def test_the_warm_start_copies_the_backbone_and_keeps_the_new_input_side(tmp_path):
    torch.manual_seed(7)
    source = VitsModel(num_symbols=len(TEACHER_MAP), num_speakers=1, dataset=None, **TINY)
    ckpt = tmp_path / "source.ckpt"
    torch.save({"state_dict": source.state_dict(), "hyper_parameters": dict(source.hparams)}, ckpt)
    model = build_model(freeze_backbone=True)
    before = snapshot(model, ("model_g.enc_p.input_layer.", "ipa_head."))
    get_engine("phonevits").load_checkpoint(model, ckpt, discard_encoder=True)
    state, saved = model.state_dict(), source.state_dict()
    for key in saved:
        if key.startswith(("model_g.dec.", "model_g.flow.", "model_g.enc_q.", "model_g.dp.", "model_d.",
                           "model_g.enc_p.encoder.", "model_g.enc_p.proj.")):
            assert torch.equal(state[key], saved[key]), key
    assert changed(before, model) == []


def test_a_warm_start_needs_discard_encoder(tmp_path):
    with pytest.raises(NotImplementedError, match="--discard-encoder"):
        get_engine("phonevits").load_checkpoint(build_model(), tmp_path / "x.ckpt")


def test_a_frozen_part_missing_from_the_checkpoint_stops_the_warm_start(tmp_path):
    source = VitsModel(num_symbols=len(TEACHER_MAP), num_speakers=1, dataset=None, gin_channels=8, **TINY)
    ckpt = tmp_path / "source.ckpt"
    torch.save({"state_dict": source.state_dict(), "hyper_parameters": dict(source.hparams)}, ckpt)
    model = build_model(freeze_backbone=True, n_langs=3, gin_channels=8)
    with pytest.raises(ValueError, match="emb_l"):
        get_engine("phonevits").load_checkpoint(model, ckpt, discard_encoder=True)


# --- consistency teacher ------------------------------------------------------------------

def _oracle(teacher, batch, z_p, m_p, logs_p, y_mask, lid=None):
    """The consistency loss with the teacher reading the teacher_ids of the batch."""
    with torch.no_grad():
        _, m_i, logs_i, x_mask = teacher.model_g.enc_p(batch.teacher_ids, batch.teacher_lengths, lid)
        attn = maximum_path_attn(z_p, m_i, logs_i, x_mask, y_mask).squeeze(1)
        m_i = torch.matmul(attn, m_i.transpose(1, 2)).transpose(1, 2)
        logs_i = torch.matmul(attn, logs_i.transpose(1, 2)).transpose(1, 2)
    return (((m_p - m_i) ** 2 + (logs_p - logs_i) ** 2) * y_mask).sum() / (y_mask.sum() * m_p.size(1))


def _consistency(model, batch, z_p, m_p, logs_p, y_mask, lid=None):
    return model.consistency_loss(batch.phone_ids, batch.phone_lengths, batch.phone_segments, z_p, m_p, logs_p,
                                  y_mask, lid, batch.teacher_ids, batch.teacher_lengths)


def test_the_teacher_reads_the_row_in_its_own_tokenization(tmp_path):
    teacher, ckpt, _ = make_teacher(tmp_path)
    model = build_model()
    attach_teacher(model, ckpt)
    batch, z_p, m_p, logs_p, y_mask = _ipa_outputs(model)
    # the teacher tokenization has a pad between symbols, so it is longer than the segment sequence
    assert batch.teacher_ids.size(1) > batch.phone_ids.size(1)
    got = _consistency(model, batch, z_p, m_p, logs_p, y_mask)
    expected = _oracle(teacher, batch, z_p, m_p, logs_p, y_mask)
    assert expected > 0, "the student and the teacher differ, so the target is the teacher"
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


def test_a_teacher_without_teacher_ids_in_the_rows_stops_the_run(tmp_path):
    _, ckpt, _ = make_teacher(tmp_path)
    write_dataset(tmp_path)
    model = get_engine("phonevits").create_model(
        adapt_config(freeze_backbone=True, consistency_teacher=str(ckpt), modality_probs=(1.0, 0.0, 0.0)),
        [tmp_path])
    with pytest.raises(ValueError, match="teacher_ids"):
        fit(model)


def test_a_teacher_leaves_its_weights_and_the_checkpoint_alone(tmp_path):
    _, ckpt, _ = make_teacher(tmp_path)
    write_dataset(tmp_path, teacher=True)
    torch.manual_seed(0)
    model = get_engine("phonevits").create_model(
        adapt_config(freeze_backbone=True, consistency_teacher=str(ckpt), modality_probs=(1.0, 0.0, 0.0)),
        [tmp_path])
    enc_p = model._teacher[0]
    before = {k: v.clone() for k, v in enc_p.state_dict().items()}
    calls = []
    enc_p.register_forward_hook(lambda *a: calls.append(1))
    fit(model)
    assert len(calls) == 3, "one teacher pass for each step"
    assert all(torch.equal(v, enc_p.state_dict()[k]) for k, v in before.items())
    assert not any(p.requires_grad for p in enc_p.parameters()) and not enc_p.training
    assert not any("teacher" in k for k in model.state_dict())


def test_without_a_teacher_the_model_uses_its_own_ipa_pass():
    model = build_model()
    assert model._teacher is None
    batch, z_p, m_p, logs_p, y_mask = _ipa_outputs(model)
    loss = _consistency(model, batch, z_p, m_p, logs_p, y_mask)
    torch.testing.assert_close(loss, torch.tensor(0.0), rtol=0, atol=1e-6)


def test_a_phonevits_checkpoint_is_not_a_teacher_or_a_warm_start_source(tmp_path):
    model = build_model()
    ckpt = tmp_path / "pv.ckpt"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams)}, ckpt)
    with pytest.raises(ValueError, match="is a PhoneVITS checkpoint"):
        attach_teacher(build_model(), ckpt)


# --- the input layer from the checkpoint -----------------------------------------------------

def _layer_output(model, symbol_index, seen=True, special=None):
    layer = model.model_g.enc_p.input_layer
    ids = torch.tensor([[4 if special is None else special]])
    features = torch.tensor([[SEGMENT_FEATURES[symbol_index]]]) if special is None else torch.zeros(1, 1, len(NAMES))
    segments = torch.tensor([[symbol_index if seen and special is None else -1]])
    with torch.no_grad():
        return layer.eval()(ids, features, segments)[0, 0]


def test_the_input_layer_gives_the_checkpoint_rows_for_seen_segments_and_specials(tmp_path):
    teacher, ckpt, config = make_teacher(tmp_path)
    emb = teacher.model_g.enc_p.emb.weight.detach() * 4.0
    model = build_model()
    report = init_input_layer(model, ckpt, config)
    assert report["exact"] == ["a", "b", "k", "o", "t", "g", "\u0261"]
    assert report["summed"] == ["\u00e3"]
    assert report["unmatched"] == ["\u0283"]
    for symbol in report["exact"]:
        torch.testing.assert_close(_layer_output(model, INVENTORY.index(symbol)), emb[TEACHER_MAP[symbol]],
                                   rtol=1e-4, atol=1e-5)
    # the nasal a is the sum of the rows of a and the combining tilde
    torch.testing.assert_close(_layer_output(model, INVENTORY.index("\u00e3")),
                               emb[TEACHER_MAP["a"]] + emb[TEACHER_MAP["\u0303"]], rtol=1e-4, atol=1e-5)
    for symbol, special_id in {"_": 0, "^": 1, "$": 2, " ": 3, "\u02c8": 5}.items():
        torch.testing.assert_close(_layer_output(model, 0, special=special_id), emb[TEACHER_MAP[symbol]],
                                   rtol=1e-4, atol=1e-5)
    # a comma, which the checkpoint lacks, keeps its start row
    assert not any(torch.allclose(_layer_output(model, 0, special=7), row) for row in emb)


def test_the_residual_keeps_two_segments_with_one_vector_apart_and_an_unseen_one_takes_the_fit(tmp_path):
    teacher, ckpt, config = make_teacher(tmp_path)
    emb = teacher.model_g.enc_p.emb.weight.detach() * 4.0
    model = build_model()
    init_input_layer(model, ckpt, config)
    g, g_ipa = INVENTORY.index("g"), INVENTORY.index("\u0261")
    assert SEGMENT_FEATURES[g] == SEGMENT_FEATURES[g_ipa], "the two letters g have one vector"
    one, two = _layer_output(model, g), _layer_output(model, g_ipa)
    torch.testing.assert_close(one, emb[TEACHER_MAP["g"]], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(two, emb[TEACHER_MAP["\u0261"]], rtol=1e-4, atol=1e-5)
    assert not torch.allclose(one, two)
    # the least-squares fit gives one vector for both: the mean of their rows
    unseen = _layer_output(model, g, seen=False)
    torch.testing.assert_close(unseen, (emb[TEACHER_MAP["g"]] + emb[TEACHER_MAP["\u0261"]]) / 2, rtol=1e-4, atol=1e-5)


def test_the_input_layer_comes_from_the_flag_of_the_warm_start(tmp_path):
    teacher, ckpt, config = make_teacher(tmp_path)
    model = build_model(init_phone_emb_from_checkpoint=True, checkpoint_config=str(config))
    get_engine("phonevits").load_checkpoint(model, ckpt, discard_encoder=True)
    torch.testing.assert_close(_layer_output(model, INVENTORY.index("k")),
                               teacher.model_g.enc_p.emb.weight[TEACHER_MAP["k"]].detach() * 4.0,
                               rtol=1e-4, atol=1e-5)


def test_a_warm_start_without_the_flag_keeps_the_start_input_layer(tmp_path):
    _, ckpt, config = make_teacher(tmp_path)
    model = build_model(checkpoint_config=str(config))
    before = snapshot(model, ("model_g.enc_p.input_layer.",))
    get_engine("phonevits").load_checkpoint(model, ckpt, discard_encoder=True)
    assert changed(before, model) == []


def test_a_checkpoint_without_symbols_asks_for_its_config(tmp_path):
    _, ckpt, _ = make_teacher(tmp_path)
    with pytest.raises(ValueError, match="--checkpoint-config"):
        init_input_layer(build_model(), ckpt)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_the_input_layer_follows_the_device_and_dtype_of_the_model(tmp_path, device):
    """The checkpoint is read on the CPU in float32; the model can be on a GPU or in another dtype."""
    teacher, ckpt, config = make_teacher(tmp_path)
    model = build_model().to(device=device, dtype=torch.float64)
    init_input_layer(model, ckpt, config)
    assert model.model_g.enc_p.input_layer.residual.weight.dtype == torch.float64
    layer = model.model_g.enc_p.input_layer.eval()
    features = torch.tensor([[SEGMENT_FEATURES[2]]], dtype=torch.float64, device=device)
    with torch.no_grad():
        got = layer(torch.tensor([[4]], device=device), features, torch.tensor([[2]], device=device))[0, 0].cpu()
    torch.testing.assert_close(got, teacher.model_g.enc_p.emb.weight[TEACHER_MAP["k"]].detach().double() * 4.0,
                               rtol=1e-4, atol=1e-5)


# --- language ids -----------------------------------------------------------------------

def language_model(**overrides):
    return build_model(n_langs=3, gin_channels=8, encoder_lang=True, **overrides)


def test_language_ids_reach_the_batch_in_the_batch_order(tmp_path):
    write_dataset(tmp_path, lang_ids=[0, 1, 2, 1], num_langs=3)
    model = get_engine("phonevits").create_model(adapt_config(), [tmp_path])
    assert model.hparams.n_langs == 3 and model.hparams.gin_channels == 512
    assert model.model_g.emb_l.num_embeddings == 3
    loader = model.train_dataloader()
    collate = loader.collate_fn
    assert isinstance(collate, PhoneVitsCollate) and collate.has_language_id
    batch = collate([loader.dataset.dataset[i] for i in range(4)])
    # the collate sorts by decreasing frames; the frames grow with the row index
    assert batch.language_ids.tolist() == [1, 2, 1, 0]


def test_a_model_without_languages_has_no_language_input(tmp_path):
    write_dataset(tmp_path)
    model = get_engine("phonevits").create_model(adapt_config(), [tmp_path])
    assert model.model_g.emb_l is None and model.model_g.enc_p.enc_lang is None
    assert not model._make_collate().has_language_id


def test_the_encoder_language_vector_starts_at_zero():
    model = language_model().eval()
    enc_p = model.model_g.enc_p
    assert enc_p.enc_lang.num_embeddings == 3 and not enc_p.enc_lang.weight.any()
    batch = batch_in_mode(IPA)
    features, segments = model.segment_features(batch.input_segments), batch.input_segments
    with torch.no_grad():
        plain = enc_p(batch.phoneme_ids, batch.phoneme_lengths, None, features, segments)
        for lid in range(3):
            for got, want in zip(enc_p(batch.phoneme_ids, batch.phoneme_lengths, torch.full((4,), lid),
                                       features, segments), plain):
                assert torch.equal(got, want)


def test_a_language_trains_its_own_encoder_vector_and_leaves_the_embedding_frozen(tmp_path):
    write_dataset(tmp_path, lang_ids=[0, 1, 2, 1], num_langs=3)
    torch.manual_seed(0)
    model = get_engine("phonevits").create_model(adapt_config(freeze_backbone=True, learning_rate=1e-2), [tmp_path])
    emb_l = model.model_g.emb_l.weight.clone()
    fit(model)
    assert torch.equal(model.model_g.emb_l.weight, emb_l)
    enc_lang = model.model_g.enc_p.enc_lang
    assert enc_lang.weight.requires_grad and all(enc_lang.weight[i].abs().sum() > 0 for i in range(3))


def test_the_language_id_conditions_the_frozen_loss():
    model = language_model(freeze_backbone=True)
    with torch.no_grad():
        model.model_g.emb_l.weight.normal_()
    torch.manual_seed(1)
    batch = batch_in_mode(IPA)
    losses = []
    for lid in (0, 2):
        batch.language_ids = torch.full((4,), lid)
        torch.manual_seed(2)
        outputs = model.model_g(batch.phoneme_ids, batch.phoneme_lengths, batch.spectrograms,
                                batch.spectrogram_lengths, lid=batch.language_ids, prior_only=True,
                                features=model.segment_features(batch.input_segments),
                                segment_index=batch.input_segments)
        losses.append(outputs[6][1].sum().item())
    assert losses[0] != losses[1]


# --- command line ----------------------------------------------------------------------------

def _invoke(tmp_path, *args):
    from click.testing import CliRunner
    from phoonnx_train.train import main
    write_dataset(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"phoneme_id_map": {"_": 0}, "num_symbols": 1}))
    return CliRunner().invoke(main, ["--dataset-dir", str(tmp_path), *args])


@pytest.mark.parametrize("flag", [["--freeze-backbone"], ["--init-phone-emb-from-checkpoint"],
                                  ["--residual-dropout", "0.2"]])
def test_the_adaptation_flags_apply_to_the_phonevits_engine_only(tmp_path, flag):
    result = _invoke(tmp_path, *flag)
    assert result.exit_code == 2
    assert "apply to the phonevits engine only" in result.output


def test_a_frozen_backbone_needs_a_warm_start(tmp_path):
    from click.testing import CliRunner
    from phoonnx_train.train import main
    from tests.train.phonevits_support import config_fields
    write_dataset(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"engine": "phonevits", "num_symbols": NUM_SYMBOLS,
                                                      **config_fields()}))
    result = CliRunner().invoke(main, ["--dataset-dir", str(tmp_path), "--engine", "phonevits", "--freeze-backbone"])
    assert result.exit_code == 2
    assert "needs --resume-from-checkpoint" in result.output


def test_input_features_do_not_apply_to_phonevits(tmp_path):
    from click.testing import CliRunner
    from phoonnx_train.train import main
    from tests.train.phonevits_support import config_fields
    write_dataset(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"engine": "phonevits", "num_symbols": NUM_SYMBOLS,
                                                      **config_fields()}))
    features = tmp_path / "features.json"
    features.write_text("{}")
    result = CliRunner().invoke(main, ["--dataset-dir", str(tmp_path), "--engine", "phonevits",
                                       "--input-features", str(features)])
    assert result.exit_code == 2
    assert "do not pass --input-features" in result.output


# --- the language count of the checkpoint ----------------------------------------------------

@pytest.mark.parametrize("model_langs", [0, 2])
def test_a_warm_start_stops_when_the_dataset_has_other_languages_than_the_checkpoint(tmp_path, model_langs):
    source = VitsModel(num_symbols=len(TEACHER_MAP), num_speakers=1, dataset=None, n_langs=3, gin_channels=8, **TINY)
    ckpt = tmp_path / "source.ckpt"
    torch.save({"state_dict": source.state_dict(), "hyper_parameters": dict(source.hparams)}, ckpt)
    model = build_model(n_langs=model_langs, gin_channels=8)
    with pytest.raises(ValueError, match=rf"has 3 languages .* the dataset has {model_langs}"):
        get_engine("phonevits").load_checkpoint(model, ckpt, discard_encoder=True)


def test_a_warm_start_with_the_same_language_count_copies_the_language_embedding(tmp_path):
    source = VitsModel(num_symbols=len(TEACHER_MAP), num_speakers=1, dataset=None, n_langs=3, gin_channels=8, **TINY)
    ckpt = tmp_path / "source.ckpt"
    torch.save({"state_dict": source.state_dict(), "hyper_parameters": dict(source.hparams)}, ckpt)
    model = build_model(n_langs=3, gin_channels=8, freeze_backbone=True)
    get_engine("phonevits").load_checkpoint(model, ckpt, discard_encoder=True)
    assert torch.equal(model.model_g.emb_l.weight, source.model_g.emb_l.weight)


# --- resume, old checkpoints, teacher language --------------------------------------------------

def test_a_frozen_run_resumes_from_its_own_checkpoint_with_the_full_state(tmp_path):
    write_dataset(tmp_path, lang_ids=[0, 1, 2, 1], num_langs=3)
    torch.manual_seed(0)
    first = get_engine("phonevits").create_model(
        adapt_config(freeze_backbone=True, duration_start_step=2, learning_rate=1e-2), [tmp_path])
    trainer = fit(first, steps=3)
    ckpt = tmp_path / "frozen.ckpt"
    trainer.save_checkpoint(ckpt)
    trained = snapshot(first, ("model_g.enc_p.", "ipa_head.", "model_g.dp."))

    torch.manual_seed(99)
    second = get_engine("phonevits").create_model(
        adapt_config(freeze_backbone=True, duration_start_step=2, learning_rate=1e-2), [tmp_path])
    assert changed(trained, second), "the new model starts with other weights"
    again = fit(second, steps=3, ckpt_path=str(ckpt))
    assert changed(trained, second) == []
    assert second.model_g.enc_p.enc_lang.weight.abs().sum() > 0
    assert again.global_step == 3 and len(again.optimizers) == 1
    # the restored Adam state continues the run
    moved = fit(second, steps=5, ckpt_path=str(ckpt))
    assert moved.global_step == 5
    assert changed(trained, second) != []


def test_a_frozen_run_takes_the_language_count_of_its_checkpoint(tmp_path):
    from phoonnx_train.train import _checkpoint_langs

    write_dataset(tmp_path, lang_ids=[0, 1, 2, 1], num_langs=3)
    torch.manual_seed(0)
    first = get_engine("phonevits").create_model(
        adapt_config(freeze_backbone=True, learning_rate=1e-2, n_langs=5), [tmp_path])
    trainer = fit(first, steps=2)
    ckpt = tmp_path / "frozen.ckpt"
    trainer.save_checkpoint(ckpt)
    assert first.model_g.emb_l.num_embeddings == 5

    rows = _checkpoint_langs(str(ckpt), 3)
    assert rows == 5
    second = get_engine("phonevits").create_model(
        adapt_config(freeze_backbone=True, learning_rate=1e-2, n_langs=rows), [tmp_path])
    again = fit(second, steps=2, ckpt_path=str(ckpt))
    assert again.global_step == 2
    assert second.model_g.emb_l.num_embeddings == 5 and second.model_g.enc_p.enc_lang.num_embeddings == 5


def test_a_checkpoint_without_encoder_lang_loads_without_it(tmp_path):
    model = build_model(n_langs=3, gin_channels=8)
    assert model.model_g.enc_p.enc_lang is None
    hparams = {k: v for k, v in dict(model.hparams).items() if k != "encoder_lang"}
    ckpt = tmp_path / "old.ckpt"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": hparams,
                "pytorch-lightning_version": "0.0.0", "global_step": 0, "epoch": 0}, ckpt)
    with trusting_torch_load():
        loaded = PhoneVitsModel.load_from_checkpoint(ckpt, dataset=None)
    assert loaded.model_g.enc_p.enc_lang is None


def test_a_new_model_has_the_encoder_language_vector_only_when_asked():
    assert language_model().model_g.enc_p.enc_lang is not None
    assert build_model(n_langs=3, gin_channels=8).model_g.enc_p.enc_lang is None


def test_the_teacher_reads_the_language_id(tmp_path):
    teacher, ckpt, _ = make_teacher(tmp_path, n_langs=3, gin_channels=8, encoder_lang=True)
    with torch.no_grad():
        teacher.model_g.enc_p.enc_lang.weight.normal_()
    torch.save({"state_dict": teacher.state_dict(), "hyper_parameters": dict(teacher.hparams)}, ckpt)
    model = language_model()
    attach_teacher(model, ckpt)
    batch, z_p, m_p, logs_p, y_mask = _ipa_outputs(model)
    lid = torch.tensor([0, 1, 2, 1])
    got = _consistency(model, batch, z_p, m_p, logs_p, y_mask, lid)
    torch.testing.assert_close(got, _oracle(teacher, batch, z_p, m_p, logs_p, y_mask, lid), rtol=1e-5, atol=1e-6)
    assert not torch.allclose(_oracle(teacher, batch, z_p, m_p, logs_p, y_mask, lid),
                              _oracle(teacher, batch, z_p, m_p, logs_p, y_mask, None))
