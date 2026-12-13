"""PhoneVITS adaptation of a trained VITS checkpoint: frozen backbone, consistency teacher,
symbol-mapped phone rows, and language ids. Every model is tiny and random, and runs on the CPU.
"""
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("pytorch_lightning")
pytest.importorskip("phonematcher")

import pytorch_lightning as pl  # noqa: E402

from phoonnx_train.engines import get_engine  # noqa: E402
from phoonnx_train.engines.base import TrainingEngineConfig  # noqa: E402
from phoonnx_train.phonevits.lightning import PhoneVitsModel  # noqa: E402
from phoonnx_train.torch_compat import trusting_torch_load  # noqa: E402
from phoonnx_train.phonevits.sampler import IPA, PhoneVitsCollate  # noqa: E402
from phoonnx_train.phonevits.warmstart import attach_teacher, init_phone_rows  # noqa: E402
from phoonnx_train.vits.lightning import VitsModel  # noqa: E402
from phoonnx_train.vits.models import maximum_path_attn  # noqa: E402
from tests.test_phonevits_model import (GRAPHEME_MAP, NUM_SYMBOLS, PHONE_MAP, SENTENCES,  # noqa: E402
                                        SYMBOL_KINDS, TINY, _engine_config, _ipa_outputs,
                                        batch_in_mode, build_model, phone_features, utterance)

pytestmark = pytest.mark.usefixtures("release_memory_each_test")

# the ids of the teacher checkpoint: the phone symbols of the model in the reverse order
TEACHER_MAP = {symbol: len(PHONE_MAP) - 1 - i for symbol, i in PHONE_MAP.items()}
FROZEN = ("model_g.dec.", "model_g.flow.", "model_g.enc_q.", "model_d.")


def write_dataset(path: Path, lang_ids=None, num_langs=None):
    """The four sentences as a dataset with a different number of frames each, so the batch order is known."""
    rows = []
    for index, (text, words) in enumerate(SENTENCES):
        utt = utterance(text, words, frames=24 + 4 * index)
        torch.save(utt.audio_norm, path / f"norm{index}.pt")
        torch.save(utt.spectrogram, path / f"spec{index}.pt")
        row = {"phoneme_ids": utt.phoneme_ids.tolist(), "audio_norm_path": str(path / f"norm{index}.pt"),
               "audio_spec_path": str(path / f"spec{index}.pt"), "text": text,
               "text_ids": utt.text_ids.tolist(), "phone_ids": utt.phone_ids.tolist(),
               "word_spans": utt.word_spans}
        if lang_ids is not None:
            row["language_id"] = lang_ids[index]
        rows.append(json.dumps(row))
    (path / "dataset.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    if num_langs:
        (path / "config.json").write_text(json.dumps({"num_langs": num_langs}), encoding="utf-8")


def adapt_config(**extra):
    config = _engine_config()
    config.extra.update(extra)
    return config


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


def make_teacher(tmp_path, drop=()):
    """A random plain VITS checkpoint with its own phone ids, and the config.json that names them."""
    torch.manual_seed(5)
    teacher = VitsModel(num_symbols=len(TEACHER_MAP), num_speakers=1, dataset=None, **TINY).eval()
    ckpt = tmp_path / "teacher.ckpt"
    torch.save({"state_dict": teacher.state_dict(), "hyper_parameters": dict(teacher.hparams)}, ckpt)
    config = tmp_path / "teacher.json"
    config.write_text(json.dumps({"phoneme_id_map": {s: [i] for s, i in TEACHER_MAP.items() if s not in drop}}))
    return teacher, ckpt, config


# --- frozen backbone ------------------------------------------------------------------

def test_a_frozen_backbone_trains_only_the_input_side(tmp_path):
    write_dataset(tmp_path)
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
    write_dataset(tmp_path)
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
    write_dataset(tmp_path)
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
    source = VitsModel(num_symbols=9, num_speakers=1, dataset=None, **TINY)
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
    source = VitsModel(num_symbols=9, num_speakers=1, dataset=None, gin_channels=8, **TINY)
    ckpt = tmp_path / "source.ckpt"
    torch.save({"state_dict": source.state_dict(), "hyper_parameters": dict(source.hparams)}, ckpt)
    model = build_model(freeze_backbone=True, n_langs=3, gin_channels=8)
    with pytest.raises(ValueError, match="emb_l"):
        get_engine("phonevits").load_checkpoint(model, ckpt, discard_encoder=True)


# --- consistency teacher ------------------------------------------------------------------

def test_the_teacher_prior_is_the_consistency_target(tmp_path):
    teacher, ckpt, config = make_teacher(tmp_path)
    model = build_model()
    attach_teacher(model, ckpt, config)
    batch, z_p, m_p, logs_p, y_mask = _ipa_outputs(model)
    got = model.consistency_loss(batch.phone_ids, batch.phone_lengths, z_p, m_p, logs_p, y_mask)

    # the oracle: the teacher reads the same symbols under its own ids
    teacher_ids = batch.phone_ids.clone().apply_({PHONE_MAP[s]: TEACHER_MAP[s] for s in PHONE_MAP}.__getitem__)
    with torch.no_grad():
        _, m_i, logs_i, x_mask = teacher.model_g.enc_p(teacher_ids, batch.phone_lengths)
        attn = maximum_path_attn(z_p, m_i, logs_i, x_mask, y_mask).squeeze(1)
        m_i = torch.matmul(attn, m_i.transpose(1, 2)).transpose(1, 2)
        logs_i = torch.matmul(attn, logs_i.transpose(1, 2)).transpose(1, 2)
    expected = (((m_p - m_i) ** 2 + (logs_p - logs_i) ** 2) * y_mask).sum() / (y_mask.sum() * m_p.size(1))
    assert expected > 0, "the student and the teacher differ, so the target is the teacher"
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


def test_a_teacher_without_a_phone_symbol_stops_the_run(tmp_path):
    _, ckpt, config = make_teacher(tmp_path, drop=("k", "o"))
    with pytest.raises(ValueError, match=r"has no symbol for \['k', 'o'\]"):
        attach_teacher(build_model(), ckpt, config)


def test_a_teacher_leaves_its_weights_and_the_checkpoint_alone(tmp_path):
    _, ckpt, config = make_teacher(tmp_path)
    write_dataset(tmp_path)
    torch.manual_seed(0)
    model = get_engine("phonevits").create_model(
        adapt_config(freeze_backbone=True, consistency_teacher=str(ckpt), checkpoint_config=str(config),
                     modality_probs=(1.0, 0.0, 0.0)),
        [tmp_path])
    enc_p, _ = model._teacher
    before = {k: v.clone() for k, v in enc_p.state_dict().items()}
    calls = []
    enc_p.register_forward_hook(lambda *a: calls.append(1))
    fit(model)
    assert len(calls) == 3, "one teacher pass for each step"
    assert all(torch.equal(v, enc_p.state_dict()[k]) for k, v in before.items())
    assert not any(p.requires_grad for p in enc_p.parameters()) and not enc_p.training
    assert not any(k.startswith("_teacher") or "teacher" in k for k in model.state_dict())


def test_without_a_teacher_the_model_uses_its_own_ipa_pass():
    model = build_model()
    assert model._teacher is None
    batch, z_p, m_p, logs_p, y_mask = _ipa_outputs(model)
    loss = model.consistency_loss(batch.phone_ids, batch.phone_lengths, z_p, m_p, logs_p, y_mask)
    torch.testing.assert_close(loss, torch.tensor(0.0), rtol=0, atol=1e-6)


def test_a_teacher_symbol_that_no_row_uses_is_not_required(tmp_path):
    _, ckpt, config = make_teacher(tmp_path, drop=("k", "o"))
    used = {i for s, i in PHONE_MAP.items() if s not in ("k", "o")}
    model = build_model()
    attach_teacher(model, ckpt, config, used_ids=used)
    assert model._teacher[1][PHONE_MAP["k"]] == 0 and model._teacher[1][PHONE_MAP["o"]] == 0
    assert model._teacher[1][PHONE_MAP["t"]] == TEACHER_MAP["t"]
    with pytest.raises(ValueError, match=r"has no symbol for \['k'\]"):
        attach_teacher(build_model(), ckpt, config, used_ids=used | {PHONE_MAP["k"]})


def test_phone_rows_count_the_unmatched_symbols_that_no_row_uses_apart(tmp_path):
    _, ckpt, config = make_teacher(tmp_path, drop=("t", "k"))
    used = {i for s, i in PHONE_MAP.items() if s != "k"}
    report = init_phone_rows(build_model(), ckpt, config, used_ids=used)
    assert (report["unmatched"], report["unmatched_unused"]) == (["t"], ["k"])


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_phone_rows_follow_the_device_and_dtype_of_the_model(tmp_path, device):
    """The checkpoint is read on the CPU in float32; the model can be on a GPU or in another dtype."""
    teacher, ckpt, config = make_teacher(tmp_path)
    model = build_model().to(device=device, dtype=torch.float64)
    report = init_phone_rows(model, ckpt, config)
    layer = model.model_g.enc_p.input_layer
    assert layer.phones.base.weight.dtype == torch.float64
    emb = teacher.model_g.enc_p.emb.weight.detach().double()
    with torch.no_grad():
        for symbol in report["exact"]:
            got = layer(torch.tensor([PHONE_MAP[symbol]], device=device))[0].cpu()
            torch.testing.assert_close(got, emb[TEACHER_MAP[symbol]] * 4.0, rtol=1e-4, atol=1e-5)


def test_used_phone_ids_come_from_the_rows_of_the_dataset(tmp_path):
    from phoonnx_train.phonevits.warmstart import used_phone_ids

    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_text('{"phone_ids": [1, 5, 7]}\n{"phone_ids": [5, 9]}\n', encoding="utf-8")
    second.write_text('{"phone_ids": [2]}\n\n', encoding="utf-8")
    assert used_phone_ids([first, second]) == {1, 2, 5, 7, 9}


# --- phone rows from the checkpoint -----------------------------------------------------

def test_phone_rows_copy_the_checkpoint_rows_by_symbol(tmp_path):
    teacher, ckpt, config = make_teacher(tmp_path, drop=("t",))
    model = build_model()
    layer = model.model_g.enc_p.input_layer
    ids = torch.tensor([PHONE_MAP["t"]])
    with torch.no_grad():
        t_before = layer(ids).clone()
    report = init_phone_rows(model, ckpt, config)
    assert report == {"exact": [s for s in PHONE_MAP if s != "t"], "base_only": [], "unmatched": ["t"],
                      "unmatched_unused": []}
    emb = teacher.model_g.enc_p.emb.weight.detach()
    with torch.no_grad():
        for symbol in report["exact"]:
            got = layer(torch.tensor([PHONE_MAP[symbol]]))[0]
            torch.testing.assert_close(got, emb[TEACHER_MAP[symbol]] * 4.0, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(layer(ids), t_before)
        # a grapheme keeps its own vector
        assert not torch.allclose(layer(torch.tensor([GRAPHEME_MAP["a"]]))[0], emb[TEACHER_MAP["a"]] * 4.0)


def test_phone_rows_come_from_the_flag_of_the_warm_start(tmp_path):
    teacher, ckpt, config = make_teacher(tmp_path)
    model = build_model(init_phone_emb_from_checkpoint=True, checkpoint_config=str(config))
    get_engine("phonevits").load_checkpoint(model, ckpt, discard_encoder=True)
    got = model.model_g.enc_p.input_layer(torch.tensor([PHONE_MAP["k"]]))[0]
    torch.testing.assert_close(got, teacher.model_g.enc_p.emb.weight[TEACHER_MAP["k"]].detach() * 4.0,
                               rtol=1e-5, atol=1e-5)


def test_a_checkpoint_without_symbols_asks_for_its_config(tmp_path):
    _, ckpt, _ = make_teacher(tmp_path)
    with pytest.raises(ValueError, match="--checkpoint-config"):
        init_phone_rows(build_model(), ckpt)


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
    with torch.no_grad():
        plain = enc_p(batch.phoneme_ids, batch.phoneme_lengths)
        for lid in range(3):
            for got, want in zip(enc_p(batch.phoneme_ids, batch.phoneme_lengths,
                                       torch.full((4,), lid)), plain):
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
    batch = batch_in_mode(IPA)
    model.eval()
    with torch.no_grad():
        outs = [model.model_g.enc_p(batch.phoneme_ids, batch.phoneme_lengths, torch.full((4,), lid))[1]
                for lid in range(3)]
    assert not torch.allclose(outs[0], outs[1]) and not torch.allclose(outs[1], outs[2])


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
                                batch.spectrogram_lengths, lid=batch.language_ids, prior_only=True)
        losses.append(outputs[6][1].sum().item())
    assert losses[0] != losses[1]


def test_export_keeps_the_signature_and_the_encoder_language_vector_reaches_the_graph(tmp_path):
    import numpy as np
    import onnxruntime

    model = language_model().eval()
    with torch.no_grad():
        for p in [*model.model_g.enc_p.input_layer.parameters(), *model.ipa_head.parameters()]:
            p.normal_()
        for p in [*model.model_g.enc_p.enc_lang.parameters(), *model.model_g.emb_l.parameters()]:
            p.normal_(0.0, 0.5)
    ckpt = tmp_path / "pv.ckpt"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams),
                "pytorch-lightning_version": "0.0.0", "global_step": 0, "epoch": 0}, ckpt)
    config = {"engine": "phonevits", "audio": {"sample_rate": 16000}, "phoneme_type": "orthography2ipa",
              "text_casing": "lower", "phoneme_id_map": {k: [v] for k, v in PHONE_MAP.items()},
              "grapheme_id_map": GRAPHEME_MAP, "symbol_kinds": SYMBOL_KINDS, "num_symbols": NUM_SYMBOLS}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    onnx_path = get_engine("phonevits").export_onnx(ckpt, tmp_path / "config.json", out)
    ids = torch.tensor([[1, 9, 3, 11, 9, 12, 3, 0, 6, 0, 4, 0, 7, 2]])
    sess = onnxruntime.InferenceSession(str(onnx_path))
    assert [i.name for i in sess.get_inputs()] == ["input", "input_lengths", "scales", "langid"]
    for lid in (0, 2):
        with torch.no_grad():
            expected = model.model_g.infer(ids, torch.tensor([ids.size(1)]), noise_scale=0.0, noise_scale_w=0.0,
                                           lid=torch.tensor([lid]))[0].squeeze().numpy()
        got = sess.run(None, {"input": ids.numpy(), "input_lengths": np.array([ids.size(1)]),
                              "scales": np.array([0.0, 1.0, 0.0], dtype=np.float32),
                              "langid": np.array([lid])})[0].squeeze()
        assert float(np.abs(got - expected).max()) < 1e-4, lid


# --- command line ----------------------------------------------------------------------------

def _invoke(tmp_path, *args):
    from click.testing import CliRunner
    from phoonnx_train.train import main
    write_dataset(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"phoneme_id_map": PHONE_MAP, "num_symbols": 9}))
    return CliRunner().invoke(main, ["--dataset-dir", str(tmp_path), *args])


@pytest.mark.parametrize("flag", [["--freeze-backbone"], ["--init-phone-emb-from-checkpoint"]])
def test_the_adaptation_flags_apply_to_the_phonevits_engine_only(tmp_path, flag):
    result = _invoke(tmp_path, *flag)
    assert result.exit_code == 2
    assert "apply to the phonevits engine only" in result.output


def test_a_frozen_backbone_needs_a_warm_start(tmp_path):
    json_config = {"engine": "phonevits", "phoneme_id_map": PHONE_MAP, "grapheme_id_map": GRAPHEME_MAP,
                   "symbol_kinds": SYMBOL_KINDS, "num_symbols": NUM_SYMBOLS}
    write_dataset(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(json_config))
    from click.testing import CliRunner
    from phoonnx_train.train import main
    result = CliRunner().invoke(main, ["--dataset-dir", str(tmp_path), "--engine", "phonevits",
                                       "--freeze-backbone"])
    assert result.exit_code == 2
    assert "needs --resume-from-checkpoint" in result.output


# --- the language count of the checkpoint ----------------------------------------------------

@pytest.mark.parametrize("model_langs", [0, 2])
def test_a_warm_start_stops_when_the_dataset_has_other_languages_than_the_checkpoint(tmp_path, model_langs):
    source = VitsModel(num_symbols=9, num_speakers=1, dataset=None, n_langs=3, gin_channels=8, **TINY)
    ckpt = tmp_path / "source.ckpt"
    torch.save({"state_dict": source.state_dict(), "hyper_parameters": dict(source.hparams)}, ckpt)
    model = build_model(n_langs=model_langs, gin_channels=8)
    with pytest.raises(ValueError, match=rf"has 3 languages .* the dataset has {model_langs}"):
        get_engine("phonevits").load_checkpoint(model, ckpt, discard_encoder=True)


def test_a_warm_start_with_the_same_language_count_copies_the_language_embedding(tmp_path):
    source = VitsModel(num_symbols=9, num_speakers=1, dataset=None, n_langs=3, gin_channels=8, **TINY)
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
    from phoonnx_train.phonevits.warmstart import load_encoder

    model = build_model(n_langs=3, gin_channels=8)
    assert model.model_g.enc_p.enc_lang is None
    hparams = {k: v for k, v in dict(model.hparams).items() if k != "encoder_lang"}
    ckpt = tmp_path / "old.ckpt"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": hparams,
                "pytorch-lightning_version": "0.0.0", "global_step": 0, "epoch": 0}, ckpt)
    assert not any("enc_lang" in k for k in model.state_dict())
    with trusting_torch_load():
        loaded = PhoneVitsModel.load_from_checkpoint(ckpt, dataset=None)
    assert loaded.model_g.enc_p.enc_lang is None
    assert load_encoder(ckpt).model_g.enc_p.enc_lang is None


def test_a_new_model_has_the_encoder_language_vector_only_when_asked():
    assert language_model().model_g.enc_p.enc_lang is not None
    assert build_model(n_langs=3, gin_channels=8).model_g.enc_p.enc_lang is None


def test_the_teacher_reads_the_language_id(tmp_path):
    torch.manual_seed(5)
    teacher = VitsModel(num_symbols=len(TEACHER_MAP), num_speakers=1, dataset=None, n_langs=3, gin_channels=8,
                        encoder_lang=True, **TINY).eval()
    with torch.no_grad():
        teacher.model_g.enc_p.enc_lang.weight.normal_()
    ckpt = tmp_path / "teacher.ckpt"
    torch.save({"state_dict": teacher.state_dict(), "hyper_parameters": dict(teacher.hparams)}, ckpt)
    config = tmp_path / "teacher.json"
    config.write_text(json.dumps({"phoneme_id_map": {s: [i] for s, i in TEACHER_MAP.items()}}))
    model = language_model()
    attach_teacher(model, ckpt, config)
    batch, z_p, m_p, logs_p, y_mask = _ipa_outputs(model)
    lid = torch.tensor([0, 1, 2, 1])
    got = model.consistency_loss(batch.phone_ids, batch.phone_lengths, z_p, m_p, logs_p, y_mask, lid)

    teacher_ids = batch.phone_ids.clone().apply_({PHONE_MAP[s]: TEACHER_MAP[s] for s in PHONE_MAP}.__getitem__)

    def oracle(lids):
        with torch.no_grad():
            _, m_i, logs_i, x_mask = teacher.model_g.enc_p(teacher_ids, batch.phone_lengths, lids)
            attn = maximum_path_attn(z_p, m_i, logs_i, x_mask, y_mask).squeeze(1)
            m_i = torch.matmul(attn, m_i.transpose(1, 2)).transpose(1, 2)
            logs_i = torch.matmul(attn, logs_i.transpose(1, 2)).transpose(1, 2)
        return (((m_p - m_i) ** 2 + (logs_p - logs_i) ** 2) * y_mask).sum() / (y_mask.sum() * m_p.size(1))

    torch.testing.assert_close(got, oracle(lid), rtol=1e-5, atol=1e-6)
    assert not torch.allclose(oracle(lid), oracle(None))
