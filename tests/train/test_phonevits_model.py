"""PhoneVITS training model: input layer, modality sampler, CTC head, consistency loss, engine and export.

Every model here is tiny and random, and runs on the CPU in seconds.
"""
import json
from collections import Counter

import pytest
import torch

pytest.importorskip("pytorch_lightning")
pytest.importorskip("phonematcher")

from phoonnx_train.engines import get_engine  # noqa: E402
from phoonnx_train.phonevits.input_layer import PhoneInput  # noqa: E402
from phoonnx_train.phonevits.lightning import PhoneVitsModel  # noqa: E402
from phoonnx_train.phonevits.sampler import IPA, MIXED, TEXT, ModalitySampler  # noqa: E402
from tests.train.phonevits_support import (GRAPHEME_MAP, INVENTORY, NAMES, NUM_SYMBOLS, SENTENCES,  # noqa: E402
                                     SEGMENT_FEATURES, TINY, batch_in_mode, build_model, collate, config_fields,
                                     encode, engine_config, utterance, write_dataset)


# --- input layer ----------------------------------------------------------------

def layer(**kwargs):
    torch.manual_seed(1)
    return PhoneInput(NUM_SYMBOLS, len(INVENTORY), len(NAMES), 16, **kwargs)


def read(layer_, ids, segments, features=None):
    ids, segments = torch.tensor([ids]), torch.tensor([segments])
    if features is None:
        features = torch.tensor([[SEGMENT_FEATURES[s] if s >= 0 else [0.0] * len(NAMES) for s in segments[0]]])
    return layer_(ids, features, segments)[0]


def test_a_phone_is_the_projection_of_its_features_plus_its_residual_row():
    module = layer().eval()
    with torch.no_grad():
        module.residual.weight.normal_()
        got = read(module, [4], [2])
        features = torch.tensor(SEGMENT_FEATURES[2])
        expected = module.proj(features) + module.residual.weight[2] * 4.0
    torch.testing.assert_close(got[0], expected)


def test_an_unseen_segment_has_no_residual():
    module = layer().eval()
    with torch.no_grad():
        module.residual.weight.normal_()
        features = torch.tensor([[SEGMENT_FEATURES[2]]])
        unseen = module(torch.tensor([[4]]), features, torch.tensor([[-1]]))[0, 0]
        assert torch.equal(unseen, module.proj(features[0, 0]))
        seen = module(torch.tensor([[4]]), features, torch.tensor([[2]]))[0, 0]
    assert not torch.allclose(seen, unseen)


def test_the_residual_and_the_kind_and_language_rows_start_at_zero():
    module = layer()
    assert not module.residual.weight.any() and not module.kind.weight.any()
    assert not build_model(n_langs=3, gin_channels=8, encoder_lang=True).model_g.enc_p.enc_lang.weight.any()


def test_a_grapheme_special_and_phone_take_the_embedding_table_or_the_features():
    module = layer().eval()
    with torch.no_grad():
        for special in (0, 1, 2, 3, 5, 12):
            torch.testing.assert_close(read(module, [special], [-1])[0], module.tokens.weight[special] * 4.0)
        torch.testing.assert_close(read(module, [GRAPHEME_MAP["a"]], [-1])[0],
                                   module.tokens.weight[GRAPHEME_MAP["a"]] * 4.0)


def test_residual_dropout_zeroes_whole_positions_in_training_only():
    module = layer(residual_dropout=0.5)
    with torch.no_grad():
        module.residual.weight.normal_()
    ids = torch.full((1, 400), 4)
    segments = torch.full((1, 400), 2)
    features = torch.tensor(SEGMENT_FEATURES[2]).expand(1, 400, -1)
    with torch.no_grad():
        plain = module.proj(features)[0]
        module.train()
        out = module(ids, features, segments)[0]
        dropped = torch.isclose(out, plain).all(dim=1)
        # the other positions keep the whole residual
        torch.testing.assert_close(out[~dropped] - plain[~dropped],
                                   (module.residual.weight[2] * 4.0).expand(int((~dropped).sum()), -1))
        module.eval()
        full = module(ids, features, segments)[0]
    assert 0.35 < dropped.float().mean() < 0.65
    assert not torch.isclose(full, plain).all(dim=1).any()


def test_feature_dropout_zeroes_single_features_in_training_only():
    module = layer(feature_dropout=0.5)
    ids, segments = torch.full((1, 200), 4), torch.full((1, 200), -1)
    features = torch.ones(1, 200, len(NAMES))
    with torch.no_grad():
        module.train()
        a = module(ids, features, segments)[0]
        b = module(ids, features, segments)[0]
        module.eval()
        c = module(ids, features, segments)[0]
        d = module(ids, features, segments)[0]
    assert not torch.allclose(a, b)
    assert torch.equal(c, d)
    # evaluation uses every feature
    torch.testing.assert_close(c[0], module.proj(torch.ones(len(NAMES))))


def test_dropout_values_are_checked():
    with pytest.raises(ValueError, match="residual_dropout needs 0 <= p < 1"):
        layer(residual_dropout=1.0)


# --- modality sampler -----------------------------------------------------------

def test_mode_frequencies_follow_modality_probs():
    sampler = ModalitySampler((0.4, 0.3, 0.3), generator=torch.Generator().manual_seed(1))
    counts = Counter(sampler.mode(mixable=True) for _ in range(10_000))
    freqs = [counts[m] / 10_000 for m in (TEXT, IPA, MIXED)]
    for got, want in zip(freqs, (0.4, 0.3, 0.3)):
        assert abs(got - want) < 0.02


def test_a_row_without_word_spans_is_never_mixed():
    sampler = ModalitySampler((0.4, 0.3, 0.3), generator=torch.Generator().manual_seed(2))
    counts = Counter(sampler.mode(mixable=False) for _ in range(10_000))
    assert counts[MIXED] == 0
    assert abs(counts[TEXT] / 10_000 - 0.4 / 0.7) < 0.02
    utt = utterance("a cot a bat", ["a", "kot", "a", "bat"], spans=False)
    batch = collate((0.2, 0.0, 0.8))([utt] * 50)
    assert set(batch.modes.tolist()) == {TEXT}
    with pytest.raises(ValueError, match="cannot be mixed"):
        collate((0.0, 0.0, 1.0))([utt])


def test_mixed_keeps_word_order_and_replaces_whole_words_with_their_segment_indices():
    text, words = "a cot a bat", ["a", "kot", "a", "bat"]
    text_ids, phone_ids, segments, spans = encode(text, words)
    text_ids, phone_ids, segments = torch.LongTensor(text_ids), torch.LongTensor(phone_ids), torch.LongTensor(segments)
    sampler = ModalitySampler((0, 0, 1), generator=torch.Generator().manual_seed(3))
    seen_ratios = set()
    for _ in range(200):
        mode, seq, seq_segments = sampler.sample(text_ids, phone_ids, segments, spans)
        assert mode == MIXED and seq.shape == seq_segments.shape
        # independent oracle: every word is either its grapheme ids or its phone ids, in order
        options = [[(text_ids[s["text"][0]:s["text"][1]].tolist(), [-1] * (s["text"][1] - s["text"][0]), False),
                    (phone_ids[s["phone"][0]:s["phone"][1]].tolist(), segments[s["phone"][0]:s["phone"][1]].tolist(),
                     True)] for s in spans]
        rest, rest_segments, replaced = seq.tolist(), seq_segments.tolist(), 0
        assert rest[0] == 1 and rest[-1] == 2
        rest, rest_segments = rest[1:-1], rest_segments[1:-1]
        for index, choice in enumerate(options):
            if index:
                assert rest[0] == 3, "the word blank between words stays"
                rest, rest_segments = rest[1:], rest_segments[1:]
            match = [(ids, segs, is_phone) for ids, segs, is_phone in choice
                     if rest[:len(ids)] == ids and rest_segments[:len(ids)] == segs]
            assert match, f"word {index} is neither whole graphemes nor whole phones: {seq.tolist()}"
            ids, segs, is_phone = max(match, key=lambda m: len(m[0]))
            replaced += is_phone
            rest, rest_segments = rest[len(ids):], rest_segments[len(ids):]
        assert rest == []
        seen_ratios.add(replaced)
    # 0.3-0.5 of 4 words rounds to 1 or 2 words
    assert seen_ratios == {1, 2}


def test_the_collated_batch_has_the_segment_index_of_its_input():
    batch = batch_in_mode(IPA)
    assert batch.input_segments.tolist() == batch.phone_segments.tolist()
    assert (batch.input_segments[batch.phoneme_ids == 4] >= 0).all()
    assert (batch.input_segments[batch.phoneme_ids != 4] == -1).all()
    text = batch_in_mode(TEXT)
    assert (text.input_segments == -1).all()


# --- training steps -------------------------------------------------------------

@pytest.mark.parametrize("mode", [TEXT, IPA, MIXED])
def test_generator_and_discriminator_losses_are_finite_in_each_mode(mode):
    model = build_model()
    batch = batch_in_mode(mode)
    assert set(batch.modes.tolist()) == {mode}
    loss_g = model.training_step_g(batch)
    loss_d = model.training_step_d(batch)
    assert torch.isfinite(loss_g) and torch.isfinite(loss_d)
    loss_g.backward()
    head_grad = model.ipa_head.weight.grad
    if mode == IPA:
        assert head_grad is None, "the IPA head trains only on text and mixed rows"
    else:
        assert head_grad is not None and head_grad.abs().sum() > 0


def test_the_input_layer_trains_in_ipa_mode():
    model = build_model()
    batch = batch_in_mode(IPA)
    model.training_step_g(batch).backward()
    layer_ = model.model_g.enc_p.input_layer
    assert layer_.proj.weight.grad.abs().sum() > 0
    assert layer_.residual.weight.grad[:5].abs().sum() > 0


def encoder_hidden(model, batch):
    model.model_g.enc_p(batch.phoneme_ids, batch.phoneme_lengths, None,
                        model.segment_features(batch.input_segments), batch.input_segments)
    return model._enc_hidden


def test_ctc_loss_falls_on_a_four_utterance_overfit_loop():
    model = build_model()
    batch = batch_in_mode(TEXT)
    opt = torch.optim.Adam([*model.model_g.enc_p.parameters(), *model.ipa_head.parameters()], lr=1e-2)
    losses = []
    for _ in range(40):
        hidden = encoder_hidden(model, batch)
        loss = model.ctc_loss(hidden, batch.phoneme_lengths, batch.phone_ids, batch.phone_lengths,
                              batch.phone_segments)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def test_the_ctc_head_covers_the_inventory_and_its_targets_are_the_phone_segments():
    model = build_model()
    assert model.ipa_head.out_features == len(INVENTORY) + 1 and model.ctc.blank == len(INVENTORY)
    batch = batch_in_mode(TEXT)
    hidden = encoder_hidden(model, batch)
    # the loss of a zero-weight head is the CTC of uniform scores over len + 1 classes; the targets set its value
    model.ipa_head.weight.data.zero_()
    model.ipa_head.bias.data.zero_()
    got = model.ctc_loss(hidden, batch.phoneme_lengths, batch.phone_ids, batch.phone_lengths, batch.phone_segments)
    reference = torch.nn.CTCLoss(blank=len(INVENTORY), zero_infinity=True)
    log_probs = torch.full((2 * hidden.size(2), 4, len(INVENTORY) + 1), -torch.tensor(len(INVENTORY) + 1.0).log())
    targets = [torch.tensor([INVENTORY.index(c) for c in "".join(w)]) for _, w in SENTENCES]
    lengths = torch.tensor([t.numel() for t in targets])
    # the batch is sorted by the frames, which grow with nothing here: match each row by its target length
    order = sorted(range(4), key=lambda i: -batch.spectrogram_lengths[i].item())
    want = reference(log_probs, torch.nn.utils.rnn.pad_sequence([targets[i] for i in order], batch_first=True),
                     batch.phoneme_lengths * 2, lengths[order])
    torch.testing.assert_close(got, want)


def _ipa_outputs(model, teacher=False):
    batch = batch_in_mode(IPA, teacher=teacher)
    outputs = model.model_g(batch.phone_ids, batch.phone_lengths, batch.spectrograms, batch.spectrogram_lengths,
                            features=model.segment_features(batch.phone_segments), segment_index=batch.phone_segments)
    _, _, _, _, _, y_mask, (_, z_p, m_p, logs_p, _, _) = outputs
    return batch, z_p, m_p, logs_p, y_mask


def consistency(model, batch, z_p, m_p, logs_p, y_mask, lid=None):
    return model.consistency_loss(batch.phone_ids, batch.phone_lengths, batch.phone_segments, z_p, m_p, logs_p,
                                  y_mask, lid, batch.teacher_ids, batch.teacher_lengths)


def test_consistency_loss_is_zero_when_both_paths_read_the_same_input():
    model = build_model()
    loss = consistency(model, *_ipa_outputs(model))
    torch.testing.assert_close(loss, torch.tensor(0.0), rtol=0, atol=1e-6)


def test_consistency_loss_sends_no_gradient_into_the_ipa_path():
    model = build_model()
    batch = batch_in_mode(TEXT)
    outputs = model.model_g(batch.phoneme_ids, batch.phoneme_lengths, batch.spectrograms, batch.spectrogram_lengths,
                            features=model.segment_features(batch.input_segments),
                            segment_index=batch.input_segments)
    _, _, _, _, _, y_mask, (_, z_p, m_p, logs_p, _, _) = outputs
    ipa_outputs = []
    hook = model.model_g.enc_p.register_forward_hook(lambda m, i, o: ipa_outputs.append(o))
    loss = consistency(model, batch, z_p, m_p, logs_p, y_mask)
    hook.remove()
    assert loss > 0
    assert not any(t.requires_grad for t in ipa_outputs[0])
    model.zero_grad()
    loss.backward()
    layer_ = model.model_g.enc_p.input_layer
    # the text rows hold graphemes and specials; the feature rows are read only by the IPA path
    assert layer_.proj.weight.grad is None or layer_.proj.weight.grad.abs().sum() == 0
    assert layer_.residual.weight.grad is None or layer_.residual.weight.grad.abs().sum() == 0
    assert layer_.tokens.weight.grad.abs().sum() > 0


def test_consistency_weight_warms_up_and_skips_steps(monkeypatch):
    model = build_model(c_cons=0.2, cons_warmup_steps=4, cons_every_n=2)
    weights = []
    for step in range(6):
        monkeypatch.setattr(PhoneVitsModel, "global_step", property(lambda self, s=step: s))
        weights.append(model.consistency_weight())
    assert weights == pytest.approx([0.05, 0.0, 0.15, 0.0, 0.2, 0.0])


# --- checkpoints and the engine -------------------------------------------------

def test_a_checkpoint_with_another_inventory_does_not_load():
    model = build_model()
    other = dict(model.hparams, ctc_segments=INVENTORY[:-1])
    with pytest.raises(ValueError, match="ctc_segments"):
        model.on_load_checkpoint({"hyper_parameters": other, "state_dict": model.state_dict()})
    model.on_load_checkpoint({"hyper_parameters": dict(model.hparams), "state_dict": model.state_dict()})


def _old_format_checkpoint(tmp_path):
    hparams = {"num_symbols": 20, "symbol_kinds": [0, 1], "phoneme_id_map": {"a": [4]}, "c_ctc": 0.1}
    path = tmp_path / "old.ckpt"
    torch.save({"hyper_parameters": hparams, "state_dict": {}, "pytorch-lightning_version": "2.0"}, path)
    return path


def test_an_old_format_checkpoint_is_refused_by_the_export_with_a_clear_message(tmp_path):
    path = _old_format_checkpoint(tmp_path)
    with pytest.raises(ValueError, match=r"earlier PhoneVITS format.*Preprocess the dataset again with --phonevits"):
        get_engine("phonevits")._load_for_export(path)


def test_an_old_format_checkpoint_is_refused_by_the_resume_with_a_clear_message(tmp_path):
    from phoonnx_train.torch_compat import read_checkpoint
    path = _old_format_checkpoint(tmp_path)
    with pytest.raises(ValueError, match=r"earlier PhoneVITS format.*train again"):
        get_engine("phonevits").resumes_training_state(build_model(), read_checkpoint(path))


def test_hyperparameters_keep_the_phonevits_fields():
    model = build_model(c_ctc=0.3, residual_dropout=0.2)
    assert model.hparams.ctc_segments == INVENTORY
    assert model.hparams.c_ctc == 0.3 and model.hparams.residual_dropout == 0.2
    assert model.hparams.grapheme_id_map == GRAPHEME_MAP


def test_the_feature_table_must_fit_the_inventory():
    with pytest.raises(ValueError, match="one vector of len"):
        build_model(segment_features=SEGMENT_FEATURES[:-1])


def test_the_engine_trains_two_steps_with_lightning(tmp_path):
    import pytorch_lightning as pl
    write_dataset(tmp_path)
    torch.manual_seed(0)
    model = get_engine("phonevits").create_model(engine_config(), [tmp_path])
    assert type(model) is PhoneVitsModel
    trainer = pl.Trainer(logger=False, enable_checkpointing=False, accelerator="cpu", max_steps=2,
                         enable_progress_bar=False, enable_model_summary=False, limit_val_batches=0)
    trainer.fit(model)
    assert trainer.global_step >= 2
    for name in ("loss_gen_all", "loss_disc_all", "loss_ctc", "loss_cons"):
        assert torch.isfinite(trainer.callback_metrics[name])


def test_the_engine_refuses_a_dataset_without_phonevits_fields(tmp_path):
    write_dataset(tmp_path, phonevits=False)
    with pytest.raises(ValueError, match="preprocess the dataset with --phonevits"):
        get_engine("phonevits").create_model(engine_config(), [tmp_path])


# --- Export -------------------------------------------------------------------

EXPORT_LEAD = ["input", "features", "segment_index", "input_lengths", "scales"]
# BOS, a phone, a grapheme, the word blank, the phones of "kat", a stress mark, EOS
EXPORT_IDS = torch.tensor([[1, 4, 13, 3, 4, 4, 4, 5, 2]])
EXPORT_SEGMENTS = torch.tensor([[-1, 0, -1, -1, 2, 0, 4, -1, -1]])


def _export_config(**overrides):
    config = {"engine": "phonevits", "audio": {"sample_rate": 16000}, "phoneme_type": "orthography2ipa",
              "text_casing": "lower", "num_symbols": NUM_SYMBOLS, **config_fields()}
    config.update(overrides)
    return config


def _trained_checkpoint(tmp_path, **model_kwargs):
    """A random model with random input and head weights, saved as a Lightning checkpoint."""
    model = build_model(**model_kwargs).eval()
    with torch.no_grad():
        for p in [*model.model_g.enc_p.input_layer.parameters(), *model.ipa_head.parameters()]:
            p.normal_()
        if model.model_g.enc_p.enc_lang is not None:
            model.model_g.enc_p.enc_lang.weight.normal_(0.0, 0.5)
            model.model_g.emb_l.weight.normal_(0.0, 0.5)
    path = tmp_path / "pv.ckpt"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams),
                "pytorch-lightning_version": "0.0.0", "global_step": 0, "epoch": 0}, path)
    return model, path


def _export(tmp_path, config=None, model_kwargs=None, **kwargs):
    model, ckpt = _trained_checkpoint(tmp_path, **(model_kwargs or {}))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config or _export_config()), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    return model, get_engine("phonevits").export_onnx(ckpt, config_path, out, **kwargs)


def _features(segments):
    table = torch.tensor(SEGMENT_FEATURES + [[0.0] * len(NAMES)])
    return table[segments.clamp(min=-1)]


def _torch_output(model_g, ids, segments, features, lid=None):
    with torch.no_grad():
        return model_g.infer(ids, torch.tensor([ids.size(1)]), noise_scale=0.0, length_scale=1.0,
                             noise_scale_w=0.0, features=features, segment_index=segments,
                             lid=lid)[0].squeeze().numpy()


def _run(sess, ids, segments, features, **extra):
    import numpy as np
    feed = {"input": ids.numpy(), "features": features.numpy(), "segment_index": segments.numpy(),
            "input_lengths": np.array([ids.size(1)]), "scales": np.array([0.0, 1.0, 0.0], dtype=np.float32), **extra}
    return sess.run(None, feed)[0].squeeze()


def _phone_features(segments, ids):
    """The graph feature input: the vector of the segment at a phone position and zeros elsewhere."""
    features = _features(torch.where(ids == 4, segments.abs(), torch.full_like(segments, -1)))
    return features


def test_onnx_output_equals_the_torch_model_for_a_seen_and_an_unseen_segment(tmp_path):
    import numpy as np
    import onnxruntime
    model, onnx_path = _export(tmp_path)
    sess = onnxruntime.InferenceSession(str(onnx_path))
    assert [i.name for i in sess.get_inputs()] == EXPORT_LEAD
    assert [o.name for o in sess.get_outputs()] == ["output"]
    features = _phone_features(EXPORT_SEGMENTS, EXPORT_IDS)
    seen = _torch_output(model.model_g, EXPORT_IDS, EXPORT_SEGMENTS, features)
    # the same features with no residual row: the segment is unseen
    unseen_segments = torch.where(EXPORT_IDS == 4, torch.full_like(EXPORT_SEGMENTS, -1), EXPORT_SEGMENTS)
    unseen = _torch_output(model.model_g, EXPORT_IDS, unseen_segments, features)
    assert seen.shape != unseen.shape or float(np.abs(seen - unseen).max()) > 1e-3, "the residual changes the output"
    got_seen = _run(sess, EXPORT_IDS, EXPORT_SEGMENTS, features)
    got_unseen = _run(sess, EXPORT_IDS, unseen_segments, features)
    assert got_seen.shape == seen.shape
    assert float(np.abs(got_seen - seen).max()) < 1e-4
    assert float(np.abs(got_unseen - unseen).max()) < 1e-4


def test_onnx_runs_a_segment_that_is_not_in_the_inventory(tmp_path):
    import numpy as np
    import onnxruntime
    from phoonnx.phone_units import segment_vector

    model, onnx_path = _export(tmp_path)
    sess = onnxruntime.InferenceSession(str(onnx_path))
    ids = torch.tensor([[1, 4, 4, 2]])
    segments = torch.tensor([[-1, -1, -1, -1]])
    features = torch.zeros(1, 4, len(NAMES))
    features[0, 1] = torch.tensor(segment_vector("\u0288", NAMES))
    features[0, 2] = torch.tensor(segment_vector("a", NAMES))
    got = _run(sess, ids, segments, features)
    assert float(np.abs(got - _torch_output(model.model_g, ids, segments, features)).max()) < 1e-4


def test_a_loaded_voice_gives_the_audio_of_the_torch_model(tmp_path):
    """The export and its config load as a voice, and text with an IPA block gives the output of the checkpoint."""
    import numpy as np
    from phoonnx.config import SynthesisConfig
    from phoonnx.phone_units import segment_vector
    from phoonnx.postprocess import with_params
    from phoonnx.request import build_request
    from phoonnx.voice import TTSVoice

    config = _export_config(phoonnx_version="1.0.0", phoneme_type="graphemes", alphabet="ipa", lang_code="pt-PT",
                            num_langs=3, lang_id_map={"und": 0, "es-ES": 1, "pt-PT": 2})
    model, onnx_path = _export(tmp_path, config, dict(n_langs=3, gin_channels=8, encoder_lang=True))
    voice = TTSVoice.load(onnx_path, onnx_path.parent / "pv.json")
    quiet = SynthesisConfig(noise_scale=0.0, noise_w_scale=0.0)
    # "ʃ" is in the inventory and "ʈ" is not
    utterance, = voice.prepare("a [[ʃaʈ]] cat", quiet)
    ids = torch.tensor([[1, 13, 3, 4, 4, 4, 3, 15, 13, 17, 2]])
    segments = torch.full_like(ids, -1)
    segments[0, 3], segments[0, 4] = INVENTORY.index("ʃ"), INVENTORY.index("a")
    features = torch.zeros(1, ids.size(1), len(NAMES))
    for position, segment in ((3, "ʃ"), (4, "a"), (5, "ʈ")):
        features[0, position] = torch.tensor(segment_vector(segment, NAMES))
    assert list(utterance.ids) == ids[0].tolist()
    for language, lid in ((None, 2), ("es-ES", 1)):
        call = with_params(SynthesisConfig(noise_scale=0.0, noise_w_scale=0.0, language=language), utterance)
        request = build_request(voice.config, voice.adapter, utterance.ids, call,
                                defaults=voice.adapter.default_params())
        got = voice.adapter.synthesize(request, voice.session).audio
        expected = _torch_output(model.model_g, ids, segments, features, lid=torch.tensor([lid]))
        assert got.shape == expected.shape
        assert float(np.abs(got - expected).max()) < 1e-4, language


def test_onnx_metadata_values(tmp_path):
    import onnx
    from phoonnx.phone_units import SPECIAL_IDS
    _, onnx_path = _export(tmp_path)
    meta = {p.key: p.value for p in onnx.load(str(onnx_path)).metadata_props}
    assert meta["model_type"] == "phonevits"
    assert json.loads(meta["special_ids"]) == SPECIAL_IDS
    assert json.loads(meta["grapheme_id_map"]) == GRAPHEME_MAP
    assert json.loads(meta["feature_names"]) == NAMES
    assert meta["phonematcher_version"] == _export_config()["phonematcher_version"]
    assert json.loads(meta["input_modes"]) == ["text", "ipa", "mixed"]
    assert json.loads(meta["ctc_segments"]) == INVENTORY
    assert meta["n_vocab"] == str(NUM_SYMBOLS)
    assert "phoneme_id_map" not in meta


def test_the_graph_has_the_residual_table_and_no_ipa_head(tmp_path):
    import onnx
    _, onnx_path = _export(tmp_path)
    shapes = {tuple(t.dims) for t in onnx.load(str(onnx_path)).graph.initializer}
    hidden = TINY["hidden_channels"]
    assert (len(INVENTORY), hidden) in shapes, "one residual row for each inventory segment"
    assert (hidden, len(NAMES)) in shapes or (len(NAMES), hidden) in shapes, "W"
    assert (len(INVENTORY) + 1, hidden) not in shapes, "the IPA head weight"


def test_exported_config_fields(tmp_path):
    _, onnx_path = _export(tmp_path)
    config = json.loads((onnx_path.parent / "pv.json").read_text(encoding="utf-8"))
    assert config["engine"] == "phonevits"
    assert config["phoneme_type"] == "orthography2ipa"
    assert config["input_modes"] == ["text", "ipa", "mixed"]
    assert config["text_casing"] == "lower"
    assert config["grapheme_id_map"] == GRAPHEME_MAP
    assert config["ctc_segments"] == INVENTORY and config["feature_names"] == NAMES
    assert "segment_features" not in config and "phoneme_id_map" not in config


def test_a_multilingual_multispeaker_voice_takes_langid_then_sid(tmp_path):
    import numpy as np
    import onnxruntime
    kwargs = dict(n_langs=3, gin_channels=8, encoder_lang=True, num_speakers=2)
    model, onnx_path = _export(tmp_path, model_kwargs=kwargs)
    sess = onnxruntime.InferenceSession(str(onnx_path))
    assert [i.name for i in sess.get_inputs()] == EXPORT_LEAD + ["langid", "sid"]
    features = _phone_features(EXPORT_SEGMENTS, EXPORT_IDS)
    for lid, sid in ((0, 0), (2, 1)):
        with torch.no_grad():
            expected = model.model_g.infer(EXPORT_IDS, torch.tensor([EXPORT_IDS.size(1)]), noise_scale=0.0,
                                           noise_scale_w=0.0, features=features, segment_index=EXPORT_SEGMENTS,
                                           lid=torch.tensor([lid]), sid=torch.tensor([sid]))[0].squeeze().numpy()
        got = _run(sess, EXPORT_IDS, EXPORT_SEGMENTS, features, langid=np.array([lid]), sid=np.array([sid]))
        assert float(np.abs(got - expected).max()) < 1e-4, (lid, sid)


@pytest.mark.parametrize("change, message", [
    (dict(grapheme_id_map={**GRAPHEME_MAP, "c": 12}), "below 13"),
    (dict(grapheme_id_map={**GRAPHEME_MAP, "c": 13}), "is given to the characters"),
    (dict(grapheme_id_map={**GRAPHEME_MAP, "c": [15, 19]}), "has the ids"),
    (dict(grapheme_id_map={**GRAPHEME_MAP, "c": 16, "o": 17, "t": 19}), r"no character has the ids \[15\]"),
    (dict(feature_names=NAMES + ["no_such_feature"]), "has no feature"),
    (dict(segment_features=[[v + 1 for v in row] for row in SEGMENT_FEATURES]), "another vector"),
    (dict(special_ids={"_": 0}), "special_ids is"),
])
def test_export_refuses_a_bad_symbol_table(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        _export(tmp_path, _export_config(**change))
    assert not list((tmp_path / "out").iterdir())


def test_export_refuses_piper_and_sherpa(tmp_path):
    from phoonnx.errors import ExportNotSupported
    with pytest.raises(ExportNotSupported):
        _export(tmp_path, piper=True)


def test_g2p_graph_gives_the_logits_of_the_ipa_head(tmp_path):
    import numpy as np
    import onnx
    import onnxruntime
    model, onnx_path = _export(tmp_path, g2p=True)
    g2p_path = onnx_path.parent / "pv.g2p.onnx"
    features = torch.zeros(1, 9, len(NAMES))
    segments = torch.full((1, 9), -1)
    with torch.no_grad():
        hidden = model.model_g.enc_p(EXPORT_IDS, torch.tensor([9]), None, features, segments)[0]
        expected = model.ipa_head(hidden.transpose(1, 2)).repeat_interleave(2, dim=1).numpy()
    sess = onnxruntime.InferenceSession(str(g2p_path))
    assert [i.name for i in sess.get_inputs()] == ["input", "features", "segment_index", "input_lengths"]
    got = sess.run(None, {"input": EXPORT_IDS.numpy(), "features": features.numpy(),
                          "segment_index": segments.numpy(), "input_lengths": np.array([9])})[0]
    assert got.shape == (1, 18, len(INVENTORY) + 1)
    assert float(np.abs(got - expected).max()) < 1e-4
    meta = {p.key: p.value for p in onnx.load(str(g2p_path)).metadata_props}
    assert meta["blank_id"] == str(len(INVENTORY))
    assert json.loads(meta["ctc_segments"]) == INVENTORY


def test_g2p_graph_takes_langid_for_a_multilingual_voice(tmp_path):
    import numpy as np
    import onnxruntime
    kwargs = dict(n_langs=3, gin_channels=8, encoder_lang=True)
    model, onnx_path = _export(tmp_path, model_kwargs=kwargs, g2p=True)
    sess = onnxruntime.InferenceSession(str(onnx_path.parent / "pv.g2p.onnx"))
    assert [i.name for i in sess.get_inputs()] == ["input", "features", "segment_index", "input_lengths", "langid"]
    features, segments = torch.zeros(1, 9, len(NAMES)), torch.full((1, 9), -1)
    for lid in (0, 2):
        with torch.no_grad():
            hidden = model.model_g.enc_p(EXPORT_IDS, torch.tensor([9]), torch.tensor([lid]), features, segments)[0]
            expected = model.ipa_head(hidden.transpose(1, 2)).repeat_interleave(2, dim=1).numpy()
        got = sess.run(None, {"input": EXPORT_IDS.numpy(), "features": features.numpy(),
                              "segment_index": segments.numpy(), "input_lengths": np.array([9]),
                              "langid": np.array([lid])})[0]
        assert float(np.abs(got - expected).max()) < 1e-4, lid


def test_g2p_graph_is_written_only_with_the_flag(tmp_path):
    _, onnx_path = _export(tmp_path)
    assert not (onnx_path.parent / "pv.g2p.onnx").exists()


def test_train_refuses_a_dataset_without_phonevits_fields(tmp_path):
    from click.testing import CliRunner
    from phoonnx_train.train import main
    write_dataset(tmp_path, phonevits=False)
    (tmp_path / "config.json").write_text(json.dumps({"num_symbols": NUM_SYMBOLS}))
    result = CliRunner().invoke(main, ["--dataset-dir", str(tmp_path), "--engine", "phonevits"])
    assert result.exit_code == 2
    assert "preprocess the dataset with --phonevits" in result.output


def test_train_refuses_phonevits_flags_for_another_engine(tmp_path):
    from click.testing import CliRunner
    from phoonnx_train.train import main
    write_dataset(tmp_path, phonevits=False)
    (tmp_path / "config.json").write_text(json.dumps({"phoneme_id_map": {"_": 0}, "num_symbols": 1}))
    result = CliRunner().invoke(main, ["--dataset-dir", str(tmp_path), "--c-cons", "0.5"])
    assert result.exit_code == 2
    assert "--c-cons apply to the phonevits engine only" in result.output
