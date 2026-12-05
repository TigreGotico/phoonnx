"""PhoneVITS training model: input layer, modality sampler, CTC head, consistency loss.

Every model here is tiny and random, and runs on the CPU in seconds.
"""
import json
from collections import Counter
from pathlib import Path

import pytest
import torch

pytest.importorskip("pytorch_lightning")
pytest.importorskip("phonematcher")

from phoonnx_train.engines import get_engine  # noqa: E402
from phoonnx_train.engines.base import TrainingEngineConfig  # noqa: E402
from phoonnx_train.features_json import build_features  # noqa: E402
from phoonnx_train.phonevits.input_layer import MixedInput  # noqa: E402
from phoonnx_train.phonevits.lightning import PhoneVitsModel  # noqa: E402
from phoonnx_train.phonevits.sampler import (IPA, MIXED, TEXT, ModalitySampler,  # noqa: E402
                                             PhoneVitsCollate)
from phoonnx_train.vits.dataset import UtteranceTensors  # noqa: E402
from phoonnx_train.vits.input_features import input_features_from_table  # noqa: E402

PHONE_MAP = {"_": 0, "^": 1, "$": 2, " ": 3, "a": 4, "b": 5, "k": 6, "t": 7, "o": 8}
GRAPHEME_MAP = {"a": 9, "b": 10, "c": 11, "t": 12, "o": 13}
NUM_SYMBOLS = 14
SYMBOL_KINDS = {**{str(i): "phone" for i in PHONE_MAP.values()},
                **{str(i): "grapheme" for i in GRAPHEME_MAP.values()}}
# (text, phone words): the phone words spell the text with phone symbols
SENTENCES = [("a cat", ["a", "kat"]), ("to bat", ["to", "bat"]),
             ("cab", ["kab"]), ("a cot a bat", ["a", "kot", "a", "bat"])]
HOP = 16
TINY = dict(
    inter_channels=16, hidden_channels=16, filter_channels=32, n_heads=1, n_layers=1,
    p_dropout=0.0, resblock="2", resblock_kernel_sizes=(3,), resblock_dilation_sizes=((1, 2),),
    upsample_rates=(4, 4), upsample_initial_channel=16, upsample_kernel_sizes=(8, 8),
    filter_length=64, win_length=64, hop_length=HOP, mel_channels=16, sample_rate=16000,
    segment_size=HOP * 8, use_sdp=False,
)


pytestmark = pytest.mark.usefixtures("release_memory_each_test")


def phone_features():
    table, _, _ = build_features(PHONE_MAP, "phonematcher")
    return input_features_from_table(table, PHONE_MAP, NUM_SYMBOLS)


def encode(text, phone_words):
    """text_ids, phone_ids and word_spans in the layout of preprocess --phonevits.

    Phone ids put the pad id between symbols, as the VITS tokenizer does.
    """
    text_ids = [1] + [3 if c == " " else GRAPHEME_MAP[c] for c in text] + [2]
    symbols = list(" ".join(phone_words))
    phone_ids, word_of, word = [1], [0], 0
    for prev, sym in zip([" ", *symbols], symbols):
        word += prev == " " and sym != " "
        phone_ids += [0, PHONE_MAP[sym]]
        word_of += [0, 0 if sym == " " else word]
    phone_ids += [0, 2]
    starts = [i + 1 for i, c in enumerate(text) if c != " " and (i == 0 or text[i - 1] == " ")]
    spans = []
    for w, start in enumerate(starts, 1):
        end = text.find(" ", start)
        end = len(text) + 1 if end < 0 else end + 1
        at = [i for i, v in enumerate(word_of) if v == w]
        spans.append({"text": [start, end], "phone": [at[0], at[-1] + 1]})
    return text_ids, phone_ids, spans


def utterance(text, phone_words, frames=24, spans=True):
    text_ids, phone_ids, word_spans = encode(text, phone_words)
    gen = torch.Generator().manual_seed(len(text))
    return UtteranceTensors(
        phoneme_ids=torch.LongTensor(phone_ids),
        spectrogram=torch.rand(TINY["filter_length"] // 2 + 1, frames, generator=gen),
        audio_norm=torch.rand(1, frames * HOP, generator=gen) * 2 - 1,
        text_ids=torch.LongTensor(text_ids), phone_ids=torch.LongTensor(phone_ids),
        word_spans=word_spans if spans else None,
    )


def build_model(**overrides):
    torch.manual_seed(0)
    kwargs = dict(TINY, num_symbols=NUM_SYMBOLS, num_speakers=1, symbol_kinds=SYMBOL_KINDS,
                  grapheme_id_map=GRAPHEME_MAP, phoneme_id_map=PHONE_MAP, phone_features=phone_features())
    kwargs.update(overrides)
    return PhoneVitsModel(**kwargs)


def collate(modality_probs, seed=0):
    sampler = ModalitySampler(modality_probs, generator=torch.Generator().manual_seed(seed))
    return PhoneVitsCollate(sampler, is_multispeaker=False, segment_size=TINY["segment_size"])


def batch_in_mode(mode):
    probs = [0.0, 0.0, 0.0]
    probs[mode] = 1.0
    return collate(probs)([utterance(t, p) for t, p in SENTENCES])


# --- MixedInput ---------------------------------------------------------------

def test_baked_table_equals_the_live_layer_for_every_id():
    model = build_model()
    enc_p = model.model_g.enc_p
    ids = torch.arange(NUM_SYMBOLS)
    with torch.no_grad():
        live = enc_p.input_layer(ids)
    enc_p.bake_input()
    with torch.no_grad():
        baked = enc_p.emb(ids) * enc_p.hidden_channels ** 0.5
    assert enc_p.input_layer is None
    torch.testing.assert_close(baked, live, rtol=1e-5, atol=1e-5)


def test_a_grapheme_and_a_phone_of_the_same_character_differ():
    layer = MixedInput(SYMBOL_KINDS, phone_features(), 16)
    with torch.no_grad():
        for char in "abto":
            phone, grapheme = layer(torch.tensor([PHONE_MAP[char], GRAPHEME_MAP[char]]))
            assert not torch.allclose(phone, grapheme), char


def test_kinds_must_cover_every_id():
    with pytest.raises(ValueError, match="each of the 14 ids"):
        MixedInput({k: v for k, v in SYMBOL_KINDS.items() if k != "13"}, phone_features(), 16)


# --- modality sampler -----------------------------------------------------------

def test_mode_frequencies_follow_modality_probs():
    sampler = ModalitySampler((0.4, 0.3, 0.3), generator=torch.Generator().manual_seed(1))
    counts = Counter(sampler.mode(mixable=True) for _ in range(10_000))
    freqs = [counts[m] / 10_000 for m in (TEXT, IPA, MIXED)]
    print("mode frequencies", freqs)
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


def test_mixed_keeps_word_order_and_replaces_whole_words():
    text = "a cot a bat"
    words = ["a", "kot", "a", "bat"]
    text_ids, phone_ids, spans = encode(text, words)
    text_ids, phone_ids = torch.LongTensor(text_ids), torch.LongTensor(phone_ids)
    sampler = ModalitySampler((0, 0, 1), generator=torch.Generator().manual_seed(3))
    seen_ratios = set()
    for _ in range(200):
        mode, seq = sampler.sample(text_ids, phone_ids, spans)
        assert mode == MIXED
        # independent oracle: every word is either its grapheme ids or its phone ids, in order
        options = [[(text_ids[s["text"][0]:s["text"][1]].tolist(), False),
                    (phone_ids[s["phone"][0]:s["phone"][1]].tolist(), True)] for s in spans]
        rest, replaced = seq.tolist(), 0
        assert rest[0] == 1 and rest[-1] == 2
        rest = rest[1:-1]
        for index, choice in enumerate(options):
            if index:
                assert rest[0] == 3, "the word blank between words stays"
                rest = rest[1:]
            match = [(ids, is_phone) for ids, is_phone in choice if rest[:len(ids)] == ids]
            assert match, f"word {index} is neither whole graphemes nor whole phones: {seq.tolist()}"
            ids, is_phone = max(match, key=lambda m: len(m[0]))
            replaced += is_phone
            rest = rest[len(ids):]
        assert rest == []
        seen_ratios.add(replaced)
    # 0.3-0.5 of 4 words rounds to 1 or 2 words
    assert seen_ratios == {1, 2}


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


def test_ctc_loss_falls_on_a_four_utterance_overfit_loop():
    model = build_model()
    batch = batch_in_mode(TEXT)
    enc_p = model.model_g.enc_p
    opt = torch.optim.Adam([*enc_p.parameters(), *model.ipa_head.parameters()], lr=1e-2)
    losses = []
    for _ in range(40):
        hidden, _, _, _ = enc_p(batch.phoneme_ids, batch.phoneme_lengths)
        loss = model.ctc_loss(hidden, batch.phoneme_lengths, batch.phone_ids, batch.phone_lengths)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    print(f"CTC loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert losses[-1] < 0.5 * losses[0]


def test_ctc_targets_drop_pad_bos_and_eos():
    model = build_model()
    assert sorted(model.ctc_dropped_ids.tolist()) == [0, 1, 2]
    assert model.ipa_head.out_features == len(PHONE_MAP) + 1


def _ipa_outputs(model):
    batch = batch_in_mode(IPA)
    outputs = model.model_g(batch.phone_ids, batch.phone_lengths, batch.spectrograms, batch.spectrogram_lengths)
    _, _, _, _, _, y_mask, (_, z_p, m_p, logs_p, _, _) = outputs
    return batch, z_p, m_p, logs_p, y_mask


def test_consistency_loss_is_zero_when_both_paths_read_the_same_input():
    model = build_model()
    batch, z_p, m_p, logs_p, y_mask = _ipa_outputs(model)
    loss = model.consistency_loss(batch.phone_ids, batch.phone_lengths, z_p, m_p, logs_p, y_mask)
    torch.testing.assert_close(loss, torch.tensor(0.0), rtol=0, atol=1e-6)


def test_consistency_loss_sends_no_gradient_into_the_ipa_path():
    model = build_model()
    batch = batch_in_mode(TEXT)
    outputs = model.model_g(batch.phoneme_ids, batch.phoneme_lengths, batch.spectrograms,
                            batch.spectrogram_lengths)
    _, _, _, _, _, y_mask, (_, z_p, m_p, logs_p, _, _) = outputs
    ipa_outputs = []
    hook = model.model_g.enc_p.register_forward_hook(lambda m, i, o: ipa_outputs.append(o))
    loss = model.consistency_loss(batch.phone_ids, batch.phone_lengths, z_p, m_p, logs_p, y_mask)
    hook.remove()
    assert loss > 0
    assert not any(t.requires_grad for t in ipa_outputs[0])
    model.zero_grad()
    loss.backward()
    layer = model.model_g.enc_p.input_layer
    # the text rows hold graphemes and specials; the learned rows of the phones
    # a, b, k, t, o are read only by the IPA path
    rows = layer.phones.base_ids[[PHONE_MAP[p] for p in "abkto"]]
    assert layer.phones.base.weight.grad[rows].abs().sum() == 0
    assert layer.graphemes.weight.grad.abs().sum() > 0


def test_consistency_weight_warms_up_and_skips_steps(monkeypatch):
    model = build_model(c_cons=0.2, cons_warmup_steps=4, cons_every_n=2)
    weights = []
    for step in range(6):
        monkeypatch.setattr(PhoneVitsModel, "global_step", property(lambda self, s=step: s))
        weights.append(model.consistency_weight())
    assert weights == pytest.approx([0.05, 0.0, 0.15, 0.0, 0.2, 0.0])


# --- checkpoints and the engine -------------------------------------------------

def test_a_checkpoint_with_other_symbol_kinds_does_not_load():
    model = build_model()
    kinds = dict(SYMBOL_KINDS, **{"13": "phone"})
    checkpoint = {"hyper_parameters": dict(model.hparams, symbol_kinds=kinds), "state_dict": model.state_dict()}
    with pytest.raises(ValueError, match="symbol_kinds"):
        model.on_load_checkpoint(checkpoint)
    same = {"hyper_parameters": dict(model.hparams), "state_dict": model.state_dict()}
    model.on_load_checkpoint(same)


def test_hyperparameters_keep_the_phonevits_fields():
    model = build_model(c_ctc=0.3)
    assert model.hparams.symbol_kinds == SYMBOL_KINDS
    assert model.hparams.c_ctc == 0.3
    assert model.hparams.grapheme_id_map == GRAPHEME_MAP


def _write_dataset(tmp_path: Path, phonevits=True):
    rows = []
    for index, (text, words) in enumerate(SENTENCES):
        utt = utterance(text, words)
        torch.save(utt.audio_norm, tmp_path / f"norm{index}.pt")
        torch.save(utt.spectrogram, tmp_path / f"spec{index}.pt")
        row = {"phoneme_ids": utt.phoneme_ids.tolist(), "audio_norm_path": str(tmp_path / f"norm{index}.pt"),
               "audio_spec_path": str(tmp_path / f"spec{index}.pt"), "text": text}
        if phonevits:
            row.update(text_ids=utt.text_ids.tolist(), phone_ids=utt.phone_ids.tolist(),
                       word_spans=utt.word_spans)
        rows.append(json.dumps(row))
    (tmp_path / "dataset.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _engine_config():
    return TrainingEngineConfig(num_symbols=NUM_SYMBOLS, num_speakers=1, sample_rate=16000, extra=dict(
        {k: v for k, v in TINY.items() if k != "sample_rate"}, symbol_kinds=SYMBOL_KINDS,
        grapheme_id_map=GRAPHEME_MAP, phoneme_id_map=PHONE_MAP,
        phone_features=phone_features(), batch_size=4, validation_split=0.0, num_test_examples=0,
        num_workers=0))


def test_the_engine_trains_two_steps_with_lightning(tmp_path):
    import pytorch_lightning as pl
    _write_dataset(tmp_path)
    torch.manual_seed(0)
    model = get_engine("phonevits").create_model(_engine_config(), [tmp_path])
    assert type(model) is PhoneVitsModel
    trainer = pl.Trainer(logger=False, enable_checkpointing=False, accelerator="cpu", max_steps=2,
                         enable_progress_bar=False, enable_model_summary=False, limit_val_batches=0)
    trainer.fit(model)
    assert trainer.global_step >= 2
    for name in ("loss_gen_all", "loss_disc_all", "loss_ctc", "loss_cons"):
        assert torch.isfinite(trainer.callback_metrics[name])


def test_the_engine_refuses_a_dataset_without_phonevits_fields(tmp_path):
    _write_dataset(tmp_path, phonevits=False)
    with pytest.raises(ValueError, match="preprocess the dataset with --phonevits"):
        get_engine("phonevits").create_model(_engine_config(), [tmp_path])


# --- Export -------------------------------------------------------------------

VITS_INPUTS = ["input", "input_lengths", "scales"]
EXPORT_IDS = torch.tensor([[1, 9, 3, 11, 9, 12, 3, 0, 6, 0, 4, 0, 7, 2]])


def _export_config(**overrides):
    config = {"engine": "phonevits", "audio": {"sample_rate": 16000}, "phoneme_type": "orthography2ipa",
              "text_casing": "lower", "phoneme_id_map": {k: [v] for k, v in PHONE_MAP.items()},
              "grapheme_id_map": GRAPHEME_MAP, "symbol_kinds": SYMBOL_KINDS, "num_symbols": NUM_SYMBOLS}
    config.update(overrides)
    return config


def _trained_checkpoint(tmp_path):
    """A random model with random input and head weights, saved as a Lightning checkpoint."""
    model = build_model().eval()
    with torch.no_grad():
        for p in [*model.model_g.enc_p.input_layer.parameters(), *model.ipa_head.parameters()]:
            p.normal_()
    path = tmp_path / "pv.ckpt"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams),
                "pytorch-lightning_version": "0.0.0", "global_step": 0, "epoch": 0}, path)
    return model, path


def _export(tmp_path, config=None, **kwargs):
    model, ckpt = _trained_checkpoint(tmp_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config or _export_config()), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    return model, get_engine("phonevits").export_onnx(ckpt, config_path, out, **kwargs)


def _vits_output(model_g, ids):
    with torch.no_grad():
        return model_g.infer(ids, torch.tensor([ids.size(1)]), noise_scale=0.0, length_scale=1.0,
                             noise_scale_w=0.0)[0].squeeze().numpy()


def test_onnx_output_equals_the_torch_model(tmp_path):
    import numpy as np
    import onnxruntime
    model, onnx_path = _export(tmp_path)
    expected = _vits_output(model.model_g, EXPORT_IDS)
    sess = onnxruntime.InferenceSession(str(onnx_path))
    got = sess.run(None, {"input": EXPORT_IDS.numpy(), "input_lengths": np.array([EXPORT_IDS.size(1)]),
                          "scales": np.array([0.0, 1.0, 0.0], dtype=np.float32)})[0].squeeze()
    assert [i.name for i in sess.get_inputs()] == VITS_INPUTS
    assert [o.name for o in sess.get_outputs()] == ["output"]
    assert got.shape == expected.shape
    assert float(np.abs(got - expected).max()) < 1e-4


def test_onnx_metadata_values(tmp_path):
    import onnx
    _, onnx_path = _export(tmp_path)
    meta = {p.key: p.value for p in onnx.load(str(onnx_path)).metadata_props}
    assert meta["model_type"] == "phonevits"
    assert json.loads(meta["symbol_kinds"]) == [0] * 9 + [1] * 5
    assert meta["word_blank_id"] == "3"
    assert json.loads(meta["input_modes"]) == ["text", "ipa", "mixed"]
    assert json.loads(meta["grapheme_id_map"]) == GRAPHEME_MAP
    assert json.loads(meta["phoneme_id_map"]) == {k: [v] for k, v in PHONE_MAP.items()}
    assert meta["n_vocab"] == "14"


def test_the_graph_has_no_ipa_head(tmp_path):
    import onnx
    _, onnx_path = _export(tmp_path)
    shapes = {tuple(t.dims) for t in onnx.load(str(onnx_path)).graph.initializer}
    # the IPA head weight is [phones + 1, hidden]
    assert (10, TINY["hidden_channels"]) not in shapes
    assert (NUM_SYMBOLS, TINY["hidden_channels"]) in shapes


def test_exported_config_fields(tmp_path):
    _, onnx_path = _export(tmp_path)
    config = json.loads((onnx_path.parent / "pv.json").read_text(encoding="utf-8"))
    assert config["engine"] == "phonevits"
    assert config["phoneme_type"] == "orthography2ipa"
    assert config["input_modes"] == ["text", "ipa", "mixed"]
    assert config["text_casing"] == "lower"
    assert config["num_symbols"] == NUM_SYMBOLS
    assert config["grapheme_id_map"] == GRAPHEME_MAP
    assert config["symbol_kinds"] == SYMBOL_KINDS


def test_baked_checkpoint_loads_into_a_plain_vits_generator(tmp_path):
    from phoonnx_train.vits.lightning import VitsModel
    model, onnx_path = _export(tmp_path)
    import pytorch_lightning as pl
    saved = torch.load(onnx_path.parent / "pv.baked.ckpt", weights_only=False)
    assert saved["pytorch-lightning_version"] == pl.__version__
    beside = json.loads((onnx_path.parent / "pv.baked.ckpt.json").read_text(encoding="utf-8"))
    assert beside == json.loads((onnx_path.parent / "pv.json").read_text(encoding="utf-8"))
    assert beside["engine"] == "phonevits"
    vits = VitsModel(**saved["hyper_parameters"]).eval()
    assert vits.model_g.enc_p.input_layer is None
    vits.model_g.load_state_dict({k[len("model_g."):]: v for k, v in saved["state_dict"].items()})
    live = model.model_g.enc_p.input_layer(torch.arange(NUM_SYMBOLS)).detach()
    baked = vits.model_g.enc_p.emb.weight * TINY["hidden_channels"] ** 0.5
    torch.testing.assert_close(baked, live, rtol=1e-5, atol=1e-5)
    np_close = _vits_output(vits.model_g, EXPORT_IDS) - _vits_output(model.model_g, EXPORT_IDS)
    assert abs(np_close).max() < 1e-5


@pytest.mark.parametrize("change, message", [
    (dict(grapheme_id_map={**GRAPHEME_MAP, "c": 4}), "id 4 is given to"),
    (dict(num_symbols=NUM_SYMBOLS + 1), r"no symbol has the ids \[14\]"),
    (dict(symbol_kinds={**SYMBOL_KINDS, "9": "phone"}), r"symbol_kinds does not agree .* \[9\]"),
    (dict(num_symbols=NUM_SYMBOLS - 1, symbol_kinds={k: v for k, v in SYMBOL_KINDS.items() if k != "13"}),
     r"the ids \[13\] are not below num_symbols 13"),
    (dict(phoneme_id_map={**{k: [v] for k, v in PHONE_MAP.items() if k != "o"}, "o": [13]},
          grapheme_id_map={**GRAPHEME_MAP, "o": 8}),
     r"the grapheme ids \[8, 9, 10, 11, 12\] are below the last phone id 13"),
    (dict(symbol_kinds={**SYMBOL_KINDS, "14": "grapheme"}), r"symbol_kinds does not agree .* \[14\]"),
])
def test_export_refuses_an_id_clash_a_gap_or_a_wrong_kind(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        _export(tmp_path, _export_config(**change))
    assert not list((tmp_path / "out").iterdir())


def test_g2p_graph_gives_the_logits_of_the_ipa_head(tmp_path):
    import numpy as np
    import onnx
    import onnxruntime
    model, onnx_path = _export(tmp_path, g2p=True)
    g2p_path = onnx_path.parent / "pv.g2p.onnx"
    with torch.no_grad():
        hidden = model.model_g.enc_p(EXPORT_IDS, torch.tensor([EXPORT_IDS.size(1)]))[0]
        expected = model.ipa_head(hidden.transpose(1, 2)).repeat_interleave(2, dim=1).numpy()
    sess = onnxruntime.InferenceSession(str(g2p_path))
    got = sess.run(None, {"input": EXPORT_IDS.numpy(), "input_lengths": np.array([EXPORT_IDS.size(1)])})[0]
    assert got.shape == (1, 2 * EXPORT_IDS.size(1), 10)
    assert float(np.abs(got - expected).max()) < 1e-4
    meta = {p.key: p.value for p in onnx.load(str(g2p_path)).metadata_props}
    assert meta["blank_id"] == "9"


def test_g2p_graph_is_written_only_with_the_flag(tmp_path):
    _, onnx_path = _export(tmp_path)
    assert not (onnx_path.parent / "pv.g2p.onnx").exists()


def test_train_refuses_a_dataset_without_phonevits_fields(tmp_path):
    from click.testing import CliRunner
    from phoonnx_train.train import main
    _write_dataset(tmp_path, phonevits=False)
    (tmp_path / "config.json").write_text(json.dumps({"phoneme_id_map": PHONE_MAP, "num_symbols": 9}))
    result = CliRunner().invoke(main, ["--dataset-dir", str(tmp_path), "--engine", "phonevits"])
    assert result.exit_code == 2
    assert "preprocess the dataset with --phonevits" in result.output


def test_train_refuses_phonevits_flags_for_another_engine(tmp_path):
    from click.testing import CliRunner
    from phoonnx_train.train import main
    _write_dataset(tmp_path, phonevits=False)
    (tmp_path / "config.json").write_text(json.dumps({"phoneme_id_map": PHONE_MAP, "num_symbols": 9}))
    result = CliRunner().invoke(main, ["--dataset-dir", str(tmp_path), "--c-cons", "0.5"])
    assert result.exit_code == 2
    assert "--c-cons apply to the phonevits engine only" in result.output
