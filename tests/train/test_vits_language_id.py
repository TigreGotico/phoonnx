"""A VITS voice with a language input: preprocess, the training start, the export and the runtime.

The models are tiny and run on the CPU. The dataset is the toy clips of
tests/train/train_roundtrip.py, preprocessed as two lects of one voice.
"""
import json
import shutil
from unittest.mock import MagicMock, patch

import click.testing
import numpy as np
import onnx
import onnxruntime
import pytest
import pytorch_lightning as pl
import torch

from phoonnx.formats import export_piper
from phoonnx.config import SynthesisConfig
from phoonnx.errors import ExportNotSupported
from phoonnx.voice import TTSVoice
from phoonnx_train import export_onnx
from phoonnx_train.engines import get_engine
from phoonnx_train.engines.base import TrainingEngineConfig
from phoonnx_train.vits.lightning import VitsModel
from tests.train import train_roundtrip as rt

pytestmark = pytest.mark.usefixtures("release_memory_each_test")

LANG_ID_MAP = {"pt": 0, "pt-PT": 1, "pt-BR": 2}
LANG_ID_FLAG = "pt=0,pt-PT=1,pt-BR=2"
TINY = dict(
    inter_channels=16, hidden_channels=16, filter_channels=32, n_heads=2, n_layers=1,
    resblock="2", resblock_kernel_sizes=(3,), resblock_dilation_sizes=((1, 3),),
    upsample_initial_channel=16, segment_size=2048, num_test_examples=0,
)
LETTERS = "abcdefgh"
# A voice config that needs no phonemizer package. It has the map and no num_langs.
VOICE_CONFIG = {
    "phoonnx_version": "1.0", "phoneme_type": "unicode", "alphabet": "unicode", "lang_code": "pt-PT",
    "audio": {"sample_rate": 22050}, "num_symbols": len(LETTERS) + 3, "num_speakers": 1,
    "phoneme_id_map": {"_": [0], "^": [1], "$": [2], **{c: [i + 3] for i, c in enumerate(LETTERS)}},
    "lang_id_map": LANG_ID_MAP,
}
# The metadata keys of a VITS export without languages.
METADATA_KEYS = {"model_type", "n_speakers", "n_vocab", "sample_rate", "alphabet", "phoneme_type",
                 "phonemizer_model", "phoneme_id_map", "has_espeak"}


def _model(num_speakers=1, n_langs=0, seed=0, num_symbols=VOICE_CONFIG["num_symbols"], gin_channels=None):
    torch.manual_seed(seed)
    if gin_channels is None:
        gin_channels = 8 if num_speakers > 1 or n_langs > 1 else 0
    return VitsModel(num_symbols=num_symbols, num_speakers=num_speakers, n_langs=n_langs,
                     gin_channels=gin_channels, dataset=None, **TINY)


def _checkpoint(model, path):
    trainer = pl.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
    trainer.strategy.connect(model)
    trainer.save_checkpoint(path)
    return path


def _export(model, folder, config=VOICE_CONFIG):
    """Export *model*; return the graph path and the config path beside it."""
    config_path = folder / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    out = folder / "voice"
    out.mkdir()
    onnx_path = get_engine("vits").export_onnx(_checkpoint(model, folder / "model.ckpt"), config_path, out)
    return onnx_path, rt.export_config(out)


def _session(onnx_path):
    return onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])


def _run(session, **ids):
    """The audio of one fixed sentence. The noise scales are 0, so only the ids change it."""
    feed = {"input": np.array([[3, 4, 5, 6, 7, 8]], np.int64), "input_lengths": np.array([6], np.int64),
            "scales": np.array([0.0, 1.0, 0.0], np.float32),
            **{name: np.array([value], np.int64) for name, value in ids.items()}}
    return session.run(None, feed)[0]


def _torch_run(model, sid, lid):
    """The audio of :func:`_run` from the torch model."""
    model.eval()
    with torch.no_grad():
        return model.model_g.infer(
            torch.LongTensor([[3, 4, 5, 6, 7, 8]]), torch.LongTensor([6]), sid=torch.LongTensor([sid]),
            noise_scale=0.0, length_scale=1.0, noise_scale_w=0.0, lid=torch.LongTensor([lid]))[0].unsqueeze(1).numpy()


def _same_audio(left, right):
    return left.shape == right.shape and np.allclose(left, right, atol=1e-4)


def _spread_languages(model):
    """Give each language a vector far from the others."""
    with torch.no_grad():
        for lid, value in enumerate((0.0, 2.0, -2.0)):
            model.model_g.emb_l.weight[lid] = value


def _infer(model, lid=None, num_symbols=VOICE_CONFIG["num_symbols"]):
    """The audio of one fixed sentence with one fixed noise."""
    model.eval()
    torch.manual_seed(0)
    ids = torch.arange(3, num_symbols).unsqueeze(0)
    with torch.no_grad():
        return model.model_g.infer(ids, torch.LongTensor([ids.size(1)]),
                                   lid=None if lid is None else torch.LongTensor([lid]))[0]


# -------------------------------------------------------------------- export

def test_export_has_a_langid_input_that_changes_the_audio(tmp_path):
    model = _model(n_langs=3)
    _spread_languages(model)
    onnx_path, config_path = _export(model, tmp_path)

    session = _session(onnx_path)
    inputs = {i.name: i for i in session.get_inputs()}
    assert list(inputs) == ["input", "input_lengths", "scales", "langid"]
    assert (inputs["langid"].type, inputs["langid"].shape) == ("tensor(int64)", ["batch_size"])

    audio = [_run(session, langid=lid) for lid in (0, 1, 2)]
    assert np.array_equal(audio[0], _run(session, langid=0))
    assert not np.array_equal(audio[0], audio[1])
    assert not np.array_equal(audio[1], audio[2])

    metadata = {p.key: p.value for p in onnx.load(str(onnx_path)).metadata_props}
    assert metadata["n_langs"] == "3"
    assert set(metadata) == METADATA_KEYS | {"n_langs"}
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert (config["num_langs"], config["lang_id_map"]) == (3, LANG_ID_MAP)


def test_export_of_speakers_and_languages_has_both_inputs(tmp_path):
    model = _model(num_speakers=2, n_langs=3)
    _spread_languages(model)
    with torch.no_grad():
        model.model_g.emb_g.weight[0] = 1.0
        model.model_g.emb_g.weight[1] = -1.0
    onnx_path, _ = _export(model, tmp_path, {**VOICE_CONFIG, "num_speakers": 2})

    session = _session(onnx_path)
    assert [i.name for i in session.get_inputs()] == ["input", "input_lengths", "scales", "sid", "langid"]
    base = _run(session, sid=0, langid=0)
    assert np.array_equal(base, _run(session, sid=0, langid=0))
    assert not np.array_equal(base, _run(session, sid=1, langid=0))
    assert not np.array_equal(base, _run(session, sid=0, langid=1))
    # each id reaches its own embedding: the graph gives the audio of the torch model for the same pair
    for sid, langid in ((1, 0), (0, 1), (1, 2)):
        assert _same_audio(_run(session, sid=sid, langid=langid), _torch_run(model, sid, langid)), (sid, langid)
    assert not _same_audio(_run(session, sid=1, langid=0), _torch_run(model, 0, 1))


def test_export_with_a_piper_config_refuses_a_language_input(tmp_path):
    """``--piper`` gives the reason of ``phoonnx-voices export --to piper``, and writes nothing."""
    onnx_path, config_path = _export(_model(n_langs=3), tmp_path)
    with pytest.raises(ExportNotSupported) as of_the_voice:
        export_piper(TTSVoice.load(onnx_path, config_path=config_path), tmp_path / "piper")
    reason = ("Piper runs a VITS graph with the inputs input, input_lengths, scales, sid; "
              "this graph takes input, input_lengths, scales, langid")
    assert str(of_the_voice.value) == reason

    out = tmp_path / "with-piper"
    result = click.testing.CliRunner().invoke(export_onnx.cli, [
        str(tmp_path / "model.ckpt"), "-c", str(tmp_path / "config.json"), "-o", str(out), "--piper"])
    assert (result.exit_code, result.output) == (1, f"Error: {reason}\n")
    assert list(out.iterdir()) == []
    # a graph with speakers and no languages is one that Piper runs
    speakers = _checkpoint(_model(num_speakers=2), tmp_path / "speakers.ckpt")
    get_engine("vits").export_onnx(speakers, tmp_path / "config.json", out, piper=True)
    assert sorted(path.name for path in out.iterdir()) == [
        "speakers.ckpt.onnx", "speakers.json", "speakers.piper.json"]


@pytest.mark.parametrize("num_speakers, inputs", [
    (1, ["input", "input_lengths", "scales"]),
    (2, ["input", "input_lengths", "scales", "sid"]),
])
def test_export_without_languages_keeps_its_inputs_and_metadata(tmp_path, num_speakers, inputs):
    config = {k: v for k, v in VOICE_CONFIG.items() if k != "lang_id_map"}
    onnx_path, config_path = _export(_model(num_speakers=num_speakers), tmp_path,
                                     {**config, "num_speakers": num_speakers})
    assert [i.name for i in _session(onnx_path).get_inputs()] == inputs
    assert {p.key for p in onnx.load(str(onnx_path)).metadata_props} == METADATA_KEYS
    assert json.loads(config_path.read_text(encoding="utf-8")) == {**config, "num_speakers": num_speakers}


# ------------------------------------------------------------------- runtime

def test_exported_voice_feeds_the_id_of_the_language_tag(tmp_path):
    onnx_path, config_path = _export(_model(n_langs=3), tmp_path)
    voice = TTSVoice.load(onnx_path, config_path=config_path)
    assert (voice.config.num_langs, dict(voice.config.lang_id_map)) == (3, LANG_ID_MAP)

    fed = []
    run = onnxruntime.InferenceSession.run

    def recording_run(session, output_names, feed, *args, **kwargs):
        fed.append(feed["langid"].tolist())
        return run(session, output_names, feed, *args, **kwargs)

    with patch.object(onnxruntime.InferenceSession, "run", recording_run):
        for language in ("pt-BR", "pt-PT", "pt", 2, None):
            list(voice.synthesize("abc", SynthesisConfig(language=language)))
    # No language: the voice language (pt-PT, id 1), not id 0.
    assert fed == [[2], [1], [0], [2], [1]]


# ------------------------------------------------------- in-training evaluation

def test_eval_synthesize_takes_a_language_id(tmp_path):
    model = _model(n_langs=3)
    _spread_languages(model)
    synth = get_engine("vits").eval_synthesize(
        _checkpoint(model, tmp_path / "model.ckpt"), {**VOICE_CONFIG, "lang_code": "pt-BR"})

    def audio(**ids):
        torch.manual_seed(0)
        return synth([3, 4, 5, 6, 7, 8], [0.667, 1.0, 0.8], **ids)

    assert not np.array_equal(audio(lid=0), audio(lid=1))
    # with no id, the language is that of the config: pt-BR is id 2
    assert np.array_equal(audio(), audio(lid=2))
    assert not np.array_equal(audio(), audio(lid=0))


@pytest.mark.parametrize("lang_code", ["pt_PT", "pt-pt", "pt-AO"])
def test_eval_synthesize_speaks_with_the_id_that_the_runtime_feeds(tmp_path, lang_code):
    """The config's ``lang_code`` gets one id, in the evaluation and in the exported voice."""
    model = _model(n_langs=3)
    _spread_languages(model)
    onnx_path, config_path = _export(model, tmp_path, {**VOICE_CONFIG, "lang_code": lang_code})

    fed = []
    run = onnxruntime.InferenceSession.run

    def recording_run(session, output_names, feed, *args, **kwargs):
        fed.append(feed["langid"].tolist())
        return run(session, output_names, feed, *args, **kwargs)

    with patch.object(onnxruntime.InferenceSession, "run", recording_run):
        list(TTSVoice.load(onnx_path, config_path=config_path).synthesize("abc", SynthesisConfig(language=lang_code)))
    assert fed == [[{"pt_PT": 1, "pt-pt": 1, "pt-AO": 0}[lang_code]]]

    synth = get_engine("vits").eval_synthesize(tmp_path / "model.ckpt", {**VOICE_CONFIG, "lang_code": lang_code})

    def audio(**ids):
        torch.manual_seed(0)
        return synth([3, 4, 5, 6, 7, 8], [0.667, 1.0, 0.8], **ids)

    by_id = [audio(lid=lid) for lid in range(3)]
    assert [np.array_equal(audio(), of_id) for of_id in by_id] == [lid == fed[0][0] for lid in range(3)]


# ---------------------------------------------------------------- checkpoints

def _conditioning(model_g):
    """The parameters that the language vector reaches, and the vectors."""
    return {name: parameter.detach().clone() for name, parameter in model_g.named_parameters()
            if name.startswith(("emb_l", "dec.cond", "dp.cond")) or "enc.cond_layer" in name}


def test_weights_file_that_lightning_did_not_write_loads(tmp_path):
    source = _model(seed=0)
    path = tmp_path / "weights.pt"
    torch.save({"state_dict": source.state_dict(), "hyper_parameters": dict(source.hparams)}, path)

    target = _model(seed=1)
    assert not torch.equal(target.model_g.enc_p.emb.weight, source.model_g.enc_p.emb.weight)
    get_engine("vits").load_checkpoint(target, path)
    loaded = target.state_dict()
    assert {name for name, value in source.state_dict().items() if not torch.equal(loaded[name], value)} == set()


@pytest.mark.parametrize("lightning_file", [True, False])
def test_language_model_starts_with_the_output_of_a_single_language_checkpoint(tmp_path, lightning_file):
    source = _model(seed=0)
    path = tmp_path / "single.ckpt"
    if lightning_file:
        _checkpoint(source, path)
    else:
        torch.save({"state_dict": source.state_dict(), "hyper_parameters": dict(source.hparams)}, path)

    target = _model(n_langs=3, seed=1)
    get_engine("vits").load_checkpoint(target, path)

    want = _infer(source)
    assert want.abs().max() > 0
    for lid in range(3):
        assert torch.equal(_infer(target, lid), want), f"language {lid} does not give the checkpoint's audio"
    # the vectors differ, so the layers that read them can learn
    vectors = target.model_g.emb_l.weight
    assert not torch.equal(vectors[0], vectors[1]) and vectors.abs().min() > 0
    # a weight-norm layer is zero through its gain; its direction is not zero and gives no NaN
    cond_layer = target.model_g.enc_q.enc.cond_layer
    assert cond_layer.weight_g.abs().max() == 0 and cond_layer.weight_v.abs().max() > 0
    assert torch.isfinite(cond_layer.weight).all()


def test_language_model_starts_with_the_output_of_a_speaker_checkpoint(tmp_path):
    """The checkpoint has trained conditioning layers, so the language vectors are the ones that start at zero."""
    source = _model(num_speakers=2, seed=0)
    path = _checkpoint(source, tmp_path / "speakers.ckpt")
    target = _model(num_speakers=2, n_langs=3, seed=1)
    get_engine("vits").load_checkpoint(target, path)

    sid = torch.LongTensor([1])

    def audio(model, lid=None):
        model.eval()
        torch.manual_seed(0)
        ids = torch.arange(3, 11).unsqueeze(0)
        with torch.no_grad():
            return model.model_g.infer(ids, torch.LongTensor([8]), sid=sid,
                                       lid=None if lid is None else torch.LongTensor([lid]))[0]

    for lid in range(3):
        assert torch.equal(audio(target, lid), audio(source))
    assert target.model_g.emb_l.weight.abs().max() == 0
    assert torch.equal(target.model_g.dec.cond.weight, source.model_g.dec.cond.weight)
    assert target.model_g.dec.cond.weight.abs().max() > 0


def test_language_model_starts_with_the_output_of_a_checkpoint_that_gave_its_layers_no_vector(tmp_path):
    """One speaker and ``gin_channels`` above 0: the checkpoint has conditioning layers and never ran them."""
    source = _model(gin_channels=8, seed=0)
    assert source.model_g.dec.cond.bias.abs().max() > 0
    path = _checkpoint(source, tmp_path / "single.ckpt")
    target = _model(n_langs=3, seed=1)
    get_engine("vits").load_checkpoint(target, path)

    want = _infer(source)
    assert want.abs().max() > 0
    for lid in range(3):
        assert torch.equal(_infer(target, lid), want), f"language {lid} does not give the checkpoint's audio"
    vectors = target.model_g.emb_l.weight
    assert not torch.equal(vectors[0], vectors[1]) and vectors.abs().min() > 0
    layers = {name: value for name, value in _conditioning(target.model_g).items()
              if not name.startswith("emb_l") and not name.endswith("weight_v")}
    assert layers and all(value.abs().max() == 0 for value in layers.values())


def test_language_model_starts_with_the_output_of_a_d_vector_checkpoint(tmp_path):
    """The checkpoint gave its conditioning layers a speaker vector, so they are trained and stay."""
    d_vector = dict(external_speaker_embedding=True, speaker_embedding_dim=6, gin_channels=8, dataset=None, **TINY)
    torch.manual_seed(0)
    source = VitsModel(num_symbols=VOICE_CONFIG["num_symbols"], num_speakers=1, **d_vector)
    path = _checkpoint(source, tmp_path / "d-vector.ckpt")
    torch.manual_seed(1)
    target = VitsModel(num_symbols=VOICE_CONFIG["num_symbols"], num_speakers=1, n_langs=3, **d_vector)
    get_engine("vits").load_checkpoint(target, path)

    torch.manual_seed(2)
    speaker, other_speaker = torch.randn(2, 1, 6)

    def audio(model, lid=None, speaker=speaker):
        model.eval()
        torch.manual_seed(0)
        ids = torch.arange(3, 11).unsqueeze(0)
        with torch.no_grad():
            return model.model_g.infer(ids, torch.LongTensor([8]), speaker_embedding=speaker,
                                       lid=None if lid is None else torch.LongTensor([lid]))[0]

    want = audio(source)
    # the speaker vector reaches the audio of the checkpoint through its conditioning layers
    assert want.shape != audio(source, speaker=other_speaker).shape or not torch.equal(
        want, audio(source, speaker=other_speaker))
    for lid in range(3):
        assert torch.equal(audio(target, lid), want), f"language {lid} does not give the checkpoint's audio"
    assert target.model_g.emb_l.weight.abs().max() == 0
    assert torch.equal(target.model_g.dec.cond.weight, source.model_g.dec.cond.weight)


def test_single_speaker_conversion_keeps_its_random_conditioning(tmp_path):
    """``--resume-from-single-speaker-checkpoint`` does not start the conditioning layers at zero."""
    path = _checkpoint(_model(seed=0), tmp_path / "single.ckpt")
    target = _model(num_speakers=2, seed=1)
    before = _conditioning(target.model_g)
    get_engine("vits").load_checkpoint(target, path, resume_from_single_speaker_checkpoint=True)
    after = _conditioning(target.model_g)
    assert before and all(torch.equal(after[name], value) for name, value in before.items())
    assert target.model_g.dec.cond.weight.abs().max() > 0


# ------------------------------------------------ preprocess, training and the CLI

@pytest.fixture(scope="module")
def lects(tmp_path_factory):
    """The toy clips as two lects of one voice.

    Each lect is preprocessed into its own folder with the same ``--lang-id-map``,
    the second with the phoneme map of the first. The combined dataset is the
    config of the first folder and the rows of both.
    """
    root = tmp_path_factory.mktemp("lects")
    first = rt.preprocess(root / "pt-PT", 22050, language="pt-PT", extra_args=["--lang-id-map", LANG_ID_FLAG])
    second = rt.preprocess(root / "pt-BR", 22050, language="pt-BR", extra_args=[
        "--lang-id-map", LANG_ID_FLAG, "--prev-config", str(first / "config.json")])
    combined = root / "combined"
    combined.mkdir()
    shutil.copy(first / "config.json", combined / "config.json")
    (combined / "dataset.jsonl").write_text(
        (first / "dataset.jsonl").read_text(encoding="utf-8") + (second / "dataset.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8")
    return {"pt-PT": first, "pt-BR": second, "combined": combined}


def _rows(data):
    return [json.loads(line) for line in (data / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]


def _engine_config(data, **extra):
    config = rt.dataset_config(data)
    return TrainingEngineConfig(
        num_symbols=config["num_symbols"], num_speakers=config["num_speakers"],
        sample_rate=config["audio"]["sample_rate"],
        extra={"batch_size": 2, "num_workers": 0, "validation_split": 0.0, **TINY, **extra})


def test_preprocess_writes_the_language_id_and_the_map(lects):
    for language, language_id in (("pt-PT", 1), ("pt-BR", 2)):
        rows = _rows(lects[language])
        assert [row["language_id"] for row in rows] == [language_id] * len(rt.TEXTS)
        config = rt.dataset_config(lects[language])
        assert (config["num_langs"], config["lang_id_map"], config["lang_code"]) == (3, LANG_ID_MAP, language)
    # one phoneme map, so the rows of the two folders go in one dataset
    assert (rt.dataset_config(lects["pt-BR"])["phoneme_id_map"]
            == rt.dataset_config(lects["pt-PT"])["phoneme_id_map"])


def test_training_builds_the_language_embedding_of_the_dataset_config(lects):
    module = get_engine("vits").create_model(_engine_config(lects["combined"]), [lects["combined"]])
    assert tuple(module.model_g.emb_l.weight.shape) == (3, 512)
    assert module.model_g.dec.cond.weight.shape[1] == 512
    batches = [batch.language_ids.tolist() for batch in module.train_dataloader()]
    assert sorted(lid for batch in batches for lid in batch) == [1] * len(rt.TEXTS) + [2] * len(rt.TEXTS)


def test_single_language_dataset_builds_no_language_embedding(toy_plain):
    module = get_engine("vits").create_model(_engine_config(toy_plain), [toy_plain])
    assert module.model_g.emb_l is None
    assert (module.hparams.n_langs, module.hparams.gin_channels) == (0, 0)


@pytest.mark.parametrize("num_langs", [None, "3", 1, 0])
def test_dataset_config_without_a_count_of_languages_builds_no_language_embedding(toy_plain, tmp_path, num_langs):
    config = {**rt.dataset_config(toy_plain), "num_langs": num_langs}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    shutil.copy(toy_plain / "dataset.jsonl", tmp_path / "dataset.jsonl")
    module = get_engine("vits").create_model(_engine_config(tmp_path), [tmp_path])
    assert module.model_g.emb_l is None
    assert (module.hparams.n_langs, module.hparams.gin_channels) == (0, 0)


@pytest.fixture(scope="module")
def toy_plain(tmp_path_factory):
    """The toy clips with no language id."""
    return rt.preprocess(tmp_path_factory.mktemp("plain"), 22050)


def test_rows_without_a_language_id_stop_the_model_build(lects, toy_plain, tmp_path):
    shutil.copy(lects["combined"] / "config.json", tmp_path / "config.json")
    shutil.copy(toy_plain / "dataset.jsonl", tmp_path / "dataset.jsonl")
    with pytest.raises(ValueError, match=r"3 languages, and 4 of 4 utterances have no language_id from 0 to 2"):
        get_engine("vits").create_model(_engine_config(tmp_path), [tmp_path])


def test_rows_with_a_language_id_outside_the_model_stop_the_model_build(lects, tmp_path):
    rows = _rows(lects["combined"])
    rows[0]["language_id"] = 3
    rows[-1]["language_id"] = -1
    shutil.copy(lects["combined"] / "config.json", tmp_path / "config.json")
    (tmp_path / "dataset.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"3 languages, and 2 of {len(rows)} utterances have no language_id from 0 to 2"):
        get_engine("vits").create_model(_engine_config(tmp_path), [tmp_path])


def test_training_moves_the_language_vectors_after_a_warm_start(lects, tmp_path):
    """The first generator step moves the conditioning layers, which start at zero.
    The language vectors get a gradient through them from the second step."""
    data = lects["combined"]
    num_symbols = rt.dataset_config(data)["num_symbols"]
    source = _model(seed=0, num_symbols=num_symbols)
    path = _checkpoint(source, tmp_path / "single.ckpt")

    engine = get_engine("vits")
    torch.manual_seed(1)
    module = engine.create_model(_engine_config(data), [data])
    engine.load_checkpoint(module, path)
    want = _infer(source, num_symbols=num_symbols)
    for lid in range(3):
        assert torch.equal(_infer(module, lid, num_symbols=num_symbols), want)

    before = _conditioning(module.model_g)
    # a training step is one generator step and one discriminator step
    rt.fit(module, steps=4, root=tmp_path)
    after = _conditioning(module.model_g)
    assert all(torch.isfinite(value).all() for value in after.values())
    moved = {name for name, value in before.items() if not torch.equal(after[name], value)}
    assert {"emb_l.weight", "dec.cond.weight", "dp.cond.weight", "enc_q.enc.cond_layer.weight_g"} <= moved
    # Language 0 is in no row, so only the weight decay moves its vector. The
    # gradient moves the vectors of languages 1 and 2 much more.
    decay, *trained = (after["emb_l.weight"] - before["emb_l.weight"]).abs().amax(dim=1).tolist()
    assert min(trained) > 5 * decay, (decay, trained)


def _train_cli(data, tmp_path, checkpoint):
    """Run ``phoonnx_train.train`` on *data* up to the call of ``Trainer.fit``."""
    from phoonnx_train.train import main

    folder = tmp_path / "data"
    shutil.copytree(data, folder)
    config = rt.dataset_config(folder)
    config["engine_params"] = {k: v for k, v in TINY.items()}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with patch("phoonnx_train.train.Trainer") as trainer_cls:
        trainer = MagicMock()
        trainer_cls.return_value = trainer
        result = click.testing.CliRunner().invoke(main, [
            "--dataset-dir", str(folder), "--default-root-dir", str(tmp_path / "run"),
            "--num-workers", "0", "--batch-size", "2", "--validation-split", "0",
            "--resume-from-checkpoint", str(checkpoint)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    (model,), kwargs = trainer.fit.call_args
    return model, kwargs["ckpt_path"]


@pytest.mark.parametrize("lightning_file, reason", [
    (True, "does not hold every parameter of this model"),
    (False, "is not a Lightning checkpoint"),
])
def test_train_cli_warm_starts_a_language_model_from_a_single_language_checkpoint(
        lects, tmp_path, caplog, lightning_file, reason):
    num_symbols = rt.dataset_config(lects["combined"])["num_symbols"]
    source = _model(seed=0, num_symbols=num_symbols)
    path = tmp_path / "single.ckpt"
    if lightning_file:
        _checkpoint(source, path)
    else:
        torch.save({"state_dict": source.state_dict(), "hyper_parameters": dict(source.hparams)}, path)

    with caplog.at_level("WARNING", logger="phoonnx_train"):
        model, ckpt_path = _train_cli(lects["combined"], tmp_path, path)
    assert ckpt_path is None, "the optimizer state of a single-language checkpoint does not fit the model"
    assert f"{path} {reason}: loading its weights only" in caplog.text
    assert tuple(model.model_g.emb_l.weight.shape) == (3, 512)
    want = _infer(source, num_symbols=num_symbols)
    for lid in range(3):
        assert torch.equal(_infer(model, lid, num_symbols=num_symbols), want)


def test_train_cli_resumes_the_run_of_a_language_checkpoint(lects, tmp_path):
    data = lects["combined"]
    torch.manual_seed(0)
    own = get_engine("vits").create_model(_engine_config(data), [data])
    path = _checkpoint(own, tmp_path / "own.ckpt")
    model, ckpt_path = _train_cli(data, tmp_path, path)
    assert ckpt_path == str(path)
    assert tuple(model.model_g.emb_l.weight.shape) == (3, 512)
