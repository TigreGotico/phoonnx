"""PhoneVITS training engine: VITS that reads graphemes, phone features, or a mix.

The dataset comes from ``preprocess --phonevits``. The ONNX graph keeps the
feature input layer: it takes ``input``, ``features`` and ``segment_index``.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from phoonnx.errors import ExportNotSupported
from phoonnx_train.engines.base import BaseTrainingEngine, TrainingEngineConfig
from phoonnx_train.engines.vits import VitsTrainingEngine, read_config_beside
from phoonnx_train.phonevits.units import (BOS, EOS, FIRST_GRAPHEME_ID, PHONE, SPECIAL_IDS, feature_names,
                                           phonematcher_version, segment_vector)

#: config.json fields that preprocess --phonevits writes and the model reads.
CONFIG_FIELDS = ("special_ids", "grapheme_id_map", "feature_names", "phonematcher_version", "ctc_segments",
                 "segment_features")
#: dataset.jsonl fields of each row.
ROW_FIELDS = ("text_ids", "phone_ids", "segment_index", "word_spans")
#: Values of the ``input_modes`` metadata: the inputs that a PhoneVITS voice reads.
INPUT_MODES = ["text", "ipa", "mixed"]
#: Hyperparameters of PhoneVitsModel that a plain VitsModel does not take.
PHONEVITS_HPARAMS = ("grapheme_id_map", "feature_names", "ctc_segments", "segment_features", "residual_dropout",
                     "feature_dropout", "c_ctc", "c_cons", "cons_warmup_steps", "cons_every_n", "modality_probs",
                     "mix_word_ratio", "freeze_backbone", "duration_start_step", "consistency_teacher",
                     "checkpoint_config", "init_phone_emb_from_checkpoint")

_LOG = logging.getLogger(__name__)


def check_checkpoint_format(hparams: Dict[str, Any], name: Any) -> None:
    """Refuse a checkpoint of the id-table PhoneVITS, which has no feature input layer."""
    if "symbol_kinds" in hparams or ("c_ctc" in hparams and "feature_names" not in hparams):
        raise ValueError(f"{name} is a checkpoint of the earlier PhoneVITS format (phone ids, no feature input "
                         "layer). Preprocess the dataset again with --phonevits and train again")


def check_symbols(config: Dict[str, Any]) -> None:
    """Raise ValueError when the symbol ids or the features of a PhoneVITS config cannot be exported.

    The grapheme ids must be single ids from 13 up, with no id shared by two characters and no gap.
    The feature names and the vectors of the inventory must be what the installed phonematcher gives.
    """
    if config["special_ids"] != SPECIAL_IDS:
        raise ValueError(f"special_ids is {config['special_ids']}; PhoneVITS needs {SPECIAL_IDS}")
    owner: Dict[int, str] = {}
    for char, value in config["grapheme_id_map"].items():
        if isinstance(value, list):
            raise ValueError(f"grapheme {char!r} has the ids {value}; a PhoneVITS map gives one id to each character")
        if value < FIRST_GRAPHEME_ID:
            raise ValueError(f"grapheme {char!r} has the id {value}, below {FIRST_GRAPHEME_ID}: "
                             "those ids belong to the special symbols")
        if value in owner:
            raise ValueError(f"the id {value} is given to the characters {owner[value]!r} and {char!r}")
        owner[value] = char
    num_symbols = FIRST_GRAPHEME_ID + len(owner)
    if gaps := sorted(set(range(FIRST_GRAPHEME_ID, num_symbols)) - set(owner)):
        raise ValueError(f"no character has the ids {gaps}: the grapheme ids must run without a gap from "
                         f"{FIRST_GRAPHEME_ID}")
    if config.get("num_symbols", num_symbols) != num_symbols:
        raise ValueError(f"num_symbols is {config['num_symbols']}; the maps give {num_symbols}")
    names = config["feature_names"]
    if missing := [n for n in names if n not in feature_names()]:
        raise ValueError(f"the installed phonematcher {phonematcher_version()} has no feature {missing}: "
                         f"the voice needs phonematcher {config['phonematcher_version']}")
    for segment, saved in zip(config["ctc_segments"], config["segment_features"]):
        if segment_vector(segment, names) != saved:
            raise ValueError(f"the installed phonematcher {phonematcher_version()} gives {segment!r} another "
                             f"vector than phonematcher {config['phonematcher_version']}, which trained the voice")


def _optional_path(value: Optional[str]) -> Optional[Path]:
    return Path(value) if value else None


def check_dataset(dataset_config: Dict[str, Any], dataset_files: List[Path]) -> None:
    """Raise ValueError when the config or a dataset file has no PhoneVITS fields."""
    missing = [key for key in CONFIG_FIELDS if key not in dataset_config]
    if dataset_config.get("engine") != "phonevits" or missing:
        raise ValueError(f"the dataset config is not a PhoneVITS config (engine "
                         f"{dataset_config.get('engine')!r}, missing {missing}): "
                         "preprocess the dataset with --phonevits")
    for path in dataset_files:
        with open(path, encoding="utf-8") as f:
            first = next((line for line in f if line.strip()), None)
        row = json.loads(first) if first else {}
        if absent := [key for key in ROW_FIELDS if key not in row]:
            raise ValueError(f"{path} has no {', '.join(absent)} in its first row: "
                             "preprocess the dataset with --phonevits")


class PhoneVitsTrainingEngine(VitsTrainingEngine):
    """Trains :class:`phoonnx_train.phonevits.lightning.PhoneVitsModel`.

    ``config.extra`` holds the PhoneVITS config fields (``grapheme_id_map``,
    ``feature_names``, ``ctc_segments``, ``segment_features``, ...) and the loss and
    sampler settings.
    """

    ID_INPUTS = ("langid", "sid")
    LEAD_INPUTS = ("input", "features", "segment_index", "input_lengths")

    # train.py refuses in-training evaluation for an engine without its own synthesis
    eval_synthesize = BaseTrainingEngine.eval_synthesize

    def create_model(self, config: TrainingEngineConfig, dataset_paths: List[Path], **kwargs: Any):
        from phoonnx_train.phonevits.lightning import PhoneVitsModel

        dataset_files = [Path(p) / "dataset.jsonl" if Path(p).is_dir() else Path(p) for p in dataset_paths]
        check_dataset({"engine": "phonevits", **config.extra}, dataset_files)
        extra = {"encoder_lang": True, **config.extra}
        # the voice config records these two; the model does not take them
        extra.pop("special_ids")
        extra.pop("phonematcher_version")
        num_langs = read_config_beside(dataset_files).get("num_langs")
        if isinstance(num_langs, int) and num_langs > 1:
            extra.setdefault("n_langs", num_langs)
        # the language embeddings have the size of the conditioning vector
        if extra.get("n_langs", 0) > 1 and not extra.get("gin_channels"):
            extra["gin_channels"] = 512
        model = PhoneVitsModel(
            num_symbols=config.num_symbols,
            num_speakers=config.num_speakers,
            sample_rate=config.sample_rate,
            dataset=[str(p) for p in dataset_files],
            **extra,
            **kwargs,
        )
        if model.hparams.consistency_teacher:
            from phoonnx_train.phonevits.warmstart import attach_teacher
            attach_teacher(model, Path(model.hparams.consistency_teacher))
        return model

    def export_onnx(self, checkpoint_path: Path, config_path: Path, output_dir: Path, **kwargs: Any) -> Path:
        """Export ``<ckpt>.onnx``, ``<stem>.json`` and, with ``g2p=True``, ``<stem>.g2p.onnx``.

        The IPA head is not part of ``<ckpt>.onnx``.
        """
        if kwargs.get("piper") or kwargs.get("generate_tokens"):
            raise ExportNotSupported("a PhoneVITS voice has no Piper or sherpa-onnx form: "
                                     "its graph reads features, not only ids")
        with open(config_path, encoding="utf-8") as f:
            model_config = json.load(f)
        check_dataset(model_config, [])
        check_symbols(model_config)
        onnx_path = super().export_onnx(checkpoint_path, config_path, output_dir, **kwargs)
        if kwargs.get("g2p"):
            self.export_g2p(checkpoint_path, output_dir)
        return onnx_path

    def resumes_training_state(self, model, checkpoint: Dict[str, Any]) -> bool:
        check_checkpoint_format(checkpoint["hyper_parameters"], "the checkpoint")
        return super().resumes_training_state(model, checkpoint)

    def _load_for_export(self, checkpoint_path: Path):
        from phoonnx_train.phonevits.lightning import PhoneVitsModel
        from phoonnx_train.torch_compat import read_checkpoint, trusting_torch_load

        check_checkpoint_format(read_checkpoint(checkpoint_path)["hyper_parameters"], checkpoint_path)
        with trusting_torch_load():
            return PhoneVitsModel.load_from_checkpoint(checkpoint_path, dataset=None)

    def _prepare_input(self, model_g: "torch.nn.Module") -> None:
        """The feature input layer stays in the graph."""

    def _dummy_lead(self, model_g: "torch.nn.Module", device: "torch.device",
                    dynamic_axes: Dict[str, Dict[int, str]]) -> tuple:
        layer = model_g.enc_p.input_layer
        features = layer.proj.in_features
        ids = torch.full((1, 50), PHONE, dtype=torch.long, device=device)
        ids[0, 0], ids[0, -1] = BOS, EOS
        segments = torch.arange(50, device=device).remainder(layer.residual.num_embeddings)
        for name in ("features", "segment_index"):
            dynamic_axes[name] = {0: "batch_size", 1: "phonemes"}
        return (ids, torch.randn(1, 50, features, device=device), segments.unsqueeze(0),
                torch.LongTensor([50]).to(device))

    def _metadata(self, metadata: Dict[str, Any], model_config: Dict[str, Any]) -> Dict[str, Any]:
        for key in ("alphabet", "phonemizer_model", "phoneme_id_map", "has_espeak"):
            metadata.pop(key)
        return {**metadata, "model_type": "phonevits", "special_ids": json.dumps(SPECIAL_IDS),
                "grapheme_id_map": json.dumps(model_config["grapheme_id_map"]),
                "feature_names": json.dumps(model_config["feature_names"]),
                "phonematcher_version": model_config["phonematcher_version"],
                "input_modes": json.dumps(INPUT_MODES), "ctc_segments": json.dumps(model_config["ctc_segments"])}

    def _export_config(self, model_config: Dict[str, Any]) -> Dict[str, Any]:
        config = {k: v for k, v in model_config.items() if k not in ("segment_features", "phoneme_id_map")}
        return {**config, "engine": "phonevits", "input_modes": INPUT_MODES,
                "text_casing": model_config.get("text_casing", "ignore")}

    def export_g2p(self, checkpoint_path: Path, output_dir: Path) -> Path:
        """Export the text encoder and the IPA head as ``<stem>.g2p.onnx``.

        Inputs ``input``, ``features``, ``segment_index``, ``input_lengths`` and, for a
        voice with more than one language, ``langid``; output ``logits``,
        ``[batch, 2 * ids, segments + 1]``. The last class is the CTC blank, and class
        ``i`` below it is ``ctc_segments[i]``.
        """
        import onnx

        from phoonnx_train.engines.vits import OPSET_VERSION
        from phoonnx_train.torch_compat import onnx_export_kwargs

        model = self._load_for_export(checkpoint_path).eval()
        enc_p = model.model_g.enc_p
        multilingual = enc_p.enc_lang is not None
        names = ["input", "features", "segment_index", "input_lengths"] + (["langid"] if multilingual else [])

        class G2p(torch.nn.Module):
            def __init__(self, enc_p, head):
                super().__init__()
                self.enc_p, self.head = enc_p, head

            def forward(self, ids, features, segment_index, lengths, lid=None):
                hidden = self.enc_p(ids, lengths, lid, features, segment_index)[0]
                return self.head(hidden.transpose(1, 2)).repeat_interleave(2, dim=1)

        device = next(model.parameters()).device
        ids, features, segments, lengths = self._dummy_lead(model.model_g, device, {})
        inputs = (ids, features, segments, lengths) + ((torch.LongTensor([0]).to(device),) if multilingual else ())
        axes = {name: {0: "batch_size"} for name in names}
        axes.update({name: {0: "batch_size", 1: "ids"} for name in ("input", "features", "segment_index")})
        axes["logits"] = {0: "batch_size", 1: "frames"}
        path = output_dir / f"{checkpoint_path.stem}.g2p.onnx"
        torch.onnx.export(G2p(enc_p, model.ipa_head), inputs, str(path), opset_version=OPSET_VERSION,
                          input_names=names, output_names=["logits"], dynamic_axes=axes, **onnx_export_kwargs())
        graph = onnx.load(str(path))
        for key, value in {"model_type": "phonevits_g2p", "blank_id": model.num_segments,
                           "ctc_segments": json.dumps(model.hparams.ctc_segments)}.items():
            meta = graph.metadata_props.add()
            meta.key, meta.value = key, str(value)
        onnx.save(graph, str(path))
        _LOG.info("Exported the PhoneVITS G2P graph to %s", path)
        return path

    def load_checkpoint(self, model, checkpoint_path: Path, discard_encoder: bool = False,
                        resume_from_single_speaker_checkpoint: bool = False):
        """Warm start from a VITS checkpoint, with the new input side at its own values.

        Every weight whose key and shape the model has is copied. The input layer, the
        language vector of the text encoder and the IPA head keep their values, unless
        ``init_phone_emb_from_checkpoint`` sets the input vectors from the embedding
        rows of the checkpoint. A weight of the model that has the key but another shape
        raises ValueError, and so does a frozen part that the checkpoint lacks.
        """
        from phoonnx_train.phonevits.warmstart import init_input_layer, load_encoder

        if resume_from_single_speaker_checkpoint:
            raise NotImplementedError("--resume-from-single-speaker-checkpoint is not available for PhoneVITS")
        if not discard_encoder:
            raise NotImplementedError("a PhoneVITS run resumes from its own Lightning checkpoint; "
                                      "a warm start from a VITS checkpoint needs --discard-encoder")
        saved = load_encoder(checkpoint_path).state_dict()
        state = model.state_dict()
        saved_langs = saved["model_g.emb_l.weight"].shape[0] if "model_g.emb_l.weight" in saved else 0
        model_langs = model.model_g.emb_l.num_embeddings if model.model_g.emb_l is not None else 0
        if saved_langs and saved_langs != model_langs:
            raise ValueError(f"{checkpoint_path} has {saved_langs} languages (emb_l rows) and the dataset has "
                             f"{model_langs} (num_langs): preprocess with a --lang-id-map of {saved_langs} ids")
        new_state, wrong, missing = {}, [], []
        for key, value in state.items():
            if key.startswith(("model_g.enc_p.input_layer.", "model_g.enc_p.enc_lang.", "ipa_head.")):
                new_state[key] = value
            elif key not in saved:
                new_state[key] = value
                missing.append(key)
            elif saved[key].shape != value.shape:
                wrong.append(f"{key} {tuple(saved[key].shape)} != {tuple(value.shape)}")
            else:
                new_state[key] = saved[key]
        if wrong:
            raise ValueError(f"{checkpoint_path} does not fit this model: {'; '.join(wrong)}")
        if model.hparams.freeze_backbone:
            frozen = tuple(f"model_g.{n}." for n in ("dec", "flow", "enc_q", "emb_g", "emb_l", "speaker_embedding_proj"))
            if absent := [k for k in missing if k.startswith(frozen)]:
                raise ValueError(f"--freeze-backbone keeps weights that {checkpoint_path} does not have: {absent}")
        model.load_state_dict(new_state)
        _LOG.info("Loaded %d of %d weights from %s; not in the checkpoint: %s", len(new_state) - len(missing),
                  len(state), checkpoint_path, missing)
        if model.hparams.init_phone_emb_from_checkpoint:
            init_input_layer(model, checkpoint_path, _optional_path(model.hparams.checkpoint_config))
        return model
