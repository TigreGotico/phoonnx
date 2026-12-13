"""PhoneVITS training engine: VITS that reads graphemes, phones, or a mix.

The dataset comes from ``preprocess --phonevits``. The export bakes the mixed
input layer into one id embedding, so ``model.onnx`` has the VITS signature.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from phoonnx_train.engines.base import BaseTrainingEngine, TrainingEngineConfig
from phoonnx_train.engines.vits import VitsTrainingEngine, _dataset_config

#: config.json fields that preprocess --phonevits writes and the model reads.
CONFIG_FIELDS = ("phoneme_id_map", "grapheme_id_map", "symbol_kinds")
#: dataset.jsonl fields of each row.
ROW_FIELDS = ("text_ids", "phone_ids", "word_spans")
#: Values of the ``input_modes`` metadata: the inputs that a PhoneVITS voice reads.
INPUT_MODES = ["text", "ipa", "mixed"]
#: Hyperparameters of PhoneVitsModel that a plain VitsModel does not take.
PHONEVITS_HPARAMS = ("symbol_kinds", "grapheme_id_map", "phoneme_id_map", "phone_features", "c_ctc",
                     "c_cons", "cons_warmup_steps", "cons_every_n", "modality_probs", "mix_word_ratio",
                     "freeze_backbone", "duration_start_step", "consistency_teacher", "checkpoint_config",
                     "init_phone_emb_from_checkpoint")

_LOG = logging.getLogger(__name__)


def _single_id(symbol: str, value: Any) -> int:
    ids = value if isinstance(value, list) else [value]
    if len(ids) != 1:
        raise ValueError(f"symbol {symbol!r} has the ids {ids}; a PhoneVITS map gives one id to each symbol")
    return int(ids[0])


def symbol_kind_list(dataset_config: Dict[str, Any]) -> List[int]:
    """The kind of each id, 0 for a phone and 1 for a grapheme.

    Raise ValueError when two symbols share an id, when an id in
    ``range(num_symbols)`` has no symbol, when a grapheme id is below a phone
    id, or when ``symbol_kinds`` does not agree with the map that holds the id.
    """
    owner: Dict[int, str] = {}
    kinds: Dict[int, int] = {}
    for kind, key in enumerate(("phoneme_id_map", "grapheme_id_map")):
        for symbol, value in dataset_config[key].items():
            i = _single_id(symbol, value)
            if i in owner:
                raise ValueError(f"id {i} is given to {owner[i]} and to {key} {symbol!r}")
            owner[i] = f"{key} {symbol!r}"
            kinds[i] = kind
    num_symbols = dataset_config["num_symbols"]
    if gaps := sorted(set(range(num_symbols)) - set(kinds)):
        raise ValueError(f"no symbol has the ids {gaps} of the {num_symbols} ids")
    if extra := sorted(set(kinds) - set(range(num_symbols))):
        raise ValueError(f"the ids {extra} are not below num_symbols {num_symbols}")
    last_phone = max(i for i, kind in kinds.items() if kind == 0)
    if low := sorted(i for i, kind in kinds.items() if kind == 1 and i < last_phone):
        raise ValueError(f"the grapheme ids {low} are below the last phone id {last_phone}")
    declared = {int(i): ("phone", "grapheme").index(k) for i, k in dataset_config["symbol_kinds"].items()}
    if declared != kinds:
        wrong = sorted(i for i in kinds.keys() | declared.keys() if declared.get(i) != kinds.get(i))
        raise ValueError(f"symbol_kinds does not agree with the maps for the ids {wrong}")
    return [kinds[i] for i in range(num_symbols)]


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

    ``config.extra`` holds the PhoneVITS config fields (``phoneme_id_map``,
    ``grapheme_id_map``, ``symbol_kinds``), the ``phone_features`` table and
    the loss and sampler settings.
    """

    # train.py refuses in-training evaluation for an engine without its own synthesis
    eval_synthesize = BaseTrainingEngine.eval_synthesize

    def create_model(self, config: TrainingEngineConfig, dataset_paths: List[Path], **kwargs: Any):
        from phoonnx_train.phonevits.lightning import PhoneVitsModel

        dataset_files = [Path(p) / "dataset.jsonl" if Path(p).is_dir() else Path(p) for p in dataset_paths]
        check_dataset({"engine": "phonevits", **config.extra}, dataset_files)
        extra = {"encoder_lang": True, **config.extra}
        num_langs = _dataset_config(dataset_files).get("num_langs")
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
            from phoonnx_train.phonevits.warmstart import attach_teacher, used_phone_ids
            attach_teacher(model, Path(model.hparams.consistency_teacher),
                           _optional_path(model.hparams.checkpoint_config), used_phone_ids(dataset_files))
        return model

    def export_onnx(self, checkpoint_path: Path, config_path: Path, output_dir: Path, **kwargs: Any) -> Path:
        """Export ``<ckpt>.onnx``, ``<stem>.baked.ckpt`` (+ ``.json``), ``<stem>.json`` and, with ``g2p=True``, ``<stem>.g2p.onnx``.

        The IPA head is not part of ``<ckpt>.onnx``.
        """
        with open(config_path, encoding="utf-8") as f:
            model_config = json.load(f)
        check_dataset(model_config, [])
        symbol_kind_list(model_config)
        onnx_path = super().export_onnx(checkpoint_path, config_path, output_dir, **kwargs)
        if kwargs.get("g2p"):
            self.export_g2p(checkpoint_path, output_dir)
        return onnx_path

    def _load_for_export(self, checkpoint_path: Path):
        from phoonnx_train.phonevits.lightning import PhoneVitsModel
        return PhoneVitsModel.load_from_checkpoint(checkpoint_path, dataset=None)

    def _after_bake(self, model, model_config: Dict[str, Any], output_dir: Path, stem: str) -> None:
        """Write the generator with its baked embedding, in the key names and hyperparameters of VITS."""
        import pytorch_lightning as pl
        import torch

        hparams = {k: v for k, v in model.hparams.items() if k not in PHONEVITS_HPARAMS}
        hparams.update(input_layer="ids", input_features=None, dataset=None)
        state = {f"model_g.{k}": v for k, v in model.model_g.state_dict().items()}
        path = output_dir / f"{stem}.baked.ckpt"
        torch.save({"state_dict": state, "hyper_parameters": hparams,
                    "pytorch-lightning_version": pl.__version__}, path)
        # loom-exporter looks for the config at the checkpoint path plus ".json"
        with open(f"{path}.json", "w", encoding="utf-8") as f:
            json.dump(self._export_config(model_config), f, indent=2, ensure_ascii=False)
        _LOG.info("Wrote the baked VITS checkpoint: %s", path)

    def _extra_metadata(self, model_config: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "model_type": "phonevits",
            "symbol_kinds": json.dumps(symbol_kind_list(model_config)),
            "word_blank_id": _single_id(" ", model_config["phoneme_id_map"][" "]),
            "input_modes": json.dumps(INPUT_MODES),
            "grapheme_id_map": json.dumps(model_config["grapheme_id_map"]),
        }

    def _export_config(self, model_config: Dict[str, Any]) -> Dict[str, Any]:
        return {**model_config, "engine": "phonevits", "input_modes": INPUT_MODES,
                "text_casing": model_config.get("text_casing", "ignore")}

    def export_g2p(self, checkpoint_path: Path, output_dir: Path) -> Path:
        """Export the text encoder and the IPA head as ``<stem>.g2p.onnx``.

        Inputs ``input`` and ``input_lengths``; output ``logits``, ``[batch, 2 * ids, phones + 1]``.
        The last class is the CTC blank, and class ``i`` below it is phone id ``i``.
        """
        import onnx
        import torch

        from phoonnx_train.engines.vits import OPSET_VERSION
        from phoonnx_train.torch_compat import onnx_export_kwargs

        model = self._load_for_export(checkpoint_path).eval()
        model.model_g.enc_p.bake_input()

        class G2p(torch.nn.Module):
            def __init__(self, enc_p, head):
                super().__init__()
                self.enc_p, self.head = enc_p, head

            def forward(self, ids, lengths):
                hidden = self.enc_p(ids, lengths)[0]
                return self.head(hidden.transpose(1, 2)).repeat_interleave(2, dim=1)

        device = next(model.parameters()).device
        ids = torch.randint(0, model.model_g.n_vocab, (1, 20), device=device)
        path = output_dir / f"{checkpoint_path.stem}.g2p.onnx"
        torch.onnx.export(G2p(model.model_g.enc_p, model.ipa_head), (ids, torch.LongTensor([20]).to(device)),
                          str(path), opset_version=OPSET_VERSION, input_names=["input", "input_lengths"],
                          output_names=["logits"], dynamic_axes={"input": {0: "batch_size", 1: "ids"},
                                                                 "input_lengths": {0: "batch_size"},
                                                                 "logits": {0: "batch_size", 1: "frames"}},
                          **onnx_export_kwargs())
        graph = onnx.load(str(path))
        for key, value in {"model_type": "phonevits_g2p", "blank_id": model.num_phones,
                           "phoneme_id_map": json.dumps(model.hparams.phoneme_id_map)}.items():
            meta = graph.metadata_props.add()
            meta.key, meta.value = key, str(value)
        onnx.save(graph, str(path))
        _LOG.info("Exported the PhoneVITS G2P graph to %s", path)
        return path

    def load_checkpoint(self, model, checkpoint_path: Path, discard_encoder: bool = False,
                        resume_from_single_speaker_checkpoint: bool = False):
        """Warm start from a VITS or PhoneVITS checkpoint, with the new input side at its own values.

        Every weight whose key and shape the model has is copied. The input layer, the
        language vector of the text encoder and the IPA head keep their values, unless
        ``init_phone_emb_from_checkpoint`` sets the phone vectors. A weight of the
        model that has the key but another shape raises ValueError, and so does a
        frozen part that the checkpoint lacks.
        """
        from phoonnx_train.phonevits.warmstart import init_phone_rows, load_encoder, used_phone_ids

        if resume_from_single_speaker_checkpoint:
            raise NotImplementedError("--resume-from-single-speaker-checkpoint is not available for PhoneVITS")
        if not discard_encoder:
            raise NotImplementedError("a PhoneVITS run resumes from its own Lightning checkpoint; "
                                      "a warm start from another checkpoint needs --discard-encoder")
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
            dataset = model.hparams.dataset
            init_phone_rows(model, checkpoint_path, _optional_path(model.hparams.checkpoint_config),
                            used_phone_ids(Path(p) for p in dataset) if dataset else None)
        return model
