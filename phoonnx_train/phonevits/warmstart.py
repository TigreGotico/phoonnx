"""Warm start of a PhoneVITS model from a trained VITS or PhoneVITS checkpoint.

A checkpoint stores weights by id, not by symbol, so the symbols come from the
checkpoint hyperparameters or from a ``config.json`` beside it.
"""
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set, Tuple

import torch

from phoonnx_train.vits.input_features import split_marks

_LOGGER = logging.getLogger("phonevits.warmstart")


def _single_id(value: Any) -> int:
    return int(value[0] if isinstance(value, list) else value)


def load_encoder(checkpoint_path: Path):
    """The model of a VITS or PhoneVITS checkpoint, with its input layer baked into ``enc_p.emb``."""
    from phoonnx_train.engines.vits import VitsTrainingEngine
    from phoonnx_train.torch_compat import read_checkpoint, trusting_torch_load

    if "symbol_kinds" in read_checkpoint(checkpoint_path)["hyper_parameters"]:
        from phoonnx_train.phonevits.lightning import PhoneVitsModel
        with trusting_torch_load():
            model = PhoneVitsModel.load_from_checkpoint(checkpoint_path, dataset=None)
    else:
        model = VitsTrainingEngine._checkpoint_model(checkpoint_path)
    model.model_g.enc_p.bake_input()
    return model


def checkpoint_symbols(model, checkpoint_path: Path, config_path: Optional[Path] = None) -> Dict[str, int]:
    """The symbol of each id of a checkpoint: ``{symbol: id}``.

    Read from, in this order, ``config_path``, the ``phoneme_id_map`` hyperparameter
    of a PhoneVITS checkpoint, the symbols of a feature table, and the ``config.json``
    or ``<checkpoint>.json`` beside the checkpoint.
    """
    if config_path is not None:
        return _config_symbols(config_path)
    hparams = model.hparams
    if hparams.get("phoneme_id_map"):
        return {s: _single_id(i) for s, i in hparams["phoneme_id_map"].items()}
    if hparams.get("input_features"):
        return {s: i for i, s in enumerate(hparams["input_features"]["symbols"]) if s}
    for beside in (checkpoint_path.parent / "config.json", checkpoint_path.with_name(checkpoint_path.name + ".json")):
        if beside.is_file():
            return _config_symbols(beside)
    raise ValueError(f"{checkpoint_path} does not record its symbols: give the config.json of its voice "
                     "with --checkpoint-config")


def _config_symbols(path: Path) -> Dict[str, int]:
    with open(path, encoding="utf-8") as f:
        id_map = json.load(f)["phoneme_id_map"]
    return {s: _single_id(i) for s, i in id_map.items()}


def student_phone_symbols(model) -> Dict[str, int]:
    """The phone symbols of a PhoneVITS model: ``{symbol: id}``."""
    return {s: _single_id(i) for s, i in model.hparams.phoneme_id_map.items()}


def used_phone_ids(dataset_files: Iterable[Path]) -> Set[int]:
    """The phone ids that occur in the ``phone_ids`` of any row of the dataset files."""
    used: Set[int] = set()
    for path in dataset_files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    used.update(json.loads(line).get("phone_ids") or ())
    return used


def attach_teacher(model, checkpoint_path: Path, config_path: Optional[Path] = None,
                   used_ids: Optional[Set[int]] = None) -> None:
    """Make the text encoder of a checkpoint the target of the consistency loss of *model*.

    Raises ValueError when a phone symbol of *model* that occurs in the data (*used_ids*,
    default all) is not a symbol of the checkpoint. A symbol that no row uses maps to id 0.
    """
    teacher = load_encoder(checkpoint_path)
    symbols = checkpoint_symbols(teacher, checkpoint_path, config_path)
    phones = student_phone_symbols(model)
    if used_ids is not None:
        unused = sorted(s for s, i in phones.items() if i not in used_ids and s not in symbols)
        phones = {s: i for s, i in phones.items() if i in used_ids or s in symbols}
        if unused:
            _LOGGER.info("The consistency teacher has no symbol for %d symbols that no row uses: %s", len(unused), unused)
    if missing := sorted(s for s in phones if s not in symbols):
        raise ValueError(f"the consistency teacher {checkpoint_path} has no symbol for {missing}")
    enc_p = teacher.model_g.enc_p
    if enc_p.enc_lang is not None and enc_p.enc_lang.num_embeddings != model.hparams.n_langs:
        raise ValueError(f"the teacher has {enc_p.enc_lang.num_embeddings} languages; "
                         f"the model has {model.hparams.n_langs}")
    if enc_p.out_channels != model.model_g.enc_p.out_channels:
        raise ValueError(f"the teacher prior has {enc_p.out_channels} channels; "
                         f"the model has {model.model_g.enc_p.out_channels}")
    table = torch.zeros(model.hparams.num_symbols, dtype=torch.long)
    for symbol, i in phones.items():
        table[i] = symbols[symbol]
    enc_p.eval().requires_grad_(False)
    model.set_consistency_teacher(enc_p, table)
    _LOGGER.info("Consistency teacher %s: %d phone symbols mapped", checkpoint_path, len(phones))


def init_phone_rows(model, checkpoint_path: Path, config_path: Optional[Path] = None,
                    used_ids: Optional[Set[int]] = None) -> Dict[str, Any]:
    """Set the phone vectors of the mixed input layer to the text embedding rows of a checkpoint.

    A phone symbol without marks owns one row of the base table, so its
    vector equals the checkpoint row. A symbol with marks shares its base row
    and gets the vector of its base. Returns the ``exact``, ``base_only`` and
    ``unmatched`` symbols. A symbol that is not in the checkpoint and that no row uses
    (*used_ids*, default all) is in ``unmatched_unused`` and keeps its start row.
    """
    source = load_encoder(checkpoint_path)
    symbols = checkpoint_symbols(source, checkpoint_path, config_path)
    layer = model.model_g.enc_p.input_layer
    weight = layer.phones.base.weight
    emb = source.model_g.enc_p.emb.weight.detach().to(weight.device, weight.dtype)
    scale = layer.scale
    if emb.size(1) != model.hparams.hidden_channels:
        raise ValueError(f"the checkpoint has {emb.size(1)} hidden channels; "
                         f"the model has {model.hparams.hidden_channels}")
    exact, base_only, unmatched, unmatched_unused = [], [], [], []
    with torch.no_grad():
        for symbol, i in student_phone_symbols(model).items():
            if symbol not in symbols:
                (unmatched if used_ids is None or i in used_ids else unmatched_unused).append(symbol)
                continue
            if split_marks(symbol)[1]:
                base_only.append(symbol)
                continue
            ids = torch.tensor([i], device=weight.device)
            fixed = layer.phones.proj(layer.phones.features[ids]) * layer.phones.has_vector[ids] \
                + layer.kind(torch.zeros_like(ids)) * scale
            target = emb[symbols[symbol]][None] * math.sqrt(model.hparams.hidden_channels)
            layer.phones.base.weight[layer.phones.base_ids[i]] = ((target - fixed) / layer.phones.scale)[0]
            exact.append(symbol)
    _LOGGER.info("Phone rows from %s: %d exact, %d with marks (base row only), %d unmatched %s, %d unmatched and unused",
                 checkpoint_path, len(exact), len(base_only), len(unmatched), unmatched, len(unmatched_unused))
    return {"exact": exact, "base_only": base_only, "unmatched": unmatched, "unmatched_unused": unmatched_unused}
