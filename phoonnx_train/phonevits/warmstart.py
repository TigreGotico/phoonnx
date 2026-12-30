"""Warm start of a PhoneVITS model from a trained VITS checkpoint.

A checkpoint stores weights by id, not by symbol, so the symbols come from a
``config.json`` beside it or from the one that ``--checkpoint-config`` names.
"""
import json
import logging
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import torch

from phoonnx_train.phonevits.units import PHONE, SPECIAL_IDS

_LOGGER = logging.getLogger("phonevits.warmstart")


def _single_id(value: Any) -> int:
    return int(value[0] if isinstance(value, list) else value)


def load_encoder(checkpoint_path: Path):
    """The VITS model of a checkpoint, with a feature input layer baked into ``enc_p.emb``."""
    from phoonnx_train.engines.vits import VitsTrainingEngine
    from phoonnx_train.torch_compat import read_checkpoint

    if "ctc_segments" in read_checkpoint(checkpoint_path)["hyper_parameters"]:
        raise ValueError(f"{checkpoint_path} is a PhoneVITS checkpoint: a warm start or a consistency "
                         "teacher needs a VITS checkpoint, which reads ids")
    model = VitsTrainingEngine._checkpoint_model(checkpoint_path)
    model.model_g.enc_p.bake_input()
    return model


def checkpoint_symbols(model, checkpoint_path: Path, config_path: Optional[Path] = None) -> Dict[str, int]:
    """The symbol of each id of a VITS checkpoint: ``{symbol: id}``.

    Read from, in this order, ``config_path``, the symbols of a feature table, and
    the ``config.json`` or ``<checkpoint>.json`` beside the checkpoint.
    """
    if config_path is not None:
        return _config_symbols(config_path)
    if model.hparams.get("input_features"):
        return {s: i for i, s in enumerate(model.hparams["input_features"]["symbols"]) if s}
    for beside in (checkpoint_path.parent / "config.json", checkpoint_path.with_name(checkpoint_path.name + ".json")):
        if beside.is_file():
            return _config_symbols(beside)
    raise ValueError(f"{checkpoint_path} does not record its symbols: give the config.json of its voice "
                     "with --checkpoint-config")


def _config_symbols(path: Path) -> Dict[str, int]:
    with open(path, encoding="utf-8") as f:
        id_map = json.load(f)["phoneme_id_map"]
    # a symbol with no id has no row in the teacher
    return {s: _single_id(i) for s, i in id_map.items() if i != []}


def attach_teacher(model, checkpoint_path: Path) -> None:
    """Make the text encoder of a VITS checkpoint the target of the consistency loss of *model*."""
    teacher = load_encoder(checkpoint_path)
    enc_p = teacher.model_g.enc_p
    if enc_p.enc_lang is not None and enc_p.enc_lang.num_embeddings != model.hparams.n_langs:
        raise ValueError(f"the teacher has {enc_p.enc_lang.num_embeddings} languages; "
                         f"the model has {model.hparams.n_langs}")
    if enc_p.out_channels != model.model_g.enc_p.out_channels:
        raise ValueError(f"the teacher prior has {enc_p.out_channels} channels; "
                         f"the model has {model.model_g.enc_p.out_channels}")
    enc_p.eval().requires_grad_(False)
    model.set_consistency_teacher(enc_p)
    _LOGGER.info("Consistency teacher %s", checkpoint_path)


def segment_target(segment: str, symbols: Mapping[str, int], emb: torch.Tensor) -> Optional[torch.Tensor]:
    """The VITS vector of *segment*: the row of its symbol, or the sum of the rows of its base and marks.

    None when the checkpoint has no symbol for the segment or for one of its parts.
    """
    for form in (segment, unicodedata.normalize("NFD", segment)):
        if form in symbols:
            return emb[symbols[form]]
    parts = list(unicodedata.normalize("NFD", segment))
    if all(part in symbols for part in parts):
        return emb[[symbols[part] for part in parts]].sum(dim=0)
    return None


def fit_input_layer(layer, features: torch.Tensor, targets: Mapping[int, torch.Tensor]) -> None:
    """Set ``W``, ``b`` and the residual rows of *layer* so that each target segment gives its target.

    ``targets`` maps an inventory index to the wanted vector, in the scale of the
    layer output. ``W`` and ``b`` are the least-squares fit of ``W f + b`` to the
    targets; the residual row of each target segment takes what the fit misses, so
    the layer gives each target exactly.
    """
    index = torch.tensor(list(targets))
    x = torch.cat([features[index].double(), torch.ones(len(index), 1, dtype=torch.double)], dim=1)
    y = torch.stack([targets[int(i)] for i in index]).double()
    solution = torch.linalg.lstsq(x, y, driver="gelsd").solution
    with torch.no_grad():
        layer.proj.weight.copy_(solution[:-1].T)
        layer.proj.bias.copy_(solution[-1])
        layer.residual.weight[index] = ((y - x @ solution) / layer.scale).to(layer.residual.weight.dtype)


def init_input_layer(model, checkpoint_path: Path, config_path: Optional[Path] = None) -> Dict[str, List[str]]:
    """Start the phone and special input vectors of *model* from the embedding rows of a VITS checkpoint.

    A segment with one symbol in the checkpoint takes its row. A segment that the
    checkpoint wrote as a base and marks takes the sum of their rows. A special
    (word blank, stress marks, punctuation, BOS, EOS, pad) takes the row of its
    symbol. Returns the ``exact``, ``summed`` and ``unmatched`` segments and the
    ``specials`` that were copied.
    """
    source = load_encoder(checkpoint_path)
    symbols = checkpoint_symbols(source, checkpoint_path, config_path)
    layer = model.model_g.enc_p.input_layer
    emb = source.model_g.enc_p.emb.weight.detach().cpu()
    if emb.size(1) != model.hparams.hidden_channels:
        raise ValueError(f"the checkpoint has {emb.size(1)} hidden channels; "
                         f"the model has {model.hparams.hidden_channels}")
    exact, summed, unmatched, targets = [], [], [], {}
    for index, segment in enumerate(model.hparams.ctc_segments):
        target = segment_target(segment, symbols, emb)
        if target is None:
            unmatched.append(segment)
            continue
        (exact if segment in symbols else summed).append(segment)
        targets[index] = target * layer.scale
    if targets:
        fit_input_layer(layer, model.segment_features.table.cpu(), targets)
    specials = []
    with torch.no_grad():
        for symbol, i in SPECIAL_IDS.items():
            if i != PHONE and symbol in symbols:
                layer.tokens.weight[i] = emb[symbols[symbol]].to(layer.tokens.weight.dtype)
                specials.append(symbol)
    _LOGGER.info("Input layer from %s: %d segments with one symbol, %d summed from base and marks, "
                 "%d unmatched %s; %d specials copied", checkpoint_path, len(exact), len(summed),
                 len(unmatched), unmatched, len(specials))
    return {"exact": exact, "summed": summed, "unmatched": unmatched, "specials": specials}
