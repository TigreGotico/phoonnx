"""The PhoneVITS symbols of a corpus and the PhoneVITS fields of each row."""
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import click

from phoonnx.tokenizer import TTSTokenizer
from phoonnx_train.dataset_loaders import Utterance
from phoonnx_train.preprocess.settings import Settings

_LOGGER = logging.getLogger("preprocess")


def phonevits_symbols(config_data: Dict[str, Any], utterances: List[Utterance],
                      units: Dict[int, List[Tuple[int, Optional[str]]]]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Write the PhoneVITS symbols into *config_data*; return the grapheme map and the segment index map.

    The grapheme ids start at 13, after the special ids. The clause punctuation of
    the text has special ids, so it is not a grapheme. The segment inventory
    (``ctc_segments``) lists the segments of all rows in sorted order, with the
    feature vector of each. The VITS ``phoneme_id_map`` is dropped: a phone is
    its feature vector. ``phoneme_type`` keeps the phonemizer that labelled the phones.
    The equal-vector pairs of the inventory are logged.
    """
    from phoonnx_train.phonevits.units import (FIRST_GRAPHEME_ID, PUNCTUATION, SPECIAL_IDS, equal_vector_pairs,
                                               feature_names, phonematcher_version, segment_vector)

    graphemes = sorted({c for utt in utterances for c in utt.prepared_text or ""
                        if not c.isspace() and c not in PUNCTUATION})
    grapheme_map = {c: FIRST_GRAPHEME_ID + i for i, c in enumerate(graphemes)}
    inventory = sorted({segment for row in units.values() for _, segment in row if segment})
    names = feature_names()
    config_data.pop("phoneme_id_map")
    config_data.update(
        engine="phonevits", special_ids=SPECIAL_IDS, grapheme_id_map=grapheme_map, feature_names=names,
        phonematcher_version=phonematcher_version(), ctc_segments=inventory,
        segment_features=[segment_vector(segment, names) for segment in inventory],
        num_symbols=FIRST_GRAPHEME_ID + len(grapheme_map))
    groups = equal_vector_pairs(inventory, names)
    for group in groups:
        _LOGGER.warning("The segments %s have one feature vector: only their residual rows keep them apart, "
                        "and an unseen segment cannot use the contrast", " ".join(group))
    click.echo(f"PhoneVITS segments with an equal feature vector: {len(groups)} groups"
               + (": " + "; ".join(" ".join(group) for group in groups) if groups else ": none"))
    return grapheme_map, {segment: i for i, segment in enumerate(inventory)}


def phonevits_fields(utt: Utterance, units: List[Tuple[int, Optional[str]]], grapheme_map: Dict[str, int],
                     segment_ids: Dict[str, int], teacher_tokenizer: Optional[TTSTokenizer] = None,
                     teacher_missing: Optional[Counter] = None) -> Dict[str, Any]:
    """The ``text_ids``, ``phone_ids``, ``segment_index``, ``word_spans`` and ``teacher_ids`` of one utterance.

    A clause mark has the same special id in ``text_ids`` and in ``phone_ids``.
    ``phone_ids`` and ``segment_index`` have BOS and EOS around the units, and
    ``segment_index`` is -1 at every position that is not a phone. A word span holds the
    [start, end) range of the word in ``text_ids`` and in ``phone_ids``. Text words split on
    whitespace, phone words on the word blank. ``word_spans`` is None when the word counts
    differ. ``teacher_ids`` is the ``phoneme_ids`` column of the row, or the phones in the
    tokenization of *teacher_tokenizer* (a code point that it lacks is counted in
    *teacher_missing*), or absent.
    """
    from phoonnx_train.phonevits.units import BOS, EOS, PUNCTUATION, WORD, teacher_tokens

    text = utt.prepared_text or ""
    symbol_ids = {**grapheme_map, **PUNCTUATION}
    text_ids = [BOS] + [WORD if c.isspace() else symbol_ids[c] for c in text] + [EOS]
    text_words = [(m.start() + 1, m.end() + 1) for m in re.finditer(r"\S+", text)]

    phone_ids = [BOS] + [unit_id for unit_id, _ in units] + [EOS]
    segment_index = [-1] + [segment_ids[segment] if segment else -1 for _, segment in units] + [-1]
    phone_words: List[Tuple[int, int]] = []
    for position, (unit_id, _) in enumerate(units, 1):
        if unit_id == WORD:
            continue
        if phone_words and phone_words[-1][1] == position:
            phone_words[-1] = (phone_words[-1][0], position + 1)
        else:
            phone_words.append((position, position + 1))

    spans: Optional[List[Dict[str, List[int]]]] = None
    if len(text_words) == len(phone_words):
        spans = [{"text": [ts, te], "phone": [ps, pe]} for (ts, te), (ps, pe) in zip(text_words, phone_words)]
    fields: Dict[str, Any] = {"text_ids": text_ids, "phone_ids": phone_ids, "segment_index": segment_index,
                              "word_spans": spans}
    if utt.extras.get("phoneme_ids"):
        fields["teacher_ids"] = [int(i) for i in utt.extras["phoneme_ids"]]
    elif teacher_tokenizer is not None:
        # a teacher with an unknown id keeps every symbol, so nothing is missing
        lacking = teacher_missing if teacher_tokenizer.unknown_id is None else None
        fields["teacher_ids"] = teacher_tokenizer.tokenize(
            teacher_tokens(utt.phonemes, teacher_tokenizer.vocabulary.char2idx, lacking,
                           teacher_tokenizer.fold_compounds))
    return fields


def check_unreadable(counts: Counter, what: str, allowed: bool, flag: str) -> None:
    """Warn about each symbol in *counts*; fail unless *allowed*."""
    if not counts:
        return
    listing = ", ".join(f"{symbol!r} x{count}" for symbol, count in counts.most_common())
    if allowed:
        _LOGGER.warning("%s %d symbols, which are dropped: %s", what, sum(counts.values()), listing)
        return
    raise click.ClickException(f"{what} {sum(counts.values())} symbols: {listing}. "
                               f"Fix the data, or pass {flag} to drop them.")


@dataclass
class PhoneVITSRows:
    """What the PhoneVITS fields of each row are made from."""
    unit_lists: Dict[int, List[Tuple[int, Optional[str]]]]
    grapheme_id_map: Dict[str, int]
    segment_ids: Dict[str, int]
    teacher_tokenizer: Optional[TTSTokenizer]
    unreadable: Counter
    teacher_missing: Counter


def prepare_phonevits(settings: Settings, config_data: Dict[str, Any], utterances: List[Utterance]) -> PhoneVITSRows:
    """Split the phonemes of *utterances* into units and write the PhoneVITS symbols into *config_data*."""
    teacher_tokenizer = None
    unreadable: Counter = Counter()
    teacher_missing: Counter = Counter()
    from phoonnx_train.phonevits.units import phone_units
    unit_lists = {id(utt): phone_units(utt.phonemes or (), joined=not utt.phonemes_precomputed,
                                       dropped=unreadable)
                  for utt in utterances}
    check_unreadable(unreadable, "phonematcher cannot read", settings.allow_unreadable, "--allow-unreadable")
    grapheme_id_map, segment_ids = phonevits_symbols(config_data, utterances, unit_lists)
    if settings.teacher_config:
        teacher_config = json.loads(settings.teacher_config.read_text(encoding="utf-8"))
        teacher_tokenizer = TTSTokenizer.from_phoonnx_config(teacher_config)
    return PhoneVITSRows(unit_lists, grapheme_id_map, segment_ids, teacher_tokenizer, unreadable, teacher_missing)
