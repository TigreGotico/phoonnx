"""The phone feature table of a PhoneVITS run: standalone marks and unreadable symbols get null, not an error."""
import json
import logging

import pytest

pytest.importorskip("phonematcher")

from phoonnx_train.features_json import build_features  # noqa: E402

# a VITS map: specials, phones, standalone marks (Mn, Lm) and a symbol that phonematcher does not read
MARKS = {"̃": 6, "̯": 7, "ʲ": 8, "ː": 9}
VITS_MAP = {"_": 0, "^": 1, "$": 2, " ": 3, "a": 4, "t": 5, **MARKS, "X": 10}


def test_a_standalone_mark_or_modifier_letter_gets_null_in_a_lenient_table(caplog):
    with caplog.at_level(logging.WARNING, logger="phoonnx_train.features_json"):
        table, nulls, _ = build_features(VITS_MAP, "phonematcher", lenient=True)
    reasons = {symbol: reason for _, symbol, reason in nulls}
    for mark in MARKS:
        assert reasons[mark] == "standalone mark or modifier letter", mark
        assert table["vectors"][str(VITS_MAP[mark])]["vector"] is None
    assert table["vectors"]["4"]["vector"] is not None and table["vectors"]["5"]["vector"] is not None
    assert len(table["vectors"]) == len(VITS_MAP)
    assert any("null ids in the feature table" in r.getMessage() for r in caplog.records)


def test_phonevits_builds_its_phone_features_from_a_vits_map(tmp_path):
    from phoonnx_train.train import _phonevits_extra

    ids = {symbol: i for symbol, i in VITS_MAP.items()}
    config = {"engine": "phonevits", "phoneme_id_map": ids, "grapheme_id_map": {"a": 11},
              "symbol_kinds": {**{str(i): "phone" for i in ids.values()}, "11": "grapheme"},
              "num_symbols": 12}
    (tmp_path / "dataset.jsonl").write_text(
        json.dumps({"text_ids": [1, 11, 2], "phone_ids": [1, 4, 2], "word_spans": None}) + "\n", encoding="utf-8")
    extra = _phonevits_extra(config, tmp_path, 12, None, modality_probs="0.4,0.3,0.3", mix_word_ratio="0.3,0.5")
    features = extra["phone_features"]
    assert len(features["features"]) == 12
    assert features["has_vector"][6] is False or features["has_vector"][6] == 0
    assert features["has_vector"][4]
