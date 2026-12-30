"""A voice warns at load when a package that its training revision names is not installed.

A revision ``name==version;...`` names the packages that made the training
phonemes. text2spoken without tugalex reads Portuguese text in another way and
gives no error, so the missing package must be named at load.
"""
import copy
import importlib.metadata
import json
from unittest.mock import patch

import pytest
from onnx import TensorProto, helper, save

from phoonnx.voice import TTSVoice

CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "orthography2ipa",
          "alphabet": "ipa", "lang_code": "pt-PT", "audio": {"sample_rate": 16000},
          "num_symbols": 4, "phoneme_id_map": {"_": [0], "^": [1], "$": [2], " ": [3]},
          "lang_id_map": {"und": 0, "pt-PT": 1, "gl": 2}}
MISSING = "phoonnx-test-no-such-package"


def _write_model(path):
    ids = helper.make_tensor_value_info("input", TensorProto.INT64, [1, "T"])
    output = helper.make_tensor_value_info("output", TensorProto.INT64, [1, "T"])
    graph = helper.make_graph([helper.make_node("Identity", ["input"], ["output"])],
                              "tiny", [ids], [output])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    save(model, str(path))


def _entry(revision, lang="pt-PT"):
    return {"backend": "orthography2ipa", "distribution": "orthography2ipa", "version": "9.1.15a2",
            "lang": lang, "revision": revision}


def _package_warnings(tmp_path, **config):
    """The warnings of ``TTSVoice.load`` that name packages that are not installed."""
    model = tmp_path / "iberian-test.onnx"
    _write_model(model)
    (tmp_path / "iberian-test.onnx.json").write_text(
        json.dumps({**copy.deepcopy(CONFIG), **config}), encoding="utf-8")
    with patch("phoonnx.provenance.LOG") as log:
        voice = TTSVoice.load(model)
        if voice._provenance_thread is not None:
            voice._provenance_thread.join(timeout=30)
    return [str(call.args[0]) for call in log.warning.call_args_list if "not installed" in str(call.args[0])]


def test_a_missing_package_of_a_language_entry_is_named(tmp_path):
    by_lang = {"pt-PT": _entry(f"orthography2ipa==9.1.15a2;{MISSING}==3.10.2a3"),
               "gl": _entry(f"{MISSING}==3.10.2a3", lang="gl-ES")}
    warnings = _package_warnings(tmp_path, phonemizer_identity_by_lang=by_lang)
    assert len(warnings) == 1
    assert "iberian-test" in warnings[0]
    assert f"{MISSING} (pt-PT, gl)" in warnings[0]
    assert "orthography2ipa (" not in warnings[0]


def test_a_missing_package_of_the_top_level_block_is_named(tmp_path):
    warnings = _package_warnings(tmp_path, phonemizer_identity=_entry(f"scriptconv==0.0.4a1;{MISSING}==1"))
    assert len(warnings) == 1
    assert f"{MISSING} (pt-PT)" in warnings[0]


def test_tugalex_missing_is_named(tmp_path):
    """The case of the IberianVITS pt-PT entry: text2spoken is there, tugalex is not."""
    real = importlib.metadata.distribution

    def no_tugalex(name):
        if name == "tugalex":
            raise importlib.metadata.PackageNotFoundError(name)
        return real(name)

    by_lang = {"pt-PT": _entry("orthography2ipa==9.1.14a6;text2spoken==0.0.2a313;tugalex==3.10.2a3")}
    with patch("importlib.metadata.distribution", no_tugalex):
        warnings = _package_warnings(tmp_path, phonemizer_identity_by_lang=by_lang)
    assert len(warnings) == 1
    assert "tugalex (pt-PT)" in warnings[0]
    assert "pip install tugalex" in warnings[0]


@pytest.mark.parametrize("revision", [
    "orthography2ipa==0.0.0;scriptconv==0.0.0",   # installed, at other versions: the provenance check covers it
    "sc2:" + "0" * 64,                            # a hash names no package
    None,
])
def test_installed_or_unnamed_packages_give_no_warning(tmp_path, revision):
    assert _package_warnings(tmp_path, phonemizer_identity_by_lang={"pt-PT": _entry(revision)}) == []


@pytest.mark.parametrize("block", ["orthography2ipa", ["orthography2ipa"], {}])
def test_a_malformed_block_gives_no_package_warning(tmp_path, block):
    assert _package_warnings(tmp_path, phonemizer_identity=block) == []
