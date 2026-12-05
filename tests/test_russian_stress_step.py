import sys
from unittest.mock import MagicMock

import pytest
from stressonnx.errors import ModelLoadError

import phoonnx.lang_preprocess as lp


def _warning_text(log):
    fmt, *args = log.warning.call_args.args
    return fmt % tuple(args)


@pytest.fixture
def log(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(lp, "LOG", mock)
    monkeypatch.setattr(lp, "_russian_stresser", None)
    return mock


def test_model_load_error_degrades_with_error_type_in_warning(monkeypatch, log):
    error = ModelLoadError("ru-model", ValueError("x"))

    def _raise(text, lang):
        raise error

    monkeypatch.setitem(sys.modules, "stressonnx", MagicMock(stress=_raise))

    assert lp.russian_add_stress("привет") == "привет"
    assert _warning_text(log) == f"Russian stress labeling failed (ModelLoadError): {error}"


def test_other_error_degrades_with_error_type_in_warning(monkeypatch, log):
    def _raise(text, lang):
        raise ValueError("y")

    monkeypatch.setitem(sys.modules, "stressonnx", MagicMock(stress=_raise))

    assert lp.russian_add_stress("привет") == "привет"
    assert _warning_text(log) == "Russian stress labeling failed (ValueError): y"


def test_missing_stressonnx_degrades_with_not_installed_warning(monkeypatch, log):
    monkeypatch.setitem(sys.modules, "stressonnx", None)

    assert lp.russian_add_stress("привет") == "привет"
    assert _warning_text(log) == "stressonnx not installed — Russian stress skipped"
