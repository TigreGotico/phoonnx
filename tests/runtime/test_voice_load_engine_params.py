"""TTSVoice.load merges the engine_params of the config with the caller's: the caller wins on a shared key."""
import copy
import json
from unittest.mock import MagicMock, patch

import pytest

from phoonnx.voice import TTSVoice
from tests.config_fixtures import PIPER
from tests.harness.fake_engine import FakeAdapter


@pytest.fixture
def fake_runtime():
    with patch("phoonnx.loading.make_session", return_value=MagicMock()), \
            patch("phoonnx.loading.detect_engine", return_value=FakeAdapter()):
        yield


def _load(tmp_path, config_params, caller_params, threads=None):
    config = copy.deepcopy(PIPER)
    if config_params is not None:
        config["engine_params"] = config_params
    path = tmp_path / "voice.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return TTSVoice.load(tmp_path / "model.onnx", path, engine_params=caller_params,
                         providers=["CPUExecutionProvider"], threads=threads)


@pytest.mark.parametrize("config_params, caller_params, expected", [
    ({"vocoder_type": "griffinlim", "temperature": 0.5}, {"temperature": 0.7, "seed": 2},
     {"vocoder_type": "griffinlim", "temperature": 0.7, "seed": 2}),
    ({"temperature": 0.5}, None, {"temperature": 0.5}),
    (None, {"seed": 2}, {"seed": 2}),
    (None, None, {}),
    ({"temperature": 0.5}, {}, {"temperature": 0.5}),
], ids=["both-caller-wins", "only-config", "only-caller", "neither", "empty-caller"])
def test_config_and_caller_engine_params_both_reach_the_adapter(tmp_path, fake_runtime, config_params,
                                                                caller_params, expected):
    params = dict(_load(tmp_path, config_params, caller_params).config.engine_params)
    assert params.pop("providers") == ["CPUExecutionProvider"]
    assert params == expected


def test_load_arguments_win_over_the_config_threads_and_providers_with_no_caller_dict(tmp_path):
    with patch("phoonnx.loading.make_session", return_value=MagicMock()) as make_session, \
            patch("phoonnx.loading.detect_engine", return_value=FakeAdapter()):
        voice = _load(tmp_path, {"threads": 7, "providers": ["X"]}, None, threads=2)
    assert voice.config.engine_params == {"threads": 2, "providers": ["CPUExecutionProvider"]}
    assert make_session.call_args.kwargs == {"providers": ["CPUExecutionProvider"], "threads": 2}


def test_caller_threads_wins_over_the_threads_argument(tmp_path, fake_runtime):
    voice = _load(tmp_path, {"threads": 7, "providers": ["X"]}, {"threads": 3}, threads=2)
    assert voice.config.engine_params == {"threads": 3, "providers": ["CPUExecutionProvider"]}


def test_env_threads_wins_over_the_config_threads(tmp_path, fake_runtime, monkeypatch):
    monkeypatch.setenv("PHOONNX_ORT_THREADS", "4")
    voice = _load(tmp_path, {"threads": 7, "providers": ["X"]}, {"a": 1})
    assert voice.config.engine_params == {"threads": 4, "providers": ["CPUExecutionProvider"], "a": 1}


def test_config_threads_wins_over_a_caller_dict_without_threads_when_load_gets_none(tmp_path, fake_runtime,
                                                                                    monkeypatch):
    monkeypatch.delenv("PHOONNX_ORT_THREADS", raising=False)
    voice = _load(tmp_path, {"threads": 7, "providers": ["X"]}, {"a": 1})
    assert voice.config.engine_params == {"threads": 7, "providers": ["CPUExecutionProvider"], "a": 1}
