"""Options of the OptiSpeech training code that this repository does not
provide must fail with a clear NotImplementedError, not a missing module."""
import types

import pytest

from phoonnx_train.engines.base import TrainingEngineConfig
from phoonnx_train.engines.optispeech import (
    OptiSpeechEngineConfig,
    _build_feature_extractor,
)
from phoonnx_train.optispeech.dataset.feature_extractors.pitch_extractors import (
    EnsemblePitchExtractor,
    JDCPitchExtractor,
)
from phoonnx_train.optispeech.model.base_lightning_module import BaseLightningModule

_EXTRACTOR_KW = dict(
    sample_rate=22050,
    n_feats=80,
    hop_length=256,
    n_fft=1024,
    win_length=1024,
    f_min=0,
    f_max=8000,
    batch_size=1,
)


def _train_args(**over):
    args = {"evaluate_utmos": False, "evaluate_periodicity": False}
    args.update(over)
    return types.SimpleNamespace(**args)


def test_jdc_pitch_extractor_reports_unavailable():
    with pytest.raises(NotImplementedError, match="JDC pitch extractor is not available"):
        JDCPitchExtractor(**_EXTRACTOR_KW)


def test_ensemble_pitch_extractor_reports_unavailable_jdc():
    with pytest.raises(NotImplementedError, match="JDC pitch extractor is not available"):
        EnsemblePitchExtractor(**_EXTRACTOR_KW)


def test_f0_method_jdc_is_refused_by_the_engine_config():
    cfg = OptiSpeechEngineConfig.from_training_config(
        TrainingEngineConfig(num_symbols=40, extra={"f0_method": "jdc"})
    )
    with pytest.raises(NotImplementedError, match="JDC pitch extractor"):
        _build_feature_extractor(cfg)


def test_validation_start_reports_unavailable_utmos():
    module = types.SimpleNamespace(train_args=_train_args(evaluate_utmos=True))
    with pytest.raises(NotImplementedError, match="evaluate_utmos is not available"):
        BaseLightningModule.on_validation_epoch_start(module)


@pytest.mark.parametrize("option", ["evaluate_utmos", "evaluate_periodicity"])
def test_validation_step_reports_unavailable_eval_options(option):
    module = types.SimpleNamespace(train_args=_train_args(**{option: True}))
    with pytest.raises(NotImplementedError, match=f"{option} is not available"):
        BaseLightningModule.validation_step(module, None, 0)

@pytest.mark.parametrize("option", ["evaluate_utmos", "evaluate_periodicity"])
def test_engine_config_refuses_unavailable_eval_options(option):
    with pytest.raises(NotImplementedError, match=f"{option} is not available"):
        OptiSpeechEngineConfig.from_training_config(
            TrainingEngineConfig(num_symbols=40, extra={option: True})
        )


@pytest.mark.parametrize("option", ["evaluate_utmos", "evaluate_periodicity"])
def test_engine_config_accepts_false_eval_options(option):
    cfg = OptiSpeechEngineConfig.from_training_config(
        TrainingEngineConfig(num_symbols=40, extra={option: False})
    )
    assert cfg.num_symbols == 40
