"""
Training engine registry.

New architectures register here so that the shared CLI tools
(``train.py``, ``export_onnx.py``, ``phoonnx_train.preprocess``) can work with
any architecture.

Usage::

    from phoonnx_train.engines import get_engine, list_engines

    engine = get_engine("vits")
    model = engine.create_model(config, dataset_paths)
"""
import logging
from typing import Any, Dict, List, Type

from phoonnx_train.engines.base import BaseTrainingEngine

LOG = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Registry
# ------------------------------------------------------------------

_REGISTRY: Dict[str, Type[BaseTrainingEngine]] = {}


def register_engine(
    name: str,
    engine_cls: Type[BaseTrainingEngine],
) -> None:
    """
    Register a training engine class under *name*.

    Once registered, the engine can be selected via the ``--engine``
    CLI flag in ``train.py`` and ``export_onnx.py``.

    Parameters
    ----------
    name : str
        Short identifier (e.g. ``"vits"``, ``"optispeech"``).
    engine_cls : Type[BaseTrainingEngine]
        The engine class (not an instance).
    """
    _REGISTRY[name] = engine_cls
    LOG.debug("Registered training engine %r", name)


def get_engine(name: str) -> BaseTrainingEngine:
    """
    Return a *new instance* of the engine registered under *name*.

    Parameters
    ----------
    name : str
        Engine identifier previously passed to ``register_engine``.

    Returns
    -------
    BaseTrainingEngine
        A fresh engine instance.

    Raises
    ------
    KeyError
        If *name* is not registered.
    """
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown training engine {name!r}. "
            f"Registered engines: {list(_REGISTRY)}"
        )
    return _REGISTRY[name]()


def list_engines() -> List[str]:
    """
    Return the names of all registered training engines.

    Useful for populating CLI help text or validating user input.
    """
    return list(_REGISTRY)


# ------------------------------------------------------------------
# Built-in registrations
# ------------------------------------------------------------------

def _register_builtins() -> None:
    # Imported lazily on module load; the engine modules themselves defer
    # their heavy torch imports until a model is actually built, so the
    # registry stays importable in torch-free environments.
    from phoonnx_train.engines.matcha import MatchaTrainingEngine
    from phoonnx_train.engines.optispeech import OptiSpeechTrainingEngine
    from phoonnx_train.engines.vits import VitsTrainingEngine
    from phoonnx_train.engines.phonevits import PhoneVitsTrainingEngine
    from phoonnx_train.engines.fastpitch import (
        ForwardTTSTrainingEngine,
        SpeedySpeechTrainingEngine,
    )
    from phoonnx_train.engines.zipvoice import ZipVoiceTrainingEngine
    from phoonnx_train.engines.mixer import MixerTTSTrainingEngine
    from phoonnx_train.engines.glowtts import GlowTTSTrainingEngine
    from phoonnx_train.engines.styletts2 import StyleTTS2TrainingEngine
    from phoonnx_train.engines.styletts2_aligner import AlignerTrainingEngine
    from phoonnx_train.engines.styletts2_plbert import PLBertTrainingEngine
    from phoonnx_train.engines.styletts2_pitch import PitchTrainingEngine
    from phoonnx_train.engines.yourtts import YourttsTrainingEngine
    from phoonnx_train.engines.supertonic import SuperTonicTrainingEngine
    from phoonnx_train.engines.rapido import RapidoTrainingEngine
    from phoonnx_train.engines.xvits import XVitsTrainingEngine

    register_engine("vits", VitsTrainingEngine)
    register_engine("phonevits", PhoneVitsTrainingEngine)
    register_engine("glowtts", GlowTTSTrainingEngine)
    register_engine("matcha", MatchaTrainingEngine)
    register_engine("optispeech", OptiSpeechTrainingEngine)
    register_engine("fastpitch", ForwardTTSTrainingEngine)
    register_engine("speedyspeech", SpeedySpeechTrainingEngine)
    register_engine("zipvoice", ZipVoiceTrainingEngine)
    register_engine("mixer", MixerTTSTrainingEngine)
    register_engine("mixertts", MixerTTSTrainingEngine)
    register_engine("styletts2", StyleTTS2TrainingEngine)
    register_engine("styletts2-aligner", AlignerTrainingEngine)
    register_engine("styletts2-plbert", PLBertTrainingEngine)
    register_engine("styletts2-pitch", PitchTrainingEngine)
    register_engine("yourtts", YourttsTrainingEngine)
    register_engine("supertonic", SuperTonicTrainingEngine)
    register_engine("rapido", RapidoTrainingEngine)
    register_engine("xvits", XVitsTrainingEngine)


_register_builtins()
