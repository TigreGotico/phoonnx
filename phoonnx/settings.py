"""The engine settings of a voice and of a call.

Lowest first: the adapter's defaults, the config's ``inference`` scales, its ``engine_params``,
the scales of the call, its ``extra``. The defaults go in whole; above them a ``None`` is not set.
"""
from typing import Any, Dict, Mapping

from phoonnx.config import SynthesisConfig, VoiceConfig

SCALES = ("noise_scale", "length_scale", "noise_w_scale")


def _set(values: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


def voice_settings(config: VoiceConfig, defaults: Mapping[str, Any]) -> Dict[str, Any]:
    """The voice's own engine parameters: the engine defaults, then the ``inference`` scales of the
    config, then its ``engine_params``. A ``None`` above the defaults is "not set" and changes nothing."""
    return {**defaults,
            **_set({name: getattr(config, name) for name in SCALES}),
            **_set(config.engine_params)}


def call_settings(config: VoiceConfig, defaults: Mapping[str, Any], syn_config: SynthesisConfig) -> Dict[str, Any]:
    """:func:`voice_settings`, then the scales of the call, then its ``extra``, with the same rule for ``None``."""
    return {**voice_settings(config, defaults),
            **_set({name: getattr(syn_config, name) for name in SCALES}),
            **_set(syn_config.extra)}
