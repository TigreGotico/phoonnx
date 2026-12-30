"""Which files of a voice load: the int8 ones or the full ones."""
import os
from typing import TYPE_CHECKING, Optional, Sequence

from phoonnx.errors import PrecisionUnavailable
from phoonnx.providers import ProviderSpec, resolve_providers, uses_gpu

if TYPE_CHECKING:
    from phoonnx.model_manager import TTSModelInfo


#: The values of the ``precision`` setting. ``int8`` and ``full`` name the
#: files to load; ``auto`` lets :func:`choose_precision` pick one of them.
PRECISIONS = ("int8", "full", "auto")
DEFAULT_PRECISION = "auto"
#: Environment variable that sets the precision when no argument and no
#: plugin key sets it.
PRECISION_ENV_VAR = "PHOONNX_PRECISION"


def resolve_precision(precision: Optional[str] = None) -> str:
    """The precision setting in force: the argument, else the env var, else ``auto``.

    The argument is the load kwarg or the plugin key ``precision``; the plugin
    passes its key as the argument, so a kwarg and a plugin key never meet.
    ``None`` and an empty string count as unset. Case and surrounding spaces
    are ignored.

    Raises:
        ValueError: the value is not a string, or not one of :data:`PRECISIONS`.
    """
    if precision is not None and not isinstance(precision, str):
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, not {precision!r}")
    value = (precision or "").strip() or os.environ.get(PRECISION_ENV_VAR, "").strip()
    value = value.lower() or DEFAULT_PRECISION
    if value not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, not {value!r}")
    return value


def choose_precision(info: "TTSModelInfo", precision: str,
                     providers: Optional[Sequence[ProviderSpec]] = None) -> str:
    """Which files of ``info`` load under ``precision``: ``int8`` or ``full``.

    ``int8`` and ``full`` raise :class:`PrecisionUnavailable` when the entry has
    no such files. ``auto`` picks int8 only for an int8 variant marked
    ``"auto": true`` while no GPU provider is in the resolved providers; an
    entry that has only int8 files loads them. In every other case ``auto``
    picks full.
    """
    int8_only = info.precision == "int8"
    variant = (info.variants or {}).get("int8")
    if precision == "int8":
        if int8_only or variant:
            return "int8"
        raise PrecisionUnavailable(info.voice_id, "int8")
    if precision == "full":
        if int8_only:
            raise PrecisionUnavailable(info.voice_id, "full")
        return "full"
    if int8_only:
        return "int8"
    if variant and variant.get("auto") is True and not uses_gpu(resolve_providers(providers)):
        return "int8"
    return "full"
