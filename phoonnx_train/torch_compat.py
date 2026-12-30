"""torch version compatibility helpers for phoonnx_train."""
import inspect
import pathlib
from contextlib import contextmanager
from typing import Any, Dict

import numpy as np
import torch


@contextmanager
def trusting_torch_load():
    """In this context a ``torch.load`` that does not set ``weights_only`` loads
    pickled objects, as the Lightning checkpoint of a resumed run needs. torch
    2.6 and later refuse them by default. A file that can come from another
    person, such as a dataset tensor, must ask for ``weights_only=True``,
    which this context keeps."""
    orig = torch.load

    def _load(*a: Any, **k: Any):
        # Lightning passes None for "not set"
        if k.get("weights_only") is None:
            k["weights_only"] = False
        return orig(*a, **k)

    torch.load = _load
    try:
        yield
    finally:
        torch.load = orig


def allowing_saved_paths():
    """A context in which ``torch.load(weights_only=True)`` also reads a
    ``PosixPath``, which the ``piper_train`` package of rhasspy/piper saved in
    its hyperparameters. torch still refuses any other class. Python 3.13
    pickles the class under the name ``pathlib._local.PosixPath``."""
    path = pathlib.PosixPath
    return torch.serialization.safe_globals(
        [(path, "pathlib.PosixPath"), (path, "pathlib._local.PosixPath")])


def allowing_numpy_arrays():
    """A context in which ``torch.load(weights_only=True)`` also reads the
    numpy arrays of an x-vits prosody or emphasis file. torch still refuses any
    other class."""
    # the function that numpy pickles an array with
    rebuild = np.empty(0).__reduce__()[0]
    return torch.serialization.safe_globals([
        # NumPy 1 and NumPy 2 pickle it under different module names
        (rebuild, "numpy.core.multiarray._reconstruct"),
        (rebuild, "numpy._core.multiarray._reconstruct"),
        np.ndarray,  # the class of each array
        np.dtype,  # the element type of each array
        type(np.dtype(np.int16)),  # dur
        type(np.dtype(np.float16)),  # f0
        type(np.dtype(np.float32)),  # lf0, vfrac, energy, tilt, emphasis
    ])


def read_checkpoint(path: Any) -> Dict[str, Any]:
    """The checkpoint of a local file, on the CPU. Its tensors stay on disk
    until they are read, when the file allows it."""
    with trusting_torch_load():
        try:
            return torch.load(path, map_location="cpu", mmap=True)
        except RuntimeError:  # mmap needs the zip format, the torch.save default since 1.6
            return torch.load(path, map_location="cpu")


def compiler_disable(fn):
    """Exclude *fn* from torch.compile graph capture.

    Applied ONLY when torch.compile is actually enabled for a run — see
    ``disable_compile_on_transforms``. It must never be applied at import
    time: the wrapper carries dynamo eval-frame hooks that torch.jit.trace
    (used by ONNX export) rejects with "Detected that you are using FX to
    torch.jit.trace a dynamo-optimized function". Export paths must always
    see the raw functions."""
    return torch.compiler.disable(fn)


def disable_compile_on_transforms() -> None:
    """Wrap the VITS spline transforms with ``compiler_disable`` in place, so
    that a torch.compile'd graph excludes their data-dependent control flow.

    Call this ONLY when a training run has torch.compile enabled and it
    succeeded — never at import time, or ONNX export's torch.jit.trace of the
    flow module would hit the wrapped functions and raise."""
    from phoonnx_train.vits import models, modules, transforms

    for name in (
        "piecewise_rational_quadratic_transform",
        "unconstrained_rational_quadratic_spline",
        "rational_quadratic_spline",
    ):
        setattr(transforms, name, compiler_disable(getattr(transforms, name)))

    # modules.py binds ``piecewise_rational_quadratic_transform`` by value at
    # import (``from .transforms import ...``); re-bind its copy too so the
    # call site actually used by the flow forward is disabled under compile.
    modules.piecewise_rational_quadratic_transform = compiler_disable(
        modules.piecewise_rational_quadratic_transform
    )
    # data-dependent knots
    models.interp_prosody_frames = compiler_disable(models.interp_prosody_frames)


def onnx_export_kwargs() -> Dict[str, Any]:
    """torch>=2.5 defaults torch.onnx.export to the dynamo exporter, which
    cannot trace VITS's data-dependent control flow (and needs the optional
    onnxscript package); force the TorchScript exporter (dynamo=False)
    whenever the running torch accepts the kwarg. torch 2.1-2.4's
    onnx.export does not accept `dynamo` at all, so it must be omitted
    there entirely — probing the signature asks torch itself instead of
    hardcoding a version boundary."""
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        return {"dynamo": False}
    return {}
