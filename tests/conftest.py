"""Shared test helpers.

``retry_download`` wraps test-time network calls (model/tokenizer downloads
from HF Hub or phoonnx's own voice manager) with a small retry-with-backoff
loop. CI boxes occasionally see the download connection drop mid-transfer
(``requests.exceptions.ChunkedEncodingError`` / ``IncompleteRead``) on
multi-hundred-MB model files; these are transient network conditions, not
test bugs, so we retry a bounded number of times before letting the error
propagate.
"""
import ctypes
import gc
import os
import sys
import tempfile
import threading
import time

import httpx2
import pytest
import requests
import urllib3

# numba's on-disk cache is not safe for processes that fill it at the same time: librosa.pyin then
# ends with SIGSEGV. Set before anything imports numba; each xdist worker takes its own folder.
_NUMBA_CACHE = tempfile.TemporaryDirectory(prefix="numba-")
os.environ["NUMBA_CACHE_DIR"] = _NUMBA_CACHE.name
# phoonnx_train.xvits.extract sets this when it is imported. A test process that imports numba before
# that compiles for another CPU than its pool workers, and the workers then fill one cache together.
os.environ.setdefault("NUMBA_CPU_NAME", "generic")

# Exception classes that indicate a transient, retryable network failure
# (as opposed to a real bug in the code under test).
_TRANSIENT_EXCEPTIONS = (
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    urllib3.exceptions.IncompleteRead,
    urllib3.exceptions.ProtocolError,
    httpx2.TransportError,  # huggingface_hub
    ConnectionError,
)


def retry_download(func, *args, attempts=3, base_delay=1.0, **kwargs):
    """Call ``func(*args, **kwargs)``, retrying on transient network errors.

    Retries up to ``attempts`` times total, with exponential backoff
    (``base_delay * 2**n`` seconds between attempts). Re-raises the last
    exception if every attempt fails. Non-transient exceptions propagate
    immediately without retry.
    """
    last_exc = None
    for attempt in range(attempts):
        try:
            return func(*args, **kwargs)
        except _TRANSIENT_EXCEPTIONS as exc:
            last_exc = exc
            if attempt == attempts - 1:
                raise
            time.sleep(base_delay * (2 ** attempt))
    raise last_exc  # pragma: no cover - unreachable, satisfies linters


def count_walks(fields) -> int:
    """Top-level external-data walks seen by a mock of ``_onnx_external._fields``:
    a walk starts at offset 0 of the file."""
    return sum(1 for call in fields.call_args_list if call.args[1] == 0)


@pytest.fixture(autouse=True)
def _join_provenance_threads():
    """Wait for the provenance checks that a test's voices started, before the next test runs.

    A voice load checks its recorded phonemizer in a daemon thread that logs through
    ``phoonnx.provenance.LOG``. Left running, it logs into whatever mock a later test installs.
    """
    yield
    for thread in threading.enumerate():
        if thread.name.startswith("phoonnx-provenance-"):
            thread.join(timeout=60)



def _resident_mib() -> int:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") >> 20


# the resident memory of this process after its last release
_resident_floor = 0


def release_memory():
    """Collect the unreachable models and return the freed memory to the system.

    glibc keeps freed memory in the process, so the collection alone leaves the process as large as before.
    """
    global _resident_floor
    gc.collect()
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        _resident_floor = _resident_mib()


@pytest.fixture(autouse=True, scope="module")
def _release_memory_after_module():
    """Return a module's freed torch and onnxruntime memory before the next module starts.

    CI runners have about 16 GB and the suite otherwise holds every module's peak.
    """
    yield
    release_memory()


@pytest.fixture(autouse=True)
def _release_memory_after_a_large_test():
    """A test that leaves the process 400 MiB larger is followed by a release.

    Torch memory is outside the Python allocation counters, so the cyclic collector does not run
    between the tests of a file whose tests each build a model, and the file holds each test's peak.
    """
    yield
    if sys.platform == "linux" and _resident_mib() > _resident_floor + 400:
        release_memory()


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: a test that can take over 60 s on one CPU thread; CI runs it")
    if config.getoption("dist", "no") != "no":
        # The controller process of xdist has one thread for each worker, which imports the
        # module of each warning class that the worker sends. Two threads that import torch or
        # Lightning at the same time stop the run, so both load before the workers start.
        import pytorch_lightning  # noqa: F401
