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
import json
import os
import resource
import sys
import threading
import time

import pytest
import requests
import urllib3

# Exception classes that indicate a transient, retryable network failure
# (as opposed to a real bug in the code under test).
_TRANSIENT_EXCEPTIONS = (
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    urllib3.exceptions.IncompleteRead,
    urllib3.exceptions.ProtocolError,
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
    ``phoonnx.voice.LOG``. Left running, it logs into whatever mock a later test installs.
    """
    yield
    for thread in threading.enumerate():
        if thread.name.startswith("phoonnx-provenance-"):
            thread.join(timeout=60)



def release_memory():
    gc.collect()
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.fixture(autouse=True, scope="module")
def _release_memory_after_module():
    """Return a module's freed torch and onnxruntime memory before the next module starts.

    CI runners have about 16 GB and the suite otherwise holds every module's peak.
    """
    yield
    _memprobe_sample()  # TEMP MEMPROBE
    release_memory()


@pytest.fixture
def release_memory_each_test():
    """For a file whose tests each build a model: torch memory is outside the Python
    allocation counters, so the cyclic collector does not run between tests."""
    yield
    gc.collect()


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: a test that can take over 60 s on one CPU thread; CI runs it")


# TEMP MEMPROBE: per-worker peak RSS and minimum MemAvailable, printed at session end.
_MEMPROBE_DIR = os.environ.get("PHOONNX_MEMPROBE_DIR")
_memprobe_min_available = [None]


def _memprobe_sample():  # TEMP MEMPROBE
    if not _MEMPROBE_DIR:
        return
    with open("/proc/meminfo") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                mb = int(line.split()[1]) // 1024
                low = _memprobe_min_available[0]
                _memprobe_min_available[0] = mb if low is None else min(low, mb)


def pytest_sessionfinish(session, exitstatus):  # TEMP MEMPROBE
    if not _MEMPROBE_DIR:
        return
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    record = {
        "worker": worker,
        "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        "min_mem_available_mb": _memprobe_min_available[0],
    }
    os.makedirs(_MEMPROBE_DIR, exist_ok=True)
    with open(os.path.join(_MEMPROBE_DIR, worker + ".json"), "w") as out:
        json.dump(record, out)


def pytest_terminal_summary(terminalreporter):  # TEMP MEMPROBE
    if not _MEMPROBE_DIR or not os.path.isdir(_MEMPROBE_DIR):
        return
    records = [json.load(open(os.path.join(_MEMPROBE_DIR, name)))
               for name in sorted(os.listdir(_MEMPROBE_DIR))]
    for record in records:
        terminalreporter.write_line("MEMPROBE worker=%(worker)s maxrss_mb=%(maxrss_mb)s "
                                    "min_mem_available_mb=%(min_mem_available_mb)s" % record)
    workers = [r for r in records if r["worker"] != "main"]
    lows = [r["min_mem_available_mb"] for r in records if r["min_mem_available_mb"] is not None]
    terminalreporter.write_line("MEMPROBE sum_worker_maxrss_mb=%d min_mem_available_mb=%s"
                                % (sum(r["maxrss_mb"] for r in workers), min(lows) if lows else None))
