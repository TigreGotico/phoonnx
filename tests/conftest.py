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
def _release_memory_after_module(request):
    """Return a module's freed torch and onnxruntime memory before the next module starts.

    CI runners have about 16 GB and the suite otherwise holds every module's peak.
    """
    yield
    release_memory()
    request.config.pluginmanager.get_plugin("terminalreporter").write_line(
        _memprobe_line(request.path.name))  # TEMPORARY probe


@pytest.fixture
def release_memory_each_test():
    """For a file whose tests each build a model: torch memory is outside the Python
    allocation counters, so the cyclic collector does not run between tests."""
    yield
    release_memory()


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: a test that can take over 60 s on one CPU thread; CI runs it")


# TEMPORARY memory probe (removed before merge)
def _memprobe_line(tag):
    import resource
    with open("/proc/self/status") as f:
        rss = next(l.split()[1] for l in f if l.startswith("VmRSS"))
    with open("/proc/meminfo") as f:
        avail = next(l.split()[1] for l in f if l.startswith("MemAvailable"))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return (f"MEMPROBE {tag} rss_mb={int(rss)//1024} peak_mb={peak//1024} "
            f"child_peak_mb={child//1024} avail_mb={int(avail)//1024}")


_last = [0]


def pytest_runtest_teardown(item, nextitem):
    cur = int(_memprobe_line("x").split("rss_mb=")[1].split()[0])
    if cur - _last[0] >= 100:
        tr = item.config.pluginmanager.get_plugin("terminalreporter")
        tr.write_line(f"MEMTEST {item.nodeid} +{cur - _last[0]}")
    _last[0] = cur
