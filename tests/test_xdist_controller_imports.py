import os
import subprocess
import sys
from pathlib import Path

import pytest

# A plugin for the controller process of "pytest -n 2". xdist reads the warnings of each
# worker in its own thread there, and imports the module of the warning class.
PROBE = """
import os, sys, threading
import pytest
from xdist.workermanage import unserialize_warning_message

first, second, package = os.environ["CONTROLLER_PROBE"].split()
errors = []

def receive(warning):
    module, name = warning.rsplit(".", 1)
    # the second warning arrives while the first thread is inside the import of the package
    while warning == second and package not in sys.modules:
        pass
    try:
        unserialize_warning_message(dict(
            message_module=module, message_class_name=name, message_args=("x",),
            message_str="x", category_module=module, category_class_name=name,
            filename="f", lineno=1, file=None, line=None, source=None))
    except BaseException as error:
        errors.append(repr(error))

@pytest.hookimpl(tryfirst=True)  # before xdist starts the workers
def pytest_sessionstart(session):
    threads = [threading.Thread(target=receive, args=(warning,)) for warning in (first, second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    pytest.exit("; ".join(errors) or "both warnings read", returncode=len(errors))
"""


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="phoonnx#1579")
@pytest.mark.parametrize("first, second, package", [
    ("lightning_fabric.utilities.warnings.PossibleUserWarning",
     "torch.jit.TracerWarning", "torch"),
    ("lightning_fabric.utilities.warnings.PossibleUserWarning",
     "lightning_fabric.utilities.rank_zero.LightningDeprecationWarning", "lightning_fabric"),
], ids=["lightning-torch", "lightning-lightning"])
def test_the_xdist_controller_reads_two_warnings_at_the_same_time(
        tmp_path, first, second, package):
    (tmp_path / "controller_probe.py").write_text(PROBE)
    env = {**os.environ, "CONTROLLER_PROBE": f"{first} {second} {package}"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-n", "2", "-p", "controller_probe", __file__],
        cwd=Path(__file__).parent.parent, env=env, capture_output=True, text=True, timeout=300)
    output = result.stdout + result.stderr
    assert result.returncode == 0 and "both warnings read" in output, output[-1000:]
