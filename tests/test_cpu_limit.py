"""Without a thread count, a voice never runs on more threads than the CPUs it may use."""
import onnx
import pytest
from onnx import TensorProto, helper

from phoonnx import providers
from phoonnx.providers import THREADS_ENV_VAR, make_session, usable_cpus

CPU = ["CPUExecutionProvider"]


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """Returns a function that sets the CPUs, the cores and the cgroup files of the machine."""
    monkeypatch.delenv(THREADS_ENV_VAR, raising=False)
    monkeypatch.setenv("PHOONNX_SHARE_ONNX_SESSIONS", "0")

    def set_up(cpus=16, cores=8, files=None):
        for name, text in (files or {}).items():
            path = tmp_path / "cgroup" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        monkeypatch.setattr(providers, "_CGROUP", str(tmp_path / "cgroup"))
        monkeypatch.setattr(providers.os, "sched_getaffinity", lambda pid: set(range(cpus)), raising=False)
        # Two sockets with half of the cores each, and two CPUs a core.
        info = "".join(f"processor\t: {n}\nphysical id\t: {n % 2}\ncore id\t\t: {n % cores // 2}\n\n"
                       for n in range(cores * 2))
        (tmp_path / "cpuinfo").write_text(info)
        monkeypatch.setattr(providers, "_CPUINFO", str(tmp_path / "cpuinfo"))

    return set_up


def threads_of_a_session(tmp_path, **kwargs):
    """``intra_op_num_threads`` of a new session, as ONNX Runtime holds it."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "tiny", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(tmp_path / "tiny.onnx"))
    return make_session(str(tmp_path / "tiny.onnx"), CPU, **kwargs).get_session_options().intra_op_num_threads


@pytest.mark.parametrize("cpus, files, expected", [
    (16, {}, 16),
    (3, {}, 3),
    (16, {"cpu.max": "200000 100000\n"}, 2),
    (16, {"cpu.max": "250000 100000\n"}, 2),
    (16, {"cpu.max": "50000 100000\n"}, 1),
    (16, {"cpu.max": "max 100000\n"}, 16),
    (1, {"cpu.max": "400000 100000\n"}, 1),
    (16, {"cpu.max": "nonsense\n"}, 16),
    (16, {"cpu/cpu.cfs_quota_us": "300000\n", "cpu/cpu.cfs_period_us": "100000\n"}, 3),
    (16, {"cpu/cpu.cfs_quota_us": "-1\n", "cpu/cpu.cfs_period_us": "100000\n"}, 16),
])
def test_usable_cpus(machine, cpus, files, expected):
    machine(cpus=cpus, files=files)
    assert usable_cpus() == expected


def test_a_container_limit_sets_the_threads(machine, tmp_path):
    machine(files={"cpu.max": "200000 100000\n"})
    assert threads_of_a_session(tmp_path) == 2


def test_an_affinity_sets_the_threads(machine, tmp_path):
    machine(cpus=4)
    assert threads_of_a_session(tmp_path) == 4


@pytest.mark.parametrize("files", [{}, {"cpu.max": "800000 100000\n"}, {"cpu.max": "1200000 100000\n"}])
def test_a_process_with_every_core_keeps_the_runtime_default(machine, tmp_path, files):
    machine(files=files)
    assert threads_of_a_session(tmp_path) == 0


def test_a_count_that_was_asked_for_wins_over_the_limit(machine, tmp_path, monkeypatch):
    machine(files={"cpu.max": "200000 100000\n"})
    assert threads_of_a_session(tmp_path, threads=5) == 5
    assert threads_of_a_session(tmp_path, threads=0) == 0
    monkeypatch.setenv(THREADS_ENV_VAR, "3")
    assert threads_of_a_session(tmp_path) == 3


def test_cores_without_cpuinfo(machine, monkeypatch, tmp_path):
    machine()
    monkeypatch.setattr(providers, "_CPUINFO", str(tmp_path / "missing"))
    monkeypatch.setattr(providers.os, "cpu_count", lambda: 12)
    assert providers._physical_cores() == 12
