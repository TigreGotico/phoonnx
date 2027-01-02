"""Without a thread count, a voice never runs on more threads than the CPUs it may use."""
import onnx
import pytest
from onnx import TensorProto, helper

from phoonnx import providers
from phoonnx.engines.libratts import _spinless_options
from phoonnx.providers import THREADS_ENV_VAR, make_session, usable_cpus

CPU = ["CPUExecutionProvider"]


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """Returns a function that sets the CPUs, the cores and the cgroup files of the machine."""
    monkeypatch.delenv(THREADS_ENV_VAR, raising=False)
    monkeypatch.setenv("PHOONNX_SHARE_ONNX_SESSIONS", "0")

    def set_up(cpus=16, cores=8, files=None, member="0::/", root="/", folder="", kind="cgroup2 cgroup rw"):
        for name, text in (files or {}).items():
            path = tmp_path / "cgroup" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (tmp_path / "member").write_text(f"1:name=systemd:/other\n{member}\n")
        (tmp_path / "mounts").write_text(
            f"20 1 0:5 / /proc rw - proc proc rw\n"
            f"31 24 0:27 {root} {tmp_path / 'cgroup' / folder} ro,nosuid shared:9 - {kind}\n")
        monkeypatch.setattr(providers, "_PROC_CGROUP", str(tmp_path / "member"))
        monkeypatch.setattr(providers, "_PROC_MOUNTS", str(tmp_path / "mounts"))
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
])
def test_usable_cpus(machine, cpus, files, expected):
    machine(cpus=cpus, files=files)
    assert usable_cpus() == expected


@pytest.mark.parametrize("quotas, expected", [
    ({"system.slice/tts.service": 2}, 2),
    ({"system.slice/tts.service": 4, "system.slice": 3}, 3),  # the tightest one counts
    ({"other.slice": 1}, 16),  # the limit of another group
])
def test_a_limit_below_the_mount_and_the_limits_above_it(machine, quotas, expected):
    machine(files={f"{name}/cpu.max": f"{cpus}00000 100000\n" for name, cpus in quotas.items()},
            member="0::/system.slice/tts.service")
    assert usable_cpus() == expected


@pytest.mark.parametrize("quota, expected", [("300000", 3), ("-1", 16)])
@pytest.mark.parametrize("folder", ["cpu", "cpu,cpuacct"])
@pytest.mark.parametrize("member, root, inside", [
    ("/docker/abc", "/docker/abc", ""),  # the group of the container is the root of the mount
    ("/user/tts", "/", "/user/tts"),
])
def test_cgroup_v1(machine, quota, expected, folder, member, root, inside):
    machine(files={f"{folder}{inside}/cpu.cfs_quota_us": quota, f"{folder}{inside}/cpu.cfs_period_us": "100000\n"},
            member=f"4:cpu,cpuacct:{member}", root=root, folder=folder, kind="cgroup cgroup rw,cpu,cpuacct")
    assert usable_cpus() == expected


@pytest.mark.parametrize("name, member, kind", [
    ("cpu.max", "0::/docker/abc/tts", "cgroup2 cgroup rw"),
    ("cpu.cfs_quota_us", "4:cpu,cpuacct:/docker/abc/tts", "cgroup cgroup rw,cpu,cpuacct"),
])
def test_a_group_below_the_root_of_the_mount(machine, name, member, kind):
    """The mount shows /docker/abc as its top folder, so the group is in the folder tts of the mount."""
    machine(files={f"tts/{name}": "200000 100000\n"}, member=member, root="/docker/abc", kind=kind)
    assert usable_cpus() == 2


@pytest.mark.parametrize("controller", ["memory", "cpuset"])
def test_cgroup_v1_reads_the_mount_of_the_cpu_controller_only(machine, controller):
    machine(files={"cpu.cfs_quota_us": "200000", "cpu.cfs_period_us": "100000"},
            member="4:cpu,cpuacct:/", kind=f"cgroup cgroup rw,{controller}")
    assert usable_cpus() == 16


def test_no_cgroup_files(machine, monkeypatch, tmp_path):
    machine()
    for name in ("_PROC_CGROUP", "_PROC_MOUNTS"):
        monkeypatch.setattr(providers, name, str(tmp_path / "missing"))
    assert usable_cpus() == 16


def test_engines_that_build_their_own_options_follow_the_limit(machine):
    machine(files={"cpu.max": "200000 100000\n"})
    assert [_spinless_options(n).intra_op_num_threads for n in (None, 0, 5)] == [2, 0, 5]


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
