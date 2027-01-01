"""Exercise Linux CPU checks against temporary sysfs and cgroup files only."""

import os
import signal
from pathlib import Path

import pytest

from benchmarks import linux_isolation as isolation


@pytest.fixture
def host(tmp_path, monkeypatch):
    for name in ("CPU", "CGROUP", "SELF"):
        path = tmp_path / name
        path.mkdir()
        monkeypatch.setattr(isolation, name, path)
    monkeypatch.setattr(isolation.sys, "platform", "linux")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {1, 2, 3}, raising=False)
    (isolation.CPU / "online").write_text("0-3")
    for cpu in (1, 2):
        topology = isolation.CPU / f"cpu{cpu}/topology"
        topology.mkdir(parents=True)
        (topology / "thread_siblings_list").write_text(str(cpu))
    (isolation.SELF / "task/1").mkdir(parents=True)
    (isolation.SELF / "cgroup").write_text("0::/original\n")
    (isolation.CGROUP / "original").mkdir()
    (isolation.CGROUP / "original/cgroup.procs").touch()
    (isolation.CGROUP / "cpuset.cpus.effective").write_text("0-3")
    (isolation.CGROUP / "cgroup.subtree_control").write_text("cpu cpuset")


@pytest.mark.usefixtures("host")
def test_pinning_does_not_claim_isolation():
    for cpu in (0, 1, 4, -1):
        with pytest.raises(ValueError), isolation.isolate_cpus(1, cpu, mode="pinned"):
            pytest.fail("Accepted an unavailable or duplicate CPU")
    with isolation.isolate_cpus(1, 2, mode="pinned") as info:
        assert info["source"] == "affinity"
        assert not info["isolated"]
    with (
        pytest.raises(RuntimeError, match="boot-isolated"),
        isolation.isolate_cpus(1, 2, mode="isolated"),
    ):
        pytest.fail("Affinity alone does not imply isolation")


@pytest.mark.usefixtures("host")
def test_boot_isolation_requires_idle_siblings():
    (isolation.CPU / "isolated").write_text("1-2\n")
    siblings = isolation.CPU / "cpu1/topology/thread_siblings_list"
    siblings.write_text("1,3")
    with pytest.raises(ValueError, match="SMT"), isolation.isolate_cpus(1, 2, mode="isolated"):
        pytest.fail("Accepted a competing sibling")
    (isolation.CPU / "online").write_text("0-2")
    with isolation.isolate_cpus(1, 2, mode="isolated") as info:
        assert info["source"] == "isolcpus"


@pytest.mark.usefixtures("host")
def test_existing_partition_rechecked_on_exit():
    group = isolation.CGROUP / "original"
    flag = group / "cpuset.cpus.partition"
    flag.write_text("isolated")
    (group / "cpuset.cpus.effective").write_text("1,2")
    with (
        pytest.raises(RuntimeError, match="valid isolated"),
        isolation.isolate_cpus(1, 2, mode="isolated") as info,
    ):
        assert info["isolated"]
        flag.write_text("isolated invalid (no cpu)")


@pytest.mark.usefixtures("host")
def test_partition_reserves_online_siblings_and_rejects_shared_cores():
    siblings = isolation.CPU / "cpu1/topology/thread_siblings_list"
    siblings.write_text("1,3")
    assert isolation._required_cpus({1, 2}, "partition") == {1, 2, 3}
    siblings.write_text("1,2")
    with pytest.raises(ValueError, match="physical cores"):
        isolation._required_cpus({1, 2}, "partition")
    siblings.write_text("0,1")
    with pytest.raises(ValueError, match="SMT siblings"):
        isolation._required_cpus({1, 2}, "partition")


@pytest.mark.usefixtures("host")
def test_partition_requires_housekeeping_cpu_and_return_path():
    controls = isolation.CGROUP / "cpuset.cpus.effective"
    controls.write_text("1-2")
    with (
        pytest.raises(ValueError, match="housekeeping"),
        isolation.isolate_cpus(1, 2, mode="partition"),
    ):
        pytest.fail("Accepted all available CPUs")
    controls.write_text("0-3")
    (isolation.CGROUP / "original/cgroup.procs").unlink()
    with (
        pytest.raises(PermissionError, match="return"),
        isolation.isolate_cpus(1, 2, mode="partition"),
    ):
        pytest.fail("Accepted a missing return path")
    assert not list(isolation.CGROUP.glob("aster-replay-*"))


@pytest.mark.usefixtures("host")
@pytest.mark.parametrize("failure", ["setup", "replay", "hotplug", "terminate", None])
def test_partition_restores_group_and_affinity(monkeypatch, failure):
    group = isolation.CGROUP / f"aster-replay-{os.getpid()}"
    current = isolation.SELF / "cgroup"
    write, remove = Path.write_text, Path.rmdir
    restored = []

    def write_control(path, value):
        if path.name == "cgroup.procs":
            if failure == "setup" and path.parent == group:
                raise PermissionError("setup")
            write(current, f"0::/{path.parent.name}")
        if path.name == "cpuset.cpus":
            write(group / "cpuset.cpus.effective", value)
        return write(path, value)

    def remove_group(path):
        assert path == group and isolation._current_group() == isolation.CGROUP / "original"
        for child in path.iterdir():
            child.unlink()
        remove(path)

    monkeypatch.setattr(Path, "write_text", write_control)
    monkeypatch.setattr(Path, "rmdir", remove_group)
    monkeypatch.setattr(os, "sched_setaffinity", lambda _, m: restored.append(m), raising=False)

    def replay():
        with isolation.isolate_cpus(1, 2, mode="partition") as info:
            assert info["source"] == "cpuset.cpus.partition"
            assert isolation._current_group() == group
            if failure == "replay":
                raise RuntimeError("replay")
            if failure == "terminate":
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            if failure == "hotplug":
                (group / "cpuset.cpus.effective").write_text("2")

    if failure == "terminate":
        original = signal.getsignal(signal.SIGTERM)
        with pytest.raises(SystemExit):
            replay()
        assert signal.getsignal(signal.SIGTERM) is original
    elif failure:
        with pytest.raises(
            (PermissionError, RuntimeError),
            match="does not cover" if failure == "hotplug" else failure,
        ):
            replay()
    else:
        replay()
    assert not group.exists()
    assert restored == [{1, 2, 3}]
