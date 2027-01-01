"""Check two Linux replay CPUs or temporarily reserve them on a dedicated host."""

import os
import signal
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path

CPU = Path("/sys/devices/system/cpu")
CGROUP = Path("/sys/fs/cgroup")
SELF = Path("/proc/self")


def _cpus(path):
    result = set()
    for span in path.read_text().strip().split(","):
        if span:
            start, _, end = span.partition("-")
            result.update(range(int(start), int(end or start) + 1))
    return result


def _current_group():
    for line in (SELF / "cgroup").read_text().splitlines():
        if line.startswith("0::/"):
            relative = Path(line[4:])
            if relative.is_absolute() or ".." in relative.parts:
                break
            return CGROUP / relative
    raise RuntimeError("Expected a visible cgroup v2 hierarchy")


def _required_cpus(cpus, mode):
    online = _cpus(CPU / "online")
    allowed = online & os.sched_getaffinity(0)
    if not cpus <= allowed:
        raise ValueError("Choose CPUs that are online and allowed by the current affinity mask")
    if mode == "pinned":
        return cpus
    required = set()
    for cpu in cpus:
        siblings = _cpus(CPU / f"cpu{cpu}/topology/thread_siblings_list") & online
        if cpu not in siblings or siblings & required:
            raise ValueError("Choose two distinct physical cores")
        if mode == "isolated" and siblings != {cpu}:
            raise ValueError(f"CPU {cpu} has an online SMT sibling. Use a whole-core partition")
        if not siblings <= allowed:
            raise ValueError("All SMT siblings must be available to the partition")
        required.update(siblings)
    return required


def _source(cpus, mode, partition):
    if mode == "pinned":
        return "affinity"
    if mode == "isolated" and (CPU / "isolated").exists() and cpus <= _cpus(CPU / "isolated"):
        return "isolcpus"
    group = _current_group()
    if partition is not None and group != partition:
        raise RuntimeError("Replay process left its temporary CPU partition")
    flag = group / "cpuset.cpus.partition"
    if not flag.exists() or flag.read_text().strip() != "isolated":
        raise RuntimeError("Required CPUs must be boot-isolated or in a valid isolated partition")
    effective = _cpus(group / "cpuset.cpus.effective")
    if not cpus <= effective or (partition is not None and cpus != effective):
        raise RuntimeError("The isolated partition does not cover the requested CPUs")
    return "cpuset.cpus.partition"


@contextmanager
def _unwind_on_disconnect():
    def stop(number, _frame):
        raise SystemExit(128 + number)

    previous = {}
    try:
        for sig in (signal.SIGHUP, signal.SIGTERM):
            if signal.getsignal(sig) != signal.SIG_IGN:
                previous[sig] = signal.signal(sig, stop)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def _temporary_partition(cpus):
    # cgroup.procs moves all threads. Avoid changing unrelated worker affinities.
    if len(list((SELF / "task").iterdir())) != 1:
        raise RuntimeError("Start a single-threaded process with OPENBLAS_NUM_THREADS=1")
    original = _current_group()
    affinity = os.sched_getaffinity(0)
    if "cpuset" not in (CGROUP / "cgroup.subtree_control").read_text().split():
        raise RuntimeError("The cgroup v2 root must already have the cpuset controller enabled")
    if not cpus < _cpus(CGROUP / "cpuset.cpus.effective"):
        raise ValueError("Leave at least one CPU outside the partition for housekeeping")
    if not os.access(original / "cgroup.procs", os.W_OK):
        raise PermissionError("Need write access to return to the original cgroup")
    group = CGROUP / f"aster-replay-{os.getpid()}"
    group.mkdir()
    try:
        (group / "cpuset.cpus").write_text(",".join(map(str, sorted(cpus))))
        (group / "cpuset.cpus.partition").write_text("isolated")
        (group / "cgroup.procs").write_text("0")
        yield group
    finally:
        if _current_group() == group:
            (original / "cgroup.procs").write_text("0")
        group.rmdir()
        # Reapply the original mask after the CPUs return to the parent partition.
        os.sched_setaffinity(0, affinity)
        if _current_group() != original or os.sched_getaffinity(0) != affinity:
            raise RuntimeError("Could not restore original cgroup and CPU affinity")


@contextmanager
def isolate_cpus(sender_cpu: int, receiver_cpu: int, *, mode: str):
    """Verify scheduling isolation at both boundaries. Native threads pin themselves."""
    if sys.platform != "linux":
        raise RuntimeError("CPU isolation requires Linux")
    if mode not in ("isolated", "partition", "pinned"):
        raise ValueError("Expected isolated, partition or pinned mode")
    cpus = {sender_cpu, receiver_cpu}
    if len(cpus) != 2 or any(type(cpu) is not int or cpu < 0 for cpu in cpus):
        raise ValueError("Sender and receiver need distinct nonnegative CPU IDs")
    required = _required_cpus(cpus, mode)
    scope = _temporary_partition(required) if mode == "partition" else nullcontext()
    signals = _unwind_on_disconnect() if mode == "partition" else nullcontext()
    with signals, scope as partition:
        source = _source(required, mode, partition)
        yield {
            "mode": mode,
            "sender_cpu": sender_cpu,
            "receiver_cpu": receiver_cpu,
            "logical_cpus": sorted(required),
            "source": source,
            "isolated": mode != "pinned",
        }
        if _required_cpus(cpus, mode) != required or _source(required, mode, partition) != source:
            raise RuntimeError("CPU isolation changed during replay")
