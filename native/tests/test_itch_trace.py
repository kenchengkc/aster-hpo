"""Synthetic intervals exercise overlap at both ends of the latency window."""

import numpy as np
import pytest

from benchmarks.itch_trace import _thread_summary


def test_tail_overlap_counts_messages_once_and_excludes_idle_switches():
    thread = {
        "cpu": {},
        "trace_status": "ok",
        "elapsed_ns": 200,
        "switches": np.array([[1, 5, 0], [10, 20, 1], [30, 50, 1]]),
    }
    summary = _thread_summary(thread, np.array([0, 11, 20, 48, 50]), np.array([10, 60, 30, 59, 75]))
    assert summary["tail_overlapping_preemption"] == 2
    assert summary["off_cpu_ns"] == 34
    assert summary["preempted_ns"] == 30
    assert summary["preemptions"] == 2
    thread["switches"][2, 0] = 19
    with pytest.raises(ValueError, match="Invalid scheduler"):
        _thread_summary(thread, np.array([0]), np.array([10]))


def test_failed_trace_is_distinct_from_no_switches():
    thread = {"cpu": {}, "trace_status": "overflow", "elapsed_ns": 1, "switches": np.empty((0, 3))}
    assert "switches" not in _thread_summary(thread, np.array([0]), np.array([1]))
    thread["trace_status"] = "ok"
    result = _thread_summary(thread, np.array([0]), np.array([1]))
    assert result["switches"] == result["tail_overlapping_preemption"] == 0
