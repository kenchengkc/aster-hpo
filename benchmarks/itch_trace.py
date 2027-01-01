"""Summarize Linux per-thread switch intervals on the replay's monotonic timeline."""

import numpy as np


def _thread_summary(thread, due, completed):
    status = thread["trace_status"]
    result = {"cpu": thread["cpu"], "trace_status": status, "elapsed_ns": thread["elapsed_ns"]}
    if status != "ok":
        return result
    out, back, preempted = thread["switches"].T
    if (
        np.any(out < 0)
        or np.any(back <= out)
        or np.any(back > thread["elapsed_ns"])
        or np.any(out[1:] < back[:-1])
    ):
        raise ValueError("Invalid scheduler trace intervals")
    result.update(
        switches=len(out),
        off_cpu_ns=int((back - out).sum()),
        preemptions=int(preempted.sum()),
        preempted_ns=int((back - out) @ preempted),
    )
    # A blocked receiver may just be waiting for its next packet. Only count
    # involuntary switches that intersect a slow message's [due, completion).
    mask = preempted.astype(bool)
    began = np.searchsorted(out[mask], completed, side="left")
    ended = np.searchsorted(back[mask], due, side="right")
    result["tail_overlapping_preemption"] = int(np.count_nonzero(began > ended))
    return result


def trace_summary(run, path, p99_ns):
    rx = run["rx_delay_ns"].ravel()
    latency = run["latency_ns"].ravel()
    due = run["message_due_ns"].ravel()
    if len(rx) != run["packets"] or np.any(rx < 0) or len(due) != len(latency):
        raise ValueError("Incomplete packet or message timing")
    tail = latency >= p99_ns
    summary = {
        "rx_packets": len(rx),
        "rx_p50_ns": float(np.median(rx)),
        "rx_p99_ns": float(np.percentile(rx, 99)),
        "rx_p99_9_ns": float(np.percentile(rx, 99.9)),
        "tail_messages": int(tail.sum()),
    }
    for role in ("sender", "receiver"):
        summary[role] = _thread_summary(run[role], due[tail], (due + latency)[tail])
    np.savez(
        path,
        rx_delay_ns=rx,
        message_due_ns=due,
        latency_ns=latency,
        sender=run["sender"]["switches"],
        receiver=run["receiver"]["switches"],
    )
    return summary
