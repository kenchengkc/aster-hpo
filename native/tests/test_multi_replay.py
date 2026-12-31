"""Public instrument replay API, including overlapping IDs and one-sided books."""

import numpy as np
import pytest
from aster_hpo_native import allowed_cpus, replay_instruments

from benchmarks.order_book import CANCEL, LIMIT, MARKET, MODIFY, reference_book
from benchmarks.replay import reference_replay

TAPE = np.array(
    [
        [2, 5, LIMIT, 1, 1, 97, 8],
        [0, 1, LIMIT, 1, 1, 98, 8],
        [1, 2, LIMIT, 1, -1, 99, 3],
        [0, 1, LIMIT, 2, -1, 100, 6],
        [1, 2, MARKET, 2, 1, 0, 4],
        [2, 7, CANCEL, 1, 0, 0, 0],
        [0, 1, MODIFY, 1, 0, 100, 7],
    ],
    dtype=np.int64,
)


@pytest.mark.parametrize("workers", [0, 1, 2, 3])
def test_mapped_instruments_match_independent_books(tmp_path, workers):
    path = tmp_path / "events.npy"
    np.save(path, TAPE)
    tape = np.load(path, mmap_mode="r")
    result = replay_instruments(
        tape,
        instruments=3,
        workers=workers,
        queue_capacity=1,
        price_index="dense",
        price_range=(97, 100),
        pool_capacity=2,
    )
    assert len(result) == 3
    for i, actual in enumerate(result):
        events = np.ascontiguousarray(TAPE[TAPE[:, 0] == i, 1:])
        ref = reference_book(events)
        assert actual["events"] == len(events)
        assert actual["fill_count"] == len(ref["fills"])
        for key, values in ref.items():
            np.testing.assert_array_equal(actual[key], values, strict=True)
        policy = reference_replay(ref["quotes"]) if len(ref["quotes"]) else None
        assert actual["policy"] == policy
    np.testing.assert_array_equal(tape, TAPE)


@pytest.mark.parametrize(
    "options",
    [
        dict(instruments=2),
        dict(workers=4),
        dict(workers=True),
        dict(queue_capacity=0),
        dict(workers=2, cpus=(1, 2)),
        dict(workers=1, cpus=(1, 1)),
        dict(cpus=(-1,)),
        dict(cpus=(False,)),
    ],
)
def test_invalid_options(options):
    with pytest.raises((TypeError, ValueError)):
        replay_instruments(TAPE, **({"instruments": 3} | options))


def test_worker_exception_and_new_call():
    bad = TAPE.copy()
    bad[-1, 3] = 9
    with pytest.raises(ValueError, match="Unknown order ID"):
        replay_instruments(bad, instruments=3, workers=2, queue_capacity=1)
    assert replay_instruments(TAPE, instruments=3, workers=2)[0]["fill_count"] == 1


def test_pin_or_report_unsupported():
    cpus = allowed_cpus()
    if len(cpus) >= 2:
        replay_instruments(TAPE, instruments=3, workers=1, cpus=cpus[:2])
        assert allowed_cpus() == cpus
    elif not cpus:
        with pytest.raises(RuntimeError, match="Linux"):
            replay_instruments(TAPE, instruments=3, workers=1, cpus=[0, 1])
