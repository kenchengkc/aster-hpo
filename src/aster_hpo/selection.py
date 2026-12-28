"""Two-stage selection with a fixed replication budget and paired pilot losses."""

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

from .core import FullBudget, Objective, Study, StudyResult
from .space import Scalar
from .workers import WorkerPool


@dataclass(frozen=True)
class PairedResult:
    """Scores, finalist indices and winner refer to the original configuration order."""

    screen: StudyResult
    final: StudyResult
    finalists: tuple[int, ...]
    scores: tuple[float, ...]
    winner: int


def _check_penalty(penalty):
    if type(penalty) not in (int, float) or not math.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be finite and nonnegative")


def paired_scores(losses: Sequence[Sequence[float]], penalty: float = 1.0) -> tuple[float, ...]:
    """Worst estimated excess loss against any peer, including self.

    Each row holds one candidate's losses on the same ordered scenarios. Add
    penalty times the standard error of each paired gap. Lower is better.
    This heuristic provides no coverage guarantee. Zero penalty ranks by mean.
    """
    _check_penalty(penalty)
    if not len(losses) or (n := len(losses[0])) < 2 or any(len(row) != n for row in losses):
        raise ValueError("Provide aligned rows of at least two replications")
    if not all(math.isfinite(x) for row in losses for x in row):
        raise ValueError("Pilot losses must be finite")
    root_n = math.sqrt(n)
    scores = [0.0] * len(losses)
    for i, j in combinations(range(len(losses)), 2):
        differences = [x - y for x, y in zip(losses[i], losses[j], strict=True)]
        if not all(map(math.isfinite, differences)):
            raise ValueError("Paired differences must be finite")
        # Subtract before averaging to cancel large common offsets.
        gap = statistics.mean(differences)
        margin = 0.0
        if penalty:
            try:
                se = statistics.stdev(differences) / root_n
            except OverflowError:
                # The standard deviation can overflow even when the SE is finite.
                se = statistics.stdev(d / root_n for d in differences)
            margin = penalty * se
        if not math.isfinite(abs(gap) + margin):
            raise ValueError("Paired scores must be finite")
        scores[i] = max(scores[i], gap + margin)
        scores[j] = max(scores[j], -gap + margin)
    return tuple(scores)


def _shortlist(losses, finalists, penalty):
    scores = paired_scores(losses, penalty)
    order = sorted(range(len(losses)), key=lambda i: (scores[i], statistics.mean(losses[i]), i))
    return tuple(order[:finalists]), scores


def _run(study, objective, worker_pool):
    result = study.optimize(objective, worker_pool=worker_pool)
    for trial in result.trials:
        if trial.status != "complete":
            error = trial.observations[-1].error if trial.observations else trial.status
            raise RuntimeError(f"{study._phase} trial {trial.id} failed: {error}")
    return result


def paired_search(
    objective: Objective,
    configs: Sequence[Mapping[str, Scalar]],
    *,
    budget: int,
    pilot: int,
    finalists: int,
    seed: int = 0,
    workers: int = 1,
    penalty: float = 1.0,
    worker_pool: WorkerPool | None = None,
) -> PairedResult:
    """Screen on shared scenarios and select by fresh finalist means alone.

    Spend pilot runs on each configuration and split all remaining calls
    equally among finalists. Ties in the final round favor the earlier
    shortlisted configuration. Audit the winner separately.
    """
    if not callable(objective):
        raise TypeError("objective must be callable")
    _check_penalty(penalty)
    if type(pilot) is not int or pilot < 2:
        raise ValueError("pilot must be an integer >= 2")
    study = Study(configs, scheduler=FullBudget(pilot), seed=seed, workers=workers, max_retries=0)
    pool = study.configs
    if type(finalists) is not int or not 2 <= finalists <= len(pool):
        raise ValueError("finalists must be an integer between 2 and the pool size")
    if len({frozenset(c.items()) for c in pool}) != len(pool):
        raise ValueError("Duplicate configurations are not allowed")
    if (
        type(budget) is not int
        or budget <= pilot * len(pool)
        or (budget - pilot * len(pool)) % finalists
    ):
        raise ValueError("budget must leave a positive whole number of runs per finalist")
    runs = (budget - pilot * len(pool)) // finalists
    screen = _run(study, objective, worker_pool)
    indices, scores = _shortlist([t.losses for t in screen.trials], finalists, penalty)
    selected = Study(
        [pool[i] for i in indices],
        scheduler=FullBudget(runs),
        seed=seed,
        workers=workers,
        max_retries=0,
    )
    selected._phase = "finalist"
    final = _run(selected, objective, worker_pool)
    return PairedResult(screen, final, indices, scores, indices[final.best_trial.id])
