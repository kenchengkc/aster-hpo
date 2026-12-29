"""Paired, fixed-budget comparisons. One observation per optimizer seed."""

import math
from statistics import mean

from .common import validate_seeds


def _nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _ids(values):
    return (
        isinstance(values, list)
        and values
        and all(type(i) is int and i >= 0 for i in values)
        and len(set(values)) == len(values)
    )


def _validate(record, methods, budget):
    outcomes = record.get("methods")
    if not isinstance(outcomes, dict) or outcomes.keys() != methods:
        raise ValueError("Missing or unexpected method")
    optimum = record.get("optimum")
    if record["case"] in ("hedging", "hedging_local"):
        if optimum is not None:
            raise ValueError("Audit MSE has no known optimum")
    elif not _ids(optimum):
        raise ValueError("Synthetic cases require a nonempty set of optimum IDs")

    candidates = set(optimum or ())
    observed = {}
    for run in outcomes.values():
        if not isinstance(run, dict) or type(run.get("calls")) is not int or run["calls"] != budget:
            raise ValueError("Every method must spend the specified budget")
        winner, retained, loss = run.get("winner"), run.get("retained"), run.get("loss")
        if not _ids(retained) or type(winner) is not int or winner not in retained:
            raise ValueError("The winner must be a retained candidate")
        candidates.update(retained)
        if not _nonnegative(loss) or observed.setdefault(winner, loss) != loss:
            raise ValueError("Expected one finite nonnegative loss per winner")
        if optimum and (winner in optimum) != (loss == 0):
            raise ValueError("Zero regret must coincide with selection of an optimum")

    if candidates != set(outcomes["uniform"]["retained"]):
        raise ValueError("Candidate IDs must belong to the uniform pool")


def _paired(differences):
    from .study_plots import mean_interval

    center = mean(differences)
    half = mean_interval(differences)
    return {
        "mean_difference": center,
        "interval95": [center - half, center + half] if half else None,
        "wins": sum(d < 0 for d in differences),
        "ties": differences.count(0),
        "losses": sum(d > 0 for d in differences),
    }


def summarize(records, *, cases, seeds, methods, budget, epsilon, baseline="uniform"):
    """Report loss minus baseline, with descriptive paired 95% t intervals."""
    cases, seeds, methods = tuple(cases), validate_seeds(seeds), tuple(methods)
    for names in (cases, methods):
        if (
            not names
            or not all(isinstance(name, str) and name for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Cases and methods require distinct nonempty names")
    if baseline not in methods:
        raise ValueError("Unknown comparison method")
    if (
        "uniform" not in methods
        or type(budget) is not int
        or budget < 1
        or not _nonnegative(epsilon)
    ):
        raise ValueError("Require uniform, a positive budget and finite nonnegative epsilon")

    missing = {(case, seed) for case in cases for seed in seeds}
    results = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("case"), str):
            raise ValueError("Expected a named case")
        key = record["case"], record.get("seed")
        if type(key[1]) is not int or key not in missing:
            raise ValueError(f"Duplicate or unexpected case and seed: {key}")
        missing.remove(key)
        _validate(record, set(methods), budget)
        results[key] = record
    if missing:
        raise ValueError(f"Missing {len(missing)} case and seed pairs")

    report = {case: {} for case in cases}
    for case in cases:
        rows = [results[case, seed] for seed in seeds]
        for name in methods:
            runs = [row["methods"][name] for row in rows]
            losses = [run["loss"] for run in runs]
            lost = above = None
            if case not in ("hedging", "hedging_local"):
                above = sum(loss > epsilon for loss in losses)
                lost = sum(
                    set(row["optimum"]).isdisjoint(run["retained"])
                    for row, run in zip(rows, runs, strict=True)
                )
            report[case][name] = {
                "n": len(runs),
                "mean_loss": mean(losses),
                "above_epsilon": above,
                "all_optima_lost": lost,
                f"vs_{baseline}": _paired(
                    [
                        loss - row["methods"][baseline]["loss"]
                        for row, loss in zip(rows, losses, strict=True)
                    ]
                ),
            }
    return report
