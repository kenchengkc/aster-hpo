"""Render the static loss-threshold curves from the archived seed-level outcomes."""

import gzip
import hashlib
import json
import statistics
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/evidence/matched/synthetic"
CHART = ROOT / "website/evidence/selection.json"


def build_chart():
    path = SOURCE / "records.jsonl.gz"
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    summary = json.loads((SOURCE / "summary.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["records_sha256"]:
        raise ValueError("Archive digest mismatch")
    losses = defaultdict(list)
    with gzip.open(path, "rt") as records:
        for line in records:
            row = json.loads(line)
            for method, run in row["methods"].items():
                losses[row["case"], method].append(run["loss"])
    cases = {}
    for case, methods in summary.items():
        cases[case] = {}
        for method, result in methods.items():
            values = sorted(losses[case, method])
            misses = [len(values) - bisect_right(values, i / 1000) for i in range(41)]
            if len(values) != result["n"] or misses[5] != result["above_epsilon"]:
                raise ValueError("Thresholds disagree with the study")
            mean = statistics.mean(values)
            if mean != result["mean_loss"]:
                raise ValueError("Mean disagrees with the study")
            cases[case][method] = {"mean": mean, "misses": misses}
    return {"n": len(manifest["seeds"]), "cases": cases}


if __name__ == "__main__":
    CHART.write_text(json.dumps(build_chart(), separators=(",", ":")) + "\n")
