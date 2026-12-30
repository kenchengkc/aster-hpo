"""Render every website figure from the saved study records.

Pages mark generated regions with <!-- render:NAME --> and <!-- /render:NAME -->.
Running this script rewrites those regions and the standalone allocation SVGs.
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / "website"
SMOKE = WEBSITE / "evidence/smoke"
CUDA = WEBSITE / "evidence/cuda-launch-2026-11-04"

NAVY, NAVY_TEXT = "#204d91", "#204d91"
AMBER, AMBER_TEXT = "#c9780a", "#965804"
GRAY, GRAY_TEXT = "#a3afbe", "#56657a"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_race():
    """Return per-candidate losses for both saved searches and check they are comparable."""
    race, full = read(SMOKE / "race.json"), read(SMOKE / "full_budget.json")
    losses = [
        {trial["id"]: [o["loss"] for o in trial["observations"]] for trial in result["trials"]}
        for result in (race, full)
    ]
    raced, complete = losses
    cap = race["metadata"]["scheduler_parameters"]["checkpoints"][-1]
    if raced.keys() != complete.keys() or any(len(row) != cap for row in complete.values()):
        raise ValueError("The two saved searches do not cover the same candidates")
    if any(complete[i][: len(row)] != row for i, row in raced.items()):
        raise ValueError("A raced candidate saw different losses from the full search")
    if race["best_trial_id"] != full["best_trial_id"]:
        raise ValueError("The two saved searches picked different winners")
    return race, raced, complete


def race_figure():
    race, raced, complete = load_race()
    checkpoints = race["metadata"]["scheduler_parameters"]["checkpoints"]
    cap, winner, count = checkpoints[-1], race["best_trial_id"], len(raced)
    used, total = (sum(map(len, rows.values())) for rows in (raced, complete))
    stopped = [d for d in race["decisions"] if d["action"] == "prune"]
    (stop_at,) = {d["replications"] for d in stopped}
    values = [loss for row in complete.values() for loss in row]
    low, high = min(values), max(values)

    def color(position):
        light, dark = (208, 222, 241), (24, 60, 116)
        mix = math.sqrt(position)
        return "#" + "".join(
            f"{round(a + (b - a) * mix):02x}" for a, b in zip(light, dark, strict=True)
        )

    lines = [
        '<div class="race-head">',
        '  <p class="count" aria-live="polite">',
        f'    <span class="when-race"><b>{used}</b> of {total} runs, same winner</span>',
        f'    <span class="when-full"><b>{total}</b> runs, every candidate gets {cap}</span>',
        "  </p>",
        '  <div class="seg" role="group" aria-label="Search method" hidden>',
        '    <button type="button" data-show="race" aria-pressed="true">Racing</button>',
        '    <button type="button" data-show="full" aria-pressed="false">Full search</button>',
        "  </div>",
        "</div>",
        f'<p class="sr-only when-race">Grid of {count} candidates by {cap} runs. Racing stops '
        f"{len(stopped)} candidates after {stop_at} runs each and gives candidate {winner} all "
        f"{cap}, for {used} runs in total.</p>",
        f'<p class="sr-only when-full">Grid of {count} candidates by {cap} runs. The full search '
        f"runs every candidate {cap} times, for {total} runs in total. Candidate {winner} has "
        "the lowest average loss.</p>",
        f'<div class="plot" aria-hidden="true" style="--rows:{count};--runs:{cap}">',
        '  <div class="ids">'
        + "".join(f"<span{' class=won' if i == winner else ''}>{i}</span>" for i in raced)
        + "</div>",
        '  <div class="cells">',
    ]
    for trial, row in complete.items():
        cells = "".join(
            f'<i{"" if run < len(raced[trial]) else " class=saved"} style="--c:'
            f'{color((loss - low) / (high - low))}"></i>'
            for run, loss in enumerate(row)
        )
        lines.append(f"    {cells}")
    for n in checkpoints:
        label = f"{n} runs" if n == checkpoints[0] else n
        kind = "mark cap" if n == cap else "mark"
        lines.append(f'    <b class="{kind}" style="--n:{n}"><span>{label}</span></b>')
    lines += [f'    <b class="winner" style="--row:{winner}"></b>', "  </div>", "</div>"]
    swatches = "".join(f'<i style="--c:{color(step / 4)}"></i>' for step in range(5))
    lines.append(
        f'<p class="legend"><span>Lower loss {swatches} higher loss</span>'
        '<span class="when-race"><i class="saved"></i> not run</span></p>'
    )
    return "\n".join(lines)


def load_workflow():
    """Return (label, small seconds, larger seconds) medians for the full-budget comparison."""
    summary = read(CUDA / "summary.json")
    markets = read(CUDA / "manifest.json")["protocol"]["markets"]
    series = []
    for label, category, prefix in (
        ("Optimized CUDA", "full_budget", "cuda"),
        ("4 CPU workers", "cpu_four_worker_control", "numpy"),
        ("1 CPU worker", "full_budget", "numpy"),
        ("Original CUDA", "cuda_optimization", "eager"),
    ):
        medians = {
            group["workload"]: group[f"{prefix}_workflow_seconds"]["median"]
            for group in summary[category]
            if group["scheduler"] == "full"
        }
        series.append((label, medians["tiny"], medians["scaled"]))
    return [markets[name]["batch_paths"] for name in ("tiny", "scaled")], series


def spread(positions, gap):
    """Move label centers apart until neighbors are at least gap pixels from each other."""
    order = sorted(range(len(positions)), key=positions.__getitem__)
    placed = list(positions)
    for _ in range(200):
        for above, below in zip(order, order[1:], strict=False):
            overlap = gap - (placed[below] - placed[above])
            if overlap > 0:
                placed[above] -= overlap / 2
                placed[below] += overlap / 2
    return placed


def slope_chart(*, narrow):
    paths, series = load_workflow()
    # The phone version puts each name under its time and is drawn close to its display size.
    width, height, left, right, size = (
        (284, 400, 58, 165, 13.5) if narrow else (680, 400, 92, 448, 15)
    )
    top, bottom, low, high = 46, 352, 0.6, 20

    def y(seconds):
        return bottom - math.log(seconds / low) / math.log(high / low) * (bottom - top)

    description = "; ".join(f"{name}, {a:.3f} then {b:.3f}" for name, a, b in series)
    lines = [
        f'<svg class="slope-{"narrow" if narrow else "wide"}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="Median seconds at {paths[0]:,} and {paths[1]:,} training paths. '
        f'{description}. The lines for 4 CPU workers and optimized CUDA cross.">',
    ]
    for x, count in zip((left, right), paths, strict=True):
        lines.append(
            f'<line x1="{x}" x2="{x}" y1="{top - 10}" y2="{bottom + 4}" stroke="#c8d2de"/>'
        )
        label = f"{count:,} paths" if narrow else f"{count:,} training paths"
        lines.append(
            f'<text x="{x}" y="22" text-anchor="middle" font-size="{size - 0.5}" '
            f'fill="{GRAY_TEXT}">{label}</text>'
        )
    starts = spread([y(a) for _, a, _ in series], size + 2)
    ends = spread([y(b) for _, _, b in series], 2 * size + 3 if narrow else size + 2)
    styles = {
        "Optimized CUDA": (NAVY, NAVY_TEXT, 3.2, 600),
        "4 CPU workers": (AMBER, AMBER_TEXT, 3.2, 600),
    }
    for (name, a, b), start, end in reversed(list(zip(series, starts, ends, strict=True))):
        stroke, fill, weight, bold = styles.get(name, (GRAY, GRAY_TEXT, 1.8, 400))
        lines.append(
            f'<line x1="{left}" y1="{y(a):.1f}" x2="{right}" y2="{y(b):.1f}" '
            f'stroke="{stroke}" stroke-width="{weight}"/>'
        )
        for x, seconds in ((left, a), (right, b)):
            lines.append(
                f'<circle cx="{x}" cy="{y(seconds):.1f}" r="{weight + 1.4:.1f}" fill="{stroke}"/>'
            )
        text = f'font-size="{size}" font-weight="{bold}" fill="{fill}"'
        middle = size * 0.35
        lines.append(
            f'<text x="{left - 10}" y="{start + middle:.1f}" text-anchor="end" {text}>'
            f"{a:.3f} s</text>"
        )
        if narrow:
            lines.append(
                f'<text x="{right + 10}" y="{end - 3:.1f}" {text}>{b:.3f} s'
                f'<tspan x="{right + 10}" dy="{size + 1}">{name}</tspan></text>'
            )
        else:
            lines.append(
                f'<text x="{right + 14}" y="{end + middle:.1f}" {text}>{b:.3f} s'
                f'<tspan dx="8">{name}</tspan></text>'
            )
    lines.append(
        f'<text x="{0 if narrow else left}" y="388" font-size="{13 if narrow else 14}" '
        f'fill="{GRAY_TEXT}">Log scale. Lower is faster.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def selection_rows():
    """Render the near-tie rows shown before (or without) the interactive controls."""
    data = read(WEBSITE / "evidence/selection.json")
    names = {
        "uniform": "Uniform",
        "race": "Racing",
        "mean": "Mean",
        "paired": "Paired",
        "pooled": "Pooled",
    }
    rows = []
    for key, name in names.items():
        result = data["cases"]["near_ties"][key]
        misses = result["misses"][5]
        rows.append(
            f'<tr{" class=chosen" if key == "paired" else ""}><th scope="row">{name}</th>'
            f'<td>{result["mean"]:.5f}</td><td><div class="bar"><span style="width:'
            f'{100 * misses / data["n"]:g}%"></span></div>{misses}</td></tr>'
        )
    return "\n".join(rows)


def allocation_svg(source, label):
    data = read(SMOKE / source)
    trials = sorted(data["trials"], key=lambda trial: trial["id"])
    cap = 27
    assert len(trials) == 16
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 392 308" '
        'role="img" aria-labelledby="title desc">',
        f'<title id="title">{label}: objective evaluations by candidate</title>',
        '<desc id="desc">Each square is one replication. '
        "Rows are candidate IDs, columns are replication indices.</desc>",
        '<g font-family="Arial, sans-serif" font-size="10" fill="#5d6961">',
        '<text x="0" y="15">ID</text>',
        '<text x="47" y="15">01</text>',
        '<text x="143" y="15">09</text>',
        '<text x="251" y="15">18</text>',
        '<text x="359" y="15">27</text>',
        "</g>",
    ]
    for row, trial in enumerate(trials):
        count = len(trial["observations"])
        assert count <= cap
        y = 29 + row * 16
        svg.append(
            f'<text x="0" y="{y + 9}" font-family="Arial, sans-serif" '
            f'font-size="10" fill="#5d6961">{trial["id"]:02d}</text>'
        )
        for col in range(cap):
            color = "#204d91" if col < count else "#e7ece6"
            svg.append(f'<rect x="{47 + col * 12}" y="{y}" width="9" height="9" fill="{color}"/>')
    svg.append(
        '<text x="47" y="300" font-family="Arial, sans-serif" font-size="10" '
        'fill="#5d6961">Replication index →</text></svg>'
    )
    return "\n".join(svg) + "\n"


def fill(text, name, content):
    start, end = f"<!-- render:{name} -->\n", f"<!-- /render:{name} -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Expected one {name} region")
    before, rest = text.split(start)
    return before + start + content + "\n" + end + rest.split(end)[1]


def outputs():
    """Return the expected contents of every generated file, without writing anything."""
    home = WEBSITE / "index.html"
    selection = WEBSITE / "studies/model-selection/index.html"
    slopes = slope_chart(narrow=False) + "\n" + slope_chart(narrow=True)
    page = fill(home.read_text(encoding="utf-8"), "race", race_figure())
    return {
        home: fill(page, "slope", slopes),
        selection: fill(selection.read_text(encoding="utf-8"), "selection", selection_rows()),
        # The home page no longer shows these two, but other sites link to them.
        WEBSITE / "assets/full-budget.svg": allocation_svg("full_budget.json", "Full budget"),
        WEBSITE / "assets/replication-race.svg": allocation_svg("race.json", "Replication race"),
    }


if __name__ == "__main__":
    for path, content in outputs().items():
        path.write_text(content, encoding="utf-8")
