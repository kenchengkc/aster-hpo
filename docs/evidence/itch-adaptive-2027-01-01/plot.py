"""Compare packet policies using the three archived rounds at each replay speed."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parent
policies = {"single": "#50647a", "fixed": "#b94919", "adaptive": "#007668"}
groups = []
for folder, minute in (("open", "09:30"), ("next", "09:31")):
    report = json.loads((ROOT / folder / "report.json").read_text())
    for speed in ("1", "60"):
        groups.append((f"{minute}   {speed}×", report[speed]))

fig, axes = plt.subplots(1, 2, figsize=(11, 7), sharey=True)
fig.subplots_adjust(left=0.21, right=0.97, top=0.81, bottom=0.1, wspace=0.13)
fig.suptitle("Nasdaq replay by packet policy", weight="bold", fontsize=16, y=0.97)
fig.text(
    0.5,
    0.90,
    "Dots show rounds 1–3 from top to bottom. The vertical mark shows the median.",
    ha="center",
    color="#465664",
)

axes[0].set_xscale("log")
axes[0].set_xlabel("Microseconds (log scale)", labelpad=8)
axes[0].set_ylim(14.8, -0.8)
axes[0].set_yticks(
    [4 * i + j for i in range(4) for j in range(3)],
    [name.capitalize() for name in policies] * 4,
)
axes[1].set_xlabel("Messages/s", labelpad=8)
axes[1].xaxis.set_major_locator(MaxNLocator(nbins=4))
panels = [
    ("Paced replay · p99 latency", "p99_ns", 1e-3),
    ("Unpaced replay · throughput", "drain_events_per_second", 1),
]
for ax, (title, metric, scale) in zip(axes, panels, strict=True):
    ax.set_title(title, fontsize=12, weight="bold", pad=11)
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0, pad=7)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", color="#e4e9ee")
    ax.set_axisbelow(True)
    for i, (label, result) in enumerate(groups):
        if ax is axes[0]:
            ax.text(
                -0.21,
                4 * i + 1,
                label,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                weight="bold",
            )
        if i:
            ax.axhline(4 * i - 1, color="#cfd8e1", linewidth=0.8)
        for j, (policy, color) in enumerate(policies.items()):
            y = 4 * i + j
            values = [run[policy][metric] * scale for run in result["runs"]]
            median = result["medians"][policy][metric] * scale
            ax.vlines(median, y - 0.44, y + 0.44, color="#142e40", linewidth=2)
            ax.scatter(
                values,
                [y - 0.25, y, y + 0.25],
                color=color,
                s=27,
                edgecolors="white",
                linewidths=0.6,
                zorder=3,
            )
axes[1].set_xlim(left=0)
fig.savefig(ROOT / "comparison.png", dpi=160)
