"""Draw the paired runs in the archived Linux UDP comparison."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
report = json.loads((ROOT / "scheduled" / "report.json").read_text())
config = json.loads((ROOT / "scheduled" / "manifest.json").read_text())
rounds = list(range(config["repeats"]))
sizes = (1, config["batch_size"])
colors = ("#155e75", "#bc4217")
panels = [
    ("throughput", "events_per_second", 1e-6, "Unpaced replay", "Million messages/s"),
    ("latency", "p99_ns", 1e-6, "Replay at 60×", "p99 delay (ms)"),
    ("loss", "loss_fraction", 100, "Separate loss test at 60×", "Missing packets (%)"),
]

fig, axes = plt.subplots(1, 3, figsize=(10, 5), sharey=True)
fig.subplots_adjust(left=0.085, right=0.98, top=0.76, bottom=0.14, wspace=0.22)
fig.suptitle("UDP replay of the Nasdaq opening minute", weight="bold", fontsize=15, y=0.98)
fig.legend(
    [
        Line2D([], [], marker=mark, linestyle="none", color=color, markersize=7)
        for mark, color in zip(("o", "D"), colors, strict=True)
    ],
    ["recvmsg  ·  one packet", f"recvmmsg  ·  up to {sizes[1]} packets"],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.92),
    ncol=2,
    frameon=False,
)
axes[0].set_ylabel("Paired run")
axes[0].set_yticks(rounds, [str(i + 1) for i in rounds])
axes[0].invert_yaxis()
for ax, (scenario, key, scale, title, units) in zip(axes, panels, strict=True):
    values = {
        (r["repeat"], r["batch_size"]): r[key] * scale
        for r in report["runs"]
        if r["scenario"] == scenario
    }
    for i in rounds:
        first, second = (values[i, size] for size in sizes)
        ax.plot([first, second], [i - 0.1, i + 0.1], color="#a8b6bf", zorder=1)
    for size, color, shift, marker in zip(sizes, colors, (-0.1, 0.1), ("o", "D"), strict=True):
        ax.scatter(
            [values[i, size] for i in rounds],
            [i + shift for i in rounds],
            color=color,
            marker=marker,
            s=28,
            zorder=2,
        )
    ax.set_title(title, fontsize=11, pad=12)
    ax.set_xlabel(units, labelpad=9)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.grid(axis="x", color="#dfe6eb")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    ax.margins(x=0.08)
fig.savefig(ROOT / "comparison.png", dpi=150)
