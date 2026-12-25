"""Draw the two pictures of the README from the result files. Run: uv run python scripts/figures.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
TEST = json.loads((ROOT / "results" / "test.json").read_text())
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = {  # colour follows the forecast in both pictures
    "lear/gate": ("LEAR", "#257de0"),
    "gbm/gate": ("Boosted trees", "#f47230"),
    "chronos3-small/gate": ("Chronos-3 small", "#00b894"),
}
MARKETS = {"de": "Germany", "be": "Belgium"}
plt.rcParams.update(
    {"font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT}
)


def clean(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=SOFT, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def calibration():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    levels = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    for ax, (m, name) in zip(axes, MARKETS.items(), strict=True):
        ax.plot([0, 100], [0, 100], color=SOFT, linewidth=1, linestyle=(0, (4, 3)))
        for key, (label, colour) in SERIES.items():
            seen = [100 * v for v in TEST[m]["models"][key]["reliability"]]
            ax.plot(
                levels,
                seen,
                color=colour,
                linewidth=2,
                marker="o",
                markersize=7,
                markeredgecolor="white",
                label=label,
            )
        clean(ax, name)
        ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="promised: % of hours below the forecast")
    axes[0].set_ylabel("observed: % of hours below it")
    axes[1].annotate(
        "exactly right", (22, 22), (30, 10), color=SOFT, arrowprops={"arrowstyle": "-", "color": SOFT}
    )
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "calibration.png", dpi=160)


def months():
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    for ax, (m, name) in zip(axes, MARKETS.items(), strict=True):
        rows = TEST[m]["months"]
        for key, (label, colour) in SERIES.items():
            y = [100 * v[key]["rmae"] for v in rows.values()]
            ax.plot(
                range(len(y)),
                y,
                color=colour,
                linewidth=2,
                marker="o",
                markersize=6,
                markeredgecolor="white",
                label=label,
            )
        clean(ax, name)
        ax.set_ylim(0, None)
        ax.set_ylabel("error, % of the error of\nlast week's price")
        ax.set_xticks(range(len(rows)), [k[2:].replace("-", "/") for k in rows])
    axes[-1].set_xlabel("year/month")
    axes[0].legend(frameon=False, ncols=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "months.png", dpi=160)


calibration()
months()
