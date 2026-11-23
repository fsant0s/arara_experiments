"""Figures 1-4 of the Results, drawn from docs/paper/stats/results_numbers.json.

    uv run --no-project --with matplotlib python -I docs/paper/figures/results_figures.py

VERA keeps the violet of the overview figure; Fixed is the dark reference; the other advisors are light.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
NUMBERS = json.loads((HERE.parent / "stats" / "results_numbers.json").read_text(encoding="utf-8"))
SOURCES = {"goodreads": "Goodreads", "librarything": "LibraryThing", "suggestmeabook": "r/suggestmeabook"}
ORDER = ("VERA", "Fixed", "Uniform", "Silent", "Heuristic")
VIOLET, DARK = "#7048e8", "#343a40"
STYLE = {
    "VERA": {"color": VIOLET, "lw": 2.6, "ls": "-", "zorder": 6},
    "Fixed": {"color": DARK, "lw": 1.6, "ls": "-", "zorder": 5},
    "Uniform": {"color": "#868e96", "lw": 1.2, "ls": "--", "zorder": 4},
    "Silent": {"color": "#a5adb5", "lw": 1.2, "ls": ":", "zorder": 3},
    "Heuristic": {"color": "#c3c9cf", "lw": 1.2, "ls": "-.", "zorder": 2},
}
# Figures are drawn at the ACM text width (395.8 pt = 5.48 in), so fonts keep their nominal size.
WIDTH = 5.48
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def spread(values, gap):
    """Vertical positions for end labels, kept at least `gap` apart; ties keep the advisor order on top."""
    order = sorted(range(len(values)), key=lambda i: (values[i], -i))
    placed = list(values)
    for previous, current in zip(order, order[1:]):
        placed[current] = max(placed[current], placed[previous] + gap)
    return placed


def end_labels(ax, x, finals, gap):
    names = list(finals)
    for name, y in zip(names, spread([finals[n] for n in names], gap)):
        ax.text(x, y, name, color=STYLE[name]["color"], va="center", ha="left", fontsize=8,
                fontweight="bold" if name == "VERA" else "normal", clip_on=False)


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png", dpi=300)
    plt.close(fig)


def figure_cumulative():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), sharey=True)
    for index, (ax, (key, name)) in enumerate(zip(axes, SOURCES.items())):
        curves = NUMBERS["sources"][key]["cumulative"]
        for advisor in reversed(ORDER):
            ax.step(range(len(curves[advisor])), [100 * v for v in curves[advisor]], where="post", **STYLE[advisor])
        final = 100 * curves["VERA"][-1]
        ax.annotate(f"{final:.0f}%", (45, final), xytext=(-2, 5), textcoords="offset points", ha="right",
                    color=VIOLET, fontweight="bold", fontsize=8)
        ax.set_title(name)
        ax.set_xlim(0, 45)
        ax.set_xticks([0, 15, 30, 45])
        ax.set_ylim(0, 60)
        ax.grid(axis="y", color="#e9ecef", lw=0.6)
        ax.set_xlabel("Reader steps")
        if index == len(SOURCES) - 1:
            end_labels(ax, 46.5, {a: 100 * curves[a][-1] for a in ORDER}, gap=5.5)
    axes[0].set_ylabel("Sessions with a robust\ncorrect choice (%)")
    fig.subplots_adjust(left=0.115, right=0.85, bottom=0.2, top=0.88, wspace=0.14)
    save(fig, "results_cumulative")


def figure_strata():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), sharey=True)
    for index, (ax, (key, name)) in enumerate(zip(axes, SOURCES.items())):
        strata = NUMBERS["sources"][key]["robust_by_stratum"]
        rates = {a: [100 * strata[s][a] / 30 for s in ("T1", "T2", "T3")] for a in ORDER}
        for advisor in reversed(ORDER):
            ax.plot([0, 1, 2], rates[advisor], marker="o", ms=5 if advisor == "VERA" else 3.5, **STYLE[advisor])
        ax.set_title(name)
        ax.set_xticks([0, 1, 2], ["Low", "Medium", "High"])
        ax.set_xlim(-0.25, 2.25)
        ax.set_ylim(0, 80)
        ax.grid(axis="y", color="#e9ecef", lw=0.6)
        if index == len(SOURCES) - 1:
            end_labels(ax, 2.4, {a: rates[a][-1] for a in ORDER}, gap=7)
    axes[0].set_ylabel("Robust correct choices (%)")
    fig.supxlabel("Reader attention budget", fontsize=8.5, x=0.48, y=0.02)
    fig.subplots_adjust(left=0.1, right=0.85, bottom=0.24, top=0.88, wspace=0.14)
    save(fig, "results_strata")


ABLATION = {
    "without PREFERENCE_ELICITATION": "No elicitation",
    "without GUIDED_REVIEW": "No guided review",
    "without ENDORSE_BOOK": "No endorsement",
    "only PREFERENCE_ELICITATION": "Elicitation only",
    "only GUIDED_REVIEW": "Guided review only",
    "only ENDORSE_BOOK": "Endorsement only",
}


def interval(ax, x, y, low, high, color, filled=True, horizontal=True, size=5):
    if horizontal:
        ax.plot([low, high], [y, y], color=color, lw=1.4, solid_capstyle="round", zorder=3)
    else:
        ax.plot([x, x], [low, high], color=color, lw=1.4, solid_capstyle="round", zorder=3)
    ax.plot(x, y, "o", ms=size, color=color, mfc=color if filled else "white", mew=1.4, zorder=4)


def figure_ablation():
    rows = [*ABLATION, "fixed"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45), sharey=True, sharex=True)
    for ax, (key, name) in zip(axes, SOURCES.items()):
        data = NUMBERS["sources"][key]
        for i, variant in enumerate(rows):
            y = len(rows) - 1 - i
            point = data["ablation_reference_fixed"] if variant == "fixed" else data["ablation"][variant]
            color = DARK if variant == "fixed" else VIOLET
            off = 0 if variant == "fixed" else point["off_recording"]
            interval(ax, point["difference"], y, *point["ci95"], color, filled=off == 0)
            if off:
                ax.text(16, y, str(off), ha="right", va="center", fontsize=6.5, color=DARK)
        ax.axvline(0, color=VIOLET, lw=1.2, alpha=0.6)
        ax.axhline(0.5, color="#ced4da", lw=0.6)
        ax.set_title(name)
        ax.grid(axis="x", color="#e9ecef", lw=0.6)
    axes[0].set_yticks(range(len(rows)), ["Fixed", *(ABLATION[v] for v in reversed(list(ABLATION)))])
    axes[0].set_xlim(-38, 17)
    fig.supxlabel("Change in robust correct choices relative to full VERA (of 90 sessions)", fontsize=8.5,
                  x=0.6, y=0.02)
    fig.subplots_adjust(left=0.215, right=0.985, bottom=0.2, top=0.89, wspace=0.12)
    save(fig, "results_ablation")


A_ROW = (("3|3", "3"), ("4|3", "4"), ("5|3", "5"), ("6|3", "6"), ("8|3", "8"), ("None|3", "none"))
B_ROW = (("6|2", "2"), ("6|3", "3"), ("6|4", "4"), ("6|5", "5"), ("6|None", "none"))


def figure_sensitivity():
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.5), sharey=True)
    for column, (key, name) in enumerate(SOURCES.items()):
        sensitivity = NUMBERS["sources"][key]["sensitivity"]
        for row, settings in enumerate((A_ROW, B_ROW)):
            ax = axes[row][column]
            ax.axhline(0, color=DARK, lw=0.8)
            for x, (setting, _) in enumerate(settings):
                point = sensitivity[setting]
                if setting == "6|3":
                    ax.axvspan(x - 0.4, x + 0.4, color="#f3f0ff", zorder=0)
                interval(ax, x, point["difference"], *point["ci95"], VIOLET,
                         filled=point["off_recording"] == 0, horizontal=False)
            ax.set_xticks(range(len(settings)), [label for _, label in settings])
            ax.set_xlim(-0.6, len(settings) - 0.4)
            ax.grid(axis="y", color="#e9ecef", lw=0.6)
            if row == 0:
                ax.set_title(name)
            ax.set_xlabel("Question limit A (B = 3)" if row == 0 else "Browsing limit B (A = 6)")
    axes[0][0].set_ylabel("VERA − Fixed\n(robust correct choices)")
    axes[1][0].set_ylabel("VERA − Fixed\n(robust correct choices)")
    fig.tight_layout(h_pad=1.0, w_pad=0.5)
    save(fig, "results_sensitivity")


if __name__ == "__main__":
    figure_cumulative()
    figure_strata()
    figure_ablation()
    figure_sensitivity()
