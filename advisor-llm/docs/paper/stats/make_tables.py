"""LaTeX Tables 1 and 2 of the Results, generated from sessions.csv and results_numbers.json.

    uv run python docs/paper/stats/make_tables.py

Writes docs/paper/tables/main_results.tex and docs/paper/tables/process.tex.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

from clustered_tests import boot_ci, holm, perm_p

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "tables"
SOURCES = {"goodreads": "Goodreads", "librarything": "LibraryThing", "suggestmeabook": "r/suggestmeabook"}
ORDER = ("VERA", "Fixed", "Uniform", "Silent", "Heuristic")
MEASURES = {"reader_steps": "Reader steps", "total_attention": "Attention spent",
            "intervention_attention": "Attention on interventions", "questions": "Questions answered",
            "books_read": "Books read"}


def signed(value, digits=0):
    if round(value, digits) == 0:
        return f"${0:.{digits}f}$"
    return f"${value:+.{digits}f}$"


def interval(low, high, digits=0):
    return f"[{signed(low, digits)}, {signed(high, digits)}]"


def pvalue(p):
    return "$<0.001$" if p < 0.001 else f"${p:.3f}$"


def request_differences(rows, other):
    totals = defaultdict(lambda: defaultdict(int))
    for row in rows:
        totals[row["advisor"]][(row["source"], row["request"])] += int(row["robust_correct"])
    # Rows keep the episode order of clustered_tests.py, so bootstrap resamples are identical.
    return [totals["VERA"][key] - totals[other][key] for key in totals["VERA"]]


def main_results(test):
    lines = []
    for key, name in [*SOURCES.items(), ("all", "All sources")]:
        rows = test if key == "all" else [r for r in test if r["source"] == key]
        counts = [sum(int(r["robust_correct"]) for r in rows if r["advisor"] == a) for a in ORDER]
        cells = [f"\\textbf{{{counts[0]}}}", *map(str, counts[1:])]
        if key == "all":
            contrast = "see panel B"
        else:
            diffs = request_differences(rows, "Fixed")
            contrast = f"{signed(sum(diffs))} {interval(*boot_ci(diffs))}, $p={pvalue(perm_p(diffs)).strip('$')}$"
        if key == "all":
            lines.append("    \\midrule")
        lines.append(f"    {name} & {' & '.join(cells)} & {contrast} \\\\")
    pooled = {other: request_differences(test, other) for other in ORDER[1:]}
    adjusted = holm({other: perm_p(diffs) for other, diffs in pooled.items()})
    contrasts = [f"    VERA $-$ {other} & {signed(sum(diffs))} & {interval(*boot_ci(diffs))} & {pvalue(adjusted[other])} \\\\"
                 for other, diffs in pooled.items()]
    return "\n".join([
        "\\begin{table}[t]",
        "  \\caption{Robust correct choices on the test split. Each source contributes 90 sessions per strategy "
        "(30 requests $\\times$ 3 replicas), and all sources together 270. Differences are VERA minus the "
        "comparison strategy, with 95\\% intervals from a request-level bootstrap. Per-source p-values in panel A "
        "are unadjusted; pooled p-values in panel B are Holm-adjusted over the four comparisons.}",
        "  \\label{tab:main}",
        "  \\begin{tabular}{lccccc l}",
        "    \\toprule",
        "    \\multicolumn{7}{l}{\\emph{A. Robust correct choices per strategy}} \\\\",
        "    Source & VERA & Fixed & Uniform & Silent & Heuristic & VERA $-$ Fixed \\\\",
        "    \\midrule",
        *lines,
        "    \\bottomrule",
        "  \\end{tabular}",
        "",
        "  \\medskip",
        "  \\begin{tabular}{lccc}",
        "    \\toprule",
        "    \\multicolumn{4}{l}{\\emph{B. Pooled contrasts over the 90 test requests}} \\\\",
        "    Comparison & Difference & 95\\% interval & Holm $p$ \\\\",
        "    \\midrule",
        *contrasts,
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ])


def process(numbers):
    pooled = numbers["pooled"]["process"]
    lines = []
    for measure, label in MEASURES.items():
        means = [f"{pooled[measure]['mean'][a]:.1f}" for a in ORDER]
        difference = (f"{signed(pooled[measure]['vera_minus_fixed'], 1)} "
                      f"{interval(*pooled[measure]['ci95'], 1)}")
        lines.append(f"    {label} & {' & '.join(means)} & {difference} \\\\")
    return "\n".join([
        "\\begin{table}[t]",
        "  \\caption{Interaction and attention per session on the test split. Each measure is averaged over the "
        "three replicas of a request and then over the 90 requests of the three sources. The last column gives "
        "the paired difference between VERA and Fixed with a 95\\% request-level bootstrap interval; "
        "Table~\\ref{tab:app-process} gives the per-source values.}",
        "  \\label{tab:process}",
        "  \\begin{tabular}{lcccccl}",
        "    \\toprule",
        "    Measure & \\textbf{VERA} & Fixed & Uniform & Silent & Heuristic & VERA $-$ Fixed \\\\",
        "    \\midrule",
        *lines,
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ])


def main():
    sessions = list(csv.DictReader((HERE / "sessions.csv").open(encoding="utf-8")))
    test = [r for r in sessions if r["split"] == "test"]
    numbers = json.loads((HERE / "results_numbers.json").read_text(encoding="utf-8"))
    TABLES.mkdir(exist_ok=True)
    (TABLES / "main_results.tex").write_text(main_results(test), encoding="utf-8")
    (TABLES / "process.tex").write_text(process(numbers), encoding="utf-8")
    print("written:", *(p.relative_to(HERE.parents[2]) for p in sorted(TABLES.glob("*.tex"))))


if __name__ == "__main__":
    main()
