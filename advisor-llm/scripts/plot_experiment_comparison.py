"""Render a dependency-free SVG policy-comparison figure from a summary."""

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path


POLICY_LABELS = {
    "NO_ADVISOR": "No Advisor",
    "ALWAYS_SILENT": "Always Silent",
    "UNIFORM_ACTION_POLICY": "Uniform",
    "FIXED_PRIORITY_POLICY": "Fixed Priority",
    "HEURISTIC_ACTION_POLICY": "Heuristic",
    "LLM_ADVISOR_POLICY": "LLM Advisor",
}
POLICY_COLORS = {
    "NO_ADVISOR": "#777777",
    "ALWAYS_SILENT": "#4d4d4d",
    "UNIFORM_ACTION_POLICY": "#e69f00",
    "FIXED_PRIORITY_POLICY": "#56b4e9",
    "HEURISTIC_ACTION_POLICY": "#cc79a7",
    "LLM_ADVISOR_POLICY": "#009e73",
}
ACTION_ORDER = (
    "STAY_SILENT",
    "PREFERENCE_ELICITATION",
    "GUIDED_REVIEW",
    "QUERY_REFORMULATION",
)
ACTION_COLORS = {
    "STAY_SILENT": "#777777",
    "PREFERENCE_ELICITATION": "#cc79a7",
    "GUIDED_REVIEW": "#0072b2",
    "QUERY_REFORMULATION": "#d55e00",
}


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def policy_metrics(summary, policy):
    policy_data = summary["policy_metrics"][policy]
    runs = policy_data["run_metrics"]
    actions = Counter()
    for run in runs:
        actions.update(run.get("advisor_selection_counts", {}))
    paid = summary["cost_accounting"]["actually_paid"].get(policy, {})
    return {
        "completion": policy_data["choice_completion_rate"],
        "utility": mean(
            run["selected_book_perceived_utility"]
            for run in runs
            if run.get("selected_book_perceived_utility") is not None
        ),
        "effort": mean(run["interaction_effort_units"] for run in runs),
        "fatigue": mean(bool(run.get("attention_exhausted")) for run in runs),
        "actions": actions,
        "cost": paid.get("llm_cost_usd") or 0.0,
    }


def svg_text(x, y, value, size=14, anchor="start", weight="normal"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>'
    )


def chart_panel(x, y, width, height, title):
    return [
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
        'fill="#ffffff" stroke="#bbbbbb"/>',
        svg_text(x + 14, y + 24, title, 16, weight="bold"),
    ]


def grouped_bars(x, y, width, height, labels, series, maximum, percent=False):
    result = []
    chart_x, chart_y = x + 48, y + 45
    chart_w, chart_h = width - 64, height - 90
    result.extend([
        f'<line x1="{chart_x}" y1="{chart_y + chart_h}" x2="{chart_x + chart_w}" y2="{chart_y + chart_h}" stroke="#333"/>',
        f'<line x1="{chart_x}" y1="{chart_y}" x2="{chart_x}" y2="{chart_y + chart_h}" stroke="#333"/>',
    ])
    for tick in range(5):
        value = maximum * tick / 4
        line_y = chart_y + chart_h - chart_h * tick / 4
        result.append(f'<line x1="{chart_x}" y1="{line_y:.1f}" x2="{chart_x + chart_w}" y2="{line_y:.1f}" stroke="#e1e1e1"/>')
        tick_label = f"{value * 100:.0f}%" if percent else f"{value:.1f}"
        result.append(svg_text(chart_x - 7, line_y + 4, tick_label, 11, "end"))
    group_width = chart_w / len(labels)
    bar_width = group_width / (len(series) + 1)
    for index, label in enumerate(labels):
        center = chart_x + group_width * (index + .5)
        result.append(svg_text(center, chart_y + chart_h + 18, label, 11, "middle"))
        for series_index, (name, values, color) in enumerate(series):
            value = values[index]
            bar_h = chart_h * value / maximum if maximum else 0
            bar_x = center - (len(series) * bar_width) / 2 + series_index * bar_width
            bar_y = chart_y + chart_h - bar_h
            result.append(f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_width - 3:.1f}" height="{bar_h:.1f}" fill="{color}"/>')
            if len(series) == 1:
                number = f"{value * 100:.1f}%" if percent else f"{value:.3f}"
                result.append(svg_text(bar_x + (bar_width - 3) / 2, max(chart_y + 12, bar_y - 5), number, 11, "middle"))
    if len(series) > 1:
        legend_x = chart_x
        for name, _, color in series:
            result.append(f'<rect x="{legend_x}" y="{y + height - 24}" width="10" height="10" fill="{color}"/>')
            result.append(svg_text(legend_x + 14, y + height - 15, name, 10))
            legend_x += 14 + len(name) * 6
    return result


def action_bars(x, y, width, height, policies, values):
    result = chart_panel(x, y, width, height, "Advisor actions selected")
    chart_x, chart_y = x + 48, y + 45
    chart_w, chart_h = width - 64, height - 90
    maximum = max(sum(values[p]["actions"].values()) for p in policies) or 1
    result.extend([
        f'<line x1="{chart_x}" y1="{chart_y + chart_h}" x2="{chart_x + chart_w}" y2="{chart_y + chart_h}" stroke="#333"/>',
        f'<line x1="{chart_x}" y1="{chart_y}" x2="{chart_x}" y2="{chart_y + chart_h}" stroke="#333"/>',
    ])
    bar_width = chart_w / (len(policies) * 1.55)
    gap = (chart_w - bar_width * len(policies)) / (len(policies) + 1)
    for index, policy in enumerate(policies):
        bar_x = chart_x + gap + index * (bar_width + gap)
        bottom = chart_y + chart_h
        for action in ACTION_ORDER:
            value = values[policy]["actions"][action]
            bar_h = chart_h * value / maximum
            bottom -= bar_h
            result.append(f'<rect x="{bar_x:.1f}" y="{bottom:.1f}" width="{bar_width:.1f}" height="{bar_h:.1f}" fill="{ACTION_COLORS[action]}"/>')
        result.append(svg_text(bar_x + bar_width / 2, chart_y + chart_h + 18, POLICY_LABELS[policy], 10, "middle"))
    legend_x = chart_x
    for action in ACTION_ORDER:
        result.append(f'<rect x="{legend_x}" y="{y + height - 24}" width="10" height="10" fill="{ACTION_COLORS[action]}"/>')
        result.append(svg_text(legend_x + 14, y + height - 15, action, 9))
        legend_x += 18 + len(action) * 5.4
    return result


def plot(summary_path, output_path):
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    policies = [policy for policy in POLICY_LABELS if policy in summary["policy_metrics"]]
    values = {policy: policy_metrics(summary, policy) for policy in policies}
    labels = [POLICY_LABELS[policy] for policy in policies]
    width, height = 1800, 1080
    panel_w, panel_h = 560, 460
    positions = [(20, 70), (620, 70), (1220, 70), (20, 570), (620, 570), (1220, 570)]
    content = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7f7f7"/>',
        '<style>text { font-family: Arial, sans-serif; fill: #202020; }</style>',
        svg_text(20, 36, "Goodreads development — value-planner policy comparison", 24, weight="bold"),
    ]
    x, y = positions[0]
    content.extend(chart_panel(x, y, panel_w, panel_h, "Choice completion"))
    content.extend(grouped_bars(x, y, panel_w, panel_h, labels, [("Completion", [values[p]["completion"] for p in policies], "#009e73")], 1, percent=True))
    x, y = positions[1]
    content.extend(chart_panel(x, y, panel_w, panel_h, "Completion by acceptance reserve"))
    content.extend(grouped_bars(x, y, panel_w, panel_h, ["Low", "Medium", "High"], [(POLICY_LABELS[p], [values[p]["reserve"][band] for band in ("LOW", "MEDIUM", "HIGH")], POLICY_COLORS[p]) for p in policies], 1, percent=True))
    x, y = positions[2]
    content.extend(chart_panel(x, y, panel_w, panel_h, "Mean perceived utility of chosen books"))
    content.extend(grouped_bars(x, y, panel_w, panel_h, labels, [("Utility", [values[p]["utility"] for p in policies], "#0072b2")], 1))
    x, y = positions[3]
    content.extend(chart_panel(x, y, panel_w, panel_h, "Interaction burden"))
    maximum = max(max(values[p]["effort"], values[p]["fatigue"]) for p in policies)
    content.extend(grouped_bars(x, y, panel_w, panel_h, labels, [("Effort", [values[p]["effort"] for p in policies], "#0072b2"), ("Fatigue", [values[p]["fatigue"] for p in policies], "#d55e00")], maximum))
    x, y = positions[4]
    content.extend(action_bars(x, y, panel_w, panel_h, policies, values))
    x, y = positions[5]
    content.extend(chart_panel(x, y, panel_w, panel_h, "Marginal paid LLM cost"))
    content.extend(grouped_bars(x, y, panel_w, panel_h, labels, [("USD", [values[p]["cost"] for p in policies], "#009e73")], max(values[p]["cost"] for p in policies) or 1))
    content.append("</svg>")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(content), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plot(args.summary, args.output)
    print(f"plot: {args.output.resolve()}")


if __name__ == "__main__":
    main()
