"""Check the independent Architecture-A reference against production.

No provider is called. The command fails if production diverges cell by cell
from the frozen reference or if the versioned signature artifact is stale.
"""

import argparse
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from session import _advisor_action_attention_units, _apply_interaction_effort
from user import User, attention_cdf
from user.architecture_a import architecture_a_scores as production_scores


REFERENCE_DIR = ROOT / "analysis" / "arch_a_reference"
SIGNATURE_PATH = REFERENCE_DIR / "signatures.json"
BASELINE_GOLDEN = ROOT / "analysis" / "model1_m0_baseline_golden.json"
GRID_BUDGETS = (1, 2, 9, 10, 24, 26, 27, 54)
GRID_SEEDS = (42, 43, 44)


def _reference_module():
    spec = importlib.util.spec_from_file_location(
        "arch_a_reference", REFERENCE_DIR / "reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _fraction_record(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


def _production_attention_cell(*, budget, seed, policy, reference):
    quantile = attention_cdf(budget - 1)
    user = User(
        user_realization_key=f"M7:{policy}:{seed}:B{budget}",
        attention_stratum="UNSTRATIFIED",
        attention_budget=budget,
        attention_budget_quantile_record=_fraction_record(quantile),
    )
    state = {
        "attention_budget": budget,
        "cognitive_units": 0,
        "search_willingness": 1.0,
        "interaction_effort_units": 0,
    }
    records = []
    process_index = 0
    continuation_index = 0
    can_continue = True

    for action in reference.POLICY_ACTION_SCHEDULES[policy]:
        units = (
            1 if action == "PROCESS" else _advisor_action_attention_units(action)
        )
        if not can_continue and action == "PROCESS":
            records.append({"action": action, "outcome": "NOT_AUTHORIZED"})
            continue
        if state["cognitive_units"] + units > budget:
            records.append({
                "action": action, "units": units, "outcome": "BLOCKED_W0",
                "cognitive_units": state["cognitive_units"],
                "search_willingness": _fraction_record(
                    max(Fraction(0), Fraction(1) - Fraction(state["cognitive_units"], budget))
                ),
            })
            if action == "PROCESS":
                can_continue = False
            continue

        _apply_interaction_effort(state, units)
        record = {
            "action": action, "units": units, "outcome": "EXECUTED",
            "cognitive_units": state["cognitive_units"],
            "search_willingness": _fraction_record(
                max(Fraction(0), Fraction(1) - Fraction(state["cognitive_units"], budget))
            ),
        }
        if action == "PROCESS":
            process_index += 1
            record["process_authorization"] = (
                "FIRST_PROCESS_GUARANTEED" if process_index == 1
                else "CONTINUATION_GRANTED"
            )
            continuation_index += 1
            current_willingness = Fraction(budget - state["cognitive_units"], budget)
            if current_willingness == 0:
                continuation = {
                    "continuation_index": continuation_index,
                    "continuation_draw": None, "response": "NO", "deterministic": True,
                }
                can_continue = False
            else:
                draw = user.continuation_rng.random()
                can_continue = draw < current_willingness
                continuation = {
                    "continuation_index": continuation_index,
                    "continuation_draw": draw,
                    "response": "YES" if can_continue else "NO", "deterministic": False,
                }
            record["continuation"] = continuation
        records.append(record)

    final_willingness = max(
        Fraction(0), Fraction(1) - Fraction(state["cognitive_units"], budget)
    )
    return {
        "policy": policy, "seed": seed, "attention_budget": budget,
        "records": records, "final_cognitive_units": state["cognitive_units"],
        "final_search_willingness": _fraction_record(final_willingness),
    }


def _score_cases(reference):
    latent = {
        feature: domain[0] for feature, domain in reference.FEATURE_DOMAINS.items()
    }
    all_matching = dict(latent)
    pace_mismatch = dict(all_matching)
    pace_mismatch["pace"] = reference.FEATURE_DOMAINS["pace"][1]
    cases = {
        "unarticulated_visible_match": (all_matching, set()),
        "articulated_match": (all_matching, {"pace"}),
        "articulated_mismatch": (pace_mismatch, {"pace"}),
        "articulated_unresolved": ({"pace": "unresolved"}, {"pace"}),
        "all_articulated_match": (all_matching, set(reference.FEATURE_DOMAINS)),
    }
    signatures = {}
    for name, (visible, articulated) in cases.items():
        expected = reference.architecture_a_scores(latent, visible, articulated)
        actual = production_scores(latent, visible, articulated)
        signatures[name] = {
            "reference": expected,
            "production": {key: actual[key] for key in ("S_L", "S_U", "S_E")},
        }
    return signatures


def build_report():
    reference = _reference_module()
    cells = []
    mismatches = []
    for policy in sorted(reference.POLICY_ACTION_SCHEDULES):
        for budget in GRID_BUDGETS:
            for seed in GRID_SEEDS:
                expected = reference.simulate_attention_cell(
                    budget=budget, seed=seed, policy=policy
                )
                actual = _production_attention_cell(
                    budget=budget, seed=seed, policy=policy, reference=reference
                )
                cell = {"reference": expected, "production": actual}
                cells.append(cell)
                if expected != actual:
                    mismatches.append(cell)
    scores = _score_cases(reference)
    for name, row in scores.items():
        if row["reference"] != row["production"]:
            mismatches.append({"score_case": name, **row})

    baseline = json.loads(BASELINE_GOLDEN.read_text(encoding="utf-8"))
    report = {
        "format": "arch-a-parity-signatures-v1",
        "reference_version": reference.REFERENCE_VERSION,
        "reference_source_sha256": hashlib.sha256(
            (REFERENCE_DIR / "reference.py").read_bytes()
        ).hexdigest(),
        "baseline_commit": reference.BASELINE_COMMIT,
        "baseline_golden_sha256": baseline["golden_sha256"],
        "grid": {
            "attention_budgets": list(GRID_BUDGETS),
            "seeds": list(GRID_SEEDS),
            "policies": sorted(reference.POLICY_ACTION_SCHEDULES),
        },
        "cell_count": len(cells), "cells": cells,
        "score_cases": scores, "mismatch_count": len(mismatches),
    }
    report["signature_sha256"] = _digest(report)
    return report, mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="write frozen signatures")
    group.add_argument("--check", action="store_true", help="compare frozen signatures")
    args = parser.parse_args()
    report, mismatches = build_report()
    if mismatches:
        raise SystemExit(f"production/reference divergence in {len(mismatches)} cell(s)")
    if args.write:
        SIGNATURE_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(SIGNATURE_PATH)
        return
    frozen = json.loads(SIGNATURE_PATH.read_text(encoding="utf-8"))
    if frozen != report:
        raise SystemExit("frozen Architecture-A signatures are stale")
    print(f"Architecture-A parity OK: {report['cell_count']} cells")


if __name__ == "__main__":
    main()
