"""Frozen, dependency-free reference for the Model-1 Architecture A kernel.

Do not import production modules here. Keeping this duplicated model is
intentional: a shared helper would be unable to detect a shared regression.
"""

from fractions import Fraction
import random


REFERENCE_VERSION = "arch-a-reference-v1"
BASELINE_COMMIT = "5b6666b2580dd748782b8d9d2ac5538f128b5c2d"
GEOMETRIC_TAIL = Fraction(23, 24)

FEATURE_DOMAINS = {
    "pace": ("slow", "moderate", "fast"),
    "characterization": ("character_driven", "plot_driven"),
    "storyline": ("simple", "complex"),
    "frame": ("realistic", "fantastical"),
    "dialogue_density": ("low", "moderate", "high"),
    "action_intensity": ("low", "moderate", "high"),
    "point_of_view": ("single", "multiple"),
    "character_focus": ("individual", "relationships", "ensemble"),
    "narrative_structure": ("linear", "nonlinear", "layered", "varied"),
    "story_treatment": ("straightforward", "complex", "unconventional", "varied"),
    "background_detail": ("sparse", "moderate", "rich"),
    "mood": ("light", "neutral", "dark"),
}

ACTION_UNITS = {
    "STAY_SILENT": 0,
    "PREFERENCE_ELICITATION": 1,
    "GUIDED_REVIEW": 1,
    "QUERY_REFORMULATION": 2,
    "PROCESS": 1,
}

# These schedules exercise every documented visible cost. They are not a
# second implementation of Fixed or Heuristic action-selection logic.
POLICY_ACTION_SCHEDULES = {
    "ALWAYS_SILENT": ("STAY_SILENT", "PROCESS", "PROCESS", "PROCESS"),
    "FIXED_PRIORITY_POLICY": (
        "PREFERENCE_ELICITATION", "GUIDED_REVIEW", "QUERY_REFORMULATION",
        "STAY_SILENT", "PROCESS", "PROCESS", "PROCESS",
    ),
    "HEURISTIC_ACTION_POLICY": (
        "PREFERENCE_ELICITATION", "GUIDED_REVIEW", "QUERY_REFORMULATION",
        "STAY_SILENT", "PROCESS", "PROCESS", "PROCESS",
    ),
}


def attention_cdf(budget):
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise ValueError("budget must be a non-negative integer")
    return Fraction(1) - GEOMETRIC_TAIL ** budget


def attention_budget_from_quantile(quantile):
    if not isinstance(quantile, Fraction) or not Fraction(0) <= quantile < 1:
        raise ValueError("quantile must be an exact value in [0, 1)")
    budget = 1
    while attention_cdf(budget) <= quantile:
        budget += 1
    return budget


def willingness(budget, cognitive_units):
    if not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be positive")
    if not isinstance(cognitive_units, int) or not 0 <= cognitive_units <= budget:
        raise ValueError("cognitive units must lie in [0, budget]")
    return max(Fraction(0), Fraction(1) - Fraction(cognitive_units, budget))


def architecture_a_scores(latent_preferences, visible_features, articulated):
    """Independent exact S_L/S_U/S_E implementation."""
    feature_count = len(FEATURE_DOMAINS)
    lower = upper = expected = 0
    for feature, domain in FEATURE_DOMAINS.items():
        preference = latent_preferences[feature]
        value = visible_features.get(feature)
        exact = feature in articulated and value not in {None, "unknown", "unresolved"}
        if exact:
            contribution = feature_count * int(value == preference)
            lower += contribution
            upper += contribution
            expected += contribution
        else:
            upper += feature_count
            expected += feature_count // len(domain)
    return {"S_L": lower, "S_U": upper, "S_E": expected}


def continuation_rng(user_realization_key):
    return random.Random(f"{user_realization_key}:process_continuation:v1")


def _fraction_record(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


def simulate_attention_cell(*, budget, seed, policy):
    """Return the reference ledger signature for one B/seed/policy cell."""
    actions = POLICY_ACTION_SCHEDULES[policy]
    cognitive_units = 0
    process_index = 0
    continuation_index = 0
    rng = continuation_rng(f"M7:{policy}:{seed}:B{budget}")
    records = []
    can_continue = True

    for action in actions:
        units = ACTION_UNITS[action]
        if not can_continue and action == "PROCESS":
            records.append({"action": action, "outcome": "NOT_AUTHORIZED"})
            continue
        if cognitive_units + units > budget:
            records.append({
                "action": action, "units": units, "outcome": "BLOCKED_W0",
                "cognitive_units": cognitive_units,
                "search_willingness": _fraction_record(willingness(budget, cognitive_units)),
            })
            if action == "PROCESS":
                can_continue = False
            continue

        cognitive_units += units
        record = {
            "action": action, "units": units, "outcome": "EXECUTED",
            "cognitive_units": cognitive_units,
            "search_willingness": _fraction_record(willingness(budget, cognitive_units)),
        }
        if action == "PROCESS":
            process_index += 1
            record["process_authorization"] = (
                "FIRST_PROCESS_GUARANTEED" if process_index == 1
                else "CONTINUATION_GRANTED"
            )
            continuation_index += 1
            current_willingness = willingness(budget, cognitive_units)
            if current_willingness == 0:
                continuation = {
                    "continuation_index": continuation_index,
                    "continuation_draw": None, "response": "NO", "deterministic": True,
                }
                can_continue = False
            else:
                draw = rng.random()
                can_continue = draw < current_willingness
                continuation = {
                    "continuation_index": continuation_index,
                    "continuation_draw": draw,
                    "response": "YES" if can_continue else "NO", "deterministic": False,
                }
            record["continuation"] = continuation
        records.append(record)

    return {
        "policy": policy, "seed": seed, "attention_budget": budget,
        "records": records, "final_cognitive_units": cognitive_units,
        "final_search_willingness": _fraction_record(willingness(budget, cognitive_units)),
    }
