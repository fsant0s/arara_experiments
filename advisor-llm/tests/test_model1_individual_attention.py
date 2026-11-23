"""Executable M5 contract: private geometric attention realization."""

from fractions import Fraction
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from user import (
    User,
    attention_budget_from_quantile,
    attention_cdf,
    attention_quantile,
    attention_stratum_for_seed,
    quantile_record,
)
from advisor.advisor_context import build_advisor_context
from session import _apply_interaction_effort, _initial_session_state


def test_geometric_quantile_boundaries_and_mean_parameterization():
    assert attention_budget_from_quantile(Fraction(0)) == 1
    assert attention_budget_from_quantile(attention_cdf(1)) == 2
    assert attention_cdf(1) == Fraction(1, 24)


def test_three_replications_cover_the_three_prespecified_strata():
    seeds = [42, 43, 44]
    assigned = [
        attention_stratum_for_seed(request_key="request", seed=seed, seeds=seeds)
        for seed in seeds
    ]
    assert set(assigned) == {"T1", "T2", "T3"}


def test_frozen_capacity_restores_and_random_streams_are_separate():
    first = User(user_realization_key="episode", attention_stratum="T2")
    restored = User(
        user_realization_key="episode",
        attention_stratum="T2",
        attention_budget=first.attention_budget,
        attention_budget_quantile_record=quantile_record(
            first.attention_budget_quantile
        ),
    )
    assert restored.attention_budget == first.attention_budget
    assert restored.attention_budget_quantile == first.attention_budget_quantile
    assert first.continuation_rng.random() != first.abandonment_rng.random()


def test_quantile_is_deterministic_within_its_stratum():
    assert attention_quantile(user_realization_key="e", stratum="T1") == attention_quantile(
        user_realization_key="e", stratum="T1"
    )


def test_capacity_drives_exact_willingness_and_stays_private():
    user = User(
        user_realization_key="attention-ledger",
        attention_stratum="UNSTRATIFIED",
        attention_budget=3,
        attention_budget_quantile_record={"numerator": 47, "denominator": 576},
    )
    user.start_session()
    state = _initial_session_state("Recommend a book.", {}, user)
    _apply_interaction_effort(state, 2)
    assert state["search_willingness"] == 1 / 3
    _apply_interaction_effort(state, 1)
    assert state["search_willingness"] == 0.0
    context = build_advisor_context(state, user)
    rendered = repr(context)
    for private_name in (
        "attention_budget_quantile",
        "attention_budget",
        "cognitive_units",
        "search_willingness",
    ):
        assert private_name not in rendered
