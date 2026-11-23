"""M10: Model-1 artifacts have explicit versioning and private/public split."""

from copy import deepcopy
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.advisor_context import build_advisor_context
from feature_space import FEATURE_DOMAINS
from scripts.render_selector_trace import public_value
from session import _initial_session_state
from user import User, attention_cdf


def _user(*, key, pace, acceptance_k):
    user = User(
        latent_preferences={
            feature: (pace if feature == "pace" else domain[0])
            for feature, domain in FEATURE_DOMAINS.items()
        },
        user_realization_key=key,
        choice_acceptance_k=acceptance_k,
        attention_stratum="UNSTRATIFIED",
        attention_budget=24,
        attention_budget_quantile_record={
            "numerator": attention_cdf(23).numerator,
            "denominator": attention_cdf(23).denominator,
        },
    )
    user.start_session()
    return user


def _context_bytes(state, user):
    return json.dumps(
        build_advisor_context(state, user),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def test_private_model1_variation_is_invisible_until_a_public_preference_diverges():
    first = _user(key="privacy-a", pace="slow", acceptance_k=2)
    second = _user(key="privacy-b", pace="fast", acceptance_k=9)
    first_state = _initial_session_state("Recommend a thriller.", {}, first)
    second_state = _initial_session_state("Recommend a thriller.", {}, second)

    # Different latent preference, K, attention realization, stream history,
    # draw, and index are all private. None has yet induced a public fact.
    second_state.update({
        "attention_budget_quantile": {"numerator": 1, "denominator": 2},
        "attention_budget": 9,
        "cognitive_units": 7,
        "search_willingness": 2 / 9,
        "private_random_draw_history": {
            "process_continuation:v1": [{
                "stream": "process_continuation:v1",
                "index": 1,
                "draw": 0.7,
                "cognitive_units": 7,
                "outcome": "NO",
            }],
            "abandonment:v1": [],
        },
    })
    assert _context_bytes(first_state, first) == _context_bytes(second_state, second)

    # The first intentionally public divergence changes the context.
    second.reveal_preference("pace", "fast")
    assert _context_bytes(first_state, first) != _context_bytes(second_state, second)


def test_public_html_projection_removes_model1_private_ledger_but_keeps_raw_trace():
    private_trace = {
        "final_user_state": {
            "B": 24,
            "W": 0.5,
            "K": 6,
            "unarticulated_lambda": 0.25,
            "attention_budget_quantile": {"numerator": 1, "denominator": 2},
            "private_random_draw_history": {
                "process_continuation:v1": [{"draw": 0.25, "index": 1}],
            },
        },
        "visible": {"feedback": "SHORTLISTED"},
    }
    raw_copy = deepcopy(private_trace)
    projection = public_value(private_trace)

    assert private_trace == raw_copy
    rendered = json.dumps(projection, ensure_ascii=False, sort_keys=True)
    for private_name in (
        '"B"', '"W"', '"K"', "unarticulated_lambda",
        "attention_budget_quantile", "private_random_draw_history",
        "process_continuation:v1", '"draw"', '"index"',
    ):
        assert private_name not in rendered
    assert projection == {
        "final_user_state": {},
        "visible": {"feedback": "SHORTLISTED"},
    }
