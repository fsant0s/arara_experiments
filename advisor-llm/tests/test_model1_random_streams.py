"""M8: private continuation and abandonment streams remain independent."""

import json
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.advisor_context import build_advisor_context
from feature_space import FEATURE_DOMAINS
from session import _initial_session_state, run_user_decisions
from user import User, attention_cdf
from scripts.render_selector_trace import public_value


def _user(key="m8-user"):
    user = User(
        latent_preferences={feature: domain[0] for feature, domain in FEATURE_DOMAINS.items()},
        user_realization_key=key,
        attention_stratum="UNSTRATIFIED",
        attention_budget=24,
        attention_budget_quantile_record={
            "numerator": attention_cdf(23).numerator,
            "denominator": attention_cdf(23).denominator,
        },
    )
    user.start_session()
    return user


def _unseen_exposure():
    return {
        "exposure_id": "E01",
        "book_id": "B01",
        "recommender_id": "R1",
        "rank": 1,
        "request_id": "Q01",
        "active": True,
        "seen": False,
        "visible_features": {},
        "violated_constraints": [],
    }


def test_abandonment_draws_never_shift_the_continuation_stream():
    baseline = _user("stream-isolation")
    perturbed = _user("stream-isolation")

    expected = [baseline.continuation_rng.random() for _ in range(4)]
    for _ in range(9):
        perturbed.abandonment_rng.random()
    actual = [perturbed.continuation_rng.random() for _ in range(4)]

    assert actual == expected


def test_continuation_record_is_private_indexed_and_contains_ledger_units():
    user = _user("continuation-record")
    state = _initial_session_state("Recommend a book.", {}, user)
    state.update({
        "initiative": "USER",
        "exposures": [_unseen_exposure()],
        "processing_block_active": True,
        "processing_opportunity_available": False,
    })

    with patch("session.next_user_action", side_effect=["PROCESS_CONTINUATION", "HORIZON_END"]):
        run_user_decisions(state, user, advisor_enabled=False)

    record = state["private_random_draw_history"]["process_continuation:v1"]
    assert len(record) == 1
    assert record[0]["index"] == 1
    assert record[0]["cognitive_units"] == state["cognitive_units"]
    assert record[0]["outcome"] in {"YES", "NO"}
    assert state["process_continuation_history"][0]["continuation_index"] == 1
    assert "private_random_draw_history" not in repr(build_advisor_context(state, user))
    assert "private_random_draw_history" not in public_value(state)


def test_abandonment_record_is_private_indexed_and_contains_ledger_units():
    user = _user("abandonment-record")
    state = _initial_session_state("Recommend a book.", {}, user)
    state.update({"initiative": "USER", "exposures": [_unseen_exposure()]})

    with (
        patch("session.next_user_action", return_value="USER_PAUSED"),
        patch("session.get_valid_actions", return_value=["STAY_SILENT"]),
    ):
        run_user_decisions(state, user, advisor_enabled=True)

    record = state["private_random_draw_history"]["abandonment:v1"]
    assert len(record) == 1
    assert record[0]["index"] == 1
    assert record[0]["draw"] == state["last_user_action_result"]["abandonment_draw"]
    assert record[0]["cognitive_units"] == state["cognitive_units"]
    assert record[0]["outcome"] == "NO"


def test_pre_post_distribution_report_confirms_decoupling_without_claiming_effect():
    report_path = ROOT / "analysis" / "arch_a_reference" / "m8_stream_distribution_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["comparison_scope"] == "random-stream marginals and consumption coupling only"
    assert report["golden_byte_identity_expected"] is False
    assert report["legacy_shared_decisions_stream"][
        "continuation_shift_rate_after_abandonment"
    ] == 1.0
    assert report["model1_independent_streams"][
        "continuation_shift_rate_after_abandonment"
    ] == 0.0

