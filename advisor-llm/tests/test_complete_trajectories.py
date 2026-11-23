import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from advisor.advisor_context import build_advisor_context
from advisor.policy.fixed_priority import select_fixed_priority_action
from feature_space import FEATURE_DOMAINS
from session import (
    _initial_session_state,
    run_advisor_after_item_detail,
    run_advisor_decision,
    run_user_decisions,
)
from user import User


def make_user(revealed=None):
    user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
    normalized = {
        feature: value if isinstance(value, list) else [value]
        for feature, value in (revealed or {}).items()
    }
    user.start_session(normalized)
    return user


def make_book(book_id, *, pace=None):
    features = {
        feature: values[0]
        for feature, values in FEATURE_DOMAINS.items()
    }
    if pace is not None:
        features["pace"] = pace
    return {
        "book_id": book_id,
        "title": book_id,
        "author": "Author",
        "features": features,
        "advisor_constraint_violations": [],
    }


def make_exposure(book_id, rank=1, *, seen=False, visible_features=None):
    return {
        "exposure_id": f"E{rank:02d}",
        "book_id": book_id,
        "recommender_id": "R1",
        "rank": rank,
        "request_id": "Q01",
        "active": True,
        "seen": seen,
        "visible_features": dict(visible_features or {}),
        "violated_constraints": [],
    }


def base_state(query_constraints=None, user=None):
    user = user or make_user()
    return _initial_session_state(
        "Recommend a book.",
        query_constraints or {},
        user,
    )


class CompleteTrajectoryTests(unittest.TestCase):
    def test_empty_queue_with_attention_exposes_query_capacity_without_promise(self):
        user = make_user(revealed={"pace": "fast"})
        state = _initial_session_state(
            "Recommend a book.",
            {"genre": "mystery"},
            user,
        )
        state.update({
            "books": [],
            "exposures": [],
            "search_willingness": 1.0,
            "incorporated_query_context": {
                "constraints": {},
                "revealed_preferences": {},
            },
        })
        context = build_advisor_context(state, user)
        projection = next(
            card["consequence_projection"]
            for card in context["action_cards"]
            if card["action"] == "QUERY_REFORMULATION"
        )
        self.assertTrue(projection["public_context_available"])
        self.assertTrue(projection["processing_if_candidate_arrives"]["possible"])
        self.assertEqual(
            projection["new_candidates"]["status"],
            "unknown",
        )

    def test_empty_queue_without_attention_does_not_promise_processing(self):
        user = make_user(revealed={"pace": FEATURE_DOMAINS["pace"][0]})
        state = _initial_session_state("Recommend a book.", {}, user)
        user.reveal_preference("mood", FEATURE_DOMAINS["mood"][0])
        state.update({"books": [], "exposures": [], "search_willingness": 0.0})
        context = build_advisor_context(state, user)
        self.assertEqual(
            next(
                card["consequence_projection"]
                for card in context["action_cards"]
                if card["action"] == "QUERY_REFORMULATION"
            )["processing_if_candidate_arrives"]["possible"],
            "conditional",
        )

    def test_silence_with_processable_queue_returns_user_to_processing(self):
        user = make_user()
        state = base_state(user=user)
        state.update({
            "initiative": "ADVISOR",
            "books": [make_book("B01")],
            "exposures": [make_exposure("B01")],
        })
        run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {"action": "STAY_SILENT"},
            print_fn=lambda _: None,
        )
        result = run_user_decisions(state, user, advisor_enabled=False)
        self.assertTrue(any(
            event["type"] == "EXPOSURE_PROCESSED"
            for event in result["evaluation_events"]
        ))

    def test_choose_opening_integrates_pending_facts_and_fixes_candidates(self):
        user = make_user()
        user.choice_acceptance_k = 10
        user.update_book_evidence(
            "B01", {"pace": user.latent_preferences["pace"]}
        )
        user.evaluate_book("B01")
        pending_feature = "storyline"
        pending_value = next(
            value for value in FEATURE_DOMAINS[pending_feature]
            if value != user.latent_preferences[pending_feature]
        )
        state = base_state(user=user)
        state.update({
            "initiative": "USER",
            "books": [make_book("B01")],
            "exposures": [make_exposure("B01", seen=True)],
            "canonical_disclosures": {"B01": {pending_feature: pending_value}},
        })

        result = run_user_decisions(state, user, advisor_enabled=True)

        opening = next(
            event["data"] for event in result["evaluation_events"]
            if event["type"] == "CHOOSE_OPENED"
        )
        self.assertEqual(opening["fixed_candidate_book_ids"], ["B01"])
        self.assertEqual(
            opening["integrations"][0]["new_visible_evidence"],
            {pending_feature: pending_value},
        )
        preference_event = next(
            event["data"] for event in result["evaluation_events"]
            if (
                event["type"] == "USER_PREFERENCES_REVEALED"
                and event["data"]["origin"] == "CHOOSE_OPENING"
            )
        )
        self.assertEqual(
            preference_event["preferences"],
            {pending_feature: user.latent_preferences[pending_feature]},
        )
        self.assertGreater(opening["cognitive_units"], 0)
        self.assertEqual(result["initiative"], "ITEM_DETAIL")

    def test_uncertain_choice_without_advisor_is_forced_without_detail(self):
        user = make_user()
        user.choice_acceptance_k = 10
        visible = {
            feature: user.latent_preferences[feature]
            for feature in list(FEATURE_DOMAINS)[:10]
        }
        user.update_book_evidence("B01", visible)
        user.evaluate_book("B01")
        state = base_state(user=user)
        state.update({
            "initiative": "USER",
            "books": [make_book("B01")],
            "exposures": [make_exposure("B01", seen=True)],
        })

        result = run_user_decisions(state, user, advisor_enabled=False)

        attempt = next(
            event["data"]["attempts"][0]
            for event in result["evaluation_events"]
            if event["type"] == "CHOICE_ATTEMPTED"
        )
        self.assertEqual(
            attempt["choice_evidence_status"],
            "FORCED_NO_CHANNEL",
        )
        self.assertFalse(any(
            event["type"] == "ITEM_DETAIL_DECIDED"
            for event in result["evaluation_events"]
        ))

    def test_choice_failed_and_silence_records_terminal_cause(self):
        user = make_user()
        features = dict(user.latent_preferences)
        features["pace"] = next(
            value for value in FEATURE_DOMAINS["pace"]
            if value != user.latent_preferences["pace"]
        )
        user.update_book_evidence("B01", features)
        user.evaluate_book("B01")
        user.choice_acceptance_k = 11
        state = base_state(user=user)
        state.update({
            "initiative": "USER",
            "books": [make_book("B01")],
            "exposures": [make_exposure(
                "B01", seen=True, visible_features=features,
            )],
        })
        result = run_user_decisions(state, user, advisor_enabled=True)
        result = run_advisor_decision(
            result,
            user,
            "USER_REQUEST",
            request_reason="CHOICE_FAILED",
            advisor_policy=lambda **_: {"action": "STAY_SILENT"},
            print_fn=lambda _: None,
        )
        self.assertEqual(result["status"], "ABANDONED")
        self.assertEqual(
            result["last_action_result"]["abandonment_reason"],
            "ADVISOR_DECLINED_AFTER_CHOICE_FAILED_NO_UNSEEN",
        )

    def test_guide_order_facts_queue_and_trace_agree(self):
        user = make_user(revealed={"pace": "fast"})
        state = base_state(user=user)
        state.update({
            "initiative": "ADVISOR",
            "books": [make_book("B01", pace="slow"), make_book("B02", pace="fast")],
            "exposures": [make_exposure("B01", 1), make_exposure("B02", 2)],
        })
        run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": ["B02", "B01"],
                "guide_feature_ids": {"B01": "pace", "B02": "pace"},
            },
            print_fn=lambda _: None,
        )
        run_user_decisions(state, user, advisor_enabled=False)
        applied = next(
            event["data"] for event in state["evaluation_events"]
            if event["type"] == "GUIDED_REVIEW_ORDER_APPLIED"
        )
        self.assertEqual(applied["ordered_book_ids"], ["B02", "B01"])
        self.assertEqual(applied["first_processed_book_id"], "B02")

    def test_exhausted_attention_never_processes_new_book(self):
        user = make_user()
        state = base_state(user=user)
        state.update({
            "initiative": "ADVISOR",
            "books": [make_book("B01")],
            "exposures": [make_exposure("B01")],
            "cognitive_units": user.attention_budget,
            "behavior_parameters": {
                "episode_horizon_steps": 45,
                "abandonment_reference_steps": 70,
                "abandonment_scale": 1.0,
            },
        })
        run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "GUIDED_REVIEW",
                "feature_id": "",
                "guide_order": ["B01"],
                "guide_feature_ids": {"B01": "pace"},
            },
            print_fn=lambda _: None,
        )
        result = run_user_decisions(state, user, advisor_enabled=False)
        self.assertEqual(result["status"], "ABANDONED")
        self.assertEqual(
            result["last_user_action_result"]["abandonment_reason"],
            "USER_ATTENTION_EXHAUSTED",
        )
        self.assertFalse(any(
            event["type"] == "EXPOSURE_PROCESSED"
            for event in result["evaluation_events"]
        ))

    def test_choice_at_exhausted_attention_is_marked_without_changing_choice(self):
        user = make_user()
        features = dict(user.latent_preferences)
        user.update_book_evidence("B01", features)
        user.evaluate_book("B01")
        user.choice_acceptance_k = 0
        state = base_state(user=user)
        state.update({
            "initiative": "USER",
            "books": [make_book("B01")],
            "exposures": [make_exposure(
                "B01", seen=True, visible_features=features,
            )],
            "cognitive_units": user.attention_budget,
        })

        result = run_user_decisions(state, user, advisor_enabled=False)

        choice = next(
            event for event in result["evaluation_events"]
            if event["type"] == "CHOICE_ATTEMPTED"
        )
        self.assertTrue(
            choice["data"]["forced_by_attention_exhaustion"]
        )
        self.assertEqual(result["status"], "CHOSEN")

    def test_uncertain_choice_requests_multiple_distinct_details_until_resolved(self):
        user = make_user()
        user.choice_acceptance_k = 10
        unknown = {"characterization", "storyline"}
        visible = {
            feature: user.latent_preferences[feature]
            for feature in FEATURE_DOMAINS
            if feature not in unknown
        }
        canonical = dict(user.latent_preferences)
        for feature in unknown:
            canonical[feature] = next(
                value for value in FEATURE_DOMAINS[feature]
                if value != user.latent_preferences[feature]
            )
        user.update_book_evidence("B01", visible)
        user.evaluate_book("B01")
        state = base_state(user=user)
        state.update({
            "initiative": "USER",
            "books": [{
                **make_book("B01"),
                "features": canonical,
            }],
            "exposures": [make_exposure(
                "B01", seen=True, visible_features=visible,
            )],
        })

        state = run_user_decisions(state, user, advisor_enabled=True)
        self.assertEqual(state["initiative"], "ITEM_DETAIL")
        state = run_advisor_after_item_detail(
            state, user, advisor_policy=select_fixed_priority_action,
        )
        first_feature = state["item_detail_history"][-1]["feature"]
        detail_preference_event = next(
            event["data"] for event in state["evaluation_events"]
            if (
                event["type"] == "USER_PREFERENCES_REVEALED"
                and event["data"]["origin"] == "ITEM_DETAIL"
            )
        )
        self.assertEqual(
            detail_preference_event["preferences"],
            {first_feature: user.latent_preferences[first_feature]},
        )

        state = run_user_decisions(state, user, advisor_enabled=True)
        self.assertEqual(state["initiative"], "ITEM_DETAIL")
        state = run_advisor_after_item_detail(
            state, user, advisor_policy=select_fixed_priority_action,
        )
        second_feature = state["item_detail_history"][-1]["feature"]
        self.assertNotEqual(first_feature, second_feature)

        state = run_user_decisions(state, user, advisor_enabled=True)
        attempts = [
            event["data"]["attempts"][0]
            for event in state["evaluation_events"]
            if event["type"] == "CHOICE_ATTEMPTED"
        ]
        self.assertEqual(
            [attempt["response"] for attempt in attempts],
            ["UNCERTAIN", "UNCERTAIN", "NO"],
        )
        self.assertEqual(user.book_states["B01"]["status"], "SET_ASIDE")
        self.assertEqual(state["last_user_action"], "CHOICE_FAILED")


if __name__ == "__main__":
    unittest.main()
