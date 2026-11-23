"""Real session trajectories for blockers identified by the Fable audit.

They exercise production session transitions rather than synthetic state
dictionaries, so their passing status demonstrates the actual contract rather
than a helper-level approximation.
"""

import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_space import FEATURE_DOMAINS
from advisor.advisor_context import build_planner_context
from advisor.policy.guide_specialist import guide_intent_audit
from advisor.policy.llm_selector import PLANNER_SYSTEM_PROMPT
from session import (
    _initial_session_state,
    _reuse_current_recommender_response,
    _run_session_loop,
    _send_reformulated_request,
    _user_visible_state_fingerprint,
    run_advisor_decision,
    run_user_decisions,
)
from user import User


def make_user(*, revealed=None, acceptance_k=4):
    user = User(
        latent_preferences={
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        },
        choice_acceptance_k=acceptance_k,
    )
    user.start_session(revealed or {})
    return user


def book(book_id):
    return {
        "book_id": book_id,
        "title": book_id,
        "author": "Author",
        "features": {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        },
        "advisor_constraint_violations": [],
    }


def exposure(book_id, rank, *, seen=False):
    return {
        "exposure_id": f"E{rank:02d}",
        "book_id": book_id,
        "recommender_id": "R1",
        "request_id": "Q01",
        "rank": rank,
        "active": True,
        "seen": seen,
        "visible_features": {},
        "violated_constraints": [],
    }


def active_advisor_state(user):
    state = _initial_session_state("Recommend a book.", {}, user)
    state.update({
        "initiative": "ADVISOR",
        "books": [book("B01")],
        "exposures": [exposure("B01", 1)],
        "recommender_round": 1,
        "current_request_id": "Q01",
        "current_request_query": "Recommend a book.",
        "recommender_response_cache": {
            "Q0": {
                "recommender_outputs": [],
                "unavailable_recommender_outputs": [],
            },
        },
        "emitted_query_keys": ["Q0"],
        "recommender_outputs": [],
        "unavailable_recommender_outputs": [],
    })
    return state


class _StopAtPolicy(Exception):
    pass


class FableBlockerRegressionTests(unittest.TestCase):
    def test_b1_query_response_returns_initiative_to_user(self):
        """A visible Query must not create a second Advisor turn by itself."""
        pace = FEATURE_DOMAINS["pace"][0]
        user = make_user()
        state = active_advisor_state(user)
        # pace becomes public after Q0; otherwise D5 correctly makes its
        # finite Query key unavailable.
        user.reveal_preference("pace", pace)
        state["recommender_response_cache"][f"PREFERENCE:pace={pace}"] = {
            "recommender_outputs": [],
            "unavailable_recommender_outputs": [],
        }
        run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=lambda **_: {
                "action": "QUERY_REFORMULATION",
                "feature_id": "pace",
            },
            print_fn=lambda _: None,
        )
        _send_reformulated_request(state)
        _reuse_current_recommender_response(state)

        self.assertEqual(state["initiative"], "USER")
        self.assertIsNone(state.get("pending_query_key"))

    def test_b1_repeated_preference_answer_does_not_auto_chain_advisor(self):
        """Only a newly revealed preference is the K1 exception."""
        pace = FEATURE_DOMAINS["pace"][0]
        user = make_user(revealed={"pace": [pace]})
        state = _initial_session_state("Recommend a book.", {}, user)
        state["initiative"] = "ADVISOR"
        run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=lambda **_: {
                "action": "PREFERENCE_ELICITATION",
                "feature_id": "pace",
            },
            print_fn=lambda _: None,
        )

        self.assertFalse(state["last_action_result"]["preference_was_new"])
        self.assertEqual(state["initiative"], "USER")

    def test_t_k1_only_a_new_preference_response_reopens_advisor(self):
        """Every visible Advisor action returns User initiative except new ASK."""
        pace = FEATURE_DOMAINS["pace"][0]
        repeated_user = make_user(revealed={"pace": [pace]})
        repeated_state = active_advisor_state(repeated_user)
        run_advisor_decision(
            repeated_state,
            repeated_user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=lambda **_: {
                "action": "PREFERENCE_ELICITATION", "feature_id": "pace",
            },
            print_fn=lambda _: None,
        )
        self.assertEqual(repeated_state["initiative"], "USER")

        new_user = make_user()
        new_state = active_advisor_state(new_user)
        run_advisor_decision(
            new_state,
            new_user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=lambda **_: {
                "action": "PREFERENCE_ELICITATION", "feature_id": "pace",
            },
            print_fn=lambda _: None,
        )
        self.assertTrue(new_state["last_action_result"]["preference_was_new"])
        self.assertEqual(new_state["initiative"], "ADVISOR")

    def test_b2_first_q0_empty_request_is_labeled_user_stuck(self):
        """The first request after an empty Q0 must not lose its reason to None."""
        user = make_user()
        state = _initial_session_state("Recommend a book.", {}, user)
        state.update({
            "initiative": "USER",
            "current_request_id": "Q01",
            "current_request_query": "Recommend a book.",
            "recommender_outputs": [],
            "unavailable_recommender_outputs": [],
        })
        reasons = []

        def stop_policy(**kwargs):
            reasons.append(kwargs["request_reason"])
            raise _StopAtPolicy()

        with self.assertRaises(_StopAtPolicy):
            _run_session_loop(
                state,
                user,
                advisor_policy=stop_policy,
                print_fn=lambda _: None,
                initial_round_prepared=True,
            )

        self.assertEqual(reasons, ["USER_STUCK"])

    def test_b3_empty_guide_in_user_stuck_has_the_silence_consequence(self):
        """A valid but null Guide cannot bypass the same-state decline rule."""
        user = make_user()
        state = _initial_session_state("Recommend a book.", {}, user)
        state["initiative"] = "ADVISOR"
        run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=lambda **_: {
                "action": "GUIDED_REVIEW",
                "guide_order": [],
                "guide_feature_ids": {},
            },
            print_fn=lambda _: None,
        )
        result = run_user_decisions(state, user, advisor_enabled=True)

        self.assertEqual(result["status"], "ABANDONED")
        self.assertEqual(
            result["last_user_action_result"]["abandonment_reason"],
            "ADVISOR_DECLINED_WHILE_USER_STUCK",
        )

    def test_b3_emitted_query_is_structurally_unavailable_in_same_state(self):
        """A finite key cannot be replayed merely to alter a refusal state."""
        pace = FEATURE_DOMAINS["pace"][0]
        user = make_user()
        state = _initial_session_state("Recommend a book.", {}, user)
        user.reveal_preference("pace", pace)
        state.update({
            "initiative": "ADVISOR",
            "current_query": (
                "Recommend a book.\n\nWhen possible, prefer books with "
                f"pace={pace}."
            ),
            "current_query_key": f"PREFERENCE:pace={pace}",
            "recommender_response_cache": {
                f"PREFERENCE:pace={pace}": {
                    "recommender_outputs": [],
                    "unavailable_recommender_outputs": [],
                },
            },
            "recommender_outputs": [],
            "unavailable_recommender_outputs": [],
            "emitted_query_keys": [f"PREFERENCE:pace={pace}"],
        })
        observed = []
        run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=lambda **kwargs: (
                observed.append(kwargs) or {"action": "STAY_SILENT"}
            ),
            print_fn=lambda _: None,
        )
        self.assertNotIn("QUERY_REFORMULATION", observed[0]["valid_actions"])

    def test_t_k2_repeated_preference_in_user_stuck_has_silence_consequence(self):
        """A repeated ASK consumes effort but cannot evade fingerprint refusal."""
        pace = FEATURE_DOMAINS["pace"][0]
        user = make_user(revealed={"pace": [pace]})
        state = _initial_session_state("Recommend a book.", {}, user)
        state["initiative"] = "ADVISOR"
        run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=lambda **_: {
                "action": "PREFERENCE_ELICITATION", "feature_id": "pace",
            },
            print_fn=lambda _: None,
        )
        result = run_user_decisions(state, user, advisor_enabled=True)

        self.assertEqual(result["status"], "ABANDONED")
        self.assertEqual(
            result["last_user_action_result"]["abandonment_reason"],
            "ADVISOR_DECLINED_WHILE_USER_STUCK",
        )

    def test_t_k2_fingerprint_changes_for_disclosure_or_emitted_query_key(self):
        """Only a public state change can clear the same-state refusal."""
        user = make_user()
        state = active_advisor_state(user)
        original = _user_visible_state_fingerprint(state, user)

        state["canonical_disclosures"] = {"B01": {"pace": "slow"}}
        with_disclosure = _user_visible_state_fingerprint(state, user)
        self.assertNotEqual(original, with_disclosure)

        state["canonical_disclosures"] = {}
        state["emitted_query_keys"].append("PREFERENCE:pace=slow")
        with_emitted_key = _user_visible_state_fingerprint(state, user)
        self.assertNotEqual(original, with_emitted_key)

    def test_t_k2_alternating_emitted_queries_cannot_evade_user_stuck(self):
        """Changing rendered Query text cannot make an emitted key selectable."""
        pace = FEATURE_DOMAINS["pace"][0]
        mood = FEATURE_DOMAINS["mood"][0]
        user = make_user()
        pace_key = f"PREFERENCE:pace={pace}"
        mood_key = f"PREFERENCE:mood={mood}"
        state = _initial_session_state("Recommend a book.", {}, user)
        user.reveal_preference("pace", pace)
        user.reveal_preference("mood", mood)
        state.update({
            "initiative": "ADVISOR",
            "current_query": (
                "Recommend a book.\n\nWhen possible, prefer books with "
                f"mood={mood}."
            ),
            "current_query_key": mood_key,
            "emitted_query_keys": ["Q0", pace_key, mood_key],
            "recommender_response_cache": {
                pace_key: {
                    "recommender_outputs": [],
                    "unavailable_recommender_outputs": [],
                },
                mood_key: {
                    "recommender_outputs": [],
                    "unavailable_recommender_outputs": [],
                },
            },
            "recommender_outputs": [],
            "unavailable_recommender_outputs": [],
        })

        fingerprint_before = _user_visible_state_fingerprint(state, user)
        state["current_query"] = "A different rendering of the same Query."
        self.assertEqual(
            fingerprint_before,
            _user_visible_state_fingerprint(state, user),
        )
        observed = []
        run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=lambda **kwargs: (
                observed.append(kwargs) or {"action": "STAY_SILENT"}
            ),
            print_fn=lambda _: None,
        )
        self.assertNotIn("QUERY_REFORMULATION", observed[0]["valid_actions"])

    def test_t_k2_emitted_query_is_unavailable_after_choice_failed(self):
        """CHOICE_FAILED cannot replay a finite key without an unseen Book."""
        pace = FEATURE_DOMAINS["pace"][0]
        user = make_user()
        pace_key = f"PREFERENCE:pace={pace}"
        state = _initial_session_state("Recommend a book.", {}, user)
        user.reveal_preference("pace", pace)
        state.update({
            "initiative": "ADVISOR",
            "emitted_query_keys": ["Q0", pace_key],
            "recommender_response_cache": {
                pace_key: {
                    "recommender_outputs": [],
                    "unavailable_recommender_outputs": [],
                },
            },
        })

        observed = []
        run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="CHOICE_FAILED",
            advisor_policy=lambda **kwargs: (
                observed.append(kwargs) or {"action": "STAY_SILENT"}
            ),
            print_fn=lambda _: None,
        )
        self.assertNotIn("QUERY_REFORMULATION", observed[0]["valid_actions"])

    def test_t_k2_new_query_key_does_not_decline_before_it_is_sent(self):
        """A newly selected finite key is public before external materialization."""
        pace = FEATURE_DOMAINS["pace"][0]
        user = make_user()
        state = _initial_session_state("Recommend a book.", {}, user)
        user.reveal_preference("pace", pace)
        state.update({"initiative": "ADVISOR", "emitted_query_keys": ["Q0"]})

        run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=lambda **_: {
                "action": "QUERY_REFORMULATION", "feature_id": "pace",
            },
            print_fn=lambda _: None,
        )

        self.assertIsNone(state["advisor_declined_state"])
        self.assertEqual(
            state["pending_query_key"],
            f"PREFERENCE:pace={pace}",
        )

    def test_query_is_absent_from_policy_menu_without_exact_preference(self):
        """Q0 is prepared by the environment, never a parameterless policy action."""
        user = make_user()
        state = active_advisor_state(user)
        observed = []

        def policy(**kwargs):
            observed.append(kwargs)
            return {"action": "STAY_SILENT"}

        run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=policy,
            print_fn=lambda _: None,
        )

        self.assertNotIn("QUERY_REFORMULATION", observed[0]["valid_actions"])
        self.assertNotIn(
            "QUERY_REFORMULATION",
            [card["action"] for card in observed[0]["advisor_context"]["action_cards"]],
        )

    def test_query_menu_and_card_accept_only_exact_public_feature(self):
        """A policy Query has one finite feature parameter, never Q0."""
        pace = FEATURE_DOMAINS["pace"][0]
        user = make_user()
        state = active_advisor_state(user)
        user.reveal_preference("pace", pace)
        observed = []

        def policy(**kwargs):
            observed.append(kwargs)
            return {"action": "STAY_SILENT"}

        run_advisor_decision(
            state,
            user,
            "RECOMMENDER_RESPONSE",
            advisor_policy=policy,
            print_fn=lambda _: None,
        )

        self.assertIn("QUERY_REFORMULATION", observed[0]["valid_actions"])
        query_card = next(
            card for card in observed[0]["advisor_context"]["action_cards"]
            if card["action"] == "QUERY_REFORMULATION"
        )
        self.assertEqual(
            query_card["parameters"]["feature_id"]["allowed_values"],
            ["pace"],
        )

    def test_d11_query_candidate_set_remains_permitted_when_queue_is_empty(self):
        """D11.1: a public CANDIDATE_SET state must not be vetoed by wording."""
        pace = FEATURE_DOMAINS["pace"][0]
        user = make_user()
        state = _initial_session_state("Recommend a book.", {}, user)
        # This becomes public after Q0, so its finite Query key is eligible.
        user.reveal_preference("pace", pace)
        state["initiative"] = "ADVISOR"
        observed = []

        def capture_context(**kwargs):
            observed.append(kwargs["advisor_context"])
            return {"action": "STAY_SILENT"}

        run_advisor_decision(
            state,
            user,
            "USER_REQUEST",
            request_reason="USER_STUCK",
            advisor_policy=capture_context,
            print_fn=lambda _: None,
        )

        self.assertIn(
            "QUERY_REFORMULATION",
            [card["action"] for card in observed[0]["action_cards"]],
        )
        self.assertEqual(
            observed[0]["session"]["user_transition"]
            ["processing_feasibility"]["has_unseen_books"],
            False,
        )
        self.assertTrue(
            observed[0]["session"]["user_transition"]
            ["processing_feasibility"]["horizon_allows_query_then_processing"]
        )
        # Query is withdrawn from the experiment arms, so the Planner prompt
        # no longer offers it; the session mechanics above stay available.
        self.assertNotIn("QUERY_REFORMULATION", PLANNER_SYSTEM_PROMPT)

    def test_d11_query_rule_uses_the_real_public_planner_context(self):
        """D11.3: private attention cannot alter Query's Planner input."""
        pace = FEATURE_DOMAINS["pace"][0]
        rendered_contexts_by_reason = {}

        for request_reason in ("USER_STUCK", "CHOICE_FAILED"):
            for private_willingness in (1.0, 0.0):
                user = make_user()
                state = _initial_session_state("Recommend a book.", {}, user)
                # This exact preference is public after Q0 and therefore makes
                # one finite Query key executable. No Book remains in the queue.
                user.reveal_preference("pace", pace)
                state["initiative"] = "ADVISOR"
                if private_willingness == 0.0:
                    state["cognitive_units"] = state["attention_budget"]
                observed = []

                def capture_context(**kwargs):
                    observed.append(kwargs["advisor_context"])
                    return {"action": "STAY_SILENT"}

                run_advisor_decision(
                    state,
                    user,
                    "USER_REQUEST",
                    request_reason=request_reason,
                    advisor_policy=capture_context,
                    print_fn=lambda _: None,
                )
                if private_willingness == 0.0:
                    self.assertEqual(observed, [])
                    self.assertEqual(
                        state["evaluation_events"][-1]["type"],
                        "ADVISOR_TURN_BLOCKED",
                    )
                    continue
                planner_context = build_planner_context(observed[0])
                query_card = next(
                    card for card in planner_context["action_cards"]
                    if card["action"] == "QUERY_REFORMULATION"
                )
                self.assertEqual(
                    query_card["parameters"]["feature_id"]["allowed_values"],
                    ["pace"],
                )
                self.assertFalse(
                    planner_context["session"]["user_transition"]
                    ["processing_feasibility"]["has_unseen_books"]
                )
                self.assertTrue(
                    planner_context["session"]["user_transition"]
                    ["processing_feasibility"]
                    ["horizon_allows_query_then_processing"]
                )
                self.assertTrue(
                    query_card["consequence_projection"]
                    ["processing_if_candidate_arrives"]
                    ["horizon_allows_query_then_processing"]
                )
                rendered_contexts_by_reason[request_reason] = json.dumps(
                    planner_context,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )

        for rendered_context in rendered_contexts_by_reason.values():
            for private_field in (
                "search_willingness",
                "choice_acceptance_k",
                "choice_acceptance_reserve",
                "latent_preferences",
                "draw",
                "seed",
            ):
                self.assertNotIn(private_field, rendered_context)

    def test_d11_reveal_new_facts_rejects_avoidable_confirmations(self):
        """D11.1: a Guide cannot call three public confirmations useful facts."""
        pace = "pace"
        alternate_features = [
            feature_id for feature_id in FEATURE_DOMAINS if feature_id != pace
        ]
        book_ids = ["B01", "B02", "B03"]
        context = {
            "current_process_queue": list(book_ids),
            "eligible_books": [
                {
                    "book_id": book_id,
                    "disclosure_feature_ids": [pace, *alternate_features],
                    "canonical_features": {pace: "slow"},
                    "recommender_feature_claims": [{pace: "slow"}],
                }
                for book_id in book_ids
            ],
        }
        result = guide_intent_audit(
            {"objective": "REVEAL_NEW_FACTS"},
            {
                "guide_order": list(book_ids),
                "guide_feature_ids": {book_id: pace for book_id in book_ids},
            },
            context,
        )

        self.assertEqual(result["status"], "SATISFIABLE_NOT_SATISFIED")
        self.assertEqual(result["avoidable_confirmation_count"], 3)

    def test_r1_real_choose_passage_has_the_fourth_terminal_reason(self):
        """A chosen book with unread queue remaining is USER_STOPPED_AFTER_CHOICE."""
        user = make_user(acceptance_k=0)
        user.update_book_evidence("B01", dict(user.latent_preferences))
        user.evaluate_book("B01")
        state = _initial_session_state("Recommend a book.", {}, user)
        state.update({
            "initiative": "USER",
            "books": [book("B01"), book("B02")],
            "exposures": [
                exposure("B01", 1, seen=True),
                exposure("B02", 2, seen=False),
            ],
        })

        result = run_user_decisions(state, user, advisor_enabled=False)
        terminal = next(
            event["data"]
            for event in result["evaluation_events"]
            if event["type"] == "SESSION_ENDED"
        )
        self.assertEqual(result["status"], "CHOSEN")
        self.assertEqual(
            terminal["choice_terminal_reason"],
            "USER_STOPPED_AFTER_CHOICE",
        )


if __name__ == "__main__":
    unittest.main()
