"""Guide → PROCESS invariant: an empty Guide installs no public order.

Regression for the first Goodreads development run (FIXED_PRIORITY_POLICY,
goodreads-24685382-rep-1, seed 42): Q0 had no usable Book, FIXED asked about
pace, then guided the empty queue, then queried pace; the next PROCESS raised
"GUIDED_REVIEW must be followed by processing its ordered queue".
"""

from contextlib import contextmanager
from copy import deepcopy
from fractions import Fraction
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.policy import (
    select_always_silent_action,
    select_fixed_priority_action,
    select_heuristic_action,
    select_uniform_valid_action,
)
from advisor.policy.llm_selector import select_llm_advisor_action
from config import USER_BEHAVIOR_PARAMETERS
from experiment import create_episode
from experiment.artifacts import MODEL1_SNAPSHOT_CONTRACT
from experiment.runner import execute_condition
from experiment.snapshot import environment_version
from feature_space import FEATURE_DOMAINS
from metrics import calculate_condition_metrics, calculate_run_metrics
from session import (
    _initial_session_state,
    run_advisor_decision,
    run_prepared_episode,
    run_user_decisions,
)
from user import PREFERENCE_GENERATION, User

SPEC = importlib.util.spec_from_file_location(
    "render_selector_trace", ROOT / "scripts" / "render_selector_trace.py"
)
RENDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RENDER)


LATENT = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
# The recorded episode's private attention realization (stratum T2, B=13).
RECORDED_QUANTILE = {
    "numerator": 1384432884707067797783161420500845729000098478960701,
    "denominator": 3459808481836975826741468794692706816646945068548096,
}


def no_network(*_, **__):
    raise AssertionError("offline test attempted a network connection")


def round_book(book_id, rank):
    return {
        "book_id": book_id,
        "title": f"Book {book_id}",
        "author": f"Author {book_id}",
        "features": dict(LATENT),
        "advisor_constraint_violations": [],
        "exposures": [{
            "exposure_id": f"E{book_id[1:]}",
            "book_id": book_id,
            "recommender_id": "R1",
            "request_id": "Q02",
            "rank": rank,
            "active": True,
            "seen": False,
            "visible_features": {},
        }],
    }


ROUND_BOOKS = [round_book(f"B0{index}", index) for index in range(1, 4)]


def empty_q0_episode():
    """The recorded situation: Q0 produced no usable Book."""
    initialization = {
        feature: {
            "feature": feature,
            "source": "PREPARED",
            "allowed_values": list(values),
            "historical_books": [],
            "counts": {value: 0 for value in values},
            "probabilities": {value: 1 / len(values) for value in values},
            "sampled_value": LATENT[feature],
            "seed": 42,
        }
        for feature, values in FEATURE_DOMAINS.items()
    }
    return create_episode(
        episode_id="goodreads-24685382-rep-1",
        source={
            "dataset": "GOODREADS",
            "record_id": "24685382",
            "author_id": None,
            "request_date": None,
        },
        request={
            "query": "Recommend a book like The Hollows.",
            "recipient": "SELF",
            "constraints": {},
            "constraint_evidence": {},
            "initially_revealed_preferences": {},
            "initially_incorporated_preferences": {},
        },
        replication={"replication_id": 1, "seed": 42},
        user={
            "profile_id": "GOODREADS:24685382",
            "eligible_prior_history": [],
            "latent_preferences": dict(LATENT),
            "preference_initialization": initialization,
            "preference_generation": PREFERENCE_GENERATION,
            "choice_acceptance_k": 6,
            "attention_stratum": "T2",
            "attention_budget_quantile": dict(RECORDED_QUANTILE),
            "attention_budget": 13,
        },
        initial_environment={"recommender_outputs": [], "books": [], "exposures": []},
        configuration={
            "simulation_contract": MODEL1_SNAPSHOT_CONTRACT,
            "models": {"USER": "provider/user-model"},
            "parameters": {"user_behavior": USER_BEHAVIOR_PARAMETERS},
            "code_revision": "test",
            "environment_version": environment_version(),
        },
    )


@contextmanager
def offline_environment():
    """Every Query round returns ROUND_BOOKS; any network access fails."""
    with (
        patch("socket.socket.connect", no_network),
        patch(
            "session.run_recommenders",
            side_effect=lambda *_, **__: [{
                "recommender_id": "R1",
                "model": "provider/model",
                "response": "Book B01 by Author B01; Book B02 by Author B02; Book B03 by Author B03.",
            }],
        ),
        patch(
            "session.extract_recommendation_batch",
            side_effect=lambda *_, **__: {"books": deepcopy(ROUND_BOOKS)},
        ),
        patch("session._profile_books", side_effect=lambda books, *_, **__: books),
    ):
        yield


def _query_cycle():
    """The Fixed cycle before Query was withdrawn; these tests need its Query."""
    cycle = []
    for feature_id in FEATURE_DOMAINS:
        cycle.extend((
            ("PREFERENCE_ELICITATION", feature_id),
            ("GUIDED_REVIEW", ""),
            ("QUERY_REFORMULATION", ""),
            ("STAY_SILENT", ""),
        ))
    return tuple(cycle)


@contextmanager
def query_enabled_fixed_cycle():
    with (
        patch("advisor.policy.fixed_priority.FIXED_SEQUENCE", _query_cycle()),
        patch("experiment.runner.ADVISOR_QUERY_REFORMULATION_ENABLED", True),
    ):
        yield


def run_offline_episode(advisor_policy):
    with offline_environment(), query_enabled_fixed_cycle():
        return run_prepared_episode(
            empty_q0_episode(),
            advisor_policy=advisor_policy,
            print_fn=lambda _: None,
        )


def events(state, event_type):
    return [event["data"] for event in state["evaluation_events"] if event["type"] == event_type]


def advisor_actions(state):
    return [
        (data["action"], data.get("feature_id", ""), data.get("trigger_type"))
        for data in events(state, "ADVISOR_ACTION_SELECTED")
    ]


class RecordedTrajectoryTests(unittest.TestCase):
    def test_recorded_fixed_trajectory_processes_after_an_empty_guide(self):
        state = run_offline_episode(select_fixed_priority_action)

        self.assertEqual(advisor_actions(state)[:3], [
            ("PREFERENCE_ELICITATION", "pace", "USER_REQUEST"),
            ("GUIDED_REVIEW", "", "PREFERENCE_RESPONSE"),
            ("QUERY_REFORMULATION", "pace", "USER_REQUEST"),
        ])
        self.assertEqual(len(events(state, "GUIDED_REVIEW_EMPTY")), 1)
        self.assertTrue(all(data["ordered_book_ids"] for data in events(state, "GUIDED_REVIEW_ORDER_CREATED")))
        first_process = next(
            data for data in events(state, "USER_ACTION_SELECTED") if data["action"] == "PROCESS"
        )
        self.assertEqual(Fraction(first_process["search_willingness"]).limit_denominator(13), Fraction(9, 13))
        self.assertIn(state["status"], {"CHOSEN", "ABANDONED", "HORIZON_END"})


class EmptyGuideTests(unittest.TestCase):
    def test_empty_guide_creates_no_order_and_stays_visible_in_the_trace(self):
        user = User(dict(LATENT), choice_acceptance_k=6)
        user.start_session()
        state = _initial_session_state("Recommend a book.", {}, user)
        state["initiative"] = "ADVISOR"

        run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "GUIDED_REVIEW", "feature_id": "",
                "guide_order": [], "guide_feature_ids": {},
            },
            print_fn=lambda _: None,
        )

        self.assertIsNone(state["guided_review_order"])
        self.assertEqual(state.get("guided_review_history", []), [])
        self.assertEqual(events(state, "GUIDED_REVIEW_ORDER_CREATED"), [])
        empty = next(
            event for event in state["evaluation_events"] if event["type"] == "GUIDED_REVIEW_EMPTY"
        )
        self.assertFalse(empty["data"]["order_created"])
        self.assertEqual(empty["data"]["guide_instance_id"], f"GUIDE-{empty['event_id']}")
        completed = events(state, "ADVISOR_ACTION_COMPLETED")[-1]
        self.assertEqual(completed["action"], "GUIDED_REVIEW")
        self.assertEqual(completed["guide_instance_id"], empty["data"]["guide_instance_id"])
        self.assertIn("GUIDED_REVIEW_EMPTY", RENDER.render_nonvisible_event(empty))

    def test_empty_guide_keeps_the_order_in_force(self):
        user = User(dict(LATENT), choice_acceptance_k=6)
        user.start_session()
        state = _initial_session_state("Recommend a book.", {}, user)
        books = [round_book("B01", 1)]
        books[0]["exposures"][0]["seen"] = True
        state.update({
            "books": books,
            "exposures": books[0]["exposures"],
            "guided_review_order": ["B01"],
            "initiative": "ADVISOR",
        })

        run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "GUIDED_REVIEW", "feature_id": "",
                "guide_order": [], "guide_feature_ids": {},
            },
            print_fn=lambda _: None,
        )

        self.assertEqual(state["guided_review_order"], ["B01"])
        self.assertEqual(events(state, "GUIDED_REVIEW_ORDER_CREATED"), [])
        self.assertEqual(len(events(state, "GUIDED_REVIEW_EMPTY")), 1)

    def test_non_empty_guide_keeps_its_event_and_history_shape(self):
        user = User(dict(LATENT), choice_acceptance_k=6)
        user.start_session()
        state = _initial_session_state("Recommend a book.", {}, user)
        books = [round_book("B01", 1), round_book("B02", 2)]
        state.update({
            "recommender_round": 1,
            "books": books,
            "exposures": [book["exposures"][0] for book in books],
            "initiative": "ADVISOR",
        })

        run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "GUIDED_REVIEW", "feature_id": "",
                "guide_order": ["B02", "B01"],
                "guide_feature_ids": {"B02": "pace", "B01": "pace"},
            },
            print_fn=lambda _: None,
        )

        created = next(
            event for event in state["evaluation_events"] if event["type"] == "GUIDED_REVIEW_ORDER_CREATED"
        )
        self.assertEqual(list(created["data"]), [
            "previous_ordered_book_ids", "ordered_book_ids", "guide_feature_ids", "disclosures",
            "new_canonical_disclosure_book_ids", "evidence_version", "guide_instance_id",
        ])
        self.assertEqual(created["data"]["ordered_book_ids"], ["B02", "B01"])
        self.assertEqual(list(state["guided_review_history"][-1]), [
            "ordered_book_ids", "guide_feature_ids", "previous_ordered_book_ids", "evidence_version",
            "application_count", "guide_instance_id", "created_event_id",
        ])
        self.assertEqual(state["guided_review_history"][-1]["created_event_id"], created["event_id"])
        self.assertEqual(state["guided_review_order"], ["B02", "B01"])
        self.assertEqual(events(state, "GUIDED_REVIEW_EMPTY"), [])


class EmptyGuideMetricTests(unittest.TestCase):
    def test_empty_guide_is_counted_apart_and_never_as_an_order(self):
        with offline_environment(), query_enabled_fixed_cycle():
            run = execute_condition(empty_q0_episode(), "FIXED_PRIORITY_POLICY")

        created = [event for event in run["events"] if event["type"] == "GUIDED_REVIEW_ORDER_CREATED"]
        metrics = calculate_run_metrics(run)
        condition = calculate_condition_metrics([run, run])

        self.assertTrue(created)
        self.assertTrue(all(event["data"]["ordered_book_ids"] for event in created))
        self.assertEqual(metrics["guided_review_order_creation_count"], len(created))
        self.assertEqual(metrics["empty_guided_review_count"], 1)
        self.assertEqual(condition["guided_review_order_creation_count"], 2 * len(created))
        self.assertEqual(condition["empty_guided_review_count"], 2)


class GuideThenProcessTests(unittest.TestCase):
    def guided_state(self, *, willingness=1.0):
        user = User(dict(LATENT), choice_acceptance_k=12)
        user.start_session()
        state = _initial_session_state("Recommend a book.", {}, user)
        books = [round_book(f"B0{index}", index) for index in range(1, 4)]
        budget = 24
        state.update({
            "recommender_round": 1,
            "books": books,
            "exposures": [book["exposures"][0] for book in books],
            "initiative": "ADVISOR",
            "attention_budget": budget,
            "cognitive_units": round((1 - willingness) * budget),
            "search_willingness": willingness,
        })
        run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE",
            advisor_policy=lambda **_: {
                "action": "GUIDED_REVIEW", "feature_id": "",
                "guide_order": ["B03", "B01", "B02"],
                "guide_feature_ids": {"B03": "pace", "B01": "pace", "B02": "pace"},
            },
            print_fn=lambda _: None,
        )
        return state, user

    def test_positive_attention_processes_and_records_the_ordered_queue(self):
        state, user = self.guided_state()

        state = run_user_decisions(state, user, advisor_enabled=True)

        applied = events(state, "GUIDED_REVIEW_ORDER_APPLIED")[0]
        self.assertEqual(applied["ordered_book_ids"], ["B03", "B01", "B02"])
        self.assertEqual(applied["first_processed_book_id"], "B03")
        self.assertTrue(next(e for e in state["exposures"] if e["book_id"] == "B03")["seen"])

    def test_refused_continuation_keeps_the_order_and_resumes_it(self):
        state, user = self.guided_state()

        class Draw:
            def __init__(self, value):
                self.value = value

            def random(self):
                return self.value

        user.continuation_rng = Draw(0.999)
        state = run_user_decisions(state, user, advisor_enabled=True)

        continuation = events(state, "USER_ACTION_COMPLETED")
        self.assertIn("NO", [data.get("response") for data in continuation if data.get("action") == "PROCESS_CONTINUATION"])
        self.assertEqual(state["guided_review_order"], ["B03", "B01", "B02"])
        self.assertEqual(
            [e["book_id"] for e in state["exposures"] if e["seen"]], ["B03"]
        )

        user.continuation_rng = Draw(0.0)
        state["initiative"] = "ADVISOR"
        run_advisor_decision(
            state, user, "USER_REQUEST", request_reason=state["last_user_action"],
            advisor_policy=lambda **_: {"action": "STAY_SILENT"},
            print_fn=lambda _: None,
        )
        state = run_user_decisions(state, user, advisor_enabled=True)

        applied = events(state, "GUIDED_REVIEW_ORDER_APPLIED")
        self.assertEqual(applied[1]["first_processed_book_id"], "B01")

    def test_guide_that_exhausts_attention_is_not_followed_by_process(self):
        state, user = self.guided_state(willingness=1 / 24)

        self.assertEqual(state["search_willingness"], 0.0)
        state = run_user_decisions(state, user, advisor_enabled=True)

        self.assertNotIn("PROCESS", [data["action"] for data in events(state, "USER_ACTION_SELECTED")])
        self.assertEqual(events(state, "GUIDED_REVIEW_ORDER_APPLIED"), [])
        self.assertEqual(state["guided_review_order"], ["B03", "B01", "B02"])


def scripted_llm_planner():
    """Planner stand-in replaying the recorded decisions through the real A2 path."""
    script = iter([
        ("PREFERENCE_ELICITATION", "pace"),
        ("GUIDED_REVIEW", ""),
        ("QUERY_REFORMULATION", "pace"),
    ])

    def planner(*, valid_actions, **_):
        action, feature_id = next(script, ("STAY_SILENT", ""))
        if action not in valid_actions:
            action, feature_id = "STAY_SILENT", ""
        return {
            "action": action, "feature_id": feature_id, "intent": None, "plan": None,
            "reason": None, "planner_proposal": {}, "planner_audit": {},
            "validation_status": "VALID", "validation_attempts": [], "attempt_count": 1,
            "logical_call_count": 1, "selection_origin": "LLM_PLANNER",
        }

    return planner


def guide_first_policy(*, valid_actions, **_):
    if "GUIDED_REVIEW" in valid_actions:
        return {"action": "GUIDED_REVIEW", "feature_id": "", "guide_order": [], "guide_feature_ids": {}}
    return {"action": "STAY_SILENT"}


class NoPolicyAbortsTests(unittest.TestCase):
    def test_every_policy_completes_the_empty_q0_episode(self):
        policies = {
            "ALWAYS_SILENT": select_always_silent_action,
            "FIXED_PRIORITY_POLICY": select_fixed_priority_action,
            "UNIFORM_ACTION_POLICY": select_uniform_valid_action,
            "HEURISTIC_ACTION_POLICY": select_heuristic_action,
            "EMPTY_GUIDE_WHENEVER_VALID": guide_first_policy,
        }
        for name, policy in policies.items():
            with self.subTest(policy=name):
                state = run_offline_episode(policy)
                self.assertIn(state["status"], {"CHOSEN", "ABANDONED", "HORIZON_END"})

    def test_llm_arm_guide_path_completes_the_empty_q0_episode(self):
        with patch("advisor.policy.llm_selector.select_llm_planner", side_effect=scripted_llm_planner()):
            state = run_offline_episode(
                lambda **kwargs: select_llm_advisor_action(**kwargs)
            )

        self.assertEqual(len(events(state, "GUIDED_REVIEW_EMPTY")), 1)
        self.assertTrue(all(data["ordered_book_ids"] for data in events(state, "GUIDED_REVIEW_ORDER_CREATED")))
        self.assertIn("PROCESS", [data["action"] for data in events(state, "USER_ACTION_SELECTED")])
        self.assertIn(state["status"], {"CHOSEN", "ABANDONED", "HORIZON_END"})


if __name__ == "__main__":
    unittest.main()
