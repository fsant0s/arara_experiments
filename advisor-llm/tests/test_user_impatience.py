import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import USER_BEHAVIOR_PARAMETERS, user_behavior_parameters
from experiment.runner import with_user_behavior
from feature_space import FEATURE_DOMAINS
from session import _initial_session_state, run_advisor_decision, run_user_decisions
from user import User

LEGACY_BEHAVIOR = {
    "episode_horizon_steps": 45,
    "abandonment_reference_steps": 70,
    "abandonment_scale": 1.0,
}


def make_user():
    user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
    user.start_session({})
    return user


def make_book(book_id, value_index):
    return {
        "book_id": book_id,
        "title": book_id,
        "author": "Author",
        "features": {
            feature: values[value_index]
            for feature, values in FEATURE_DOMAINS.items()
        },
        "advisor_constraint_violations": [],
    }


def make_exposure(book_id, rank):
    return {
        "exposure_id": f"E{rank:02d}",
        "book_id": book_id,
        "recommender_id": "R1",
        "rank": rank,
        "request_id": "Q01",
        "active": True,
        "seen": False,
        "visible_features": {},
        "violated_constraints": [],
    }


def make_state(user, behavior, initiative):
    state = _initial_session_state("Recommend a book.", {}, user, behavior)
    state.update({
        "initiative": initiative,
        "books": [make_book("B01", 0), make_book("B02", 1)],
        "exposures": [make_exposure("B01", 1), make_exposure("B02", 2)],
    })
    return state


def ask(**_):
    return {"action": "PREFERENCE_ELICITATION", "feature_id": "pace"}


def guide(**_):
    return {
        "action": "GUIDED_REVIEW",
        "feature_id": "",
        "guide_order": ["B01", "B02"],
        "guide_feature_ids": {"B01": "pace", "B02": "pace"},
    }


class UserBehaviorParameterTests(unittest.TestCase):
    def test_config_declares_both_limits(self):
        parameters = user_behavior_parameters()
        self.assertIn("max_consecutive_preference_questions", parameters)
        self.assertIn("max_consecutive_unproductive_books", parameters)

    def test_legacy_parameters_remain_valid_without_limits(self):
        self.assertEqual(user_behavior_parameters(LEGACY_BEHAVIOR), LEGACY_BEHAVIOR)

    def test_limits_must_be_positive_integers_or_none(self):
        for value in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                user_behavior_parameters({**LEGACY_BEHAVIOR, "max_consecutive_unproductive_books": value})
        user_behavior_parameters({**LEGACY_BEHAVIOR, "max_consecutive_unproductive_books": None})


class QuestionFatigueTests(unittest.TestCase):
    def test_user_abandons_instead_of_answering_one_question_too_many(self):
        user = make_user()
        behavior = {**LEGACY_BEHAVIOR, "max_consecutive_preference_questions": 1}
        state = make_state(user, behavior, "ADVISOR")
        state["consecutive_preference_questions"] = 1
        result = run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE",
            advisor_policy=ask, print_fn=lambda _: None,
        )
        self.assertEqual(result["status"], "ABANDONED")
        self.assertEqual(
            result["last_action_result"]["abandonment_reason"],
            "USER_QUESTION_FATIGUE",
        )
        self.assertNotIn("pace", user.revealed_preferences)
        ended = [e for e in result["evaluation_events"] if e["type"] == "SESSION_ENDED"]
        self.assertEqual(ended[0]["data"]["abandonment_reason"], "USER_QUESTION_FATIGUE")

    def test_question_is_answered_below_the_limit_and_counted(self):
        user = make_user()
        behavior = {**LEGACY_BEHAVIOR, "max_consecutive_preference_questions": 2}
        state = make_state(user, behavior, "ADVISOR")
        state["consecutive_preference_questions"] = 1
        result = run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE",
            advisor_policy=ask, print_fn=lambda _: None,
        )
        self.assertEqual(result["status"], "RUNNING")
        self.assertIn("pace", user.revealed_preferences)
        self.assertEqual(result["consecutive_preference_questions"], 2)

    def test_guide_resets_the_consecutive_question_count(self):
        user = make_user()
        behavior = {**LEGACY_BEHAVIOR, "max_consecutive_preference_questions": 1}
        state = make_state(user, behavior, "ADVISOR")
        state["consecutive_preference_questions"] = 1
        result = run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE",
            advisor_policy=guide, print_fn=lambda _: None,
        )
        self.assertEqual(result["status"], "RUNNING")
        self.assertEqual(result["consecutive_preference_questions"], 0)

    def test_without_limit_the_question_is_always_answered(self):
        user = make_user()
        state = make_state(user, LEGACY_BEHAVIOR, "ADVISOR")
        state["consecutive_preference_questions"] = 100
        result = run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE",
            advisor_policy=ask, print_fn=lambda _: None,
        )
        self.assertEqual(result["status"], "RUNNING")
        self.assertIn("pace", user.revealed_preferences)


class BrowsingPatienceTests(unittest.TestCase):
    def test_user_abandons_after_too_many_unproductive_books(self):
        user = make_user()
        behavior = {**LEGACY_BEHAVIOR, "max_consecutive_unproductive_books": 1}
        state = make_state(user, behavior, "USER")
        state["unproductive_book_streak"] = 1
        result = run_user_decisions(state, user, advisor_enabled=False)
        self.assertEqual(result["status"], "ABANDONED")
        self.assertEqual(
            result["last_user_action_result"]["abandonment_reason"],
            "USER_BROWSING_PATIENCE_EXHAUSTED",
        )
        self.assertFalse(any(
            event["type"] == "EXPOSURE_PROCESSED"
            for event in result["evaluation_events"]
        ))
        self.assertEqual(result["cognitive_units"], 0)

    def test_streak_counts_new_books_outside_the_shortlist_and_resets(self):
        user = make_user()
        behavior = {**LEGACY_BEHAVIOR, "max_consecutive_unproductive_books": None}
        state = make_state(user, behavior, "USER")
        result = run_user_decisions(state, user, advisor_enabled=False)
        streak = 0
        seen = set()
        for event in result["evaluation_events"]:
            if event["type"] != "EXPOSURE_PROCESSED":
                continue
            book_id = event["data"]["book_id"]
            if book_id in seen:
                continue
            seen.add(book_id)
            shortlisted = event["data"]["book_state"]["status"] == "SHORTLISTED"
            streak = 0 if shortlisted else streak + 1
        self.assertGreater(len(seen), 0)
        self.assertEqual(result["unproductive_book_streak"], streak)


class FrozenEpisodeOverrideTests(unittest.TestCase):
    def test_override_replaces_only_user_behavior(self):
        episode = {
            "episode_id": "E1",
            "configuration": {"parameters": {"user_behavior": dict(LEGACY_BEHAVIOR)}},
        }
        overridden = with_user_behavior(episode, USER_BEHAVIOR_PARAMETERS)
        self.assertEqual(
            overridden["configuration"]["parameters"]["user_behavior"],
            USER_BEHAVIOR_PARAMETERS,
        )
        self.assertEqual(
            episode["configuration"]["parameters"]["user_behavior"],
            LEGACY_BEHAVIOR,
        )


if __name__ == "__main__":
    unittest.main()
