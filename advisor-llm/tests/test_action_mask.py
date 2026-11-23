import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from advisor.action_mask import ADVISOR_ACTIONS, get_valid_actions
from feature_space import FEATURE_DOMAINS
from user import User


def make_user(revealed=None):
    user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
    user.start_session(revealed or {})
    return user


class ActionMaskTests(unittest.TestCase):
    def test_every_valid_advisor_trigger_excludes_query_without_exact_preference(self):
        for trigger_type, request_reason in (
            ("USER_REQUEST", None),
            ("USER_REQUEST", "USER_PAUSED"),
            ("USER_REQUEST", "USER_STUCK"),
            ("RECOMMENDER_RESPONSE", None),
            ("PREFERENCE_RESPONSE", None),
        ):
            with self.subTest(trigger_type=trigger_type, request_reason=request_reason):
                self.assertEqual(
                    get_valid_actions(
                        books=[],
                        user=make_user(),
                        query_constraints={},
                        trigger_type=trigger_type,
                        request_reason=request_reason,
                    ),
                    [
                        action for action in ADVISOR_ACTIONS
                        if action not in {"QUERY_REFORMULATION", "ENDORSE_BOOK"}
                    ],
                )

    def test_query_is_available_only_for_exact_public_preferences(self):
        pace = FEATURE_DOMAINS["pace"][0]
        actions = get_valid_actions(
            books=[],
            user=make_user({"pace": [pace]}),
            query_constraints={},
            trigger_type="RECOMMENDER_RESPONSE",
        )
        self.assertEqual(
            actions,
            [action for action in ADVISOR_ACTIONS if action != "ENDORSE_BOOK"],
        )

    def test_endorse_requires_an_unseen_eligible_book_with_undisclosed_facts(self):
        book = {
            "book_id": "B01",
            "features": {f: v[0] for f, v in FEATURE_DOMAINS.items()},
        }
        pace = FEATURE_DOMAINS["pace"][0]
        exposure = {"book_id": "B01", "active": True, "seen": False, "rank": 1,
                    "recommender_id": "R1", "request_id": "Q0", "exposure_id": "E1",
                    "visible_features": {"pace": pace}}
        arguments = dict(
            books=[book],
            user=make_user({"pace": [pace]}),
            query_constraints={},
            trigger_type="RECOMMENDER_RESPONSE",
        )
        self.assertIn(
            "ENDORSE_BOOK",
            get_valid_actions(**arguments, exposures=[exposure], critic_state={}),
        )
        disclosed = {"canonical_disclosures": {"B01": dict(book["features"])}}
        self.assertNotIn(
            "ENDORSE_BOOK",
            get_valid_actions(**arguments, exposures=[exposure], critic_state=disclosed),
        )
        self.assertNotIn(
            "ENDORSE_BOOK",
            get_valid_actions(
                **arguments,
                exposures=[{**exposure, "seen": True}],
                critic_state={},
            ),
        )

    def test_endorse_requires_a_visible_reason_for_the_book_talk(self):
        features = {f: v[0] for f, v in FEATURE_DOMAINS.items()}
        pace, other_pace = FEATURE_DOMAINS["pace"][0], FEATURE_DOMAINS["pace"][1]
        book = {"book_id": "B01", "features": features}
        exposure = {"book_id": "B01", "active": True, "seen": False, "rank": 1,
                    "recommender_id": "R1", "request_id": "Q0", "exposure_id": "E1"}

        def endorsable(revealed, claims, disclosures):
            return "ENDORSE_BOOK" in get_valid_actions(
                books=[book],
                user=make_user(revealed),
                query_constraints={},
                trigger_type="RECOMMENDER_RESPONSE",
                exposures=[{**exposure, "visible_features": claims}],
                critic_state={"canonical_disclosures": disclosures},
            )

        with self.subTest("no revealed preference"):
            self.assertFalse(endorsable({}, {"pace": pace}, {}))
        with self.subTest("claim does not match"):
            self.assertFalse(endorsable({"pace": [pace]}, {"pace": other_pace}, {}))
        with self.subTest("matching claim"):
            self.assertTrue(endorsable({"pace": [pace]}, {"pace": pace}, {}))
        with self.subTest("matching fact presented by a Guide"):
            self.assertTrue(endorsable({"pace": [pace]}, {}, {"B01": {"pace": pace}}))
        with self.subTest("presented fact corrects a matching claim"):
            self.assertFalse(endorsable(
                {"pace": [other_pace]}, {"pace": other_pace}, {"B01": {"pace": pace}},
            ))

    def test_public_queue_match_does_not_change_query_action_mask(self):
        pace = FEATURE_DOMAINS["pace"][0]
        actions = get_valid_actions(
            books=[{"book_id": "B01", "features": {"pace": pace}}],
            user=make_user({"pace": [pace]}),
            query_constraints={},
            trigger_type="PREFERENCE_RESPONSE",
        )
        self.assertIn("QUERY_REFORMULATION", actions)

    def test_q0_consumes_its_exact_preference_from_the_query_domain(self):
        pace = FEATURE_DOMAINS["pace"][0]
        user = make_user({"pace": [pace]})
        q0_state = {
            "emitted_query_keys": ["Q0"],
            "incorporated_query_context": {
                "revealed_preferences": {"pace": [pace]},
            },
        }
        self.assertNotIn(
            "QUERY_REFORMULATION",
            get_valid_actions(
                books=[],
                user=user,
                query_constraints={},
                trigger_type="RECOMMENDER_RESPONSE",
                critic_state=q0_state,
            ),
        )

        user.reveal_preference("mood", FEATURE_DOMAINS["mood"][0])
        actions = get_valid_actions(
            books=[],
            user=user,
            query_constraints={},
            trigger_type="PREFERENCE_RESPONSE",
            critic_state=q0_state,
        )
        self.assertIn("QUERY_REFORMULATION", actions)

    def test_invalid_turn_contracts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid trigger_type"):
            get_valid_actions([], None, {}, "USER_PROCESS")
        with self.assertRaisesRegex(ValueError, "USER_STUCK requires"):
            get_valid_actions(
                [],
                None,
                {},
                "RECOMMENDER_RESPONSE",
                request_reason="USER_STUCK",
            )
        with self.assertRaisesRegex(ValueError, "Invalid request_reason"):
            get_valid_actions([], None, {}, "USER_REQUEST", request_reason="USER_CONSIDERING")


if __name__ == "__main__":
    unittest.main()
