import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.policy.llm_selector import (
    planner_response_schema,
    validate_planner_output,
)
from feature_space import FEATURE_DOMAINS
from session import (
    _initial_session_state,
    run_advisor_decision,
    run_user_decisions,
)
from user import User


LATENT = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}


def book(book_id, rank, claims):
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
            "request_id": "Q01",
            "rank": rank,
            "active": True,
            "seen": False,
            "visible_features": claims,
        }],
    }


def endorse(book_id):
    return lambda **_: {
        "action": "ENDORSE_BOOK", "feature_id": "", "book_id": book_id,
        "guide_order": [], "guide_feature_ids": {},
    }


class EndorseBookSessionTests(unittest.TestCase):
    def decision_state(self):
        # The User asked for this pace; only B02 and B03 already show it.
        user = User(dict(LATENT), choice_acceptance_k=6)
        user.start_session({"pace": [LATENT["pace"]]})
        state = _initial_session_state("Recommend a book.", {}, user)
        books = [
            book("B01", 1, {}),
            book("B02", 2, {"pace": LATENT["pace"]}),
            book("B03", 3, {"pace": LATENT["pace"]}),
        ]
        state.update({
            "recommender_round": 1,
            "books": books,
            "exposures": [item["exposures"][0] for item in books],
            "initiative": "ADVISOR",
            "attention_budget": 24,
            "consecutive_preference_questions": 3,
        })
        return state, user

    def test_endorsement_heads_the_queue_and_discloses_every_fact_for_one_unit(self):
        state, user = self.decision_state()
        observed = {}

        def policy(**kwargs):
            observed["valid_actions"] = kwargs["valid_actions"]
            card = next(
                card for card in kwargs["advisor_context"]["action_cards"]
                if card["action"] == "ENDORSE_BOOK"
            )
            observed["domain"] = card["parameters"]["book_id"]["allowed_values"]
            observed["grounding"] = card["consequence_projection"]["grounding_feature_ids_by_book"]
            return endorse("B03")()

        run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE",
            advisor_policy=policy, print_fn=lambda _: None,
        )

        self.assertIn("ENDORSE_BOOK", observed["valid_actions"])
        self.assertEqual(observed["domain"], ["B02", "B03"])
        self.assertEqual(observed["grounding"], {"B02": ["pace"], "B03": ["pace"]})
        self.assertEqual(state["last_action"], "ENDORSE_BOOK")
        self.assertEqual(state["guided_review_order"], ["B03", "B01", "B02"])
        self.assertEqual(state["canonical_disclosures"]["B03"], LATENT)
        self.assertNotIn("B01", state["canonical_disclosures"])
        self.assertEqual(state["interaction_effort_units"], 1)
        self.assertEqual(state["consecutive_preference_questions"], 0)
        self.assertEqual(state["initiative"], "USER")

    def test_processing_the_endorsed_book_incorporates_the_disclosed_facts(self):
        state, user = self.decision_state()
        run_advisor_decision(
            state, user, "RECOMMENDER_RESPONSE",
            advisor_policy=endorse("B02"), print_fn=lambda _: None,
        )

        state = run_user_decisions(state, user, advisor_enabled=True)

        first = next(
            event["data"] for event in state["evaluation_events"]
            if event["type"] == "GUIDED_REVIEW_ORDER_APPLIED"
        )
        self.assertEqual(first["first_processed_book_id"], "B02")
        self.assertEqual(user.book_states["B02"]["visible_features"], LATENT)

    def test_book_id_must_come_from_the_endorsement_domain(self):
        # B01 is unseen and eligible, but nothing visible justifies a book talk.
        for book_id in ("B99", "B01"):
            state, user = self.decision_state()
            with self.assertRaisesRegex(ValueError, "book_id selected from its Action Card"):
                run_advisor_decision(
                    state, user, "RECOMMENDER_RESPONSE",
                    advisor_policy=endorse(book_id), print_fn=lambda _: None,
                )

        state, user = self.decision_state()
        with self.assertRaisesRegex(ValueError, "Only ENDORSE_BOOK may select a book_id"):
            run_advisor_decision(
                state, user, "RECOMMENDER_RESPONSE",
                advisor_policy=lambda **_: {"action": "STAY_SILENT", "book_id": "B01"},
                print_fn=lambda _: None,
            )


class EndorseBookPlannerTests(unittest.TestCase):
    def validate(self, selection):
        return validate_planner_output(
            json.dumps({
                "selection": selection,
                "intent": None,
                "plan": {"public_bottleneck": "QUEUE_ORDERING", "contingencies": []},
                "reason": "Best supported Book.",
            }),
            valid_actions=["STAY_SILENT", "ENDORSE_BOOK"],
            feature_ids=[],
            endorse_book_ids=["B01", "B02"],
        )

    def test_endorsement_requires_a_book_from_its_domain(self):
        valid = self.validate({"action": "ENDORSE_BOOK", "feature_id": "", "book_id": "B02"})
        self.assertEqual(valid["validation_status"], "VALID")
        self.assertEqual(valid["parsed"]["book_id"], "B02")

        missing = self.validate({"action": "ENDORSE_BOOK", "feature_id": ""})
        self.assertEqual(missing["validation_reason"], "MISSING_FIELD")
        outside = self.validate({"action": "ENDORSE_BOOK", "feature_id": "", "book_id": "B09"})
        self.assertEqual(outside["validation_reason"], "INCOMPATIBLE_PARAMETER")
        extra = self.validate({"action": "STAY_SILENT", "feature_id": "", "book_id": "B01"})
        self.assertEqual(extra["validation_reason"], "EXTRA_FIELD")

    def test_schema_offers_the_endorsement_domain_only_for_endorse(self):
        schema = planner_response_schema(
            valid_actions=["STAY_SILENT", "ENDORSE_BOOK"],
            feature_ids=[],
            endorse_book_ids=["B01", "B02"],
        )
        branches = schema["properties"]["selection"]["anyOf"]
        endorse_branch = next(
            branch for branch in branches
            if branch["properties"]["action"]["enum"] == ["ENDORSE_BOOK"]
        )
        self.assertEqual(endorse_branch["properties"]["book_id"]["enum"], ["B01", "B02"])
        self.assertTrue(all(
            "book_id" not in branch["properties"]
            for branch in branches if branch is not endorse_branch
        ))


if __name__ == "__main__":
    unittest.main()
