import hashlib
import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_space import FEATURE_DOMAINS
from user import User, answer_preference, attempt_choose, process


def latent_profile():
    return {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}


def exposure(book_id="B01", visible_features=None):
    return {
        "exposure_id": f"E-{book_id}",
        "book_id": book_id,
        "recommender_id": "R1",
        "request_id": "Q01",
        "rank": 1,
        "active": True,
        "seen": False,
        "visible_features": dict(visible_features or {}),
        "violated_constraints": [],
    }


class ArchitectureAUserIntegrationTests(unittest.TestCase):
    def test_m2_synthetic_golden_is_complete_and_self_consistent(self):
        path = ROOT / "analysis" / "model1_m2_synthetic_golden.json"
        golden = json.loads(path.read_text(encoding="utf-8"))
        digest_input = dict(golden)
        reported_digest = digest_input.pop("golden_sha256")
        canonical = json.dumps(
            digest_input, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )

        self.assertEqual(golden["format"], "model1-m2-synthetic-golden-v1")
        self.assertEqual(
            [record["trajectory"] for record in golden["trajectories"]],
            [
                "PROCESS_ARTICULATES_BEFORE_TRIAGE",
                "ASK_ARTICULATES_WITHOUT_REENTRY",
                "EFFECTIVE_EVIDENCE_REENTERS",
                "MULTIPLE_SELECTION_REMAINS_POSSIBLE",
            ],
        )
        self.assertEqual(
            reported_digest,
            hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        )

    def test_process_articulates_effective_evidence_before_triage(self):
        latent = latent_profile()
        user = User(latent_preferences=latent, choice_acceptance_k=8)
        user.start_session()
        current_exposure = exposure(visible_features={"pace": "slow"})

        result = process(
            user,
            [{"book_id": "B01", "title": "Book", "author": "Author"}],
            [current_exposure],
            search_willingness=1.0,
        )

        self.assertEqual(result["newly_revealed_preferences"], {"pace": "slow"})
        self.assertIn("pace", user.articulated_feature_ids())
        self.assertEqual(user.book_states["B01"]["perceived_utility"], 62 / 144)
        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")

    def test_ask_articulates_a_dimension_but_does_not_reopen_set_aside(self):
        latent = latent_profile()
        user = User(
            latent_preferences=latent,
            choice_acceptance_k=8,
            book_states={
                "B01": {
                    "status": "SET_ASIDE",
                    "visible_features": {"pace": "slow"},
                }
            },
        )
        user.start_session()

        before = user.book_states["B01"]["perceived_utility"]
        answer = answer_preference(user, "pace", FEATURE_DOMAINS["pace"])

        self.assertTrue(answer["preference_was_new"])
        self.assertIn("pace", user.articulated_feature_ids())
        self.assertGreater(user.book_states["B01"]["perceived_utility"], before)
        self.assertEqual(user.book_states["B01"]["status"], "SET_ASIDE")

    def test_new_effective_evidence_can_reopen_a_forced_rejection(self):
        latent = latent_profile()
        user = User(latent_preferences=latent, choice_acceptance_k=4)
        user.start_session()
        mismatches = {
            "characterization": "plot_driven",
            "frame": "fantastical",
        }
        user.update_book_evidence("B01", mismatches)
        user.set_choice_rejection("B01", forced=True)

        user.update_book_evidence(
            "B01",
            {"characterization": "character_driven", "frame": "realistic"},
            reference=True,
        )

        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")
        self.assertIsNone(user.book_states["B01"]["choice_rejection_cause"])

    def test_multiple_robust_acceptances_are_not_capped(self):
        latent = latent_profile()
        user = User(latent_preferences=latent, choice_acceptance_k=4)
        user.start_session({feature: [value] for feature, value in latent.items()})
        for book_id in ("B01", "B02"):
            user.update_book_evidence(book_id, latent)
            user.evaluate_book(book_id)
        result = attempt_choose(
            user,
            [exposure("B01"), exposure("B02")],
        )

        self.assertEqual(result["chosen_book_ids"], ["B01", "B02"])
        self.assertEqual(
            [user.book_states[book_id]["status"] for book_id in result["chosen_book_ids"]],
            ["CHOSEN", "CHOSEN"],
        )
