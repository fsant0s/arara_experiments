import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_space import FEATURE_DOMAINS
from user import User
from user.architecture_a import architecture_a_scores
from user.policy import choice_utility_bounds


def latent_profile():
    return {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}


class ArchitectureAScoreTests(unittest.TestCase):
    def test_articulated_known_match_and_mismatch_are_exact(self):
        latent = latent_profile()
        scores = architecture_a_scores(
            latent,
            {"pace": "slow", "frame": "fantastical"},
            {"pace", "frame"},
        )

        # pace contributes 12; frame contributes zero; the remaining domain
        # priors are the same exact integer units as the legacy score.
        expected_remaining = sum(
            12 // len(domain)
            for feature, domain in FEATURE_DOMAINS.items()
            if feature not in {"pace", "frame"}
        )
        self.assertEqual(scores["S_L"], 12)
        self.assertEqual(scores["S_U"], 12 + 10 * 12)
        self.assertEqual(scores["S_E"], 12 + expected_remaining)
        self.assertEqual(scores["exact_feature_ids"], ("pace", "frame"))

    def test_unarticulated_known_value_uses_uniform_prior_not_latent_match(self):
        latent = latent_profile()
        matching = architecture_a_scores(latent, {"pace": "slow"}, set())
        mismatching = architecture_a_scores(latent, {"pace": "fast"}, set())

        self.assertEqual(matching["S_L"], 0)
        self.assertEqual(matching["S_U"], 12 * len(FEATURE_DOMAINS))
        self.assertEqual(matching["S_E"], mismatching["S_E"])
        self.assertEqual(matching["S_E"], 54)
        self.assertIn("pace", matching["uncertain_feature_ids"])

    def test_unknown_and_unresolved_articulated_values_have_identical_bounds(self):
        latent = latent_profile()
        unknown = architecture_a_scores(latent, {"pace": "unknown"}, {"pace"})
        unresolved = architecture_a_scores(latent, {"pace": "unresolved"}, {"pace"})
        absent = architecture_a_scores(latent, {}, {"pace"})

        self.assertEqual(unknown, unresolved)
        self.assertEqual(unknown, absent)
        self.assertEqual(unknown["S_L"], 0)
        self.assertEqual(unknown["S_U"], 144)
        self.assertEqual(unknown["S_E"], 54)

    def test_all_articulated_reproduces_legacy_expected_score_and_bounds(self):
        latent = latent_profile()
        visible = dict(latent)
        visible["mood"] = "dark"
        visible["background_detail"] = "unresolved"
        user = User(latent_preferences=latent, choice_acceptance_k=5)
        user.start_session()

        scores = architecture_a_scores(latent, visible, set(FEATURE_DOMAINS))
        # Build B01 only after the reference bounds helper can inspect it.
        user.update_book_evidence("B01", {
            feature: value
            for feature, value in visible.items()
            if value != "unresolved"
        })
        user.book_states["B01"]["visible_features"]["background_detail"] = "unresolved"
        legacy_bounds = choice_utility_bounds(user, "B01")

        self.assertEqual(scores["S_E"], user.perceived_utility_score(visible))
        self.assertEqual(scores["S_L"], legacy_bounds["lower_score"])
        self.assertEqual(scores["S_U"], legacy_bounds["upper_score"])

    def test_invalid_inputs_fail_without_user_state(self):
        latent = latent_profile()
        with self.assertRaisesRegex(ValueError, "Unknown articulated"):
            architecture_a_scores(latent, {}, {"not_a_feature"})
        with self.assertRaisesRegex(ValueError, "Invalid visible"):
            architecture_a_scores(latent, {"pace": "impossible"}, {"pace"})
        incomplete = dict(latent)
        del incomplete["pace"]
        with self.assertRaisesRegex(ValueError, "latent preference"):
            architecture_a_scores(incomplete, {}, set())
