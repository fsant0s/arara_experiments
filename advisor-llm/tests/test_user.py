import math
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_space import FEATURE_DOMAINS
from user import User, user_realization_key
from user.user import (
    SET_ASIDE_FORCED_CHOICE_REJECTION,
    SET_ASIDE_HARD_CONSTRAINT,
    SET_ASIDE_ROBUST_CHOICE_REJECTION,
    acceptance_quantile_to_k,
)


def make_user(preferences=None, revealed=None, book_states=None):
    preferences = preferences or {
        feature: values[0]
        for feature, values in FEATURE_DOMAINS.items()
    }
    user = User(
        latent_preferences=preferences,
        book_states=book_states,
    )
    user.start_session({
        feature: [value]
        for feature, value in (revealed or {}).items()
    })
    return user


class UserTests(unittest.TestCase):
    def test_realization_key_pairs_all_private_user_rngs(self):
        key = user_realization_key(
            profile_id="reader-1",
            source={"dataset": "TEST", "record_id": "request-1"},
            request={"query": "Find a mystery."},
            eligible_prior_history=[],
            seed=42,
        )
        left = User(seed=42, user_id="reader-1", user_realization_key=key)
        right = User(seed=42, user_id="reader-1", user_realization_key=key)
        left.start_session()
        right.start_session()

        self.assertEqual(left.latent_preferences, right.latent_preferences)
        self.assertEqual(left.choice_acceptance_k, right.choice_acceptance_k)
        self.assertEqual(
            left.continuation_rng.random(), right.continuation_rng.random()
        )
        self.assertEqual(
            left.abandonment_rng.random(), right.abandonment_rng.random()
        )
        self.assertEqual(
            left.uniform_action_rng.random(), right.uniform_action_rng.random(),
        )

    def test_perceived_utility_uses_all_twelve_dimensions(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        visible = dict(preferences)
        visible["mood"] = "dark"
        del visible["background_detail"]

        user = make_user(preferences, revealed=preferences)

        self.assertEqual(user.perceived_utility(visible), (10 + 1 / 3) / 12)

    def test_session_starts_with_a_complete_latent_profile(self):
        user = User({"pace": "slow"}, seed=7)
        user.start_session()

        self.assertEqual(len(user.latent_preferences), 12)
        self.assertEqual(user.latent_preferences["pace"], "slow")
        self.assertEqual(user.perceived_utility({}), 0.375)
        self.assertEqual(
            user.preference_beliefs["pace"],
            {"slow": 1 / 3, "moderate": 1 / 3, "fast": 1 / 3},
        )
        # A book fact alone no longer makes a latent preference usable.
        self.assertEqual(user.perceived_utility({"pace": "slow"}), 0.375)
        user.reveal_preference("pace", "slow")
        self.assertEqual(
            user.perceived_utility({"pace": "slow"}),
            (4.5 - 1 / 3 + 1) / 12,
        )
        self.assertAlmostEqual(user.preference_uncertainty(), 11 / 12)

    def test_choice_quantile_is_paired_by_record_and_seed(self):
        left = User(seed=42, choice_acceptance_key="record-a")
        repeated_left = User(seed=42, choice_acceptance_key="record-a")
        right = User(seed=42, choice_acceptance_key="record-b")

        self.assertEqual(
            left.choice_acceptance_k,
            repeated_left.choice_acceptance_k,
        )
        self.assertIn(left.choice_acceptance_k, range(13))
        self.assertIn(right.choice_acceptance_k, range(13))

    def test_choice_quantile_maps_to_the_twelve_exact_k_values(self):
        self.assertEqual(acceptance_quantile_to_k(0.0), 0)
        self.assertEqual(acceptance_quantile_to_k(1 / 12), 2)
        self.assertEqual(acceptance_quantile_to_k(0.999999), 12)
        self.assertEqual(acceptance_quantile_to_k(1.0), 12)

    def test_expected_triage_uses_score_54_as_a_strict_boundary(self):
        user = make_user()

        self.assertEqual(user.perceived_utility_score({}), 54)
        self.assertEqual(user.evaluate_book("B01"), "SET_ASIDE")

        user.update_book_evidence(
            "B02",
            {"pace": user.latent_preferences["pace"]},
        )
        self.assertEqual(user.perceived_utility_score(
            user.book_states["B02"]["visible_features"]
        ), 62)
        self.assertEqual(user.evaluate_book("B02"), "SHORTLISTED")

    def test_triage_shortlists_when_known_matches_clear_k_despite_low_s(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        user = User(
            latent_preferences=preferences,
            choice_acceptance_k=2,
        )
        user.start_session()
        features = list(FEATURE_DOMAINS)
        known_matches = set(features[:3])
        unknown_features = set(features[-2:])
        evidence = {
            feature: (
                preferences[feature]
                if feature in known_matches
                else next(
                    value for value in FEATURE_DOMAINS[feature]
                    if value != preferences[feature]
                )
            )
            for feature in features
            if feature not in unknown_features
        }

        user.update_book_evidence("B01", evidence)

        self.assertLessEqual(
            user.perceived_utility_score(
                user.book_states["B01"]["visible_features"]
            ),
            54,
        )
        self.assertEqual(user.evaluate_book("B01"), "SHORTLISTED")

    def test_robust_rejection_remains_set_aside_until_its_upper_bound_reopens(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        user = User(
            latent_preferences=preferences,
            choice_acceptance_k=6,
        )
        user.start_session()
        mismatches = {
            feature: next(
                value for value in FEATURE_DOMAINS[feature]
                if value != preferences[feature]
            )
            for feature in FEATURE_DOMAINS
        }
        user.update_book_evidence("B01", mismatches)
        user.set_choice_rejection("B01")

        self.assertEqual(user.evaluate_book("B01"), "SET_ASIDE")
        self.assertEqual(
            user.book_states["B01"]["set_aside_cause"],
            SET_ASIDE_ROBUST_CHOICE_REJECTION,
        )

        reopening_matches = {
            feature: preferences[feature]
            for feature in list(FEATURE_DOMAINS)[:7]
        }
        user.update_book_evidence("B01", reopening_matches, reference=True)

        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")
        self.assertIsNone(user.book_states["B01"]["set_aside_cause"])

    def test_robust_rejection_is_preserved_when_its_gate_opens_but_triage_fails(self):
        """T-R5: opening U_max alone is not a return to SHORTLISTED."""
        preferences = {
            feature: values[0] for feature, values in FEATURE_DOMAINS.items()
        }
        user = User(latent_preferences=preferences, choice_acceptance_k=6)
        user.start_session()
        matches = {"pace", "characterization", "storyline", "dialogue_density"}
        unknown = {"narrative_structure", "frame"}
        initial = {
            feature: (
                preferences[feature]
                if feature in matches
                else next(
                    value for value in FEATURE_DOMAINS[feature]
                    if value != preferences[feature]
                )
            )
            for feature in FEATURE_DOMAINS
            if feature not in unknown
        }
        user.update_book_evidence("B01", initial)
        user.evaluate_book("B01")
        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")
        user.set_choice_rejection("B01")

        user.update_book_evidence("B01", {
            "pace": next(
                value for value in FEATURE_DOMAINS["pace"]
                if value != preferences["pace"]
            ),
            "story_treatment": preferences["story_treatment"],
        })

        scores = user.architecture_a_scores(user.book_states["B01"]["visible_features"])
        feature_count = len(FEATURE_DOMAINS)
        self.assertEqual(
            (scores["S_L"] // feature_count, (scores["S_U"] - scores["S_L"]) // feature_count),
            (3, 4),
        )
        self.assertEqual(
            user.perceived_utility_score(user.book_states["B01"]["visible_features"]),
            52,
        )
        self.assertEqual(user.book_states["B01"]["status"], "SET_ASIDE")
        self.assertEqual(
            user.book_states["B01"]["choice_rejection_cause"],
            SET_ASIDE_ROBUST_CHOICE_REJECTION,
        )

        user.update_book_evidence(
            "B01",
            {"narrative_structure": preferences["narrative_structure"]},
            reference=True,
        )
        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")
        self.assertIsNone(user.book_states["B01"]["choice_rejection_cause"])

    def test_forced_rejection_is_preserved_until_triage_reenters(self):
        """Forced rejection obeys the same durable-cause contract."""
        preferences = {
            feature: values[0] for feature, values in FEATURE_DOMAINS.items()
        }
        user = User(latent_preferences=preferences, choice_acceptance_k=4)
        user.start_session()
        matches = {"pace", "characterization", "storyline", "dialogue_density"}
        unknown = {"narrative_structure", "frame"}
        user.update_book_evidence("B01", {
            feature: (
                preferences[feature]
                if feature in matches
                else next(
                    value for value in FEATURE_DOMAINS[feature]
                    if value != preferences[feature]
                )
            )
            for feature in FEATURE_DOMAINS
            if feature not in unknown
        })
        user.evaluate_book("B01")
        user.set_choice_rejection("B01", forced=True)
        user.update_book_evidence("B01", {
            "pace": next(
                value for value in FEATURE_DOMAINS["pace"]
                if value != preferences["pace"]
            ),
            "story_treatment": preferences["story_treatment"],
        })

        self.assertGreater(
            user.perceived_utility_score(user.book_states["B01"]["visible_features"]),
            12 * user.choice_acceptance_k,
        )
        self.assertLessEqual(
            user.perceived_utility_score(user.book_states["B01"]["visible_features"]),
            54,
        )
        self.assertEqual(user.book_states["B01"]["status"], "SET_ASIDE")
        self.assertEqual(
            user.book_states["B01"]["choice_rejection_cause"],
            SET_ASIDE_FORCED_CHOICE_REJECTION,
        )

        user.update_book_evidence(
            "B01",
            {"narrative_structure": preferences["narrative_structure"]},
            reference=True,
        )
        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")
        self.assertIsNone(user.book_states["B01"]["choice_rejection_cause"])

    def test_hard_constraint_precedes_and_forced_rejection_does_not_lock_reentry(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        user = User(
            latent_preferences=preferences,
            choice_acceptance_k=2,
        )
        user.start_session()
        user.set_choice_rejection("B01", forced=True)
        self.assertEqual(
            user.book_states["B01"]["set_aside_cause"],
            SET_ASIDE_FORCED_CHOICE_REJECTION,
        )
        user.update_book_evidence(
            "B01",
            {
                feature: preferences[feature]
                for feature in list(FEATURE_DOMAINS)[:3]
            },
        )
        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")

        user.evaluate_book("B01", hard_constraint_violated=True)
        self.assertEqual(
            user.book_states["B01"]["set_aside_cause"],
            SET_ASIDE_HARD_CONSTRAINT,
        )

    def test_forced_rejection_reopens_only_above_its_choice_score(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        user = User(
            latent_preferences=preferences,
            choice_acceptance_k=6,
        )
        user.start_session()
        user.set_choice_rejection("B01", forced=True)
        features = list(FEATURE_DOMAINS)

        for feature in features[:2]:
            user.update_book_evidence(
                "B01", {feature: preferences[feature]}, reference=True
            )
        score = user.perceived_utility_score(
            user.book_states["B01"]["visible_features"]
        )
        self.assertGreater(score, 54)
        self.assertLessEqual(score, 12 * user.choice_acceptance_k)
        self.assertEqual(user.evaluate_book("B01"), "SET_ASIDE")
        self.assertEqual(
            user.book_states["B01"]["set_aside_cause"],
            SET_ASIDE_FORCED_CHOICE_REJECTION,
        )

        for feature in features[2:]:
            user.update_book_evidence(
                "B01", {feature: preferences[feature]}, reference=True
            )
            if user.perceived_utility_score(
                user.book_states["B01"]["visible_features"]
            ) > 12 * user.choice_acceptance_k:
                break
        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")

    def test_hard_constraint_does_not_erase_forced_rejection_reentry_rule(self):
        """R2: lifting a temporary constraint cannot launder a forced NO."""
        preferences = {
            feature: values[0] for feature, values in FEATURE_DOMAINS.items()
        }
        user = User(latent_preferences=preferences, choice_acceptance_k=6)
        user.start_session()
        user.update_book_evidence(
            "B01", {"characterization": preferences["characterization"]}
        )
        self.assertEqual(
            user.perceived_utility_score(user.book_states["B01"]["visible_features"]),
            60,
        )
        user.set_choice_rejection("B01", forced=True)

        self.assertEqual(
            user.evaluate_book("B01", hard_constraint_violated=True),
            "SET_ASIDE",
        )
        self.assertEqual(
            user.book_states["B01"]["set_aside_cause"],
            SET_ASIDE_HARD_CONSTRAINT,
        )
        self.assertEqual(
            user.book_states["B01"]["choice_rejection_cause"],
            SET_ASIDE_FORCED_CHOICE_REJECTION,
        )
        self.assertEqual(
            user.evaluate_book("B01", hard_constraint_violated=False),
            "SET_ASIDE",
        )
        self.assertEqual(
            user.book_states["B01"]["set_aside_cause"],
            SET_ASIDE_FORCED_CHOICE_REJECTION,
        )

    def test_exact_query_preference_has_priority_over_a_preset(self):
        user = User({"pace": "slow"})
        user.start_session({"pace": ["fast"]})

        self.assertEqual(user.latent_preferences["pace"], "fast")
        self.assertEqual(user.revealed_preferences["pace"], ("fast",))
        self.assertEqual(user.preference_initialization["pace"]["source"], "QUERY")

    def test_preference_model_declares_independence_as_a_structural_limitation(self):
        user = User(seed=7)

        self.assertEqual(
            user.preference_generation,
            {
                "model": "INDEPENDENT_CONDITIONAL_CATEGORICAL",
                "correlations": "NOT_MODELED",
                "history_prior": "LAPLACE_SMOOTHED_PER_FEATURE",
                "query_conditioning": "RESTRICT_SUPPORT_TO_REVEALED_VALUES",
            },
        )

    def test_negative_query_preference_renormalizes_public_belief(self):
        user = User(seed=7)
        user.start_session({"pace": ["moderate", "fast"]})

        self.assertEqual(
            user.preference_beliefs["pace"],
            {"moderate": 0.5, "fast": 0.5},
        )
        self.assertAlmostEqual(
            user.feature_preference_uncertainty("pace"),
            math.log(2) / math.log(3),
        )

    def test_full_domain_is_not_stored_as_a_revealed_preference(self):
        user = User(seed=7)
        user.start_session({"pace": ["fast", "slow", "moderate"]})

        self.assertNotIn("pace", user.revealed_preferences)
        self.assertNotIn("pace", user.initial_revealed_preferences)
        self.assertEqual(
            user.preference_initialization["pace"]["allowed_values"],
            ["slow", "moderate", "fast"],
        )
        self.assertEqual(
            user.preference_initialization["pace"]["source"],
            "UNIFORM_FALLBACK",
        )

    def test_revealed_preference_is_updated_by_the_user(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        user = make_user(preferences, {"pace": "slow"})

        user.reveal_preference("mood", "light")

        self.assertEqual(
            user.revealed_preferences,
            {"pace": ("slow",), "mood": ("light",)},
        )
        self.assertEqual(user.preference_beliefs["mood"], {"light": 1.0})
        self.assertEqual(user.feature_preference_uncertainty("mood"), 0.0)

    def test_expected_triage_uses_the_exact_score_boundary(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        user = make_user(preferences)

        self.assertEqual(user.evaluate_book("B01"), "SET_ASIDE")

        user.update_book_evidence("B02", {"pace": "fast"})
        self.assertEqual(user.evaluate_book("B02"), "SET_ASIDE")

        user.update_book_evidence(
            "B03",
            {"pace": "slow", "mood": "dark"},
        )
        self.assertAlmostEqual(user.perceived_utility(
            user.book_states["B03"]["visible_features"]
        ), (4.5 - 2 / 3 + 1) / 12)
        self.assertEqual(user.evaluate_book("B03"), "SHORTLISTED")

    def test_single_positive_evidence_is_shortlisted(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        user = make_user(preferences)
        user.update_book_evidence("B01", {"pace": "slow"})

        self.assertEqual(user.evaluate_book("B01"), "SHORTLISTED")

    def test_sufficient_positive_evidence_is_shortlisted(self):
        user = make_user()
        user.update_book_evidence("B01", {
            "pace": "slow",
            "characterization": "character_driven",
            "storyline": "simple",
        })

        self.assertEqual(user.evaluate_book("B01"), "SHORTLISTED")

    def test_new_evidence_reevaluates_only_a_processed_book(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        user = make_user(
            preferences,
            book_states={
                "B01": {
                    "status": "SET_ASIDE",
                    "visible_features": {"mood": "dark"},
                }
            },
        )

        user.update_book_evidence(
            "B01",
            {
                "pace": "slow",
                "characterization": "character_driven",
                "storyline": "simple",
                "frame": "realistic",
            },
        )
        user.update_book_evidence("B02", {"pace": "slow"})

        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")
        self.assertEqual(user.book_states["B02"]["status"], "UNPROCESSED")

        user.update_book_evidence("B01", {"storyline": "complex"})
        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")

    def test_conflicting_visible_values_become_unresolved(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        user = make_user(preferences)
        user.update_book_evidence("B01", {
            "pace": "slow",
            "characterization": "character_driven",
            "storyline": "simple",
        })
        user.evaluate_book("B01")

        changed = user.update_book_evidence("B01", {"pace": "fast"})

        self.assertEqual(changed, {"pace": "unresolved"})
        self.assertEqual(
            user.book_states["B01"]["visible_features"]["pace"],
            "unresolved",
        )
        self.assertAlmostEqual(
            user.book_states["B01"]["perceived_utility"],
            5.5 / 12,
        )
        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")

    def test_reference_evidence_resolves_and_precedes_a_conflict(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        user = make_user(preferences)
        user.update_book_evidence("B01", {
            "pace": "slow",
            "characterization": "character_driven",
            "storyline": "simple",
        })
        user.update_book_evidence("B01", {"pace": "fast"})
        user.evaluate_book("B01")

        changed = user.update_book_evidence(
            "B01",
            {"pace": "slow"},
            reference=True,
        )
        repeated_conflict = user.update_book_evidence(
            "B01",
            {"pace": "fast"},
        )

        self.assertEqual(changed, {"pace": "slow"})
        self.assertEqual(repeated_conflict, {})
        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")

    def test_hard_constraint_violation_precedes_utility(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        user = make_user(preferences)
        user.update_book_evidence("B01", {
            "pace": "slow",
            "characterization": "character_driven",
            "storyline": "simple",
        })

        self.assertEqual(
            user.evaluate_book("B01", hard_constraint_violated=True),
            "SET_ASIDE",
        )

        user.update_book_evidence("B01", {
            "mood": "light",
            "characterization": "character_driven",
            "storyline": "simple",
        })
        self.assertEqual(user.book_states["B01"]["status"], "SET_ASIDE")

        self.assertEqual(
            user.evaluate_book("B01", hard_constraint_violated=False),
            "SHORTLISTED",
        )

    def test_chosen_book_is_not_changed_by_reevaluation(self):
        preferences = {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        }
        user = make_user(
            preferences,
            book_states={"B01": {"status": "CHOSEN"}},
        )

        user.update_book_evidence("B01", {"pace": "fast"})

        self.assertEqual(user.book_states["B01"]["status"], "CHOSEN")


if __name__ == "__main__":
    unittest.main()
