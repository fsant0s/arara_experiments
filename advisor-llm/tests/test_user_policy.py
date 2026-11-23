import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_space import FEATURE_DOMAINS
from advisor.actions.guided_review import run_guided_review
from user import (
    User, attempt_choose, decide_continue_processing, decide_process,
    choice_utility_bounds, item_detail_request,
    next_user_action, process, processing_decision_state, stuck_decision,
)
from user.user import SET_ASIDE_ROBUST_CHOICE_REJECTION


def make_user():
    user = User({feature: values[0] for feature, values in FEATURE_DOMAINS.items()})
    user.start_session()
    return user


def exposure(number, book_id, rank, features=None):
    return {
        "exposure_id": f"E{number:02d}", "book_id": book_id,
        "recommender_id": "R1", "request_id": "Q01", "rank": rank,
        "active": True, "seen": False,
        "visible_features": dict(features or {}), "violated_constraints": [],
    }


def books(*book_ids):
    return [
        {"book_id": book_id, "title": f"Book {book_id}", "author": "Author"}
        for book_id in book_ids
    ]


class UserPolicyTests(unittest.TestCase):
    def test_k6_conflicting_reexposure_guide_and_process_preserve_robust_cause(self):
        """T-R5: a Guide cannot wash a robust rejection without reentry."""
        user = make_user()
        user.choice_acceptance_k = 6
        mismatches = {
            feature: next(
                value for value in FEATURE_DOMAINS[feature]
                if value != user.latent_preferences[feature]
            )
            for feature in FEATURE_DOMAINS
        }
        matches = {"pace", "characterization", "storyline", "dialogue_density"}
        unresolved = {"narrative_structure", "frame"}
        initial_claims = {
            feature: (
                user.latent_preferences[feature]
                if feature in matches
                else mismatches[feature]
            )
            for feature in FEATURE_DOMAINS
            if feature not in unresolved
        }
        canonical_features = {
            feature: (
                user.latent_preferences[feature]
                if feature in matches
                else mismatches[feature]
            )
            for feature in FEATURE_DOMAINS
        }
        current_books = [{
            "book_id": "B01",
            "title": "Book B01",
            "author": "Author",
            "features": canonical_features,
            "advisor_constraint_violations": [],
        }]
        current_exposures = [exposure(1, "B01", 1, initial_claims)]
        process(user, current_books, current_exposures, 1.0)
        user.set_choice_rejection("B01")

        # The reexposure opens the robust upper-bound gate, but its score is
        # still below triage. A later Guide disclosure is incorporated only
        # when the fresh exposure is processed.
        current_exposures.extend([
            exposure(2, "B01", 2, {
                "pace": mismatches["pace"],
                "story_treatment": user.latent_preferences["story_treatment"],
            }),
            exposure(3, "B01", 3),
        ])
        process(user, current_books, current_exposures, 1.0)
        self.assertEqual(user.book_states["B01"]["status"], "SET_ASIDE")
        self.assertEqual(
            user.perceived_utility_score(
                user.book_states["B01"]["visible_features"]
            ),
            52,
        )

        disclosures = {}
        run_guided_review(
            current_books,
            user,
            current_exposures,
            guide_order=["B01"],
            guide_feature_ids={"B01": "story_treatment"},
            canonical_disclosures=disclosures,
        )
        self.assertEqual(user.book_states["B01"]["status"], "SET_ASIDE")

        process(
            user,
            current_books,
            current_exposures,
            1.0,
            canonical_disclosures=disclosures,
        )
        state = user.book_states["B01"]
        self.assertEqual(state["visible_features"]["story_treatment"], mismatches["story_treatment"])
        self.assertEqual(state["status"], "SET_ASIDE")
        self.assertEqual(
            state["choice_rejection_cause"],
            SET_ASIDE_ROBUST_CHOICE_REJECTION,
        )

    def test_process_fuses_claim_and_canonical_evidence_before_reentry(self):
        """A transient claim conflict cannot launder a robust rejection."""
        user = make_user()
        user.choice_acceptance_k = 6
        mismatches = {
            feature: next(
                value for value in FEATURE_DOMAINS[feature]
                if value != user.latent_preferences[feature]
            )
            for feature in FEATURE_DOMAINS
        }
        matches = [
            "pace", "storyline", "dialogue_density", "action_intensity",
            "point_of_view",
        ]
        known_mismatches = [
            "frame", "character_focus", "narrative_structure",
            "story_treatment", "background_detail", "mood",
        ]
        initial_claims = {
            **{feature: user.latent_preferences[feature] for feature in matches},
            **{feature: mismatches[feature] for feature in known_mismatches},
        }
        current_books = books("B01")
        current_exposures = [exposure(1, "B01", 1, initial_claims)]
        process(user, current_books, current_exposures, 1.0)
        user.set_choice_rejection("B01")

        current_exposures.append(exposure(
            2,
            "B01",
            2,
            {"frame": user.latent_preferences["frame"]},
        ))
        result = process(
            user,
            current_books,
            current_exposures,
            1.0,
            canonical_disclosures={"B01": {"frame": mismatches["frame"]}},
        )

        state = user.book_states["B01"]
        self.assertEqual(state["visible_features"]["frame"], mismatches["frame"])
        self.assertEqual(state["status"], "SET_ASIDE")
        self.assertEqual(
            state["set_aside_cause"], SET_ASIDE_ROBUST_CHOICE_REJECTION,
        )
        self.assertEqual(
            result["processed_exposures"][0]["new_visible_evidence"], {}
        )

    def test_robust_choice_uses_integer_match_and_unknown_boundaries(self):
        exposures = [exposure(1, "B01", 1)]

        accepting_user = make_user()
        accepting_user.choice_acceptance_k = 6
        accepting_user.update_book_evidence("B01", {
            feature: accepting_user.latent_preferences[feature]
            for feature in list(FEATURE_DOMAINS)[:7]
        })
        accepting_user.evaluate_book("B01")
        accepted = attempt_choose(accepting_user, exposures, only_book_id="B01")
        self.assertEqual(accepted["attempts"][0]["response"], "YES")
        self.assertEqual(
            accepted["attempts"][0]["choice_evidence_status"],
            "ROBUST",
        )

        rejecting_user = make_user()
        rejecting_user.choice_acceptance_k = 6
        rejecting_user.update_book_evidence("B01", {
            feature: (
                rejecting_user.latent_preferences[feature]
                if index < 6
                else next(
                    value for value in FEATURE_DOMAINS[feature]
                    if value != rejecting_user.latent_preferences[feature]
                )
            )
            for index, feature in enumerate(FEATURE_DOMAINS)
        })
        rejecting_user.evaluate_book("B01")
        rejected = attempt_choose(rejecting_user, exposures, only_book_id="B01")
        self.assertEqual(rejected["attempts"][0]["response"], "NO")
        self.assertEqual(
            rejected["attempts"][0]["choice_evidence_status"],
            "ROBUST",
        )

    def test_forced_choice_compares_score_to_twelve_k(self):
        exposures = [exposure(1, "B01", 1)]

        accepts = make_user()
        accepts.choice_acceptance_k = 6
        accepts.update_book_evidence("B01", {
            feature: accepts.latent_preferences[feature]
            for feature in list(FEATURE_DOMAINS)[:5]
        })
        accepts.evaluate_book("B01")
        accepted = attempt_choose(
            accepts,
            exposures,
            only_book_id="B01",
            force_uncertain_decision=True,
        )
        self.assertGreater(
            accepted["attempts"][0]["perceived_utility_score"],
            12 * accepts.choice_acceptance_k,
        )
        self.assertEqual(accepted["attempts"][0]["response"], "YES")

        rejects = make_user()
        rejects.choice_acceptance_k = 6
        rejects.update_book_evidence("B01", {
            feature: rejects.latent_preferences[feature]
            for feature in list(FEATURE_DOMAINS)[:2]
        })
        rejects.evaluate_book("B01")
        rejected = attempt_choose(
            rejects,
            exposures,
            only_book_id="B01",
            force_uncertain_decision=True,
        )
        self.assertLessEqual(
            rejected["attempts"][0]["perceived_utility_score"],
            12 * rejects.choice_acceptance_k,
        )
        self.assertEqual(rejected["attempts"][0]["response"], "NO")

    def test_repeated_process_updates_reach_exact_zero(self):
        user = make_user()
        book_ids = [f"B{index:02d}" for index in range(1, 25)]
        exposures = [
            exposure(index, book_id, index)
            for index, book_id in enumerate(book_ids, start=1)
        ]

        for _ in book_ids:
            result = process(
                user,
                books(*book_ids),
                exposures,
                1.0,
            )
            self.assertEqual(result["cognitive_units"], 1)

    def test_process_observes_exactly_one_next_exposure(self):
        user = make_user()
        exposures = [
            exposure(1, "B01", 2, {"pace": "slow"}),
            exposure(2, "B02", 1, {"pace": "slow"}),
        ]
        result = process(user, books("B01", "B02"), exposures, 1.0)

        self.assertEqual(result["processed_exposure_ids"], ["E02"])
        self.assertTrue(exposures[1]["seen"])
        self.assertFalse(exposures[0]["seen"])
        self.assertEqual(result["cognitive_units"], 1)
        self.assertEqual(result["continue_decisions"], [])

    def test_continuation_uses_current_willingness_without_overload(self):
        user = make_user()
        exposures = [exposure(1, "B01", 1), exposure(2, "B02", 2)]
        rng = Mock()
        rng.random.return_value = 0.8
        decision = decide_continue_processing(user, exposures, rng, 0.75)

        self.assertEqual(decision["probability"], 0.75)
        self.assertEqual(decision["continuation_draw"], 0.8)
        self.assertEqual(decision["response"], "NO")
        self.assertFalse(decision["deterministic"])
        self.assertNotIn("modeled_choice_overload", decision)

    def test_cognitive_units_are_independent_of_book_utility(self):
        matching_user = make_user()
        mismatching_user = make_user()
        matching = process(
            matching_user,
            books("B01"),
            [exposure(1, "B01", 1, {"pace": matching_user.latent_preferences["pace"]})],
            1.0,
            canonical_disclosures={
                "B01": {"pace": matching_user.latent_preferences["pace"]}
            },
        )
        mismatching = process(
            mismatching_user,
            books("B01"),
            [exposure(1, "B01", 1, {"pace": "fast"})],
            1.0,
            canonical_disclosures={"B01": {"pace": "fast"}},
        )

        self.assertNotEqual(
            matching["processed_exposures"][0]["perceived_utility"],
            mismatching["processed_exposures"][0]["perceived_utility"],
        )
        self.assertEqual(
            matching["processed_exposures"][0]["cognitive_units"],
            mismatching["processed_exposures"][0]["cognitive_units"],
        )
        self.assertEqual(
            matching["cognitive_units"],
            mismatching["cognitive_units"],
        )

    def test_item_detail_request_is_generic_and_feature_free(self):
        request = item_detail_request(books("B01"), "B01")

        self.assertEqual(request["action"], "ITEM_DETAIL_REQUEST")
        self.assertEqual(request["book_id"], "B01")
        self.assertEqual(request["recipient"], "ADVISOR")
        self.assertNotIn("feature", request)
        self.assertNotIn("allowed_values", request)

    def test_choose_uses_combined_unknown_feature_bounds(self):
        user = make_user()
        exposures = [exposure(1, "B01", 1)]
        unknown = {"characterization", "storyline"}
        visible = {
            feature: user.latent_preferences[feature]
            for feature in FEATURE_DOMAINS
            if feature not in unknown
        }
        user.update_book_evidence("B01", visible)
        user.evaluate_book("B01")
        user.choice_acceptance_k = 10

        bounds = choice_utility_bounds(user, "B01")
        self.assertEqual(bounds["matches"], 10)
        self.assertEqual(bounds["unknown_count"], 2)
        self.assertEqual(bounds["lower_score"], 120)
        self.assertEqual(bounds["upper_score"], 144)
        initial = attempt_choose(user, exposures, only_book_id="B01")

        self.assertEqual(initial["attempts"][0]["response"], "UNCERTAIN")
        self.assertEqual(
            initial["attempts"][0]["choice_evidence_status"],
            "UNCERTAIN",
        )
        self.assertEqual(user.book_states["B01"]["status"], "SHORTLISTED")
        first_feature = "characterization"
        mismatch = next(
            value for value in FEATURE_DOMAINS[first_feature]
            if value != user.latent_preferences[first_feature]
        )
        user.update_book_evidence("B01", {first_feature: mismatch})
        user.evaluate_book("B01")
        second_feature = "storyline"
        mismatch = next(
            value for value in FEATURE_DOMAINS[second_feature]
            if value != user.latent_preferences[second_feature]
        )
        user.update_book_evidence("B01", {second_feature: mismatch})
        user.evaluate_book("B01")
        rejected = attempt_choose(user, exposures, only_book_id="B01")

        self.assertEqual(rejected["attempts"][0]["response"], "NO")
        self.assertEqual(
            rejected["attempts"][0]["choice_evidence_status"],
            "ROBUST",
        )
        self.assertEqual(user.book_states["B01"]["status"], "SET_ASIDE")

    def test_choose_accepts_after_one_detail_when_remaining_worst_case_is_safe(self):
        user = make_user()
        exposures = [exposure(1, "B01", 1)]
        visible = {
            feature: user.latent_preferences[feature]
            for feature in FEATURE_DOMAINS
            if feature not in {"characterization", "storyline"}
        }
        user.update_book_evidence("B01", visible)
        user.evaluate_book("B01")
        user.choice_acceptance_k = 10
        user.update_book_evidence("B01", {
            "characterization": user.latent_preferences["characterization"],
        })
        user.evaluate_book("B01")
        accepted = attempt_choose(user, exposures, only_book_id="B01")

        self.assertEqual(accepted["attempts"][0]["response"], "YES")
        self.assertEqual(
            accepted["attempts"][0]["choice_evidence_status"],
            "ROBUST",
        )

    def test_extreme_reserves_do_not_open_details_when_evidence_is_decisive(self):
        exposures = [exposure(1, "B01", 1)]

        accepting_user = make_user()
        accepting_user.choice_acceptance_k = 0
        accepting_user.update_book_evidence(
            "B01", dict(accepting_user.latent_preferences)
        )
        accepting_user.evaluate_book("B01")
        accepted = attempt_choose(accepting_user, exposures, only_book_id="B01")
        self.assertEqual(accepted["attempts"][0]["response"], "YES")

        rejecting_user = make_user()
        rejecting_user.choice_acceptance_k = 11
        evidence = dict(rejecting_user.latent_preferences)
        evidence["pace"] = next(
            value for value in FEATURE_DOMAINS["pace"]
            if value != rejecting_user.latent_preferences["pace"]
        )
        rejecting_user.update_book_evidence("B01", evidence)
        rejecting_user.evaluate_book("B01")
        rejected = attempt_choose(rejecting_user, exposures, only_book_id="B01")
        self.assertEqual(rejected["attempts"][0]["response"], "NO")
        self.assertEqual(
            rejected["attempts"][0]["choice_evidence_status"],
            "ROBUST",
        )

    def test_fully_observed_control_path_preserves_pre_u1_transitions(self):
        """When uncertainty is absent, U1/U2 add no new User decision branch."""
        user = make_user()
        user.continuation_rng = Mock()
        user.continuation_rng.random.return_value = 0.0
        exposures = [
            exposure(1, "B01", 1, dict(user.latent_preferences)),
            exposure(2, "B02", 2, dict(user.latent_preferences)),
        ]

        disclosures = {
            "B01": dict(user.latent_preferences),
            "B02": dict(user.latent_preferences),
        }
        first = process(
            user, books("B01", "B02"), exposures, 1.0,
            canonical_disclosures=disclosures,
        )
        continuation = decide_continue_processing(
            user, exposures, user.continuation_rng, first["search_willingness"]
        )
        second = process(
            user,
            books("B01", "B02"),
            exposures,
            first["search_willingness"],
            canonical_disclosures=disclosures,
        )

        self.assertEqual(first["processed_book_ids"], ["B01"])
        self.assertEqual(continuation["response"], "YES")
        self.assertEqual(second["processed_book_ids"], ["B02"])
        self.assertEqual(
            next_user_action(
                user,
                exposures,
                0,
                processing_opportunity_available=False,
            ),
            "ATTEMPT_CHOOSE",
        )

    def test_attention_exhaustion_forces_a_labeled_resolution_without_detail(self):
        user = make_user()
        exposures = [exposure(1, "B01", 1)]
        visible = {
            feature: user.latent_preferences[feature]
            for feature in FEATURE_DOMAINS
            if feature not in {"characterization", "storyline"}
        }
        user.update_book_evidence("B01", visible)
        user.evaluate_book("B01")
        user.choice_acceptance_k = 10

        result = attempt_choose(
            user,
            exposures,
            only_book_id="B01",
            force_uncertain_decision=True,
        )

        self.assertEqual(result["attempts"][0]["response"], "YES")
        self.assertEqual(
            result["attempts"][0]["choice_evidence_status"],
            "FORCED_W0",
        )

    def test_choice_attempts_every_shortlisted_book_without_fatigue(self):
        user = make_user()
        exposures = [exposure(1, "B01", 1), exposure(2, "B02", 2)]
        for book_id in ("B01", "B02"):
            user.update_book_evidence(book_id, dict(user.latent_preferences))
            user.evaluate_book(book_id)
        user.choice_acceptance_k = 0
        result = attempt_choose(user, exposures)

        self.assertEqual(result["chosen_book_ids"], ["B01", "B02"])
        self.assertEqual(len(result["attempts"]), 2)

    def test_zero_willingness_preserves_choice_but_blocks_process(self):
        user = make_user()
        exposures = [exposure(1, "B01", 1)]
        self.assertEqual(
            decide_process(user, exposures, Mock(), search_willingness=0.0)["response"],
            "NO",
        )
        self.assertEqual(
            next_user_action(user, exposures, 0, search_willingness=0.0),
            "USER_ATTENTION_EXHAUSTED",
        )
        user.update_book_evidence("B01", dict(user.latent_preferences))
        user.evaluate_book("B01")
        self.assertEqual(
            next_user_action(user, exposures, 0, search_willingness=0.0),
            "ATTEMPT_CHOOSE",
        )

    def test_next_action_prioritizes_detail_continuation_and_choice_failure(self):
        user = make_user()
        exposures = [exposure(1, "B01", 1)]
        self.assertEqual(next_user_action(
            user, exposures, 0, item_detail_sequence_active=True,
            has_pending_item_detail=True,
        ), "ITEM_DETAIL_REQUEST")
        self.assertEqual(next_user_action(
            user, exposures, 0, processing_block_active=True,
        ), "PROCESS_CONTINUATION")
        self.assertEqual(next_user_action(
            user, exposures, 0, choice_failed_pending=True,
        ), "CHOICE_FAILED")

    def test_public_labels_distinguish_pause_and_stuck_without_considering_window(self):
        user = make_user()
        exposures = [exposure(1, "B01", 1)]

        self.assertEqual(
            next_user_action(
                user,
                exposures,
                0,
                processing_opportunity_available=False,
            ),
            "USER_PAUSED",
        )

        user.update_book_evidence("B01", dict(user.latent_preferences))
        user.evaluate_book("B01")
        self.assertEqual(
            next_user_action(
                user,
                exposures,
                0,
            ),
            "ATTEMPT_CHOOSE",
        )
        self.assertEqual(
            next_user_action(user, [], 0),
            "USER_STUCK",
        )

    def test_authorized_processing_resume_preempts_unchanged_shortlist(self):
        user = make_user()
        exposures = [
            exposure(1, "B01", 1),
            exposure(2, "B02", 2),
        ]
        user.update_book_evidence("B01", dict(user.latent_preferences))
        user.evaluate_book("B01")

        self.assertEqual(
            next_user_action(
                user,
                exposures,
                0,
                processing_opportunity_available=True,
                processing_resume_pending=True,
            ),
            "PROCESS",
        )

    def test_stuck_decision_uses_existing_abandonment_model(self):
        rng = Mock()
        rng.random.return_value = 0.0
        result = stuck_decision(make_user(), [], 10, 3, rng)
        self.assertEqual(result["action"], "ABANDON")
        self.assertEqual(result["probability"], 3 / 70)

    def test_processing_state_has_no_overload_fields(self):
        state = processing_decision_state(
            make_user(), [exposure(1, "B01", 1), exposure(2, "B02", 2)],
        )
        self.assertEqual(state["unprocessed_book_count"], 2)
        self.assertNotIn("process_probability", state)
        self.assertNotIn("modeled_choice_overload", state)


if __name__ == "__main__":
    unittest.main()
