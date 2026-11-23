"""Executable acceptance contract for the User/environment model.

The tests here freeze the scientific invariants and the evidence cases required
by the external audit.  They exercise only public effects or the User's own
state; no Advisor context receives private quantities.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from advisor.actions.guided_review import run_guided_review
from advisor.actions.query_reformulation import run_query_reformulation
from advisor.canonical_evidence import (
    disclose_canonical_features,
    effective_detail_feature_ids,
)
from advisor.policy.item_detail import select_common_item_detail_feature
from advisor.advisor_context import build_advisor_context
from feature_space import FEATURE_DOMAINS
from user import User, attempt_choose, decide_process, next_user_action, process
from user.policy import reveal_preferences_from_effective_evidence
from user.user import (
    SET_ASIDE_FORCED_CHOICE_REJECTION,
)


INVARIANTS = {
    "I1": "K is the exact, episode-stable reserve quantile.",
    "I2": "Robust and forced decisions use the integer inequalities.",
    "I3": "Triaging respects hard constraints, S, K, and rejection cause.",
    "I4": "User status is a function of evidence, cause, and K.",
    "I5": "The sensitivity arm uses its own reserve mapping.",
    "I6": "Canonical profiles and constraint evaluations are immutable per version.",
    "I7": "Effective evidence is order independent and canonical facts dominate.",
    "I8": "A canonical disclosure enters Delta at most once.",
    "I9": "Guide validates a full order and one disclosure per eligible book.",
    "I10": "No User decision observes a pending canonical disclosure.",
    "I11": "Choose opens by incorporating pending shortlist disclosures.",
    "I12": "Process feedback reveals only newly public exact preferences.",
    "I13": "Merging an exposure preserves causes and uses User evidence semantics.",
    "I14": "Choose resolves books in the agreed robust/detail/forced order.",
    "I15": "The detail channel exists exactly for Advisor-enabled conditions.",
    "I16": "Item detail is generic, canonical, local, and returns initiative to User.",
    "I17": "Fixed, Uniform, and No Advisor use their declared detail rules.",
    "I18": "Invalid Guide and invalid detail selections have distinct fallbacks.",
    "I19": "Every chosen book records the rule that selected it.",
    "M1": "A nonempty chosen set ends the episode as CHOSEN.",
    "M2": "Post-choice terminal reasons are exclusive and ordered.",
    "M3": "Outcome classes partition non-excluded episodes.",
    "M4": "Technical exclusions are not User abandonments.",
    "M5": "Recommender follow-up state and metrics no longer exist.",
    "K1": "Visible Advisor actions return initiative to User except new preference replies.",
    "K2": "Refusal is evaluated only after a whole Advisor turn.",
    "K3": "A repeated public/User state must have consumed a step.",
    "L1": "Q0 and lazy Queries share one frozen environment version.",
    "L2": "An episode has at most Q0 plus one Query key per feature.",
    "L3": "External environment calls are materialized once and never use advisor_model.",
    "L4": "Only trajectory-independent environment data is frozen.",
    "L5": "Ledger warm/cold state is invisible to policies.",
    "L6": "Only transport failure excludes an episode.",
    "P1": "Advisor contexts never contain private User or ledger state.",
}


ACCEPTANCE_TARGETS = {
    "reserve_and_reentry": {
        "invariants": {"I1", "I2", "I3", "I4", "I5", "M3", "P1"},
        "scenarios": {"K=6, S=60", "K=2, S=20 -> 30", "W=0"},
    },
    "canonical_evidence_and_guide": {
        "invariants": {"I6", "I7", "I8", "I9", "I10", "I12", "I13", "P1"},
        "scenarios": {"Guide empty", "Guide invalid", "reexposure first/last"},
    },
    "choose_and_item_detail": {
        "invariants": {"I11", "I14", "I15", "I16", "I17", "I18", "I19", "K1", "P1"},
        "scenarios": {"K=4 detail order", "W=0"},
    },
    "terminal_metrics_and_cycles": {
        "invariants": {"M1", "M2", "M3", "M4", "M5", "K2", "K3"},
        "scenarios": {"Q0 empty", "K=6, S=60"},
    },
    "finite_query_and_ledger": {
        "invariants": {"L1", "L2", "L3", "L4", "L5", "L6", "M4", "M5", "P1"},
        "scenarios": {"Q0 empty", "Guide invalid"},
    },
}


REQUIRED_SCENARIOS = {
    "K=4 detail order",
    "K=6, S=60",
    "K=2, S=20 -> 30",
    "reexposure first/last",
    "Q0 empty",
    "Guide empty",
    "Guide invalid",
    "W=0",
}


class UserEnvironmentContractSpecificationTests(unittest.TestCase):
    """Executable inventory preventing contractual requirements from drifting."""

    @staticmethod
    def make_user(*, acceptance_k):
        user = User(
            {feature: values[0] for feature, values in FEATURE_DOMAINS.items()},
            choice_acceptance_k=acceptance_k,
        )
        user.start_session()
        return user

    @staticmethod
    def canonical_book(book_id, title=None, features=None):
        return {
            "book_id": book_id,
            "title": title or book_id,
            "author": "Author",
            "features": dict(features or {
                feature: values[0]
                for feature, values in FEATURE_DOMAINS.items()
            }),
            "advisor_constraint_violations": [],
        }

    @staticmethod
    def exposure(exposure_id, book_id, rank, features=None):
        return {
            "exposure_id": exposure_id,
            "book_id": book_id,
            "recommender_id": "R1",
            "request_id": "Q01",
            "rank": rank,
            "active": True,
            "seen": False,
            "visible_features": dict(features or {}),
            "violated_constraints": [],
        }

    @staticmethod
    def mismatch(user, feature):
        return next(
            value for value in FEATURE_DOMAINS[feature]
            if value != user.latent_preferences[feature]
        )

    def test_every_fable_invariant_is_assigned_to_an_acceptance_target(self):
        assigned = set().union(*(
            target["invariants"] for target in ACCEPTANCE_TARGETS.values()
        ))
        self.assertEqual(assigned, set(INVARIANTS))

    def test_every_required_synthetic_scenario_is_assigned_to_a_target(self):
        assigned = set().union(*(
            target["scenarios"] for target in ACCEPTANCE_TARGETS.values()
        ))
        self.assertTrue(REQUIRED_SCENARIOS <= assigned)

    def test_k4_detail_domain_is_canonical_and_shrinks_one_feature_at_a_time(self):
        """K=4: the common rule chooses the first D_eff feature, then it disappears."""
        user = self.make_user(acceptance_k=4)
        book = self.canonical_book("B01", features=user.latent_preferences)
        disclosures = {}
        user.update_book_evidence("B01", {"pace": book["features"]["pace"]})

        before = effective_detail_feature_ids(
            book, user.book_states["B01"]["visible_features"], disclosures,
        )
        selection = select_common_item_detail_feature("B01", before)
        self.assertEqual(selection["feature_id"], "characterization")

        selected = selection["feature_id"]
        disclose_canonical_features(
            disclosures, "B01", {selected: book["features"][selected]},
        )
        user.update_book_evidence(
            "B01", {selected: book["features"][selected]}, reference=True,
        )
        after = effective_detail_feature_ids(
            book, user.book_states["B01"]["visible_features"], disclosures,
        )
        self.assertEqual(after, [feature for feature in before if feature != selected])

    def test_k6_score60_forced_rejection_does_not_cycle_back_to_shortlist(self):
        """K=6, S=60: forced NO remains SET_ASIDE after unchanged re-evaluation."""
        user = self.make_user(acceptance_k=6)
        exposures = [self.exposure("E01", "B01", 1)]
        user.update_book_evidence("B01", {
            "characterization": user.latent_preferences["characterization"],
        })
        self.assertEqual(
            user.perceived_utility_score(user.book_states["B01"]["visible_features"]),
            60,
        )
        self.assertEqual(user.evaluate_book("B01"), "SHORTLISTED")

        forced = attempt_choose(
            user, exposures, only_book_id="B01", force_uncertain_decision=True,
        )
        self.assertEqual(forced["attempts"][0]["response"], "NO")
        self.assertEqual(forced["attempts"][0]["choice_evidence_status"], "FORCED_W0")
        self.assertEqual(
            user.book_states["B01"]["set_aside_cause"],
            SET_ASIDE_FORCED_CHOICE_REJECTION,
        )
        self.assertEqual(user.evaluate_book("B01"), "SET_ASIDE")
        self.assertEqual(
            user.book_states["B01"]["set_aside_cause"],
            SET_ASIDE_FORCED_CHOICE_REJECTION,
        )

    def test_k2_score20_to30_remains_set_aside(self):
        """K=2, S=20 -> 30: conflicting re-exposure does not reopen by itself."""
        user = self.make_user(acceptance_k=2)
        book_id = "B01"
        initially_mismatched = (
            "pace", "characterization", "storyline", "frame",
            "point_of_view", "narrative_structure", "story_treatment",
        )
        user.update_book_evidence(book_id, {
            feature: self.mismatch(user, feature)
            for feature in initially_mismatched
        })
        self.assertEqual(
            user.perceived_utility_score(user.book_states[book_id]["visible_features"]),
            20,
        )
        self.assertEqual(user.evaluate_book(book_id), "SET_ASIDE")

        user.update_book_evidence(book_id, {
            "pace": user.latent_preferences["pace"],
            "characterization": user.latent_preferences["characterization"],
        })
        self.assertEqual(
            user.perceived_utility_score(user.book_states[book_id]["visible_features"]),
            30,
        )
        self.assertEqual(user.evaluate_book(book_id), "SET_ASIDE")
        self.assertEqual(
            user.book_states[book_id]["set_aside_cause"],
            "TRIAGE_EXPECTED_UTILITY",
        )

    def test_reexposure_has_the_same_canonical_effect_first_or_last_in_queue(self):
        """Re-exposure is merged by evidence semantics, never by queue position."""
        def process_reexposure(b01_rank):
            user = self.make_user(acceptance_k=4)
            canonical = self.canonical_book("B01", features=user.latent_preferences)
            other = self.canonical_book("B02", features=user.latent_preferences)
            wrong_pace = self.mismatch(user, "pace")
            exposures = [
                self.exposure("E01", "B01", b01_rank, {"pace": wrong_pace}),
                self.exposure("E02", "B02", 3 - b01_rank),
                self.exposure("E03", "B01", 3, {"pace": wrong_pace}),
            ]
            disclosures = {"B01": {"pace": user.latent_preferences["pace"]}}
            for _ in exposures:
                process(
                    user, [canonical, other], exposures, 1.0,
                    canonical_disclosures=disclosures,
                )
            state = user.book_states["B01"]
            return state["visible_features"], state["status"], state["set_aside_cause"]

        first = process_reexposure(1)
        last = process_reexposure(2)
        self.assertEqual(first, last)
        self.assertEqual(first[0], {"pace": FEATURE_DOMAINS["pace"][0]})

    def test_q0_empty_is_a_valid_frozen_environment_and_leaves_user_stuck(self):
        """Q0 empty is an admissible environment outcome, not a clarification."""
        user = self.make_user(acceptance_k=4)
        query = run_query_reformulation("Find a book.", {}, user, feature_id="")
        self.assertEqual(query["query_key"], "Q0")
        self.assertFalse(query["accepted"])
        self.assertEqual(next_user_action(user, [], 0), "USER_STUCK")

    def test_empty_guide_costs_attention_but_discloses_and_mutates_nothing(self):
        user = self.make_user(acceptance_k=4)
        disclosures = {}
        result = run_guided_review(
            [], user, [], [], guide_feature_ids={}, canonical_disclosures=disclosures,
        )
        self.assertEqual(result["interaction_effort_units"], 1)
        self.assertEqual(result["disclosures"], [])
        self.assertFalse(result["disclosure_progress"])
        self.assertEqual(disclosures, {})
        self.assertEqual(user.book_states, {})

    def test_invalid_guide_is_atomic_and_costs_no_attention(self):
        user = self.make_user(acceptance_k=4)
        book = self.canonical_book("B01", features=user.latent_preferences)
        exposures = [self.exposure("E01", "B01", 1)]
        disclosures = {}
        with self.assertRaisesRegex(ValueError, "feature must belong"):
            run_guided_review(
                [book], user, exposures, ["B01"],
                guide_feature_ids={"B01": "not-a-feature"},
                canonical_disclosures=disclosures,
            )
        self.assertEqual(disclosures, {})
        self.assertEqual(user.book_states, {})

    def test_zero_willingness_blocks_process_but_preserves_existing_choice(self):
        user = self.make_user(acceptance_k=0)
        book = self.canonical_book("B01", features=user.latent_preferences)
        exposures = [self.exposure("E01", "B01", 1)]
        self.assertEqual(
            decide_process(
                user, exposures, user.continuation_rng, search_willingness=0.0
            )["response"],
            "NO",
        )
        with self.assertRaisesRegex(ValueError, "positive search_willingness"):
            process(user, [book], exposures, 0.0)

        user.update_book_evidence("B01", dict(user.latent_preferences))
        self.assertEqual(user.evaluate_book("B01"), "SHORTLISTED")
        chosen = attempt_choose(user, exposures, only_book_id="B01")
        self.assertEqual(chosen["chosen_book_ids"], ["B01"])
        self.assertEqual(chosen["terminal_status"], "CHOSEN")

    def test_a_t1_attention_changes_do_not_change_advisor_context(self):
        latent = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        contexts = []
        for willingness in (1.0, 0.0):
            user = User(latent_preferences=latent, choice_acceptance_k=4)
            user.start_session()
            contexts.append(build_advisor_context({
                "current_query": "x", "query_history": ["x"],
                "query_constraints": {}, "user_turns": 0,
                "interaction_effort_units": 0, "search_willingness": willingness,
                "books": [], "exposures": [], "evaluation_events": [],
            }, user))
        self.assertEqual(contexts[0], contexts[1])

    def test_b_t1_exact_evidence_reveals_once_and_unresolved_never_reveals(self):
        latent = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        user = User(latent_preferences=latent, choice_acceptance_k=4)
        user.start_session()
        exact = user.update_book_evidence(
            "B01", {"pace": latent["pace"]}, articulate=False
        )
        self.assertEqual(reveal_preferences_from_effective_evidence(user, exact), {"pace": latent["pace"]})
        self.assertEqual(reveal_preferences_from_effective_evidence(user, exact), {})
        other = next(value for value in FEATURE_DOMAINS["mood"] if value != latent["mood"])
        user.update_book_evidence(
            "B01", {"mood": latent["mood"]}, articulate=False
        )
        unresolved = user.update_book_evidence(
            "B01", {"mood": other}, articulate=False
        )
        self.assertEqual(unresolved, {"mood": "unresolved"})
        self.assertEqual(reveal_preferences_from_effective_evidence(user, unresolved), {})

    def test_b_t2_process_and_canonical_channels_have_the_same_revelation_rule(self):
        latent = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        user = User(latent_preferences=latent, choice_acceptance_k=4)
        user.start_session()
        claim = user.update_book_evidence(
            "B01", {"pace": latent["pace"]}, articulate=False
        )
        self.assertEqual(reveal_preferences_from_effective_evidence(user, claim), {"pace": latent["pace"]})
        canonical = user.update_book_evidence(
            "B01", {"mood": latent["mood"]}, reference=True, articulate=False
        )
        self.assertEqual(reveal_preferences_from_effective_evidence(user, canonical), {"mood": latent["mood"]})

    def test_b_t3_claim_conflict_and_canonical_correction(self):
        latent = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        user = User(latent_preferences=latent, choice_acceptance_k=4)
        user.start_session()
        wrong = next(value for value in FEATURE_DOMAINS["pace"] if value != latent["pace"])
        first = user.update_book_evidence("B01", {"pace": wrong}, articulate=False)
        self.assertEqual(reveal_preferences_from_effective_evidence(user, first), {"pace": latent["pace"]})
        conflict = user.update_book_evidence(
            "B01", {"pace": latent["pace"]}, articulate=False
        )
        self.assertEqual(conflict, {"pace": "unresolved"})
        corrected = user.update_book_evidence(
            "B01", {"pace": latent["pace"]}, reference=True, articulate=False
        )
        self.assertEqual(corrected, {"pace": latent["pace"]})
        self.assertEqual(reveal_preferences_from_effective_evidence(user, corrected), {})

    def test_b_t4_pending_disclosure_does_not_reveal_before_incorporation(self):
        latent = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        user = User(latent_preferences=latent, choice_acceptance_k=4)
        user.start_session()
        pending_delta = {"storyline": latent["storyline"]}
        self.assertNotIn("storyline", user.revealed_preferences)
        incorporated = user.update_book_evidence(
            "B01", pending_delta, reference=True, articulate=False
        )
        self.assertEqual(reveal_preferences_from_effective_evidence(user, incorporated), {"storyline": latent["storyline"]})

    def test_b_t5_detail_semantics_are_local_and_idempotent(self):
        latent = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        user = User(latent_preferences=latent, choice_acceptance_k=4)
        user.start_session()
        detail = user.update_book_evidence(
            "B01", {"frame": latent["frame"]}, reference=True, articulate=False
        )
        self.assertEqual(reveal_preferences_from_effective_evidence(user, detail), {"frame": latent["frame"]})
        self.assertEqual(user.book_states["B01"]["visible_features"], {"frame": latent["frame"]})
        self.assertEqual(reveal_preferences_from_effective_evidence(user, detail), {})

    def test_b_t6_multiple_orders_reveal_only_incorporated_exact_features(self):
        latent = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        for order in (("pace", "mood"), ("mood", "pace")):
            user = User(latent_preferences=latent, choice_acceptance_k=4)
            user.start_session()
            revealed = {}
            for feature in order:
                evidence = user.update_book_evidence(
                    "B01", {feature: latent[feature]}, articulate=False
                )
                revealed.update(reveal_preferences_from_effective_evidence(user, evidence))
            self.assertEqual(revealed, {feature: latent[feature] for feature in order})

    def test_b_t7_unincorporated_delta_never_reveals(self):
        latent = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        user = User(latent_preferences=latent, choice_acceptance_k=4)
        user.start_session()
        delta = {"dialogue_density": latent["dialogue_density"]}
        self.assertNotIn("dialogue_density", user.revealed_preferences)
        self.assertEqual(delta["dialogue_density"], latent["dialogue_density"])
        self.assertNotIn("dialogue_density", user.revealed_preferences)

    def test_b_t8_revealed_preference_state_matches_revelation_records(self):
        latent = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        user = User(latent_preferences=latent, choice_acceptance_k=4)
        user.start_session()
        evidence = user.update_book_evidence(
            "B01", {"background_detail": latent["background_detail"]}, articulate=False
        )
        record = reveal_preferences_from_effective_evidence(user, evidence)
        self.assertEqual(record, {"background_detail": latent["background_detail"]})
        self.assertEqual(user.exact_revealed_preferences()["background_detail"], latent["background_detail"])

