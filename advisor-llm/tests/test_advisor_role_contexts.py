"""Deterministic public-context cuts for the Advisor A2 roles."""

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.advisor_context import (
    build_guide_specialist_context,
    build_item_detail_specialist_context,
    build_planner_context,
)
from feature_space import FEATURE_DOMAINS
from session import _item_detail_context


def _canonical_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _rendered_json(value):
    """Match the insertion-order-sensitive representation before B2.2."""
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _full_context():
    first_values = {
        feature_id: values[0]
        for feature_id, values in FEATURE_DOMAINS.items()
    }
    second_values = {
        feature_id: values[-1]
        for feature_id, values in FEATURE_DOMAINS.items()
    }
    return {
        "session": {
            "constraints": {"language": "English"},
            "revealed_preferences": {"pace": [first_values["pace"]]},
            "guide_order_domain": ["B02", "B01"],
            "current_process_queue": ["B01", "B02"],
        },
        "advisor_catalog": [
            {
                "book_id": "B01",
                "title": "First",
                "author": "Author One",
                "canonical_features": first_values,
                "exposures": [{
                    "recommender_feature_claims": {
                        "pace": first_values["pace"],
                    },
                }],
                "canonical_disclosed_features": {
                    "mood": first_values["mood"],
                },
                "user_incorporated_evidence": {
                    "pace": first_values["pace"],
                },
            },
            {
                "book_id": "B02",
                "title": "Second",
                "author": "Author Two",
                "canonical_features": second_values,
                "exposures": [{
                    "recommender_feature_claims": {
                        "pace": first_values["pace"],
                    },
                }],
                "canonical_disclosed_features": {},
                "user_incorporated_evidence": {"pace": "unresolved"},
            },
        ],
        "action_cards": [{
            "action": "GUIDED_REVIEW",
            "parameters": {
                "guide_feature_ids": {
                    "domains_by_book": {
                        "B01": ["narrative_structure"],
                        "B02": ["pace", "mood"],
                    },
                },
            },
        }],
    }


def _intent():
    return {"objective": "CHANGE_NEXT_BOOK"}


def _live_and_ledger_equivalent_contexts():
    """Same claims, with live insertion order versus ledger ``sort_keys`` order."""
    live = _full_context()
    claims_by_book = {
        "B01": [
            {
                "storyline": FEATURE_DOMAINS["storyline"][1],
                "pace": FEATURE_DOMAINS["pace"][0],
            },
            {
                "mood": FEATURE_DOMAINS["mood"][-1],
                "frame": FEATURE_DOMAINS["frame"][0],
            },
        ],
        "B02": [
            {
                "character_focus": FEATURE_DOMAINS["character_focus"][1],
                "action_intensity": FEATURE_DOMAINS["action_intensity"][2],
            },
            {
                "narrative_structure": FEATURE_DOMAINS["narrative_structure"][1],
                "dialogue_density": FEATURE_DOMAINS["dialogue_density"][0],
            },
        ],
    }
    for book in live["advisor_catalog"]:
        book["exposures"] = [
            {"recommender_feature_claims": claim}
            for claim in claims_by_book[book["book_id"]]
        ]

    ledger = deepcopy(live)
    for book in ledger["advisor_catalog"]:
        for exposure in book["exposures"]:
            claims = exposure["recommender_feature_claims"]
            exposure["recommender_feature_claims"] = {
                feature_id: claims[feature_id]
                for feature_id in sorted(claims)
            }
    return live, ledger


class AdvisorRoleContextTests(unittest.TestCase):
    def test_b2_live_and_ledger_claims_render_identically_per_role(self):
        """B2.1/B2.2: role contexts erase live/ledger claim-map order.

        Persisting an equivalent environment unit with ``sort_keys=True``
        changes the insertion order of claim maps. The role contexts retain
        the same facts while rendering byte-identically.
        """
        live, ledger = _live_and_ledger_equivalent_contexts()
        self.assertEqual(_canonical_json(live), _canonical_json(ledger))

        live_planner = build_planner_context(live)
        ledger_planner = build_planner_context(ledger)
        live_guide = build_guide_specialist_context(
            live,
            trigger_type="USER_REQUEST",
            request_reason="USER_STUCK",
            planner_intent=_intent(),
        )
        ledger_guide = build_guide_specialist_context(
            ledger,
            trigger_type="USER_REQUEST",
            request_reason="USER_STUCK",
            planner_intent=_intent(),
        )

        self.assertEqual(_canonical_json(live_planner), _canonical_json(ledger_planner))
        self.assertEqual(_canonical_json(live_guide), _canonical_json(ledger_guide))
        self.assertEqual(_rendered_json(live_planner), _rendered_json(ledger_planner))
        self.assertEqual(_rendered_json(live_guide), _rendered_json(ledger_guide))
        self.assertEqual(
            list(live_planner["advisor_catalog"][0]["exposures"][0][
                "recommender_feature_claims"
            ]),
            ["pace", "storyline"],
        )

    def test_b2_absent_claims_have_no_live_ledger_order_difference(self):
        """B2.1: absence of claims is already canonical in both role cuts."""
        live = _full_context()
        for book in live["advisor_catalog"]:
            book["exposures"] = [{"recommender_feature_claims": {}}]
        ledger = deepcopy(live)

        self.assertEqual(
            _rendered_json(build_planner_context(live)),
            _rendered_json(build_planner_context(ledger)),
        )
        self.assertEqual(
            _rendered_json(build_guide_specialist_context(
                live,
                trigger_type="USER_REQUEST",
                request_reason="USER_STUCK",
                planner_intent=_intent(),
            )),
            _rendered_json(build_guide_specialist_context(
                ledger,
                trigger_type="USER_REQUEST",
                request_reason="USER_STUCK",
                planner_intent=_intent(),
            )),
        )

    def test_planner_receives_a_deep_copy_of_the_complete_public_context(self):
        full = _full_context()

        planner = build_planner_context(full)

        self.assertEqual(_canonical_json(planner), _canonical_json(full))
        planner["session"]["constraints"]["language"] = "Portuguese"
        self.assertEqual(full["session"]["constraints"]["language"], "English")

    def test_guide_context_is_a_byte_preserving_structural_subset(self):
        full = _full_context()

        guide = build_guide_specialist_context(
            full,
            trigger_type="USER_REQUEST",
            request_reason="USER_STUCK",
            planner_intent=_intent(),
        )

        self.assertEqual(guide["trigger"], {
            "trigger_type": "USER_REQUEST",
            "request_reason": "USER_STUCK",
        })
        self.assertEqual(_canonical_json(guide["planner_intent"]), _canonical_json(_intent()))
        self.assertEqual(set(guide["planner_intent"]), {"objective"})
        self.assertNotIn("basis_feature_ids", guide["planner_intent"])
        self.assertNotIn("basis_book_ids", guide["planner_intent"])
        self.assertEqual(
            _canonical_json(guide["revealed_preferences"]),
            _canonical_json(full["session"]["revealed_preferences"]),
        )
        self.assertEqual(
            _canonical_json(guide["constraints"]),
            _canonical_json(full["session"]["constraints"]),
        )
        self.assertEqual(
            _canonical_json(guide["current_process_queue"]),
            _canonical_json(full["session"]["current_process_queue"]),
        )
        self.assertEqual(
            [book["book_id"] for book in guide["eligible_books"]],
            full["session"]["guide_order_domain"],
        )
        by_id = {book["book_id"]: book for book in full["advisor_catalog"]}
        domains = full["action_cards"][0]["parameters"]["guide_feature_ids"][
            "domains_by_book"
        ]
        for cut in guide["eligible_books"]:
            source = by_id[cut["book_id"]]
            with self.subTest(book_id=cut["book_id"]):
                for source_field, cut_field in (
                    ("canonical_features", "canonical_features"),
                    ("canonical_disclosed_features", "canonical_disclosures"),
                    ("user_incorporated_evidence", "user_incorporated_evidence"),
                ):
                    self.assertEqual(
                        _canonical_json(cut[cut_field]),
                        _canonical_json(source[source_field]),
                    )
                self.assertEqual(
                    _canonical_json(cut["disclosure_feature_ids"]),
                    _canonical_json(domains[cut["book_id"]]),
                )
                self.assertEqual(
                    _canonical_json(cut["recommender_feature_claims"]),
                    _canonical_json([
                        exposure["recommender_feature_claims"]
                        for exposure in source["exposures"]
                    ]),
                )
                self.assertNotIn("rank", cut)
                self.assertNotIn("score", cut)

    def test_item_detail_context_is_single_book_and_derives_d_eff_only(self):
        full = _full_context()

        detail = build_item_detail_specialist_context(full, book_id="B01")

        source = next(
            book for book in full["advisor_catalog"] if book["book_id"] == "B01"
        )
        self.assertEqual(detail["requested_book"], {"book_id": "B01"})
        self.assertEqual(set(detail["book"]), {
            "book_id", "title", "author", "canonical_features",
            "user_incorporated_evidence", "canonical_disclosures",
        })
        self.assertEqual(
            _canonical_json(detail["book"]["canonical_features"]),
            _canonical_json(source["canonical_features"]),
        )
        self.assertEqual(
            _canonical_json(detail["book"]["user_incorporated_evidence"]),
            _canonical_json(source["user_incorporated_evidence"]),
        )
        self.assertEqual(
            _canonical_json(detail["book"]["canonical_disclosures"]),
            _canonical_json(source["canonical_disclosed_features"]),
        )
        self.assertEqual(
            detail["effective_detail_feature_ids"],
            [
                feature_id for feature_id in FEATURE_DOMAINS
                if feature_id not in {"pace", "mood"}
            ],
        )
        self.assertNotIn("B02", _canonical_json(detail).decode("utf-8"))

    def test_execution_uses_the_same_item_detail_context_builder(self):
        full = _full_context()
        expected = build_item_detail_specialist_context(full, book_id="B01")

        with patch("session.build_advisor_context", return_value=full):
            observed = _item_detail_context({}, object(), "B01")

        self.assertEqual(_canonical_json(observed), _canonical_json(expected))

    def test_all_role_contexts_reject_private_state_at_their_boundary(self):
        full = _full_context()
        full["session"]["choice_acceptance_k"] = 4

        for builder, kwargs in (
            (build_planner_context, {}),
            (build_guide_specialist_context, {
                "trigger_type": "USER_REQUEST",
                "request_reason": "USER_STUCK",
                "planner_intent": _intent(),
            }),
            (build_item_detail_specialist_context, {"book_id": "B01"}),
        ):
            with self.subTest(builder=builder.__name__):
                with self.assertRaisesRegex(ValueError, "choice_acceptance_k"):
                    builder(full, **kwargs)

    def test_role_context_builders_do_not_change_the_full_context(self):
        full = _full_context()
        build_planner_context(full)
        build_guide_specialist_context(
            full,
            trigger_type="RECOMMENDER_RESPONSE",
            request_reason=None,
            planner_intent=_intent(),
        )
        build_item_detail_specialist_context(full, book_id="B01")

        self.assertEqual(full, _full_context())


if __name__ == "__main__":
    unittest.main()
