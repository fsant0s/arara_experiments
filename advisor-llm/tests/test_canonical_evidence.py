import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.canonical_evidence import effective_detail_feature_ids
from feature_space import FEATURE_DOMAINS


def canonical_book():
    return {
        "book_id": "B01",
        "features": {
            feature: values[0]
            for feature, values in FEATURE_DOMAINS.items()
        },
    }


class EffectiveDetailDomainTests(unittest.TestCase):
    def test_effective_domain_excludes_only_disclosed_or_confirmed_facts(self):
        book = canonical_book()
        canonical = book["features"]
        mismatch = next(
            value for value in FEATURE_DOMAINS["storyline"]
            if value != canonical["storyline"]
        )
        visible = {
            "pace": canonical["pace"],          # confirmed claim
            "storyline": mismatch,                # canonical correction
            "frame": "unresolved",               # conflicting claims
            "mood": None,                          # unknown
            "characterization": canonical["characterization"],
        }
        disclosures = {"B01": {
            "characterization": canonical["characterization"],
        }}

        domain = effective_detail_feature_ids(book, visible, disclosures)

        self.assertNotIn("pace", domain)
        self.assertNotIn("characterization", domain)
        self.assertIn("storyline", domain)
        self.assertIn("frame", domain)
        self.assertIn("mood", domain)
        self.assertEqual(
            domain,
            [
                feature for feature in FEATURE_DOMAINS
                if feature not in {"pace", "characterization"}
            ],
        )

    def test_effective_domain_requires_a_complete_canonical_profile(self):
        book = canonical_book()
        book["features"].pop("pace")
        with self.assertRaisesRegex(ValueError, "complete canonical Book profile"):
            effective_detail_feature_ids(book, {}, {})


if __name__ == "__main__":
    unittest.main()
