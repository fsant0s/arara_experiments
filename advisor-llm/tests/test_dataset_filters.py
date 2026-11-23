from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset.adapters.filters import text_exclusion_reason


class SharedFilterTests(unittest.TestCase):
    def test_screens_third_party_known_item_and_meta(self):
        self.assertEqual(text_exclusion_reason("Gift ideas", "for my son who is 10"), "THIRD_PARTY")
        self.assertEqual(text_exclusion_reason("Help", "Trying to remember a book I read"), "KNOWN_ITEM")
        self.assertEqual(text_exclusion_reason("[META] rules", "body"), "META_POST")
        self.assertIsNone(text_exclusion_reason("Cozy fantasy", "I want something warm to read."))


if __name__ == "__main__":
    unittest.main()
