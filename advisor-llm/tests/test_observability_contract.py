import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


class ObservabilityContractTests(unittest.TestCase):
    def test_live_advisor_artifacts_have_no_legacy_action_interface(self):
        paths = [
            ROOT / "src" / "advisor",
            ROOT / "src" / "session.py",
            ROOT / "src" / "metrics" / "experiment_metrics.py",
            ROOT / "scripts" / "render_selector_trace.py",
        ]
        legacy_names = (
            "question_id",
            "comparison_id",
            "TRIAGE",
            "OPTION_REFINEMENT",
            "max_user_steps",
        )
        source_files = [
            path
            for root in paths
            for path in (
                root.rglob("*.py") if root.is_dir() else [root]
            )
        ]
        for path in source_files:
            text = path.read_text(encoding="utf-8")
            for name in legacy_names:
                with self.subTest(path=path, name=name):
                    self.assertNotIn(name, text)


if __name__ == "__main__":
    unittest.main()
