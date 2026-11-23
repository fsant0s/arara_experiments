import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from experiment.trace import print_trace


class ExperimentTraceTests(unittest.TestCase):
    def test_prints_text_and_structured_messages(self):
        output = io.StringIO()
        with redirect_stdout(output):
            print_trace("USER", "ADVISOR", "help me choose")
            print_trace("ADVISOR", "USER", {"action": "PREFERENCE_ELICITATION"})

        self.assertEqual(
            output.getvalue(),
            'USER -> ADVISOR\nhelp me choose\n'
            'ADVISOR -> USER\n{\n  "action": "PREFERENCE_ELICITATION"\n}\n',
        )

    def test_prints_structured_message_with_mixed_key_types(self):
        output = io.StringIO()
        with redirect_stdout(output):
            print_trace("USER", "SESSION", {0.5: "prior", "action": "PROCESS"})

        self.assertIn('"0.5": "prior"', output.getvalue())
        self.assertIn('"action": "PROCESS"', output.getvalue())


if __name__ == "__main__":
    unittest.main()
