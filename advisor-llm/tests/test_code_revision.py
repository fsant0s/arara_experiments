"""Experiment outputs under results/ never change the recorded code revision."""

import contextlib
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts" / "run_experiment.py")
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)

from experiment.recommender_ledger import RecommenderResponseLedger
from experiment.snapshot import current_code_revision


def git(*arguments):
    subprocess.run(
        [
            "git",
            "-c", "user.name=test",
            "-c", "user.email=test@example.invalid",
            "-c", "commit.gpgsign=false",
            *arguments,
        ],
        check=True,
        capture_output=True,
    )


class CodeRevisionTests(unittest.TestCase):
    def test_results_outputs_are_not_code_changes(self):
        """Uses a local temporary repository with the project's own .gitignore."""
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            git("init", "-q")
            shutil.copyfile(ROOT / ".gitignore", ".gitignore")
            source = Path("src") / "module.py"
            source.parent.mkdir()
            source.write_text("VALUE = 1\n", encoding="utf-8")
            git("add", ".gitignore", str(source))
            git("commit", "-q", "-m", "base")

            clean = current_code_revision()
            self.assertNotIn("+DIRTY", clean)
            self.assertNotEqual(clean, "UNVERSIONED")

            output = Path("results") / "development" / "goodreads"
            EXPERIMENT.write_json(output / "status.json", {"status": "IN_PROGRESS"})
            RecommenderResponseLedger(output / "recommender_ledger")
            (output / "recommender_ledger" / "environment-x.json").write_text("{}", encoding="utf-8")
            for relative in ("episodes/episode.json", "runs/ALWAYS_SILENT/episode.json", "llm_responses/scope/key.jsonl"):
                (output / relative).parent.mkdir(parents=True, exist_ok=True)
                (output / relative).write_text("{}", encoding="utf-8")
            self.assertEqual(current_code_revision(), clean)

            source.write_text("VALUE = 2\n", encoding="utf-8")
            self.assertEqual(current_code_revision(), clean + "+DIRTY")


if __name__ == "__main__":
    unittest.main()
