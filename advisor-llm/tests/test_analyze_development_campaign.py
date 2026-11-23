import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location(
    "analyze_development_campaign",
    ROOT / "scripts" / "analyze_development_campaign.py",
)
ANALYZE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYZE)


class AnalyzeDevelopmentCampaignTests(unittest.TestCase):
    def test_tuning_analysis_replaces_only_the_parent_llm_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            child = directory / "child"
            child.mkdir()
            context = {
                "parent_output_dir": str((directory / "parent").resolve()),
                "run_kind": "DEVELOPMENT_TUNING_CYCLE",
            }
            (child / "status.json").write_text(
                json.dumps({"tuning": context}), encoding="utf-8",
            )
            parent = {
                "episodes": {"episode": {"episode_id": "episode"}},
            }
            child_runs = {"LLM_ADVISOR_POLICY": ["new-llm"]}
            parent_runs = {
                "LLM_ADVISOR_POLICY": ["old-llm"],
                "ALWAYS_SILENT": ["silent"],
            }
            captured = {}
            with (
                patch.object(ANALYZE, "load_verified_parent_episodes", return_value=parent),
                patch.object(
                    ANALYZE,
                    "load_verified_run_inventory",
                    return_value={"runs": {Path("run"): {"condition": "LLM_ADVISOR_POLICY"}}},
                ),
                patch.object(
                    ANALYZE, "_runs_by_policy",
                    side_effect=[child_runs, parent_runs],
                ),
                patch.object(
                    ANALYZE, "calculate_development_diagnostics",
                    side_effect=lambda runs, episodes: captured.update(
                        runs=runs, episodes=episodes
                    ) or {"ok": True},
                ),
            ):
                report = ANALYZE.load_campaign(child)

        self.assertEqual(report, {"ok": True})
        self.assertEqual(captured["runs"]["LLM_ADVISOR_POLICY"], ["new-llm"])
        self.assertEqual(captured["runs"]["ALWAYS_SILENT"], ["silent"])
        self.assertEqual(captured["episodes"], parent["episodes"])
