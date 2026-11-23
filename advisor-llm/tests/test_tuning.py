import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from experiment import tuning


def make_parent(root, *, status="COMPLETED"):
    root = Path(root)
    (root / "episodes").mkdir(parents=True)
    episode_path = root / "episodes" / "episode.json"
    episode_path.write_text("{}", encoding="utf-8")
    summary_path = root / "summary.json"
    summary_path.write_text(json.dumps({
        "artifact_status": "COMPLETED",
        "comparison_fingerprint": "comparison",
        "policies": ["LLM_ADVISOR_POLICY", "ALWAYS_SILENT"],
        "episodes": [{
            # The runner writes project-relative artifact paths, not paths
            # relative to the campaign root.
            "path": "results/example/parent/episodes/episode.json",
            "sha256": tuning.sha256(episode_path.read_bytes()).hexdigest(),
        }],
    }), encoding="utf-8")
    (root / "status.json").write_text(json.dumps({
        "status": status,
        "manifest": {"sha256": "manifest"},
        "comparison_fingerprint": "comparison",
        "frozen_q0_set_sha256": "frozen-q0",
        "summary": {"sha256": tuning.sha256(summary_path.read_bytes()).hexdigest()},
    }), encoding="utf-8")
    (root / "recommender_ledger").mkdir()
    (root / "recommender_ledger" / "ledger.json").write_text(
        '{"response":"parent"}\n', encoding="utf-8",
    )


def parent_episode():
    return {
        "configuration": {
            "code_revision": "parent-commit",
            "source_sha256": "parent-source",
            "environment_version": {"sha256": "environment"},
        },
    }


class AdvisorOnlyTuningTests(unittest.TestCase):
    def test_builds_sealed_context_for_clean_allowed_change(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            parent = directory / "parent"
            make_parent(parent)
            child_ledger = directory / "child" / "recommender_ledger"
            child_ledger.mkdir(parents=True)
            (child_ledger / "ledger.json").write_text(
                '{"response":"parent"}\n', encoding="utf-8",
            )
            with (
                patch.object(tuning, "load_episode", return_value=parent_episode()),
                patch.object(
                    tuning,
                    "validate_advisor_only_changes",
                    return_value={
                        "base_revision": "tuning-base",
                        "infrastructure_paths": ["src/experiment/tuning.py"],
                        "policy_paths": ["src/advisor/policy/llm_selector.py"],
                    },
                ),
            ):
                context = tuning.build_advisor_only_tuning_context(
                    parent_dir=parent,
                    output_dir=directory / "child",
                    manifest_sha256="manifest",
                    policies=["LLM_ADVISOR_POLICY"],
                    frozen_episodes_dir=parent / "episodes",
                    frozen_q0_dir=None,
                    recommender_response_ledger=child_ledger,
                    cycle=1,
                    base_revision="tuning-base",
                    llm_mode="record",
                    llm_response_dir=directory / "child" / "llm_responses",
                    current_environment_sha256="environment",
                    advisor_policy_model="openai/gpt-5.4",
                )

        self.assertEqual(context["run_kind"], "DEVELOPMENT_TUNING_CYCLE")
        self.assertEqual(context["cycle"], 1)
        self.assertEqual(
            context["policy_paths_after_base"],
            ["src/advisor/policy/llm_selector.py"],
        )
        self.assertEqual(context["advisor_policy_model"], "openai/gpt-5.4")

    def test_rejects_shared_runtime_change_before_execution(self):
        with (
            patch.object(tuning, "working_tree_is_clean", return_value=True),
            patch.object(tuning, "_git_revision_exists", return_value=True),
            patch.object(tuning, "_is_ancestor", return_value=True),
            patch.object(
                tuning, "_allowlist_from_base",
                side_effect=[
                    frozenset({"src/experiment/tuning.py"}),
                    frozenset({"src/advisor/policy/llm_selector.py"}),
                ],
            ),
            patch.object(
                tuning, "changed_runtime_paths_since",
                side_effect=[{"src/experiment/tuning.py"}, {"src/session.py"}],
            ),
            self.assertRaisesRegex(ValueError, "run all five policies"),
        ):
            tuning.validate_advisor_only_changes("parent-commit", "tuning-base")

    def test_allows_reviewed_policy_history_before_a_fresh_tuning_base(self):
        with (
            patch.object(tuning, "working_tree_is_clean", return_value=True),
            patch.object(tuning, "_git_revision_exists", return_value=True),
            patch.object(tuning, "_is_ancestor", return_value=True),
            patch.object(
                tuning, "_allowlist_from_base",
                side_effect=[
                    frozenset({"src/experiment/tuning.py"}),
                    frozenset({"src/advisor/policy/llm_selector.py"}),
                ],
            ),
            patch.object(
                tuning, "changed_runtime_paths_since",
                side_effect=[
                    {
                        "src/experiment/tuning.py",
                        "src/advisor/policy/llm_selector.py",
                    },
                    set(),
                ],
            ),
        ):
            changes = tuning.validate_advisor_only_changes(
                "parent-commit", "tuning-base",
            )

        self.assertEqual(
            changes["infrastructure_paths"],
            ["src/advisor/policy/llm_selector.py", "src/experiment/tuning.py"],
        )

    def test_requires_parent_episodes_and_only_the_llm_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            parent = directory / "parent"
            make_parent(parent)
            with self.assertRaisesRegex(ValueError, "exactly --policies"):
                tuning.build_advisor_only_tuning_context(
                    parent_dir=parent,
                    output_dir=directory / "child",
                    manifest_sha256="manifest",
                    policies=["LLM_ADVISOR_POLICY", "ALWAYS_SILENT"],
                    frozen_episodes_dir=parent / "episodes",
                    frozen_q0_dir=None,
                    recommender_response_ledger=directory / "child" / "recommender_ledger",
                    cycle=1,
                    base_revision="tuning-base",
                    llm_mode="record",
                    llm_response_dir=directory / "child" / "llm_responses",
                    current_environment_sha256="environment",
                )

    def test_rejects_parent_episode_mutated_after_its_summary_was_written(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            parent = Path(directory) / "parent"
            make_parent(parent)
            (parent / "episodes" / "episode.json").write_text(
                '{"changed":true}', encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "episode hash differs"):
                tuning.load_verified_parent_episodes(parent)
            with self.assertRaisesRegex(ValueError, "requires --frozen-episodes-dir"):
                tuning.build_advisor_only_tuning_context(
                    parent_dir=parent,
                    output_dir=directory / "child",
                    manifest_sha256="manifest",
                    policies=["LLM_ADVISOR_POLICY"],
                    frozen_episodes_dir=directory / "other",
                    frozen_q0_dir=None,
                    recommender_response_ledger=directory / "child" / "recommender_ledger",
                    cycle=1,
                    base_revision="tuning-base",
                    llm_mode="record",
                    llm_response_dir=directory / "child" / "llm_responses",
                    current_environment_sha256="environment",
                )

    def test_rejects_mutated_run_before_loading_it_for_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "cycle"
            run_path = root / "runs" / "LLM_ADVISOR_POLICY" / "run.json"
            run_path.parent.mkdir(parents=True)
            run_path.write_text("{}", encoding="utf-8")
            summary_path = root / "summary.json"
            summary_path.write_text(json.dumps({
                "artifact_status": "COMPLETED",
                "runs": [{
                    "path": "results/cycle/runs/LLM_ADVISOR_POLICY/run.json",
                    "sha256": tuning.sha256(run_path.read_bytes()).hexdigest(),
                }],
            }), encoding="utf-8")
            (root / "status.json").write_text(json.dumps({
                "status": "COMPLETED",
                "summary": {"sha256": tuning.sha256(summary_path.read_bytes()).hexdigest()},
            }), encoding="utf-8")
            run_path.write_text('{"tampered":true}', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "runs hash differs"):
                tuning.load_verified_run_inventory(root, label="cycle")

    def test_runtime_diff_disables_git_rename_detection(self):
        captured = []
        with patch.object(
            tuning, "_git_output",
            side_effect=lambda arguments: captured.append(arguments) or (
                "src/advisor/advisor_context.py\n"
                "src/advisor/policy/public_projections.py\n"
            ),
        ):
            changed = tuning.changed_runtime_paths_since("base", "HEAD")

        self.assertIn("--no-renames", captured[0])
        self.assertEqual(changed, {
            "src/advisor/advisor_context.py",
            "src/advisor/policy/public_projections.py",
        })
