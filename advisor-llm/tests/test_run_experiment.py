import hashlib
import importlib.util
import contextlib
from copy import deepcopy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
SPEC = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts" / "run_experiment.py")
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)

from config import USER_BEHAVIOR_PARAMETERS
from experiment import create_episode
from experiment.artifacts import MODEL1_SNAPSHOT_CONTRACT, load_episode
from experiment.snapshot import environment_version
from feature_space import FEATURE_DOMAINS
from user import PREFERENCE_GENERATION
from dataset import frozen_profile_inventory, historical_books_for_request, load_frozen_split
from frozen_split_fixtures import write_goodreads_source
from experiment.snapshot import configuration_snapshot
from advisor.context.query_context import (
    QueryContextSemanticError,
    QueryContextTechnicalError,
)


def request_record_fixture(*, source, request, profile_availability, curation=None):
    """Request record in the schema read by dataset.load_request_records."""
    return {
        "schema_version": 1,
        "source": source,
        "request": request,
        "profile_availability": profile_availability,
        "curation": curation or {"decision": "PENDING", "reason": None, "evidence": None, "provenance": None},
    }


def write_jsonl(path, records):
    Path(path).write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def zero_usage():
    return {
        "llm_call_count": 0,
        "llm_total_tokens": 0,
        "llm_duration_seconds": 0,
        "llm_cost_usd": 0.0,
        "llm_input_cost_usd": 0.0,
        "llm_output_cost_usd": 0.0,
        "llm_total_cost_usd": 0.0,
        "cache_hit_count": 0,
        "cache_miss_count": 0,
    }


def prepared_episode_for_orchestrator():
    return {
        "episode_id": "EXAMPLE-1-rep-1",
        "replication": {"replication_id": 1, "seed": 42},
        "initial_environment": {"books": []},
        "configuration": {
            "models": {},
            "parameters": {"user_behavior": {}},
            "code_revision": "test",
            "environment_version": environment_version(),
        },
    }


def condition_run(episode_id, condition, *, failure=None):
    usage = zero_usage()
    return {
        "episode_id": episode_id,
        "condition": condition,
        "terminal_status": "ERROR" if failure else "ABANDONED",
        "final_state": {} if failure is None else {"technical_failure": failure},
        "events": [],
        "usage": {
            "condition_execution": usage,
            "actually_paid": usage,
        },
    }


def request(record_id):
    return request_record_fixture(
        source={"dataset": "EXAMPLE", "record_id": record_id, "source_url": "https://example.test", "raw_record_path": "raw.jsonl", "author_id": "u", "request_date": "2020-01-01"},
        request={"title": "Title", "text": "Recommend a book.", "language": "en"},
        profile_availability="QUERY_ONLY",
        curation={"decision": "INCLUDED", "reason": "Eligible.", "evidence": "Recommend.", "provenance": {"actor": "TEST"}},
    )


class RunExperimentTests(unittest.TestCase):
    def test_tuning_output_cannot_be_resumed_as_an_ordinary_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            status = Path(directory) / "status.json"
            context = {
                "run_kind": "DEVELOPMENT_TUNING_CYCLE",
                "cycle": 1,
                "advisor_policy_model": "openai/gpt-5.4",
            }
            status.write_text(json.dumps({"tuning": context}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires its original tuning"):
                EXPERIMENT.validate_tuning_output_identity(status, None)
            with self.assertRaisesRegex(ValueError, "different Advisor-only tuning"):
                EXPERIMENT.validate_tuning_output_identity(
                    status, {"run_kind": "DEVELOPMENT_TUNING_CYCLE", "cycle": 2},
                )
            with self.assertRaisesRegex(ValueError, "different Advisor-only tuning"):
                EXPERIMENT.validate_tuning_output_identity(
                    status,
                    {
                        "run_kind": "DEVELOPMENT_TUNING_CYCLE",
                        "cycle": 1,
                        "advisor_policy_model": "openai/gpt-5.4-mini",
                    },
                )
            EXPERIMENT.validate_tuning_output_identity(status, context)

    def test_policy_model_flag_requires_an_advisor_only_tuning_cycle(self):
        with contextlib.redirect_stderr(io.StringIO()):
            result = EXPERIMENT.main([
                "--manifest", "unused.json",
                "--output-dir", "unused",
                "--policies", "LLM_ADVISOR_POLICY",
                "--tuning-policy-model", "openai/gpt-5.4",
            ])

        self.assertEqual(result, 2)

    def test_tuning_identity_is_written_before_an_interrupted_first_run(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            record = request("one")
            manifest = {
                "schema_version": 1,
                "selection": {"record_ids": ["one"]},
                "replications": {"seeds": [42]},
                "planned_episodes": 1,
            }
            frozen = directory / "parent" / "episodes"
            frozen.mkdir(parents=True)
            (frozen / EXPERIMENT.episode_name(record, 42, 1)).write_text(
                "{}", encoding="utf-8",
            )
            frozen_episode = {
                "episode_id": EXPERIMENT.episode_id(record, 1),
                "source": record["source"],
                "replication": {"seed": 42, "replication_id": 1},
                "preparation_usage": zero_usage(),
                "configuration": {
                    "models": {}, "environment_version": {"sha256": "environment"},
                },
            }
            inputs = {
                "history_records": None,
                "requests_by_id": {"one": record},
                "request_inventory": {"path": "ignored", "sha256": "request"},
                "profile_inventory": None,
            }
            context = {"run_kind": "DEVELOPMENT_TUNING_CYCLE", "cycle": 1}
            writes = []
            with (
                contextlib.redirect_stdout(io.StringIO()),
                patch.object(EXPERIMENT, "load_manifest", return_value=manifest),
                patch.object(EXPERIMENT, "load_experiment_inputs", return_value=inputs),
                patch.object(EXPERIMENT, "load_episode", return_value=frozen_episode),
                patch.object(EXPERIMENT, "environment_version", return_value={"sha256": "environment"}),
                patch.object(EXPERIMENT, "source_sha256", return_value="source"),
                patch.object(EXPERIMENT, "file_sha256", return_value="manifest"),
                patch.object(
                    EXPERIMENT, "write_json",
                    side_effect=lambda path, value: writes.append((Path(path), value)),
                ),
                patch.object(
                    EXPERIMENT, "execute_condition_file",
                    side_effect=RuntimeError("interrupt"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "interrupt"):
                    EXPERIMENT.run_experiment(
                        manifest_path=directory / "manifest.json",
                        output_dir=directory / "child",
                        policies=["LLM_ADVISOR_POLICY"],
                        llm_mode="live",
                        llm_response_dir=None,
                        resume=False,
                        overwrite=False,
                        frozen_episodes_dir=frozen,
                        tuning_context=context,
                    )

        self.assertEqual(writes[0][0].name, "status.json")
        self.assertEqual(writes[0][1]["tuning"], context)

    def test_frozen_q0_is_injected_without_live_extraction_and_sealed_on_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            manifest = directory / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1, "dataset": "EXAMPLE",
                "q0_review_mode": "strict",
                "source_inventory": {"path": "ignored"},
                "selection": {"records": 1, "record_ids": ["one"]},
                "replications": {"count": 1, "seeds": [42]}, "planned_episodes": 1,
            }))
            record = request("one")
            context = {
                "constraints": {}, "constraint_evidence": {},
                "revealed_preferences": {}, "revealed_preference_evidence": {},
            }
            episode = {
                **prepared_episode_for_orchestrator(),
                "episode_id": EXPERIMENT.episode_id(record, 1),
                "source": record["source"], "request": {"query": "Recommend a book."},
                "user": {"choice_acceptance_k": 4},
            }
            captured = {}
            def prepare(**kwargs):
                captured.update(kwargs)
                return deepcopy(episode), zero_usage()
            def write_episode(_, written, __, **___):
                captured["written"] = deepcopy(written)
            run = condition_run(episode["episode_id"], "ALWAYS_SILENT")
            inputs = {
                "history_records": None, "requests_by_id": {"one": record},
                "request_inventory": {"path": "ignored", "sha256": "request"},
                "profile_inventory": None,
            }
            with (
                contextlib.redirect_stdout(io.StringIO()),
                patch.object(EXPERIMENT, "load_experiment_inputs", return_value=inputs),
                patch.object(EXPERIMENT, "file_sha256", return_value="manifest"),
                patch.object(EXPERIMENT, "environment_version", return_value={"sha256": "environment"}),
                patch.object(EXPERIMENT, "source_sha256", return_value="source"),
                patch.object(EXPERIMENT, "load_approved_q0_set", return_value=({"one": context}, "set", [{"record_id": "one", "q0_sha256": "sealed", "review": "APPROVED", "extraction_status": "VALID", "note": None}], [zero_usage()])),
                patch.object(EXPERIMENT, "prepare_episode", side_effect=prepare),
                patch.object(EXPERIMENT, "write_prepared_episode", side_effect=write_episode),
                patch.object(EXPERIMENT, "execute_condition_file", return_value=run),
            ):
                _, summary = EXPERIMENT.run_experiment(
                    manifest_path=manifest, output_dir=directory / "out",
                    policies=["ALWAYS_SILENT"], llm_mode="live", llm_response_dir=None,
                    resume=False, overwrite=False, frozen_q0_dir=directory / "frozen",
                )
        self.assertEqual(captured["frozen_query_context"], context)
        self.assertEqual(captured["query_cache_dir"], None)
        self.assertEqual(captured["written"]["q0_sha256"], "sealed")
        self.assertEqual(summary["reporting_panels"]["human_agreement"]["record_ids"], ["one"])
        self.assertIn(
            "human_agreement", summary["panel_paired_policy_comparisons"],
        )

    def _run_frozen_campaign(
        self, directory, q0_records, *, frozen_q0_dir, review_mode="record_only",
        set_sha256="set", resume=False,
    ):
        record_ids = [record["record_id"] for record in q0_records]
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({
            "schema_version": 1, "dataset": "EXAMPLE",
            "q0_review_mode": review_mode,
            "source_inventory": {"path": "ignored"},
            "selection": {"records": len(record_ids), "record_ids": record_ids},
            "replications": {"count": 1, "seeds": [42]},
            "planned_episodes": len(record_ids),
        }))
        requests = {record_id: request(record_id) for record_id in record_ids}
        context = {
            "constraints": {}, "constraint_evidence": {},
            "revealed_preferences": {}, "revealed_preference_evidence": {},
        }
        prepared = []

        def prepare(**kwargs):
            episode = {
                **prepared_episode_for_orchestrator(),
                "episode_id": kwargs["episode_id"],
                "source": kwargs["source"],
                "request": {"query": "Recommend a book."},
                "user": {"choice_acceptance_k": 4},
            }
            prepared.append(episode["episode_id"])
            return episode, zero_usage()

        inputs = {
            "history_records": None, "requests_by_id": requests,
            "request_inventory": {"path": "ignored", "sha256": "request"},
            "profile_inventory": None,
        }
        approved = (
            {record_id: context for record_id in record_ids},
            set_sha256, q0_records, [zero_usage() for _ in record_ids],
        )
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(EXPERIMENT, "load_experiment_inputs", return_value=inputs),
            patch.object(EXPERIMENT, "file_sha256", return_value="manifest"),
            patch.object(EXPERIMENT, "environment_version", return_value={"sha256": "environment"}),
            patch.object(EXPERIMENT, "source_sha256", return_value="source"),
            patch.object(EXPERIMENT, "load_approved_q0_set", return_value=approved),
            patch.object(EXPERIMENT, "prepare_episode", side_effect=prepare),
            patch.object(EXPERIMENT, "write_prepared_episode"),
            patch.object(
                EXPERIMENT, "execute_condition_file",
                side_effect=lambda **kwargs: condition_run(prepared[-1], kwargs["condition"]),
            ),
        ):
            return EXPERIMENT.run_experiment(
                manifest_path=manifest, output_dir=directory / "out",
                policies=["ALWAYS_SILENT"], llm_mode="live", llm_response_dir=None,
                resume=resume, overwrite=False, frozen_q0_dir=frozen_q0_dir,
            )[1]

    def test_record_only_agreement_panel_excludes_disagreement_and_extraction_failure(self):
        records = [
            {"record_id": "agree", "q0_sha256": "a", "review": "APPROVED", "extraction_status": "VALID", "note": None},
            {"record_id": "disagree", "q0_sha256": "b", "review": "REJECTED", "extraction_status": "VALID", "note": "wrong genre"},
            {"record_id": "failed", "q0_sha256": "c", "review": "EXTRACTION_FAILURE", "extraction_status": "SEMANTIC_FAILURE", "note": "error"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            summary = self._run_frozen_campaign(
                Path(directory), records, frozen_q0_dir=Path(directory) / "frozen",
            )
        panels = summary["reporting_panels"]
        self.assertEqual(panels["full_panel"]["record_ids"], ["agree", "disagree", "failed"])
        self.assertEqual(panels["human_agreement"]["record_ids"], ["agree"])
        diagnostics = summary["frozen_q0_diagnostics"]
        self.assertEqual(diagnostics["review_mode"], "record_only")
        self.assertEqual(diagnostics["human_disagreement_record_ids"], ["disagree"])
        self.assertEqual(diagnostics["extraction_failure_record_ids"], ["failed"])
        for panel in ("full_panel", "human_agreement"):
            self.assertIn("ALWAYS_SILENT", summary["panel_policy_metrics"][panel])
            self.assertIn(panel, summary["panel_paired_policy_comparisons"])

    def test_campaign_without_frozen_q0_reports_no_q0_panels(self):
        records = [{"record_id": "one", "q0_sha256": "a", "review": "APPROVED", "extraction_status": "VALID", "note": None}]
        with tempfile.TemporaryDirectory() as directory:
            summary = self._run_frozen_campaign(Path(directory), records, frozen_q0_dir=None)
        for key in (
            "frozen_q0_diagnostics", "reporting_panels",
            "panel_policy_metrics", "panel_paired_policy_comparisons",
            "frozen_q0_review_mode",
        ):
            self.assertNotIn(key, summary)

    def test_frozen_root_resume_requires_the_same_flag_set_and_review_mode(self):
        records = [{"record_id": "one", "q0_sha256": "a", "review": "APPROVED", "extraction_status": "VALID", "note": None}]
        cases = (
            ("no flag", {"frozen_q0_dir": None}, {}, "requires its original --frozen-q0-dir"),
            ("other set", {"set_sha256": "other"}, {}, "different frozen Q0 set"),
            ("other mode", {}, {"frozen_q0_review_mode": "strict"}, "different frozen Q0 review mode"),
        )
        for label, run_options, status_override, message in cases:
            with self.subTest(label), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                (directory / "out").mkdir()
                (directory / "out" / "status.json").write_text(json.dumps({
                    "frozen_q0_set_sha256": "set",
                    "frozen_q0_review_mode": "record_only",
                    **status_override,
                }))
                options = {"frozen_q0_dir": directory / "frozen", **run_options}
                with self.assertRaisesRegex(ValueError, message):
                    self._run_frozen_campaign(directory, records, resume=True, **options)

    def test_resume_configuration_rejects_book_evidence_contract_changes(self):
        base = {
            "models": {"ADVISOR": "model"},
            "parameters": {"user_behavior": {}},
            "environment_version": {
                "sha256": "old-environment",
                "components": {"prompts": {
                    "book_profile": {"sha256": "old", "text": "old"},
                    "book_constraint_assessment": {"sha256": "old", "text": "old"},
                    "selector": {"sha256": "same", "text": "same"},
                }},
            },
            "policy": "LLM_ADVISOR_POLICY",
        }
        changed_profile = {
            **base,
            "environment_version": {
                "sha256": "new-environment",
                "components": {"prompts": {
                    "book_profile": {"sha256": "new", "text": "new"},
                    "book_constraint_assessment": {"sha256": "new", "text": "new"},
                    "selector": {"sha256": "same", "text": "same"},
                }},
            },
        }
        self.assertFalse(EXPERIMENT._same_static_configuration(
            base,
            changed_profile,
        ))

    def test_parser_has_no_memory_switches(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            EXPERIMENT.parse_args(["--manifest", "m", "--output-dir", "o", "--policies", "LLM_ADVISOR_POLICY", "--memory", "off"])

    def test_parser_rejects_generic_migration_switches(self):
        for option in ("--allow-code-migration", "--allow-planner-budget-migration"):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                EXPERIMENT.parse_args([
                    "--manifest", "m", "--output-dir", "o",
                    "--policies", "LLM_ADVISOR_POLICY", option,
                ])

    def test_resume_reuses_explicit_frozen_episode_source(self):
        """A technical retry must not prepare a fresh environment."""
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            inventory = directory / "requests.jsonl"
            record = request("1")
            write_jsonl(inventory, [record])
            manifest = directory / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1,
                "source_inventory": {
                    "path": str(inventory),
                    "sha256": hashlib.sha256(inventory.read_bytes()).hexdigest(),
                },
                "selection": {"records": 1, "record_ids": ["1"]},
                "replications": {"count": 1, "seeds": [42]},
                "planned_episodes": 1,
            }), encoding="utf-8")
            frozen_dir = directory / "frozen"
            frozen_dir.mkdir()
            frozen_path = frozen_dir / EXPERIMENT.episode_name(record, 42, 1)
            frozen_path.write_text("{}", encoding="utf-8")
            episode = {
                **prepared_episode_for_orchestrator(),
                "episode_id": EXPERIMENT.episode_id(record, 1),
                "source": record["source"],
                "request": record["request"],
                "user": {
                    "choice_acceptance_k": 4,
                    "latent_preferences": {
                        "pace": "fast",
                        "mood": "dark",
                        "narrative_structure": "linear",
                        "characterization": "character-driven",
                        "theme": "hopeful",
                        "setting": "contemporary",
                        "genre_blend": "science-fiction",
                        "romance_level": "none",
                        "violence_level": "low",
                        "humor_level": "low",
                        "prose_style": "simple",
                        "ending_type": "happy",
                    },
                },
                "preparation_usage": zero_usage(),
            }
            run = condition_run(episode["episode_id"], "LLM_ADVISOR_POLICY")
            with (
                contextlib.redirect_stdout(io.StringIO()),
                patch.object(EXPERIMENT, "load_episode", return_value=episode),
                patch.object(EXPERIMENT, "execute_condition_file", return_value=run) as execute,
                patch.object(EXPERIMENT, "prepare_episode") as prepare,
            ):
                _, summary = EXPERIMENT.run_experiment(
                    manifest_path=manifest,
                    requests_path_value=inventory,
                    output_dir=directory / "out",
                    policies=["LLM_ADVISOR_POLICY"],
                    llm_mode="live",
                    llm_response_dir=None,
                    resume=True,
                    overwrite=False,
                    frozen_episodes_dir=frozen_dir,
                )

        prepare.assert_not_called()
        execute.assert_called_once()
        self.assertEqual(summary["frozen_episode_source"], str(frozen_dir))

    def test_resume_run_uses_the_episode_frozen_environment_version(self):
        frozen_environment = {
            "sha256": "frozen-environment",
            "components": {"legacy_snapshot_shape": True},
        }
        episode = {
            "episode_id": "example-1-rep-1",
            "configuration": {
                "models": {},
                "parameters": {"user_behavior": USER_BEHAVIOR_PARAMETERS},
                "environment_version": frozen_environment,
            },
        }
        configuration = configuration_snapshot(
            {},
            policy="LLM_ADVISOR_POLICY",
            advisor_architecture=EXPERIMENT.advisor_architecture_for_condition(
                "LLM_ADVISOR_POLICY"
            ),
            behavior_parameters=USER_BEHAVIOR_PARAMETERS,
            frozen_environment_version=frozen_environment,
        )
        run = {
            "episode_id": "example-1-rep-1",
            "condition": "LLM_ADVISOR_POLICY",
            "configuration": configuration,
        }

        self.assertIsNone(EXPERIMENT.validate_resumed_run(
            run,
            episode,
            "LLM_ADVISOR_POLICY",
        ))

    def test_resume_accepts_the_json_recording_of_an_unchanged_snapshot(self):
        request = {"source": {"dataset": "LIBRARYTHING", "record_id": "339547"}}
        configuration = configuration_snapshot(
            {},
            code_revision="recorded-revision",
            behavior_parameters=USER_BEHAVIOR_PARAMETERS,
        )
        episode = {
            "episode_id": EXPERIMENT.episode_id(request, 1),
            "source": dict(request["source"]),
            "replication": {"replication_id": 1, "seed": 42},
            "preparation_usage": {},
            # This is precisely what write_json/load_json does to tuples.
            "configuration": json.loads(json.dumps(configuration)),
        }

        self.assertIsNone(EXPERIMENT.validate_resumed_episode(episode, request, 42, 1))

    def test_resume_rejects_a_changed_planner_budget(self):
        frozen_environment = {
            "sha256": "frozen-environment",
            "components": {"contract": "unchanged"},
        }
        episode = {
            "episode_id": "example-1-rep-1",
            "configuration": {
                "models": {},
                "parameters": {"user_behavior": USER_BEHAVIOR_PARAMETERS},
                "environment_version": frozen_environment,
            },
        }
        current = configuration_snapshot(
            {},
            policy="LLM_ADVISOR_POLICY",
            advisor_architecture=EXPERIMENT.advisor_architecture_for_condition(
                "LLM_ADVISOR_POLICY"
            ),
            behavior_parameters=USER_BEHAVIOR_PARAMETERS,
            frozen_environment_version=frozen_environment,
        )
        old = deepcopy(current)
        options = old["policy_configuration"]["options"]
        options["planner"]["max_tokens"] -= 1024
        task_options = old["parameters"]["advisor"]["task_parameters"]
        task_options["selector"]["max_tokens"] -= 1024
        old["policy_configuration"]["sha256"] = "old-budget-snapshot"
        run = {
            "episode_id": "example-1-rep-1",
            "condition": "LLM_ADVISOR_POLICY",
            "configuration": old,
        }

        with self.assertRaisesRegex(ValueError, "does not match the current reproducibility"):
            EXPERIMENT.validate_resumed_run(run, episode, "LLM_ADVISOR_POLICY")

    def test_resume_keeps_a_changed_run_only_when_requested_and_never_another_identity(self):
        frozen_environment = {
            "sha256": "frozen-environment",
            "components": {"contract": "unchanged"},
        }
        episode = {
            "episode_id": "example-1-rep-1",
            "configuration": {
                "models": {},
                "parameters": {"user_behavior": USER_BEHAVIOR_PARAMETERS},
                "environment_version": frozen_environment,
            },
        }
        current = configuration_snapshot(
            {},
            policy="LLM_ADVISOR_POLICY",
            advisor_architecture=EXPERIMENT.advisor_architecture_for_condition(
                "LLM_ADVISOR_POLICY"
            ),
            behavior_parameters=USER_BEHAVIOR_PARAMETERS,
            frozen_environment_version=frozen_environment,
        )
        old = deepcopy(current)
        old["policy_configuration"]["options"]["guide_specialist"]["max_tokens"] -= 1024
        old["source_sha256"] = "older-source"
        run = {
            "episode_id": "example-1-rep-1",
            "condition": "LLM_ADVISOR_POLICY",
            "configuration": old,
        }

        with self.assertRaisesRegex(ValueError, "does not match the current reproducibility"):
            EXPERIMENT.validate_resumed_run(run, episode, "LLM_ADVISOR_POLICY")
        kept = EXPERIMENT.validate_resumed_run(
            run, episode, "LLM_ADVISOR_POLICY", accept_configuration_change=True,
        )
        self.assertEqual(kept["kept_changed_run"]["run_source_sha256"], "older-source")
        self.assertEqual(
            kept["kept_changed_run"]["current_source_sha256"], current["source_sha256"],
        )
        with self.assertRaisesRegex(ValueError, "requested policy"):
            EXPERIMENT.validate_resumed_run(
                run, episode, "FIXED_PRIORITY_POLICY", accept_configuration_change=True,
            )
        with self.assertRaisesRegex(ValueError, "prepared episode"):
            EXPERIMENT.validate_resumed_run(
                {**run, "episode_id": "other-rep-1"}, episode, "LLM_ADVISOR_POLICY",
                accept_configuration_change=True,
            )

    def test_frozen_q0_source_change_is_accepted_only_when_requested_and_shared(self):
        requests = [request("1"), request("2")]
        current = EXPERIMENT.source_sha256()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)

            def write(record, source_hash):
                path = directory / EXPERIMENT.artifact_name(record["source"])
                path.write_text(json.dumps({"source_sha256": source_hash}), encoding="utf-8")

            for item in requests:
                write(item, "older-source")
            self.assertEqual(
                EXPERIMENT.frozen_q0_source_binding(directory, requests, False),
                (current, None),
            )
            expected, change = EXPERIMENT.frozen_q0_source_binding(directory, requests, True)
            self.assertEqual(expected, "older-source")
            self.assertEqual(change["recorded_source_sha256"], "older-source")
            self.assertEqual(change["current_source_sha256"], current)

            write(requests[1], "another-source")
            with self.assertRaisesRegex(ValueError, "one recorded source revision"):
                EXPERIMENT.frozen_q0_source_binding(directory, requests, True)

            for item in requests:
                write(item, current)
            self.assertEqual(
                EXPERIMENT.frozen_q0_source_binding(directory, requests, True),
                (current, None),
            )

    def test_accepting_a_q0_source_change_requires_frozen_q0(self):
        with self.assertRaisesRegex(ValueError, "requires --frozen-q0-dir"):
            EXPERIMENT.run_experiment(
                manifest_path="unused.json", requests_path_value="unused.jsonl",
                output_dir="unused", policies=["NO_ADVISOR"],
                llm_mode="live", llm_response_dir=None, resume=False, overwrite=False,
                accept_frozen_q0_source_change=True,
            )

    def test_keep_changed_runs_requires_resume(self):
        with self.assertRaisesRegex(ValueError, "requires --resume"):
            EXPERIMENT.run_experiment(
                manifest_path="unused.json", requests_path_value="unused.jsonl",
                output_dir="unused", policies=["NO_ADVISOR"],
                llm_mode="live", llm_response_dir=None, resume=False, overwrite=False,
                keep_changed_runs=True,
            )

    def test_duplicate_policy_is_rejected_before_files_are_read(self):
        with self.assertRaisesRegex(ValueError, "unique registered"):
            EXPERIMENT.run_experiment(
                manifest_path="unused.json", requests_path_value="unused.jsonl",
                output_dir="unused", policies=["NO_ADVISOR", "NO_ADVISOR"],
                llm_mode="live", llm_response_dir=None, resume=False, overwrite=False,
            )

    def test_preparation_failure_is_written_as_in_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            inventory = directory / "requests.jsonl"
            write_jsonl(inventory, [request("1")])
            manifest = directory / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1,
                "source_inventory": {"path": "unused", "sha256": hashlib.sha256(inventory.read_bytes()).hexdigest()},
                "selection": {"records": 1, "record_ids": ["1"]},
                "replications": {"count": 1, "seeds": [42]},
                "planned_episodes": 1,
            }), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), patch.object(
                EXPERIMENT,
                "prepare_episode",
                side_effect=EXPERIMENT.EpisodePreparationError(
                    ValueError("bad"),
                    {"llm_call_count": 0, "llm_total_tokens": 0, "llm_duration_seconds": 0, "llm_cost_usd": 0, "cache_hit_count": 0, "cache_miss_count": 0},
                ),
            ):
                _, summary = EXPERIMENT.run_experiment(
                    manifest_path=manifest, requests_path_value=inventory, output_dir=directory / "out",
                    policies=["LLM_ADVISOR_POLICY"], llm_mode="live", llm_response_dir=None,
                    resume=False, overwrite=False,
                )
        self.assertEqual(summary["artifact_status"], "IN_PROGRESS")
        self.assertEqual(len(summary["preparation_failures"]), 1)

    def test_semantic_q0_failure_is_terminal_and_resume_does_not_reextract(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            inventory = directory / "requests.jsonl"
            write_jsonl(inventory, [request("1")])
            manifest = directory / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1,
                "source_inventory": {"path": "unused", "sha256": hashlib.sha256(inventory.read_bytes()).hexdigest()},
                "selection": {"records": 1, "record_ids": ["1"]},
                "replications": {"count": 1, "seeds": [42]},
                "planned_episodes": 1,
            }), encoding="utf-8")
            output_dir = directory / "out"
            semantic_error = EXPERIMENT.EpisodePreparationError(
                QueryContextSemanticError("invalid Q0"), zero_usage(),
            )
            with contextlib.redirect_stdout(io.StringIO()), patch.object(
                EXPERIMENT, "prepare_episode", side_effect=semantic_error,
            ) as prepare:
                _, first = EXPERIMENT.run_experiment(
                    manifest_path=manifest, requests_path_value=inventory, output_dir=output_dir,
                    policies=["LLM_ADVISOR_POLICY"], llm_mode="live", llm_response_dir=None,
                    resume=False, overwrite=False,
                )
            marker = EXPERIMENT.terminal_preparation_failure_path(output_dir, request("1"))
            self.assertEqual(prepare.call_count, 1)
            self.assertTrue(marker.exists())
            self.assertEqual(first["artifact_status"], "BLOCKED_BY_TERMINAL_PREPARATION_FAILURE")
            self.assertEqual(first["terminal_preparation_failures"][0]["classification"], "SEMANTIC_Q0")

            with contextlib.redirect_stdout(io.StringIO()), patch.object(
                EXPERIMENT, "prepare_episode", side_effect=AssertionError("must not reextract"),
            ):
                _, resumed = EXPERIMENT.run_experiment(
                    manifest_path=manifest, requests_path_value=inventory, output_dir=output_dir,
                    policies=["LLM_ADVISOR_POLICY"], llm_mode="live", llm_response_dir=None,
                    resume=True, overwrite=False,
                )

        self.assertEqual(resumed["artifact_status"], "BLOCKED_BY_TERMINAL_PREPARATION_FAILURE")
        self.assertEqual(resumed["preparation_failures"][0]["type"], "TERMINAL_Q0_INVALID")

    def test_terminal_q0_failure_cannot_be_bypassed_with_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            inventory = directory / "requests.jsonl"
            write_jsonl(inventory, [request("1")])
            manifest = directory / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1,
                "source_inventory": {"path": "unused", "sha256": hashlib.sha256(inventory.read_bytes()).hexdigest()},
                "selection": {"records": 1, "record_ids": ["1"]},
                "replications": {"count": 1, "seeds": [42]},
                "planned_episodes": 1,
            }), encoding="utf-8")
            output_dir = directory / "out"
            with contextlib.redirect_stdout(io.StringIO()), patch.object(
                EXPERIMENT,
                "prepare_episode",
                side_effect=EXPERIMENT.EpisodePreparationError(
                    QueryContextSemanticError("invalid Q0"), zero_usage(),
                ),
            ):
                EXPERIMENT.run_experiment(
                    manifest_path=manifest, requests_path_value=inventory, output_dir=output_dir,
                    policies=["LLM_ADVISOR_POLICY"], llm_mode="live", llm_response_dir=None,
                    resume=False, overwrite=False,
                )

            with contextlib.redirect_stdout(io.StringIO()), patch.object(
                EXPERIMENT, "prepare_episode", side_effect=AssertionError("must not reextract"),
            ):
                _, summary = EXPERIMENT.run_experiment(
                    manifest_path=manifest, requests_path_value=inventory, output_dir=output_dir,
                    policies=["LLM_ADVISOR_POLICY"], llm_mode="live", llm_response_dir=None,
                    resume=False, overwrite=True,
                )

        self.assertEqual(summary["artifact_status"], "BLOCKED_BY_TERMINAL_PREPARATION_FAILURE")

    def test_terminal_q0_marker_requires_the_same_reproducibility_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            inventory = directory / "requests.jsonl"
            record = request("1")
            write_jsonl(inventory, [record])
            manifest = directory / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1,
                "source_inventory": {"path": "unused", "sha256": hashlib.sha256(inventory.read_bytes()).hexdigest()},
                "selection": {"records": 1, "record_ids": ["1"]},
                "replications": {"count": 1, "seeds": [42]},
                "planned_episodes": 1,
            }), encoding="utf-8")
            output_dir = directory / "out"
            with contextlib.redirect_stdout(io.StringIO()), patch.object(
                EXPERIMENT,
                "prepare_episode",
                side_effect=EXPERIMENT.EpisodePreparationError(
                    QueryContextSemanticError("invalid Q0"), zero_usage(),
                ),
            ):
                EXPERIMENT.run_experiment(
                    manifest_path=manifest, requests_path_value=inventory, output_dir=output_dir,
                    policies=["LLM_ADVISOR_POLICY"], llm_mode="live", llm_response_dir=None,
                    resume=False, overwrite=False,
                )
            marker = EXPERIMENT.terminal_preparation_failure_path(output_dir, record)
            marker_data = json.loads(marker.read_text(encoding="utf-8"))
            marker_data["environment_version_sha256"] = "different-environment"
            marker.write_text(json.dumps(marker_data), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "does not match the current reproducibility"):
                EXPERIMENT.run_experiment(
                    manifest_path=manifest, requests_path_value=inventory, output_dir=output_dir,
                    policies=["LLM_ADVISOR_POLICY"], llm_mode="live", llm_response_dir=None,
                    resume=True, overwrite=False,
                )

    def test_resume_reuses_the_campaign_query_context_cache_after_technical_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            inventory = directory / "requests.jsonl"
            write_jsonl(inventory, [request("1")])
            manifest = directory / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1,
                "source_inventory": {"path": "unused", "sha256": hashlib.sha256(inventory.read_bytes()).hexdigest()},
                "selection": {"records": 1, "record_ids": ["1"]},
                "replications": {"count": 1, "seeds": [42]},
                "planned_episodes": 1,
            }), encoding="utf-8")
            output_dir = directory / "out"
            cache_dirs = []

            def technical_failure(**kwargs):
                cache_dirs.append(kwargs["query_cache_dir"])
                raise EXPERIMENT.EpisodePreparationError(
                    QueryContextTechnicalError("recommender transport failure"),
                    zero_usage(),
                )

            with contextlib.redirect_stdout(io.StringIO()), patch.object(
                EXPERIMENT, "prepare_episode", side_effect=technical_failure,
            ):
                EXPERIMENT.run_experiment(
                    manifest_path=manifest, requests_path_value=inventory, output_dir=output_dir,
                    policies=["LLM_ADVISOR_POLICY"], llm_mode="live", llm_response_dir=None,
                    resume=False, overwrite=False,
                )
                EXPERIMENT.run_experiment(
                    manifest_path=manifest, requests_path_value=inventory, output_dir=output_dir,
                    policies=["LLM_ADVISOR_POLICY"], llm_mode="live", llm_response_dir=None,
                    resume=True, overwrite=False,
                )

        self.assertEqual(cache_dirs, [
            output_dir / "query_context_cache",
            output_dir / "query_context_cache",
        ])

    def test_transport_failure_requires_a_paired_rerun(self):
        """A technical failure removes partial arms pending a full retry."""
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            inventory = directory / "requests.jsonl"
            write_jsonl(inventory, [request("1")])
            manifest = directory / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1,
                "source_inventory": {
                    "path": "unused",
                    "sha256": hashlib.sha256(inventory.read_bytes()).hexdigest(),
                },
                "selection": {"records": 1, "record_ids": ["1"]},
                "replications": {"count": 1, "seeds": [42]},
                "planned_episodes": 1,
            }), encoding="utf-8")
            episode = prepared_episode_for_orchestrator()
            successful = condition_run(episode["episode_id"], "NO_ADVISOR")
            transport_failure = condition_run(
                episode["episode_id"],
                "LLM_ADVISOR_POLICY",
                failure={
                    "type": "ProviderConnectionFailure",
                    "message": "connection closed",
                    "shared_transport_failure": True,
                    "paired_rerun_required": True,
                },
            )
            with (
                contextlib.redirect_stdout(io.StringIO()),
                patch.object(EXPERIMENT, "prepare_episode", return_value=(episode, zero_usage())),
                patch.object(EXPERIMENT, "write_prepared_episode"),
                patch.object(
                    EXPERIMENT,
                    "execute_condition_file",
                    side_effect=[successful, transport_failure],
                ),
            ):
                _, summary = EXPERIMENT.run_experiment(
                    manifest_path=manifest,
                    requests_path_value=inventory,
                    output_dir=directory / "out",
                    policies=["NO_ADVISOR", "LLM_ADVISOR_POLICY"],
                    llm_mode="live",
                    llm_response_dir=None,
                    resume=False,
                    overwrite=False,
                )

        self.assertEqual(len(summary["excluded_episodes"]), 0)
        self.assertEqual(len(summary["paired_rerun_episodes"]), 1)
        self.assertEqual(summary["runs"], [])
        self.assertEqual(
            summary["policy_metrics"]["NO_ADVISOR"]["session_count"], 0,
        )
        self.assertEqual(
            summary["policy_metrics"]["LLM_ADVISOR_POLICY"]["session_count"], 0,
        )
        self.assertEqual(summary["artifact_status"], "IN_PROGRESS")


def frozen_manifest(root, record_ids):
    split = load_frozen_split(root, "development")
    return split, {
        "schema_version": 1,
        "phase": "DEVELOPMENT",
        "dataset": "GOODREADS",
        "profile_availability": sorted({
            request["profile_availability"]
            for request in split["requests"]
            if request["source"]["record_id"] in record_ids
        }),
        "recipient": "SELF",
        "q0_review_mode": "strict",
        "source_inventory": {
            "dataset_root": split["dataset_root"],
            "split": "development",
            "path": split["path"],
            "records": len(split["requests"]),
            "sha256": split["sha256"],
            "profiles": frozen_profile_inventory(split, record_ids),
        },
        "selection": {"records": len(record_ids), "record_ids": record_ids},
        "replications": {"count": 1, "seeds": [42]},
        "planned_episodes": len(record_ids),
        "profile_history_inventory": None,
    }


class RunExperimentFrozenSplitTests(unittest.TestCase):
    def setUp(self):
        self.source_directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.goodreads_root = write_goodreads_source(
            Path(self.source_directory.name) / "goodreads"
        )

    def tearDown(self):
        self.source_directory.cleanup()

    def run_frozen(self, manifest, prepare):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            manifest_path = directory / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), patch.object(
                EXPERIMENT, "prepare_episode", side_effect=prepare,
            ):
                return EXPERIMENT.run_experiment(
                    manifest_path=manifest_path,
                    dataset_root_value=self.goodreads_root,
                    split_value="development",
                    output_dir=directory / "out",
                    policies=["LLM_ADVISOR_POLICY"],
                    llm_mode="live",
                    llm_response_dir=None,
                    resume=False,
                    overwrite=False,
                )[1]

    def test_profile_linked_request_reaches_preparation_with_its_derived_history(self):
        split = load_frozen_split(self.goodreads_root, "development")
        linked = next(
            request for request in split["requests"]
            if request["profile_availability"] == "PROFILE_LINKED"
        )
        record_id = linked["source"]["record_id"]
        split, manifest = frozen_manifest(self.goodreads_root, [record_id])
        observed = []

        def prepare(**kwargs):
            observed.append(kwargs)
            raise EXPERIMENT.EpisodePreparationError(ValueError("stop"), zero_usage())

        summary = self.run_frozen(manifest, prepare)

        self.assertEqual(observed[0]["source"], linked["source"])
        self.assertEqual(
            observed[0]["query"],
            f"{linked['request']['title'].strip()}\n\n{linked['request']['text'].strip()}",
        )
        self.assertEqual(
            observed[0]["profile_history_books"],
            historical_books_for_request(linked, split["history_records"]),
        )
        self.assertTrue(observed[0]["profile_history_books"])
        self.assertEqual(summary["requests"], {
            "dataset_root": split["dataset_root"],
            "split": "development",
            "path": split["path"],
            "sha256": split["sha256"],
        })
        self.assertEqual(
            summary["profile_histories"]["profiles"],
            manifest["source_inventory"]["profiles"],
        )

    def test_query_only_request_reaches_preparation_without_history(self):
        split = load_frozen_split(self.goodreads_root, "development")
        query_only = next(
            request for request in split["requests"]
            if request["profile_availability"] == "QUERY_ONLY"
        )
        _, manifest = frozen_manifest(
            self.goodreads_root, [query_only["source"]["record_id"]]
        )
        observed = []

        def prepare(**kwargs):
            observed.append(kwargs)
            raise EXPERIMENT.EpisodePreparationError(ValueError("stop"), zero_usage())

        summary = self.run_frozen(manifest, prepare)

        self.assertEqual(observed[0]["profile_history_books"], [])
        self.assertEqual(summary["profile_histories"]["profiles"], [])

    def test_changed_split_or_profile_is_rejected_before_preparation(self):
        split = load_frozen_split(self.goodreads_root, "development")
        record_id = next(
            request["source"]["record_id"] for request in split["requests"]
            if request["profile_availability"] == "PROFILE_LINKED"
        )
        for field, value, message in (
            ("sha256", "0" * 64, "Frozen split does not match"),
            ("profiles", [], "Frozen profiles do not match"),
        ):
            _, manifest = frozen_manifest(self.goodreads_root, [record_id])
            manifest["source_inventory"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                self.run_frozen(manifest, AssertionError("must not prepare"))
        _, manifest = frozen_manifest(self.goodreads_root, ["missing"])
        with self.assertRaisesRegex(ValueError, "not in the frozen split"):
            self.run_frozen(manifest, AssertionError("must not prepare"))

    def test_sibling_seeds_replicate_the_single_prepared_q0(self):
        """When Q0 succeeds, seeds 43/44 reuse it instead of preparing again."""
        _, manifest = frozen_manifest(self.goodreads_root, ["query"])
        manifest["replications"] = {"count": 3, "seeds": [42, 43, 44]}
        manifest["planned_episodes"] = 3
        latent = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
        prepared = []

        def prepare(**kwargs):
            prepared.append((kwargs["seed"], kwargs["replication_id"]))
            exposure = {
                "exposure_id": "E01", "book_id": "B01", "recommender_id": "R1",
                "request_id": "Q01", "rank": 1, "active": True, "seen": False,
                "visible_features": {},
            }
            episode = create_episode(
                episode_id=kwargs["episode_id"],
                source=kwargs["source"],
                request={
                    "query": kwargs["query"], "recipient": "SELF", "constraints": {},
                    "constraint_evidence": {}, "initially_revealed_preferences": {},
                    "initially_incorporated_preferences": {},
                },
                replication={"replication_id": kwargs["replication_id"], "seed": kwargs["seed"]},
                user={
                    "profile_id": kwargs["profile_id"],
                    "eligible_prior_history": [],
                    "latent_preferences": latent,
                    "preference_initialization": {
                        feature: {
                            "feature": feature, "source": "PREPARED",
                            "allowed_values": list(values), "historical_books": [],
                            "counts": {value: 0 for value in values},
                            "probabilities": {value: 1 / len(values) for value in values},
                            "sampled_value": latent[feature], "seed": kwargs["seed"],
                        }
                        for feature, values in FEATURE_DOMAINS.items()
                    },
                    "preference_generation": PREFERENCE_GENERATION,
                    "choice_acceptance_k": 6,
                    "attention_stratum": kwargs["attention_stratum"],
                },
                initial_environment={
                    "recommender_outputs": [{
                        "recommender_id": "R1", "model": "provider/model",
                        "response": "Book by Author.",
                    }],
                    "books": [{
                        "book_id": "B01", "title": "Book", "author": "Author",
                        "features": latent, "exposures": [dict(exposure)],
                    }],
                    "exposures": [exposure],
                },
                configuration={
                    "simulation_contract": MODEL1_SNAPSHOT_CONTRACT,
                    "models": {"USER": "provider/user-model"},
                    "parameters": {"user_behavior": USER_BEHAVIOR_PARAMETERS},
                    "code_revision": "test",
                    "environment_version": environment_version(),
                },
            )
            return episode, zero_usage()

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            manifest_path = directory / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with (
                contextlib.redirect_stdout(io.StringIO()),
                patch.object(EXPERIMENT, "prepare_episode", side_effect=prepare),
                patch.object(
                    EXPERIMENT, "execute_condition_file",
                    side_effect=lambda **kwargs: condition_run(
                        load_episode(kwargs["episode_path"])["episode_id"], kwargs["condition"],
                    ),
                ),
            ):
                _, summary = EXPERIMENT.run_experiment(
                    manifest_path=manifest_path,
                    dataset_root_value=self.goodreads_root,
                    split_value="development",
                    output_dir=directory / "out",
                    policies=["ALWAYS_SILENT"],
                    llm_mode="live",
                    llm_response_dir=None,
                    resume=False,
                    overwrite=False,
                )
            episodes = [load_episode(Path(item["path"])) for item in summary["episodes"]]

        self.assertEqual(prepared, [(42, 1)])
        self.assertEqual(summary["preparation_failures"], [])
        self.assertEqual(
            [(episode["replication"]["seed"], episode["replication"]["replication_id"]) for episode in episodes],
            [(42, 1), (43, 2), (44, 3)],
        )
        for field in ("source", "request", "initial_environment"):
            self.assertTrue(all(episode[field] == episodes[0][field] for episode in episodes), field)
        self.assertEqual(
            len({episode["user"]["user_realization_key"] for episode in episodes}), 3,
        )

    def test_location_comes_from_a_frozen_manifest_and_overrides_are_explicit(self):
        _, manifest = frozen_manifest(self.goodreads_root, [])

        self.assertEqual(
            EXPERIMENT.frozen_split_location(manifest, None, None),
            (self.goodreads_root, "development"),
        )
        self.assertEqual(
            EXPERIMENT.frozen_split_location(manifest, Path("elsewhere"), "test"),
            (Path("elsewhere"), "test"),
        )
        legacy = {"source_inventory": {"path": "requests.jsonl"}}
        self.assertEqual(EXPERIMENT.frozen_split_location(legacy, None, None), (None, None))
        with self.assertRaisesRegex(ValueError, "created from a frozen split"):
            EXPERIMENT.frozen_split_location(legacy, Path("datasets/goodreads"), "development")


if __name__ == "__main__":
    unittest.main()
