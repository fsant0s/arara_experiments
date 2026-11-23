"""N5.2: certified preservation of a campaign across the query-context schema fix."""

import contextlib
from copy import deepcopy
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CERTIFY = load_script("certify_query_context_equivalence")
EXPERIMENT = load_script("run_experiment")

from advisor.context.query_context import QUERY_CONTEXT_EXTRACTION_PROMPT, QUERY_CONTEXT_SCHEMA, extract_query_context
from completion import llm_response_scope, use_llm_response_store
from config import ADVISOR_LLM, USER_BEHAVIOR_PARAMETERS
from create_episode import request_query, response_scope as preparation_scope
from dataset import frozen_profile_inventory, load_frozen_split
from experiment import create_episode
from experiment.artifacts import load_episode
from experiment.environment_equivalence import (
    QUERY_CONTEXT_SCHEMA_EQUIVALENCE,
    append_certificate,
    applicable_certificate,
    certifies,
    load_certificates,
    seal,
)
from experiment.snapshot import advisor_policy_snapshot, configuration_snapshot, environment_version, source_sha256
from feature_space import FEATURE_DOMAINS
from user import PREFERENCE_GENERATION, User
from frozen_split_fixtures import write_goodreads_source


UNION_SCHEMA = deepcopy(QUERY_CONTEXT_SCHEMA)
UNION_SCHEMA["properties"]["revealed_preferences"]["items"] = {
    "type": "object",
    "properties": {
        "feature": {"type": "string", "enum": list(FEATURE_DOMAINS)},
        "values": {"type": "array", "items": {"type": "string", "enum": sorted(
            {value for values in FEATURE_DOMAINS.values() for value in values}
        )}},
    },
    "required": ["feature", "values"],
    "additionalProperties": False,
}
SOURCE_DIRECTORY = tempfile.TemporaryDirectory(dir=ROOT)
GOODREADS_ROOT = write_goodreads_source(Path(SOURCE_DIRECTORY.name) / "goodreads")
GOODREADS_SPLIT = load_frozen_split(GOODREADS_ROOT, "development")
REQUESTS = {
    request["source"]["record_id"]: request
    for request in GOODREADS_SPLIT["requests"]
}
LATENT = {feature: values[0] for feature, values in FEATURE_DOMAINS.items()}
# Replications rewrite models.USER with the User's model, as real preparation does.
USER_MODEL = User(dict(LATENT)).model


def tearDownModule():
    SOURCE_DIRECTORY.cleanup()


def no_network(*_, **__):
    raise AssertionError("offline test attempted a network connection")


def fake_client(outputs):
    outputs = list(outputs)

    def create(**_):
        return SimpleNamespace(
            model="provider/model",
            choices=[SimpleNamespace(message=SimpleNamespace(content=outputs.pop(0)), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def record_old_extraction(output_dir, request, outputs, seed=42):
    """Record the extractor exactly as the union-schema code did."""
    with (
        patch("advisor.context.query_context.QUERY_CONTEXT_SCHEMA", UNION_SCHEMA),
        patch("advisor.context.query_context.create_llm_client", return_value=fake_client(outputs)),
        use_llm_response_store("record", Path(output_dir) / "llm_responses", allow_existing=True),
        llm_response_scope(preparation_scope(request, seed, 1)),
    ):
        return extract_query_context(request_query(request))


def q0_episode(request, context, replication_id=1, seed=42):
    return {
        "episode_id": f"goodreads-{request['source']['record_id']}-rep-{replication_id}",
        "source": request["source"],
        "replication": {"replication_id": replication_id, "seed": seed},
        "request": {
            "query": request_query(request), "recipient": "SELF",
            "constraints": context["constraints"], "constraint_evidence": context["constraint_evidence"],
            "initially_revealed_preferences": context["revealed_preferences"],
            "revealed_preference_evidence": context["revealed_preference_evidence"],
            "revealed_preference_exclusion_evidence": context[
                "revealed_preference_exclusion_evidence"
            ],
            "initially_incorporated_preferences": context["revealed_preferences"],
        },
        "initial_environment": {"books": [], "exposures": []},
    }


VALID = json.dumps({
    "constraints": [{"name": "genre", "value": "romance", "evidence": "I am looking for a romance book"}],
    "revealed_preferences": [{"feature": "story_treatment", "values": ["unconventional", "varied"], "evidence": "unique and not predictable", "excluded_values": [{"value": "straightforward", "evidence": "unique and not predictable"}, {"value": "complex", "evidence": "unique and not predictable"}]}],
})
DUPLICATE_GENRE = json.dumps({
    "constraints": [
        {"name": "genre", "value": "romance", "evidence": "I am looking for a romance book"},
        {"name": "genre", "value": "romance", "evidence": "I am looking for a romance book"},
    ],
    "revealed_preferences": [],
})


class CertificateModuleTests(unittest.TestCase):
    def test_certificates_are_sealed_append_only_and_bound_to_today(self):
        today = {"environment_version": "E1", "source_sha256": "S1", "policy_snapshot": "P1"}
        old = seal({"kind": "K", "from": {"environment_version": "E0", "source_sha256": "S0"}, "to": dict(today),
                    "episodes": {"episodes/a.json": "h1"}, "runs": {}})
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(append_certificate(directory, old))
            self.assertFalse(append_certificate(directory, old))
            other = seal({**{k: v for k, v in old.items() if k != "certificate_sha256"}, "to": {**today, "source_sha256": "S2"}})
            self.assertTrue(append_certificate(directory, other))
            self.assertEqual([c["certificate_sha256"] for c in load_certificates(directory)],
                             [old["certificate_sha256"], other["certificate_sha256"]])
            found = applicable_certificate(load_certificates(directory), environment_sha256="E1",
                                           source_sha256="S1", policy_sha256="P1")
            self.assertEqual(found["certificate_sha256"], old["certificate_sha256"])
            self.assertIsNone(applicable_certificate(load_certificates(directory), environment_sha256="E1",
                                                     source_sha256="S1", policy_sha256="other"))
            configuration = {"source_sha256": "S0", "environment_version": {"sha256": "E0"}}
            self.assertTrue(certifies(found, "episodes", "episodes/a.json", "h1", configuration))
            self.assertFalse(certifies(found, "episodes", "episodes/a.json", "tampered", configuration))
            self.assertFalse(certifies(found, "episodes", "episodes/a.json", "h1", {**configuration, "source_sha256": "S9"}))

            path = Path(directory) / "environment_equivalence.jsonl"
            path.write_text(path.read_text().replace('"E0"', '"E9"', 1), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not intact"):
                load_certificates(directory)


class EquivalenceProofTests(unittest.TestCase):
    def test_only_the_query_context_schema_may_change_in_its_module(self):
        CERTIFY.only_schema_changed("A = 1\nQUERY_CONTEXT_SCHEMA = {1}\n", "A = 1\nQUERY_CONTEXT_SCHEMA = {2}\n")
        with self.assertRaisesRegex(ValueError, "beyond QUERY_CONTEXT_SCHEMA"):
            CERTIFY.only_schema_changed("A = 1\nQUERY_CONTEXT_SCHEMA = {1}\n", "A = 2\nQUERY_CONTEXT_SCHEMA = {1}\n")

    def test_source_outside_the_allowed_changes_must_be_byte_identical(self):
        current = (ROOT / CERTIFY.QUERY_CONTEXT_PATH).read_text(encoding="utf-8")
        previous = {path: (ROOT / path).read_bytes() if (ROOT / path).exists() else None
                    for path in CERTIFY.ALLOWED_SOURCE_CHANGES}
        previous[CERTIFY.QUERY_CONTEXT_PATH] = current.replace("QUERY_CONTEXT_SCHEMA = {", "QUERY_CONTEXT_SCHEMA = {\n    'x': 1,", 1).encode()
        recorded = source_sha256(previous)

        changes = CERTIFY.code_evidence(recorded, previous)
        self.assertEqual(set(changes), set(CERTIFY.ALLOWED_SOURCE_CHANGES))
        with self.assertRaisesRegex(ValueError, "outside the allowed changes"):
            CERTIFY.code_evidence(source_sha256({**previous, "src/session.py": b"changed"}), previous)
        previous[CERTIFY.QUERY_CONTEXT_PATH] = (current + "\nEXTRA = 1\n").encode()
        with self.assertRaisesRegex(ValueError, "beyond QUERY_CONTEXT_SCHEMA"):
            CERTIFY.code_evidence(source_sha256(previous), previous)

    def check_q0(self, outputs, alter=None, today=contextlib.nullcontext()):
        request = REQUESTS["linked"]
        with tempfile.TemporaryDirectory() as directory, patch("socket.socket.connect", no_network):
            context = record_old_extraction(directory, request, outputs)
            episodes = [q0_episode(request, context, rep, seed) for rep, seed in ((1, 42), (2, 43), (3, 44))]
            for episode in episodes:
                (alter or (lambda _: None))(episode)
            with today:
                return CERTIFY.q0_evidence(Path(directory), request, episodes)

    def test_recorded_q0_is_reproduced_by_todays_extractor(self):
        self.assertEqual(self.check_q0([VALID])["attempts"], 1)
        self.assertEqual(self.check_q0([DUPLICATE_GENRE, VALID])["attempts"], 2)

    def test_any_q0_or_extractor_divergence_is_rejected(self):
        def alter_constraint(episode):
            episode["request"]["constraints"] = {"genre": "thriller"}

        def alter_sibling(episode):
            if episode["replication"]["replication_id"] == 3:
                episode["initial_environment"] = {"books": ["B01"], "exposures": []}

        model = ADVISOR_LLM["task_parameters"]["query_context"]["models"]
        for name, alter, today, message in (
            ("public Q0", alter_constraint, contextlib.nullcontext(), "Re-extracted Q0 differs"),
            ("sibling Q0", alter_sibling, contextlib.nullcontext(), "Replications .* differ"),
            ("prompt", None, patch("advisor.context.query_context.QUERY_CONTEXT_EXTRACTION_PROMPT",
                                   QUERY_CONTEXT_EXTRACTION_PROMPT + " "), "differ beyond the revealed-preference schema"),
            ("model", None, patch.dict(model, {"openrouter": "provider/other"}), "differ beyond the revealed-preference schema"),
        ):
            with self.subTest(divergence=name), self.assertRaisesRegex(ValueError, message):
                self.check_q0([VALID], alter, today)


def prepare_q0(prepared):
    def prepare(**kwargs):
        prepared.append((kwargs["source"]["record_id"], kwargs["seed"]))
        exposure = {"exposure_id": "E01", "book_id": "B01", "recommender_id": "R1", "request_id": "Q01",
                    "rank": 1, "active": True, "seen": False, "visible_features": {}}
        if kwargs["source"]["record_id"] == "query" and prepared_fails[0]:
            raise EXPERIMENT.EpisodePreparationError(ValueError("invalid query context"), zero_usage())
        return create_episode(
            episode_id=kwargs["episode_id"], source=kwargs["source"],
            request={"query": kwargs["query"], "recipient": "SELF", "constraints": {}, "constraint_evidence": {},
                     "initially_revealed_preferences": {}, "initially_incorporated_preferences": {}},
            replication={"replication_id": kwargs["replication_id"], "seed": kwargs["seed"]},
            user={"profile_id": kwargs["profile_id"], "eligible_prior_history": [], "latent_preferences": LATENT,
                  "preference_initialization": {
                      feature: {"feature": feature, "source": "PREPARED", "allowed_values": list(values),
                                "historical_books": [], "counts": {v: 0 for v in values},
                                "probabilities": {v: 1 / len(values) for v in values},
                                "sampled_value": LATENT[feature], "seed": kwargs["seed"]}
                      for feature, values in FEATURE_DOMAINS.items()},
                  "preference_generation": PREFERENCE_GENERATION, "choice_acceptance_k": 6,
                  "attention_stratum": kwargs["attention_stratum"]},
            initial_environment={"recommender_outputs": [{"recommender_id": "R1", "model": "provider/model",
                                                          "response": "Book by Author."}],
                                 "books": [{"book_id": "B01", "title": "Book", "author": "Author",
                                            "features": LATENT, "exposures": [dict(exposure)]}],
                                 "exposures": [exposure]},
            configuration=configuration_snapshot(
                {"USER": USER_MODEL}, behavior_parameters=USER_BEHAVIOR_PARAMETERS,
            ),
        ), zero_usage()
    return prepare


prepared_fails = [True]


def zero_usage():
    return {"llm_call_count": 0, "llm_total_tokens": 0, "llm_duration_seconds": 0, "llm_cost_usd": 0.0,
            "cache_hit_count": 0, "cache_miss_count": 0}


class RunnerPreservationTests(unittest.TestCase):
    """Two Goodreads requests: one completed under the union schema, one failed."""

    def campaign(self, directory):
        record_ids = ["linked", "query"]
        manifest = {
            "schema_version": 1,
            "phase": "DEVELOPMENT",
            "dataset": "GOODREADS",
            "profile_availability": ["PROFILE_LINKED", "QUERY_ONLY"],
            "recipient": "SELF",
            "q0_review_mode": "strict",
            "source_inventory": {
                "dataset_root": GOODREADS_SPLIT["dataset_root"],
                "split": "development",
                "path": GOODREADS_SPLIT["path"],
                "records": 2,
                "sha256": GOODREADS_SPLIT["sha256"],
                "profiles": frozen_profile_inventory(GOODREADS_SPLIT, record_ids),
            },
            "selection": {
                "method": "manual_record_ids",
                "seed": None,
                "records": 2,
                "record_ids": record_ids,
            },
            "replications": {"count": 3, "seeds": [42, 43, 44]},
            "planned_episodes": 6,
            "profile_history_inventory": None,
        }
        path = Path(directory) / "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def run_campaign(self, manifest, output, *, resume, prepared, executed):
        real_execute = EXPERIMENT.execute_condition_file

        def execute(**kwargs):
            executed.append((load_episode(kwargs["episode_path"])["source"]["record_id"], kwargs["condition"]))
            return real_execute(**kwargs)

        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch("socket.socket.connect", no_network),
            patch.object(EXPERIMENT, "prepare_episode", side_effect=prepare_q0(prepared)),
            patch.object(EXPERIMENT, "execute_condition_file", side_effect=execute),
        ):
            return EXPERIMENT.run_experiment(
                manifest_path=manifest, dataset_root_value=GOODREADS_ROOT, split_value="development",
                output_dir=output, policies=["ALWAYS_SILENT"], llm_mode="live", llm_response_dir=None,
                resume=resume, overwrite=False,
            )[1]

    def old_campaign(self, directory):
        """Complete the linked request and fail the query-only request."""
        manifest = self.campaign(directory)
        output = Path(directory) / "out"
        prepared_fails[0] = True
        with (
            patch("environment_determinants.QUERY_CONTEXT_SCHEMA", UNION_SCHEMA),
            patch("experiment.snapshot.source_sha256", return_value="SOURCE_AT_RECORDING"),
        ):
            old_environment = environment_version()["sha256"]
            summary = self.run_campaign(manifest, output, resume=False, prepared=[], executed=[])
        self.assertEqual(len(summary["preparation_failures"]), 3)
        return manifest, output, old_environment

    def certify(self, output, old_environment):
        def hashes(folder):
            return {path.relative_to(output).as_posix(): sha256(path.read_bytes()).hexdigest()
                    for path in sorted((output / folder).rglob("*.json"))}

        append_certificate(output, seal({
            "schema_version": 1, "kind": QUERY_CONTEXT_SCHEMA_EQUIVALENCE,
            "from": {"code_revision": "recorded", "environment_version": old_environment,
                     "source_sha256": "SOURCE_AT_RECORDING"},
            "to": {"environment_version": environment_version()["sha256"], "source_sha256": source_sha256(),
                   "policy_snapshot": advisor_policy_snapshot()["sha256"]},
            "episodes": hashes("episodes"), "runs": hashes("runs"),
        }))

    def test_preserves_completed_episodes_and_completes_only_the_missing_request(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, output, old_environment = self.old_campaign(directory)
            preserved = {path: path.read_bytes() for path in sorted(output.rglob("*.json")) if "episodes" in path.parts or "runs" in path.parts}
            self.certify(output, old_environment)
            prepared_fails[0] = False
            prepared, executed = [], []

            summary = self.run_campaign(manifest, output, resume=True, prepared=prepared, executed=executed)

            self.assertEqual(prepared, [("query", 42)])
            self.assertEqual(executed, [("query", "ALWAYS_SILENT")] * 3)
            self.assertEqual(len(summary["episodes"]), 6)
            self.assertEqual(len(summary["runs"]), 6)
            self.assertEqual(summary["preparation_failures"], [])
            self.assertEqual(len(summary["certified_equivalences"]), 6)
            self.assertEqual(summary["artifact_status"], "COMPLETED")
            self.assertTrue(all(path.read_bytes() == content for path, content in preserved.items()))

    def test_preserved_artifacts_need_an_exact_certificate(self):
        divergences = {
            "no certificate": lambda output, _: None,
            "tampered episode": lambda output, _: next((output / "episodes").glob("*.json")).write_text(
                next((output / "episodes").glob("*.json")).read_text() + "\n", encoding="utf-8"),
        }
        for name, diverge in divergences.items():
            with self.subTest(divergence=name), tempfile.TemporaryDirectory() as directory:
                manifest, output, old_environment = self.old_campaign(directory)
                if name != "no certificate":
                    self.certify(output, old_environment)
                diverge(output, old_environment)
                prepared_fails[0] = False
                with self.assertRaisesRegex(ValueError, "does not match the current reproducibility"):
                    self.run_campaign(manifest, output, resume=True, prepared=[], executed=[])

    def test_a_later_policy_change_voids_the_certificate(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, output, old_environment = self.old_campaign(directory)
            self.certify(output, old_environment)
            prepared_fails[0] = False
            with (
                patch("experiment.snapshot.PLANNER_SYSTEM_PROMPT", "Changed Planner prompt."),
                self.assertRaisesRegex(ValueError, "does not match the current reproducibility"),
            ):
                self.run_campaign(manifest, output, resume=True, prepared=[], executed=[])


if __name__ == "__main__":
    unittest.main()
