import importlib.util
import contextlib
import io
import json
from hashlib import sha256
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "audit_development_query_context",
    ROOT / "scripts" / "audit_development_query_context.py",
)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def episode(
    *, identifier, seed, replication_id=1, dataset="GOODREADS", constraints=None,
    evidence=None, query="I want fast mystery books.",
):
    return {
        "episode_id": f"{dataset.lower()}-{identifier}-rep-{replication_id}",
        "source": {"dataset": dataset, "record_id": identifier},
        "replication": {"seed": seed, "replication_id": replication_id},
        "configuration": {"environment_version": {"sha256": "environment"}},
        "request": {
            "query": query,
            "constraints": {"genre": "mystery"} if constraints is None else constraints,
            "constraint_evidence": {"genre": "mystery"} if evidence is None else evidence,
            "initially_revealed_preferences": {"pace": ["fast"]},
            "revealed_preference_evidence": {"pace": query},
            "revealed_preference_exclusion_evidence": {
                "pace": {"slow": query, "moderate": query},
            },
        },
    }


def write_campaign(directory, episodes, seeds=None, frozen_q0_review_mode=None):
    directory = Path(directory)
    (directory / "episodes").mkdir(parents=True)
    dataset = episodes[0]["source"]["dataset"]
    record_ids = list(dict.fromkeys(item["source"]["record_id"] for item in episodes))
    seeds = (
        list(dict.fromkeys(item["replication"]["seed"] for item in episodes))
        if seeds is None else seeds
    )
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({
        "dataset": dataset,
        "selection": {"record_ids": record_ids},
        "replications": {"seeds": seeds},
        "planned_episodes": len(record_ids) * len(seeds),
    }), encoding="utf-8")
    status = {
        "manifest": {
            "path": str(manifest),
            "sha256": sha256(manifest.read_bytes()).hexdigest(),
        },
    }
    if frozen_q0_review_mode is not None:
        status["frozen_q0_review_mode"] = frozen_q0_review_mode
    (directory / "status.json").write_text(json.dumps(status), encoding="utf-8")
    for index, item in enumerate(episodes):
        (directory / "episodes" / f"episode_{index}.json").write_text(
            json.dumps(item), encoding="utf-8",
        )


class DevelopmentQueryContextAuditTests(unittest.TestCase):
    def test_frozen_audit_accepts_the_real_episode_request_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            item = episode(identifier="one", seed=42)
            context = {
                "constraints": item["request"]["constraints"],
                "constraint_evidence": item["request"]["constraint_evidence"],
                "revealed_preferences": item["request"]["initially_revealed_preferences"],
                "revealed_preference_evidence": {"pace": item["request"]["query"]},
                "revealed_preference_exclusion_evidence": {
                    "pace": {"slow": item["request"]["query"], "moderate": item["request"]["query"]},
                },
            }
            source = item["source"]
            q0_hash = AUDIT.q0_sha256(source, item["request"]["query"], context)
            item["q0_sha256"] = q0_hash
            item["request"].pop("revealed_preference_evidence")
            item["request"].pop("revealed_preference_exclusion_evidence")
            write_campaign(
                output_dir, [item], frozen_q0_review_mode="record_only",
            )
            frozen = output_dir / "frozen_q0"
            frozen.mkdir()
            (frozen / "goodreads-one.json").write_text(json.dumps({
                "review_mode": "record_only", "review": "APPROVED",
                "extraction_status": "VALID", "context": context,
                "q0_sha256": q0_hash,
            }), encoding="utf-8")
            report = AUDIT.audit(output_dir, frozen_q0_dir=frozen)

        self.assertEqual(report["verdict"], "PASS")

    def test_frozen_audit_fails_when_the_episode_q0_hash_differs(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            item = episode(identifier="one", seed=42, constraints={}, evidence={})
            item["request"]["initially_revealed_preferences"] = {}
            item["request"].pop("revealed_preference_evidence")
            item["request"].pop("revealed_preference_exclusion_evidence")
            context = {
                "constraints": {}, "constraint_evidence": {},
                "revealed_preferences": {}, "revealed_preference_evidence": {},
                "revealed_preference_exclusion_evidence": {},
            }
            q0_hash = AUDIT.q0_sha256(item["source"], item["request"]["query"], context)
            item["q0_sha256"] = "0" * 64
            write_campaign(output_dir, [item], frozen_q0_review_mode="record_only")
            frozen = output_dir / "frozen_q0"
            frozen.mkdir()
            (frozen / "goodreads-one.json").write_text(json.dumps({
                "review_mode": "record_only", "review": "APPROVED",
                "extraction_status": "VALID", "context": context,
                "q0_sha256": q0_hash,
            }), encoding="utf-8")
            report = AUDIT.audit(output_dir, frozen_q0_dir=frozen)

        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(
            report["findings"][0]["error"], "episode Q0 hash differs from frozen Q0",
        )

    def test_validates_every_recorded_q0_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            write_campaign(output_dir, [
                episode(identifier="one", seed=42),
                episode(identifier="one", seed=43, replication_id=2),
            ])

            report = AUDIT.audit(output_dir)

        self.assertEqual(report["verdict"], "PENDING")
        self.assertEqual(report["valid_query_context_count"], 2)
        self.assertEqual(report["environment_version_sha256"], "environment")
        self.assertEqual(report["semantic_review_pending_count"], 2)
        template = report["review_template"][0]
        self.assertEqual(template["episode_id"], "goodreads-one-rep-1")
        self.assertEqual(template["environment_version_sha256"], "environment")
        self.assertEqual(len(template["q0_sha256"]), 64)
        self.assertEqual(template["constraints"], [{
            "constraint_name": "genre",
            "value": "mystery",
            "evidence": "mystery",
        }])

    def test_requires_and_records_one_human_review_per_constraint(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            write_campaign(output_dir, [episode(identifier="one", seed=42)])
            reviews = Path(directory) / "reviews.json"
            review = AUDIT.audit(output_dir)["review_template"]
            review[0].update({
                "review": "APPROVED",
                "note": "Literal category named by the User.",
            })
            reviews.write_text(json.dumps(review), encoding="utf-8")

            report = AUDIT.audit(output_dir, reviews)

        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["semantic_review_approved_count"], 1)
        self.assertEqual(report["findings"][0]["semantic_review"]["review"], "APPROVED")

    def test_rejected_semantic_review_blocks_the_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            write_campaign(output_dir, [episode(identifier="one", seed=42)])
            reviews = Path(directory) / "reviews.json"
            review = AUDIT.audit(output_dir)["review_template"]
            review[0].update({
                "review": "REJECTED",
                "note": "This is not a category literal.",
            })
            reviews.write_text(json.dumps(review), encoding="utf-8")

            report = AUDIT.audit(output_dir, reviews)

        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["semantic_review_rejected_count"], 1)

    def test_review_file_cannot_cover_an_unknown_q0(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            write_campaign(output_dir, [episode(identifier="one", seed=42)])
            reviews = Path(directory) / "reviews.json"
            reviews.write_text(json.dumps([{
                "episode_id": "unknown",
                "review": "APPROVED",
            }]), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "unknown Q0s"):
                AUDIT.audit(output_dir, reviews)

    def test_empty_constraints_still_require_a_human_q0_review(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            write_campaign(output_dir, [episode(
                identifier="one", seed=42, constraints={}, evidence={}, query="Book recs?",
            )])

            report = AUDIT.audit(output_dir)

        self.assertEqual(report["verdict"], "PENDING")
        self.assertEqual(report["semantic_review_pending_count"], 1)
        self.assertEqual(report["review_template"][0]["constraints"], [])

    def test_review_of_another_q0_content_fails_instead_of_passing(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            write_campaign(output_dir, [episode(identifier="one", seed=42)])
            review = AUDIT.audit(output_dir)["review_template"]
            review[0].update({
                "review": "APPROVED",
                "note": "Approved a different Q0.",
                "q0_sha256": "0" * 64,
            })
            reviews = Path(directory) / "reviews.json"
            reviews.write_text(json.dumps(review), encoding="utf-8")

            report = AUDIT.audit(output_dir, reviews)

        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["semantic_review_verdict"], "FAIL")
        self.assertEqual(len(report["semantic_review_binding_errors"]), 1)

    def test_main_writes_then_consumes_a_per_q0_review_template(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            report_path = Path(directory) / "report.json"
            review_path = Path(directory) / "reviews.json"
            write_campaign(output_dir, [episode(identifier="one", seed=42)])

            with contextlib.redirect_stdout(io.StringIO()):
                pending_status = AUDIT.main([
                    "--output-dir", str(output_dir),
                    "--output", str(report_path),
                    "--review-template", str(review_path),
                ])
            template = json.loads(review_path.read_text(encoding="utf-8"))
            template[0]["review"] = "APPROVED"
            template[0]["note"] = "The full Q0 is semantically appropriate."
            review_path.write_text(json.dumps(template), encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()):
                approved_status = AUDIT.main([
                    "--output-dir", str(output_dir),
                    "--output", str(report_path),
                    "--reviews", str(review_path),
                ])

        self.assertEqual(pending_status, 1)
        self.assertEqual(approved_status, 0)

    def test_reports_invalid_genre_value_in_recorded_q0(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            write_campaign(output_dir, [episode(
                identifier="one",
                seed=42,
                constraints={"genre": "slow"},
                evidence={"genre": "slow"},
                query="I want slow books.",
            )])

            report = AUDIT.audit(output_dir)

        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["invalid_query_context_count"], 1)
        self.assertIn("canonical reading-experience value", report["findings"][0]["error"])

    def test_requires_the_complete_planned_q0_set(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            write_campaign(
                output_dir,
                [episode(identifier="one", seed=42)],
                seeds=[42, 43],
            )

            report = AUDIT.audit(output_dir)

        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["completeness_errors"], [
            "expected 2 episode artifacts, found 1",
            "missing expected episode_id values: ['goodreads-one-rep-2']",
        ])

    def test_rejects_an_unexpected_episode_even_when_count_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            write_campaign(output_dir, [
                episode(identifier="one", seed=42),
                episode(identifier="other", seed=43, replication_id=2, dataset="LIBRARYTHING"),
            ], seeds=[42, 43])
            manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            manifest["selection"]["record_ids"] = ["one"]
            manifest["planned_episodes"] = 2
            manifest_path = output_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            status = json.loads((output_dir / "status.json").read_text(encoding="utf-8"))
            status["manifest"]["sha256"] = sha256(manifest_path.read_bytes()).hexdigest()
            (output_dir / "status.json").write_text(json.dumps(status), encoding="utf-8")

            report = AUDIT.audit(output_dir)

        self.assertEqual(report["verdict"], "FAIL")
        self.assertIn(
            "missing expected episode_id values: ['goodreads-one-rep-2']",
            report["completeness_errors"],
        )
        self.assertIn(
            "unexpected episode_id values: ['librarything-other-rep-2']",
            report["completeness_errors"],
        )

    def test_main_writes_report_and_returns_nonzero_for_a_failed_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "campaign"
            report_path = Path(directory) / "report.json"
            write_campaign(output_dir, [episode(
                identifier="one",
                seed=42,
                constraints={"genre": "slow"},
                evidence={"genre": "slow"},
                query="I want slow books.",
            )])

            with contextlib.redirect_stdout(io.StringIO()):
                status = AUDIT.main([
                    "--output-dir", str(output_dir), "--output", str(report_path),
                ])

            written = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(status, 1)
        self.assertEqual(written["verdict"], "FAIL")


if __name__ == "__main__":
    unittest.main()
