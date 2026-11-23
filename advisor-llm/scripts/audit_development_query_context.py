#!/usr/bin/env python3
"""Audit recorded Q0 query-context extractions without calling a provider."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.context.query_context import _validate_context
from experiment.frozen_q0 import Q0_REVIEW_MODES, allowed_reviews, artifact_name, q0_sha256


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="One completed campaign source directory containing status.json and episodes/.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frozen-q0-dir", type=Path)
    parser.add_argument(
        "--reviews",
        type=Path,
        help=(
            "JSON array of human decisions, one per valid Q0: "
            "episode_id, environment_version_sha256, q0_sha256, review "
            "(APPROVED or REJECTED), and optional note."
        ),
    )
    parser.add_argument(
        "--review-template",
        type=Path,
        help="Write the pending per-Q0 human-review template; refuses to overwrite an existing file.",
    )
    return parser.parse_args(argv)


def _load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read JSON artifact {path}: {error}") from error


def _manifest_from_status(output_dir):
    status = _load_json(output_dir / "status.json")
    manifest = status.get("manifest")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("path"), str):
        raise ValueError("status.json must identify the campaign manifest")
    manifest_path = Path(manifest["path"])
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest_bytes = manifest_path.read_bytes()
    if manifest.get("sha256") != sha256(manifest_bytes).hexdigest():
        raise ValueError("campaign manifest does not match status.json")
    return json.loads(manifest_bytes)


def _expected_episodes(output_dir):
    manifest = _manifest_from_status(output_dir)
    dataset = manifest.get("dataset")
    record_ids = manifest.get("selection", {}).get("record_ids")
    seeds = manifest.get("replications", {}).get("seeds")
    count = manifest.get("planned_episodes")
    if not isinstance(dataset, str) or not dataset:
        raise ValueError("campaign manifest must declare dataset")
    if not isinstance(record_ids, list) or not all(
        isinstance(record_id, str) and record_id for record_id in record_ids
    ):
        raise ValueError("campaign manifest must declare record_ids")
    if not isinstance(seeds, list) or not all(
        isinstance(seed, int) and not isinstance(seed, bool) for seed in seeds
    ):
        raise ValueError("campaign manifest must declare replication seeds")
    if len(set(record_ids)) != len(record_ids) or len(set(seeds)) != len(seeds):
        raise ValueError("campaign manifest record_ids and seeds must be unique")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("campaign manifest must declare planned_episodes as a positive integer")
    expected = {
        f"{dataset.lower()}-{record_id}-rep-{replication_id}": {
            "dataset": dataset,
            "record_id": record_id,
            "seed": seed,
            "replication_id": replication_id,
        }
        for record_id in record_ids
        for replication_id, seed in enumerate(seeds, start=1)
    }
    if count != len(expected):
        raise ValueError("campaign manifest planned_episodes does not match selection and seeds")
    return expected


def _audit_episode(path, output_dir, frozen_q0_dir=None, frozen_q0_review_mode=None):
    artifact = _load_json(path)
    episode_q0_sha256 = artifact.get("q0_sha256")
    request = artifact.get("request")
    source = artifact.get("source")
    configuration = artifact.get("configuration")
    result = {
        "episode_path": path.relative_to(output_dir).as_posix(),
        "episode_id": artifact.get("episode_id"),
        "dataset": source.get("dataset") if isinstance(source, dict) else None,
        "record_id": source.get("record_id") if isinstance(source, dict) else None,
        "seed": artifact.get("replication", {}).get("seed")
        if isinstance(artifact.get("replication"), dict) else None,
        "replication_id": artifact.get("replication", {}).get("replication_id")
        if isinstance(artifact.get("replication"), dict) else None,
        "environment_version_sha256": configuration.get("environment_version", {}).get("sha256")
        if isinstance(configuration, dict) else None,
        "q0_sha256": episode_q0_sha256,
    }
    if not all((
        isinstance(result["episode_id"], str) and result["episode_id"],
        isinstance(result["dataset"], str) and result["dataset"],
        isinstance(result["record_id"], str) and result["record_id"],
        isinstance(result["seed"], int) and not isinstance(result["seed"], bool),
        isinstance(result["replication_id"], int)
        and not isinstance(result["replication_id"], bool),
        isinstance(result["environment_version_sha256"], str)
        and result["environment_version_sha256"],
    )):
        result.update({"status": "INVALID", "error": "episode Q0 provenance is incomplete"})
        return result
    if not isinstance(request, dict) or not isinstance(request.get("query"), str):
        result.update({"status": "INVALID", "error": "episode request.query must be a string"})
        return result
    context = {
        "constraints": request.get("constraints"),
        "constraint_evidence": request.get("constraint_evidence"),
        "revealed_preferences": request.get("initially_revealed_preferences"),
        "revealed_preference_evidence": request.get("revealed_preference_evidence"),
        "revealed_preference_exclusion_evidence": request.get(
            "revealed_preference_exclusion_evidence"
        ),
    }
    if frozen_q0_dir is not None:
        artifact_path = frozen_q0_dir / artifact_name(source)
        artifact = _load_json(artifact_path)
        context = artifact.get("context")
        artifact_hash = artifact.get("q0_sha256")
        if artifact.get("review_mode") != frozen_q0_review_mode:
            result.update({"status": "INVALID", "error": "frozen Q0 review mode differs"})
            return result
        if artifact.get("review") not in allowed_reviews(frozen_q0_review_mode):
            result.update({"status": "INVALID", "error": "frozen Q0 review is not allowed"})
            return result
        if artifact_hash != q0_sha256(
            source, request["query"], context, artifact.get("extraction_status"),
        ):
            result.update({"status": "INVALID", "error": "frozen Q0 seal differs"})
            return result
        if artifact_hash != episode_q0_sha256:
            result.update({"status": "INVALID", "error": "episode Q0 hash differs from frozen Q0"})
            return result
        if any((
            request.get("constraints") != context.get("constraints"),
            request.get("constraint_evidence") != context.get("constraint_evidence"),
            request.get("initially_revealed_preferences") != context.get("revealed_preferences"),
        )):
            result.update({"status": "INVALID", "error": "episode Q0 differs from frozen Q0"})
            return result
    try:
        normalized_context = _validate_context(deepcopy(context), request["query"])
    except ValueError as error:
        result.update({"status": "INVALID", "error": str(error)})
        return result
    result.update({
        "status": "VALID",
        "query": request["query"],
        "constraints": [
            {
                "constraint_name": name,
                "value": value,
                "evidence": normalized_context["constraint_evidence"][name],
            }
            for name, value in normalized_context["constraints"].items()
        ],
        "revealed_preferences": normalized_context["revealed_preferences"],
        "revealed_preference_evidence": normalized_context["revealed_preference_evidence"],
        "revealed_preference_exclusion_evidence": normalized_context[
            "revealed_preference_exclusion_evidence"
        ],
    })
    return result


def _load_reviews(path):
    if path is None:
        return {}
    raw = _load_json(path)
    if not isinstance(raw, list):
        raise ValueError("review file must be a JSON array")
    reviews = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each review must be a JSON object")
        episode_id = item.get("episode_id")
        decision = item.get("review")
        note = item.get("note")
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("each review must contain a non-empty episode_id")
        if decision not in {"APPROVED", "REJECTED"}:
            raise ValueError("each review must be APPROVED or REJECTED")
        if note is not None and not isinstance(note, str):
            raise ValueError("review note must be a string when present")
        if episode_id in reviews:
            raise ValueError(f"duplicate review for {episode_id}")
        reviews[episode_id] = {
            "review": decision,
            "note": note,
            "environment_version_sha256": item.get("environment_version_sha256"),
            "q0_sha256": item.get("q0_sha256"),
        }
    return reviews


def _reviewed_q0_sha256(finding):
    reviewed_content = {
        "episode_id": finding["episode_id"],
        "dataset": finding["dataset"],
        "record_id": finding["record_id"],
        "query": finding["query"],
        "constraints": finding["constraints"],
        "revealed_preferences": finding["revealed_preferences"],
        "revealed_preference_evidence": finding["revealed_preference_evidence"],
        "revealed_preference_exclusion_evidence": finding[
            "revealed_preference_exclusion_evidence"
        ],
    }
    encoded = json.dumps(
        reviewed_content,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _apply_semantic_reviews(findings, reviews):
    expected = {
        finding["episode_id"]
        for finding in findings
        if finding["status"] == "VALID"
    }
    unexpected = sorted(set(reviews) - expected)
    if unexpected:
        raise ValueError(f"review file contains unknown Q0s: {unexpected}")

    pending = []
    rejected = []
    binding_errors = []
    template = []
    for finding in findings:
        if finding["status"] != "VALID":
            continue
        reviewed_q0_sha256 = _reviewed_q0_sha256(finding)
        decision = reviews.get(finding["episode_id"])
        if decision is None:
            finding["semantic_review"] = {"review": "PENDING", "note": None}
        elif (
            decision["environment_version_sha256"]
            != finding["environment_version_sha256"]
            or decision["q0_sha256"] != reviewed_q0_sha256
        ):
            finding["semantic_review"] = {
                "review": "INVALID",
                "note": decision["note"],
            }
            binding_errors.append({
                "episode_id": finding["episode_id"],
                "expected_environment_version_sha256": finding[
                    "environment_version_sha256"
                ],
                "reviewed_environment_version_sha256": decision[
                    "environment_version_sha256"
                ],
                "expected_q0_sha256": reviewed_q0_sha256,
                "reviewed_q0_sha256": decision["q0_sha256"],
            })
        else:
            finding["semantic_review"] = {
                "review": decision["review"],
                "note": decision["note"],
            }
        template.append({
            "episode_id": finding["episode_id"],
            "dataset": finding["dataset"],
            "record_id": finding["record_id"],
            "environment_version_sha256": finding["environment_version_sha256"],
            "q0_sha256": reviewed_q0_sha256,
            "query": finding["query"],
            "constraints": finding["constraints"],
            "revealed_preferences": finding["revealed_preferences"],
            "revealed_preference_evidence": finding[
                "revealed_preference_evidence"
            ],
            "revealed_preference_exclusion_evidence": finding[
                "revealed_preference_exclusion_evidence"
            ],
            **finding["semantic_review"],
        })
        if finding["semantic_review"]["review"] == "PENDING":
            pending.append(finding["episode_id"])
        elif finding["semantic_review"]["review"] == "REJECTED":
            rejected.append(finding["episode_id"])
    return template, pending, rejected, binding_errors


def audit(output_dir, reviews_path=None, frozen_q0_dir=None):
    output_dir = Path(output_dir)
    status = _load_json(output_dir / "status.json")
    frozen_q0_review_mode = status.get("frozen_q0_review_mode")
    if frozen_q0_dir is not None and frozen_q0_review_mode not in Q0_REVIEW_MODES:
        raise ValueError("status.json must declare a frozen Q0 review mode")
    expected_episodes = _expected_episodes(output_dir)
    expected_count = len(expected_episodes)
    episode_paths = sorted((output_dir / "episodes").glob("*.json"))
    findings = [
        _audit_episode(path, output_dir, frozen_q0_dir, frozen_q0_review_mode)
        for path in episode_paths
    ]
    if frozen_q0_dir is None:
        reviews = _load_reviews(reviews_path)
        review_template, pending_reviews, rejected_reviews, binding_errors = _apply_semantic_reviews(
            findings, reviews,
        )
    else:
        review_template, pending_reviews, rejected_reviews, binding_errors = [], [], [], []
    episode_ids = [finding["episode_id"] for finding in findings]
    duplicates = sorted({item for item in episode_ids if episode_ids.count(item) > 1})
    environments = sorted({
        finding["environment_version_sha256"]
        for finding in findings
        if isinstance(finding["environment_version_sha256"], str)
    })
    invalid = [finding for finding in findings if finding["status"] != "VALID"]
    completeness_errors = []
    if len(findings) != expected_count:
        completeness_errors.append(
            f"expected {expected_count} episode artifacts, found {len(findings)}"
        )
    if duplicates:
        completeness_errors.append(f"duplicate episode_id values: {duplicates}")
    observed = {
        finding["episode_id"]: finding
        for finding in findings
        if isinstance(finding["episode_id"], str)
    }
    missing = sorted(set(expected_episodes) - set(observed))
    unexpected = sorted(set(observed) - set(expected_episodes))
    if missing:
        completeness_errors.append(f"missing expected episode_id values: {missing}")
    if unexpected:
        completeness_errors.append(f"unexpected episode_id values: {unexpected}")
    for episode_id, expected in expected_episodes.items():
        finding = observed.get(episode_id)
        if finding is None:
            continue
        mismatched = {
            field: {"expected": expected[field], "observed": finding[field]}
            for field in expected
            if finding[field] != expected[field]
        }
        if mismatched:
            completeness_errors.append(
                f"episode identity mismatch for {episode_id}: {mismatched}"
            )
    if len(environments) != 1:
        completeness_errors.append(
            "all audited Q0 artifacts must have one environment_version_sha256"
        )
    semantic_review_verdict = (
        "FAIL"
        if rejected_reviews or binding_errors
        else "PENDING" if pending_reviews else "PASS"
    ) if frozen_q0_dir is None else "PASS"
    return {
        "schema_version": 2,
        "method": "offline_recorded_q0_query_context_audit",
        "output_dir": str(output_dir),
        "expected_episode_count": expected_count,
        "observed_episode_count": len(findings),
        "valid_query_context_count": len(findings) - len(invalid),
        "invalid_query_context_count": len(invalid),
        "environment_version_sha256": environments[0] if len(environments) == 1 else None,
        "frozen_q0_review_mode": frozen_q0_review_mode,
        "completeness_errors": completeness_errors,
        "semantic_review_required_count": len(review_template),
        "semantic_review_approved_count": sum(
            item["review"] == "APPROVED" for item in review_template
        ),
        "semantic_review_rejected_count": len(rejected_reviews),
        "semantic_review_pending_count": len(pending_reviews),
        "semantic_review_binding_errors": binding_errors,
        "semantic_review_verdict": semantic_review_verdict,
        "review_template": review_template,
        "findings": findings,
        "verdict": (
            "PASS"
            if not invalid and not completeness_errors and semantic_review_verdict == "PASS"
            else "FAIL" if invalid or completeness_errors or semantic_review_verdict == "FAIL"
            else "PENDING"
        ),
    }


def main(argv=None):
    args = parse_args(argv)
    try:
        report = audit(args.output_dir, args.reviews, args.frozen_q0_dir)
    except ValueError as error:
        print(f"ValueError: {error}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.review_template is not None:
        if args.review_template.exists():
            print(f"ValueError: review template already exists: {args.review_template}", file=sys.stderr)
            return 1
        args.review_template.parent.mkdir(parents=True, exist_ok=True)
        args.review_template.write_text(
            json.dumps(report["review_template"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        "query_context_audit: "
        f"{report['verdict']} | "
        f"valid={report['valid_query_context_count']}/{report['expected_episode_count']}"
    )
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
