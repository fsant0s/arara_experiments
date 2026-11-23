"""Canonical identities and validation for frozen Q0 artifacts."""

from hashlib import sha256
import json
from pathlib import Path

from advisor.context.query_context import _validate_context


Q0_REVIEW_MODES = frozenset({"strict", "record_only"})
STRICT_REVIEWS = frozenset({"APPROVED"})
RECORD_ONLY_REVIEWS = frozenset({
    "APPROVED", "REJECTED", "EXTRACTION_FAILURE",
})
EXTRACTION_STATUSES = frozenset({"VALID", "SEMANTIC_FAILURE"})
EMPTY_Q0_CONTEXT = {
    "constraints": {},
    "constraint_evidence": {},
    "revealed_preferences": {},
    "revealed_preference_evidence": {},
    "revealed_preference_exclusion_evidence": {},
}


def allowed_reviews(review_mode):
    if review_mode == "strict":
        return STRICT_REVIEWS
    if review_mode == "record_only":
        return RECORD_ONLY_REVIEWS
    raise ValueError(f"Unsupported frozen Q0 review mode: {review_mode!r}")


def stable_sha256(value):
    return sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def q0_content(source, query, context, extraction_status="VALID"):
    return {
        "dataset": source["dataset"],
        "record_id": source["record_id"],
        "extraction_status": extraction_status,
        "query": query,
        "constraints": context["constraints"],
        "constraint_evidence": context["constraint_evidence"],
        "revealed_preferences": context["revealed_preferences"],
        "revealed_preference_evidence": context["revealed_preference_evidence"],
        "revealed_preference_exclusion_evidence": context[
            "revealed_preference_exclusion_evidence"
        ],
    }


def q0_sha256(source, query, context, extraction_status="VALID"):
    return stable_sha256(q0_content(source, query, context, extraction_status))


def artifact_name(source):
    return f"{source['dataset'].lower()}-{source['record_id']}.json"


def q0_hashes(records):
    return {record["record_id"]: record["q0_sha256"] for record in records}


def load_approved_q0_set(
    directory,
    *,
    requests,
    query_for_request,
    manifest_sha256,
    environment_sha256,
    source_sha256,
    review_mode,
):
    directory = Path(directory)
    allowed = allowed_reviews(review_mode)
    contexts = {}
    records = []
    for request in requests:
        source = request["source"]
        path = directory / artifact_name(source)
        if not path.exists():
            raise ValueError(f"Frozen Q0 artifact is missing: {path}")
        try:
            artifact = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Cannot read frozen Q0 artifact {path}: {error}") from error
        expected = {
            "schema_version": 1,
            "source": source,
            "manifest_sha256": manifest_sha256,
            "environment_version_sha256": environment_sha256,
            "source_sha256": source_sha256,
            "review_mode": review_mode,
        }
        if any(artifact.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Frozen Q0 artifact is not valid for the current snapshot: {path}")
        review = artifact.get("review")
        if review not in allowed:
            raise ValueError(
                f"Frozen Q0 artifact review is not allowed in {review_mode}: {path}"
            )
        context = artifact.get("context")
        extraction_status = artifact.get("extraction_status")
        if extraction_status not in EXTRACTION_STATUSES:
            raise ValueError(f"Frozen Q0 artifact has invalid extraction status: {path}")
        query = query_for_request(request)
        if artifact.get("query") != query:
            raise ValueError(f"Frozen Q0 artifact query differs from its request: {path}")
        try:
            context = _validate_context(context, query)
        except ValueError as error:
            raise ValueError(f"Frozen Q0 artifact has invalid context: {path}: {error}") from error
        if not isinstance(context, dict) or artifact.get("q0_sha256") != q0_sha256(
            source, query, context, extraction_status,
        ):
            raise ValueError(f"Frozen Q0 artifact has an invalid Q0 seal: {path}")
        if extraction_status == "SEMANTIC_FAILURE" and (
            review != "EXTRACTION_FAILURE" or context != EMPTY_Q0_CONTEXT
        ):
            raise ValueError(
                f"Frozen Q0 semantic failure must use the empty fallback: {path}"
            )
        if extraction_status == "VALID" and review == "EXTRACTION_FAILURE":
            raise ValueError(
                f"Frozen Q0 extraction fallback must be a semantic failure: {path}"
            )
        key = source["record_id"]
        contexts[key] = context
        records.append({
            "record_id": key,
            "q0_sha256": artifact["q0_sha256"],
            "extraction_status": extraction_status,
            "review": review,
            "note": artifact.get("note"),
        })
    return contexts, stable_sha256(records), records, [
        json.loads((directory / artifact_name(request["source"])).read_text(encoding="utf-8")).get("usage", {})
        for request in requests
    ]
