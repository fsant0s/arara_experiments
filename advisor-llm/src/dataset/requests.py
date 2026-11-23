import json
from pathlib import Path


REQUEST_SCHEMA_VERSION = 1
PROFILE_AVAILABILITY = {
    "PROFILE_LINKED",
    "REQUEST_ONLY",
    "QUERY_ONLY",
}
CURATION_DECISIONS = {"PENDING", "INCLUDED", "EXCLUDED"}


def _json_copy(value, name):
    try:
        return json.loads(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be JSON serializable") from error


def _mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _required_fields(value, name, fields):
    missing = set(fields) - set(value)
    if missing:
        raise ValueError(f"{name} is missing fields: {sorted(missing)}")


def _nonempty_string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _optional_string(value, name):
    if value is not None:
        _nonempty_string(value, name)


def _relative_raw_path(value):
    _nonempty_string(value, "request.source.raw_record_path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(
            "request.source.raw_record_path must be a project-relative path"
        )


def _validate_curation(value):
    curation = _mapping(value, "request.curation")
    _required_fields(
        curation,
        "request.curation",
        {"decision", "reason", "evidence", "provenance"},
    )
    if curation["decision"] not in CURATION_DECISIONS:
        raise ValueError(
            "request.curation.decision must be one of "
            f"{sorted(CURATION_DECISIONS)}"
        )
    for field in ("reason", "evidence"):
        _optional_string(curation[field], f"request.curation.{field}")
    if curation["provenance"] is not None:
        _mapping(curation["provenance"], "request.curation.provenance")

    if curation["decision"] == "PENDING":
        if any(curation[field] is not None for field in curation if field != "decision"):
            raise ValueError("A pending request curation must not include a decision")
    elif curation["reason"] is None or curation["evidence"] is None:
        raise ValueError(
            "A completed request curation requires reason and evidence"
        )


def _validate_request_record(record):
    record = _mapping(record, "request")
    _required_fields(
        record,
        "request",
        {
            "schema_version",
            "source",
            "request",
            "profile_availability",
            "curation",
        },
    )
    if record["schema_version"] != REQUEST_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported request schema_version: "
            f"{record['schema_version']}"
        )

    source = _mapping(record["source"], "request.source")
    _required_fields(
        source,
        "request.source",
        {"dataset", "record_id", "source_url", "raw_record_path", "author_id", "request_date"},
    )
    _nonempty_string(source["dataset"], "request.source.dataset")
    _nonempty_string(source["record_id"], "request.source.record_id")
    _optional_string(source["source_url"], "request.source.source_url")
    _relative_raw_path(source["raw_record_path"])
    _optional_string(source["author_id"], "request.source.author_id")
    _optional_string(source["request_date"], "request.source.request_date")

    request = _mapping(record["request"], "request.request")
    _required_fields(request, "request.request", {"title", "text", "language"})
    _optional_string(request["title"], "request.request.title")
    _nonempty_string(request["text"], "request.request.text")
    _nonempty_string(request["language"], "request.request.language")

    if record["profile_availability"] not in PROFILE_AVAILABILITY:
        raise ValueError(
            "request.profile_availability must be one of "
            f"{sorted(PROFILE_AVAILABILITY)}"
        )
    _validate_curation(record["curation"])
    return record


def load_request_records(path):
    path = Path(path)
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid request JSON at {path}:{line_number}"
            ) from error
        records.append(_validate_request_record(_json_copy(record, "request")))
    return records
