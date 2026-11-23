import json
from pathlib import Path


PROFILE_HISTORY_SCHEMA_VERSION = 1


def _nonempty_string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _validate_history_record(record):
    if not isinstance(record, dict):
        raise ValueError("profile history must be an object")
    if record.get("schema_version") != PROFILE_HISTORY_SCHEMA_VERSION:
        raise ValueError("Unsupported profile history schema_version")
    for field in ("dataset", "profile_id", "books"):
        if field not in record:
            raise ValueError(f"profile history is missing {field}")
    _nonempty_string(record["dataset"], "profile_history.dataset")
    _nonempty_string(record["profile_id"], "profile_history.profile_id")
    if not isinstance(record["books"], list):
        raise ValueError("profile_history.books must be an array")

    book_ids = set()
    for book in record["books"]:
        if not isinstance(book, dict):
            raise ValueError("profile_history.books entries must be objects")
        for field in ("book_id", "title", "author"):
            if field not in book:
                raise ValueError(f"profile_history book is missing {field}")
            _nonempty_string(book[field], f"profile_history.book.{field}")
        if book["book_id"] in book_ids:
            raise ValueError("profile_history book_id values must be unique")
        book_ids.add(book["book_id"])
    return record


def load_profile_history_records(path):
    records = []
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid profile history JSON at {path}:{line_number}"
            ) from error
        records.append(_validate_history_record(record))
    return records


def historical_books_for_request(request, history_records):
    if request["profile_availability"] != "PROFILE_LINKED":
        return []

    source = request["source"]
    profile_id = source["author_id"]
    if profile_id is None:
        raise ValueError("A PROFILE_LINKED request requires source.author_id")
    matches = [
        record
        for record in history_records
        if record["dataset"] == source["dataset"]
        and record["profile_id"] == profile_id
    ]
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one profile history for "
            f"{source['dataset']}:{profile_id}"
        )
    return matches[0]["books"]
