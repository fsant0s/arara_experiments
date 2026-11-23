"""Read a frozen request split directly as internal request and history records.

The split files stay untouched: rows are converted in memory into the request
record contract of `dataset.requests` and the history contract of
`dataset.profile_history`.  Only the referenced profile of a PROFILE_LINKED row
is read, and only its canonical books (book_id, title, author) leave this module.
"""

from hashlib import sha256
import json
from pathlib import Path

from config import BASE_DIR
from .adapters.goodreads import DATASET as GOODREADS, positive_history_books
from .adapters.reddit import DATASET as REDDIT
from .profile_history import PROFILE_HISTORY_SCHEMA_VERSION, _validate_history_record
from .requests import REQUEST_SCHEMA_VERSION, _validate_request_record


SPLITS = ("development", "test")
SPLIT_FIELDS = {
    "request_id",
    "title",
    "text",
    "post_path",
    "profile_path",
    "profile_availability",
}
# Every source is an English-language forum; the previous adapters recorded the
# same constant for them.
REQUEST_LANGUAGE = "en"


def _goodreads_books(profile_id, profile):
    if str(profile.get("user_id")) != profile_id:
        raise ValueError(f"Goodreads profile user_id does not match {profile_id}")
    return positive_history_books(profile_id, profile)


def _reddit_books(profile_id, profile):
    record = _validate_history_record(profile)
    if record["dataset"] != REDDIT or record["profile_id"] != profile_id:
        raise ValueError(f"Reddit profile does not match {REDDIT}:{profile_id}")
    return record["books"]


PROFILE_BOOKS = {GOODREADS: _goodreads_books, REDDIT: _reddit_books}


def _dataset_file(root, value, folder, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    path = Path(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or len(path.parts) < 2
        or path.parts[0] != folder
    ):
        raise ValueError(f"{name} must be a relative path inside {folder}/: {value}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"{name} does not exist: {value}")
    return resolved


def _split_rows(path):
    data = path.read_bytes()
    rows = []
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid split JSON at {path}:{line_number}") from error
        if not isinstance(row, dict) or set(row) != SPLIT_FIELDS:
            raise ValueError(
                f"Split row at {path}:{line_number} must have exactly the fields "
                f"{sorted(SPLIT_FIELDS)}"
            )
        rows.append(row)
    if not rows:
        raise ValueError(f"Split has no requests: {path}")
    return data, rows


def load_frozen_split(dataset_root, split):
    """Return the split's internal request records, histories and file hashes."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}")
    root = Path(dataset_root).resolve()
    try:
        root_relative = root.relative_to(BASE_DIR)
    except ValueError as error:
        raise ValueError("dataset root must be inside the project directory") from error
    split_path = root / f"{split}.jsonl"
    if not split_path.is_file():
        raise ValueError(f"Split does not exist: {split_path}")
    data, rows = _split_rows(split_path)

    datasets = set()
    record_ids = set()
    requests = []
    histories = {}
    profiles = {}
    for row in rows:
        request_id = row["request_id"]
        dataset, _, record_id = (
            request_id.partition(":") if isinstance(request_id, str) else ("", "", "")
        )
        if not dataset or not record_id:
            raise ValueError(f"request_id must be DATASET:ID: {request_id}")
        if record_id in record_ids:
            raise ValueError(f"Duplicate request_id in split: {request_id}")
        datasets.add(dataset)
        record_ids.add(record_id)
        _dataset_file(root, row["post_path"], "posts", "post_path")

        availability = row["profile_availability"]
        profile_id = None
        if availability == "PROFILE_LINKED":
            profile_path = _dataset_file(
                root, row["profile_path"], "profiles", "profile_path"
            )
            if profile_path.suffix != ".json":
                raise ValueError(f"profile_path must be a JSON file: {row['profile_path']}")
            if dataset not in PROFILE_BOOKS:
                raise ValueError(f"{dataset} has no profile format for PROFILE_LINKED")
            profile_id = profile_path.stem
            profile_data = profile_path.read_bytes()
            if (dataset, profile_id) not in histories:
                history = _validate_history_record({
                    "schema_version": PROFILE_HISTORY_SCHEMA_VERSION,
                    "dataset": dataset,
                    "profile_id": profile_id,
                    "books": PROFILE_BOOKS[dataset](
                        profile_id, json.loads(profile_data.decode("utf-8"))
                    ),
                })
                if not history["books"]:
                    raise ValueError(
                        f"PROFILE_LINKED {request_id} has no canonical history"
                    )
                histories[(dataset, profile_id)] = history
            profiles[record_id] = {
                "path": row["profile_path"],
                "sha256": sha256(profile_data).hexdigest(),
            }
        elif availability == "QUERY_ONLY":
            if row["profile_path"] is not None:
                raise ValueError(f"QUERY_ONLY {request_id} must not reference a profile")
        else:
            raise ValueError(
                f"profile_availability must be PROFILE_LINKED or QUERY_ONLY: {availability}"
            )

        requests.append(_validate_request_record({
            "schema_version": REQUEST_SCHEMA_VERSION,
            "source": {
                "dataset": dataset,
                "record_id": record_id,
                "source_url": None,
                "raw_record_path": (root_relative / row["post_path"]).as_posix(),
                "author_id": profile_id,
                "request_date": None,
            },
            "request": {
                "title": row["title"],
                "text": row["text"],
                "language": REQUEST_LANGUAGE,
            },
            "profile_availability": availability,
            "curation": {
                "decision": "INCLUDED",
                "reason": f"Member of the frozen {split} split.",
                "evidence": request_id,
                "provenance": {"dataset_root": root_relative.as_posix(), "split": split},
            },
        }))
    if len(datasets) != 1:
        raise ValueError(f"Split mixes datasets: {sorted(datasets)}")

    return {
        "dataset": datasets.pop(),
        "dataset_root": root_relative.as_posix(),
        "split": split,
        "path": (root_relative / split_path.name).as_posix(),
        "sha256": sha256(data).hexdigest(),
        "requests": requests,
        "history_records": list(histories.values()),
        "profiles": profiles,
    }


def frozen_profile_inventory(frozen_split, record_ids):
    """Hashes of the profiles referenced by the selected requests."""
    used = {
        frozen_split["profiles"][record_id]["path"]: frozen_split["profiles"][record_id]
        for record_id in record_ids
        if record_id in frozen_split["profiles"]
    }
    return [used[path] for path in sorted(used)]
