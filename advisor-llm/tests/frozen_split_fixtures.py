"""Synthetic frozen-split fixtures shared by offline tests."""

import json
from pathlib import Path


GOODREADS_PROFILE = {
    "user_id": 101,
    "name": "Synthetic Reader",
    "about_me": "Synthetic private biography.",
    "details": "Synthetic City",
    "recent_updates": [
        {
            "book_title": "Dune",
            "text": (
                "Synthetic Reader rated a book it was amazing "
                "Dune by Frank Herbert Want to Read"
            ),
        },
        {
            "book_title": "Emma",
            "text": "Synthetic Reader started reading Emma by Jane Austen",
        },
    ],
}


REDDIT_PROFILE = {
    "schema_version": 1,
    "dataset": "REDDIT_SUGGESTMEABOOK",
    "profile_id": "linked",
    "books": [
        {
            "book_id": "REDDIT:linked:1",
            "title": "Eye of the Needle",
            "author": "Ken Follett",
        }
    ],
    "source_post_ids": ["older"],
}


def frozen_row(
    dataset,
    record_id,
    *,
    post_path,
    profile_path=None,
    title="Book recs",
    text="I am looking for a romance book.",
):
    return {
        "request_id": f"{dataset}:{record_id}",
        "title": title,
        "text": text,
        "post_path": post_path,
        "profile_path": profile_path,
        "profile_availability": "PROFILE_LINKED" if profile_path else "QUERY_ONLY",
    }


def goodreads_rows():
    return [
        frozen_row(
            "GOODREADS",
            "linked",
            post_path="posts/linked.html",
            profile_path="profiles/101.json",
            text=(
                "I am looking for a romance book that is unique and not predictable."
            ),
        ),
        frozen_row(
            "GOODREADS",
            "query",
            post_path="posts/query.html",
            title="Horror recs",
            text="Recommend a horror book.",
        ),
    ]


def librarything_rows():
    return [
        frozen_row(
            "LIBRARYTHING",
            "query",
            post_path="posts/query.html",
        )
    ]


def reddit_rows():
    return [
        frozen_row(
            "REDDIT_SUGGESTMEABOOK",
            "linked",
            post_path="posts/0000.parquet",
            profile_path="profiles/linked.json",
        ),
        frozen_row(
            "REDDIT_SUGGESTMEABOOK",
            "query",
            post_path="posts/0000.parquet",
        ),
    ]


def write_frozen_source(root, rows, *, profiles=None, split="development", posts=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    post_paths = posts if posts is not None else {row["post_path"] for row in rows}
    for relative in post_paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic post", encoding="utf-8")
    for relative, profile in (profiles or {}).items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(profile), encoding="utf-8")
    (root / f"{split}.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return root


def write_goodreads_source(root, *, split="development"):
    return write_frozen_source(
        root,
        goodreads_rows(),
        profiles={"profiles/101.json": GOODREADS_PROFILE},
        split=split,
    )


def write_librarything_source(root, *, split="development"):
    return write_frozen_source(root, librarything_rows(), split=split)


def write_reddit_source(root, *, split="development", with_parquet=True):
    return write_frozen_source(
        root,
        reddit_rows(),
        profiles={"profiles/linked.json": REDDIT_PROFILE},
        split=split,
        posts={"posts/0000.parquet"} if with_parquet else set(),
    )
