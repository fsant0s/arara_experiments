#!/usr/bin/env python3
"""Reddit r/suggestmeabook dataset: datasets/suggestmeabook/{posts/, profiles/, development.jsonl, test.jsonl}.

posts/0000.parquet is the canonical source (one row per submission); later
selections point to post ids and never copy raw records. It is not versioned
in Git: `download` restores it from a pinned Hugging Face revision.

download fetch posts/0000.parquet from HuggingFaceGECLM/REDDIT_submissions
         (split suggestmeabook, parquet conversion at a fixed commit) and
         verify its size and SHA-256; an existing file needs --force.
status   count submissions, candidates after the basic filters, and
         candidates with a derived profile.
review   print a reproducible review sample of candidates: half with a derived
         profile, half QUERY_ONLY, each stratum shuffled with --seed; a larger
         --size keeps the smaller sample as its prefix.
select   freeze development.jsonl (exactly 10, half PROFILE_LINKED) and
         test.jsonl (a seeded draw of --test-size from --test-pool, half per
         stratum; the rest of the pool is the reserve). Derived profiles of
         the selected PROFILE_LINKED requests go to profiles/<post_id>.json.
         Existing selections are never overwritten.

Basic filters: platform removal, deleted or bot author, empty or removed body,
moderator/sticky, NSFW, link post, the shared meta/known-item/third-party text
screen, and exact title+body duplicates (the earliest post is kept).

Derived profile: explicit "Title by Author" mentions in the same author's
submissions strictly earlier than the request (the parquet has no comments).
No such mention means QUERY_ONLY. Profiles initialize the User only.
"""

import argparse
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import random
import sys
import urllib.request

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dataset.adapters import reddit


SUGGESTMEABOOK = ROOT / "datasets/suggestmeabook"
POSTS = "posts/0000.parquet"
PROFILES = "profiles"
# Hugging Face parquet conversion of HuggingFaceGECLM/REDDIT_submissions,
# split suggestmeabook, pinned to the refs/convert/parquet commit whose file
# matches the parquet used to build the frozen selections.
PARQUET_URL = (
    "https://huggingface.co/datasets/HuggingFaceGECLM/REDDIT_submissions/resolve/"
    "6b49af8dd414d1f8bcb3e2c8939dcade0aacf279/default/suggestmeabook/0000.parquet"
)
PARQUET_BYTES = 106181954
PARQUET_SHA256 = "563abb98dbdcc2bd4c7fc9e175712f24df7a82e9d831bdbc8dae29ab2adec1bb"
SELECTIONS = {"development": 10, "test": 30}
STRATA = ("PROFILE_LINKED", "QUERY_ONLY")
_INVISIBLE_AUTHORS = ("REMOVED_BY_CATEGORY", "AUTHOR_DELETED_OR_BOT", "EMPTY_OR_REMOVED_BODY")


def download_parquet(base, force=False, opener=urllib.request.urlopen,
                     url=PARQUET_URL, expected_bytes=PARQUET_BYTES, expected_sha256=PARQUET_SHA256):
    """Write the pinned parquet to posts/0000.parquet after verifying size and SHA-256."""
    target = base / POSTS
    if target.exists() and not force:
        raise ValueError(f"{target} already exists; pass --force to replace it")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    digest, size = sha256(), 0
    try:
        with opener(url) as response, partial.open("wb") as output:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                size += len(chunk)
                output.write(chunk)
        if size != expected_bytes or digest.hexdigest() != expected_sha256:
            raise ValueError(f"Downloaded file does not match the pinned parquet ({size} bytes, sha256 {digest.hexdigest()})")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def load_rows(base):
    table = pq.read_table(base / POSTS, columns=list(reddit.COLUMNS)).to_pydict()
    return [dict(zip(table, values)) for values in zip(*table.values())]


def _created(row):
    return int(float(row["created_utc"]))


def _normalized(value):
    return " ".join(reddit.field_text(value).casefold().split())


def candidates(rows):
    """Candidates after the basic filters, each with its prior-mention books."""
    reasons = {row["id"]: reddit.exclusion_reason(row) for row in rows}
    posts_by_author = defaultdict(list)
    for row in rows:
        if reasons[row["id"]] not in _INVISIBLE_AUTHORS:
            text = f"{reddit.field_text(row['title'])}\n{reddit.field_text(row['selftext'])}"
            posts_by_author[row["author"]].append((_created(row), row["id"], reddit.book_mentions(text)))
    for posts in posts_by_author.values():
        posts.sort(key=lambda post: post[:2])

    excluded = Counter()
    seen_texts = set()
    pool = []
    for row in sorted(rows, key=lambda row: (_created(row), row["id"])):
        if reasons[row["id"]]:
            excluded[reasons[row["id"]]] += 1
            continue
        text_key = (_normalized(row["title"]), _normalized(row["selftext"]))
        if text_key in seen_texts:
            excluded["DUPLICATE_TEXT"] += 1
            continue
        seen_texts.add(text_key)
        books, source_ids = reddit.prior_history_books(posts_by_author[row["author"]], _created(row))
        pool.append({"row": row, "books": books, "source_post_ids": source_ids})
    return pool, excluded


def availability(candidate):
    return "PROFILE_LINKED" if candidate["books"] else "QUERY_ONLY"


def review_sample(pool, size, seed):
    sample = []
    for stratum in ("PROFILE_LINKED", "QUERY_ONLY"):
        ordered = sorted((c for c in pool if availability(c) == stratum), key=lambda c: c["row"]["id"])
        random.Random(f"{seed}:{stratum}").shuffle(ordered)
        sample += ordered[: size // 2]
    return sample


def _clean(value):
    return " ".join(unescape(reddit.field_text(value)).split())


def selection_record(candidate):
    """One selected request pointing to its parquet row (request_id carries the post id)."""
    row = candidate["row"]
    linked = availability(candidate) == "PROFILE_LINKED"
    return {
        "request_id": f"{reddit.DATASET}:{row['id']}",
        "title": _clean(row["title"]),
        "text": _clean(row["selftext"]),
        "post_path": POSTS,
        "profile_path": f"{PROFILES}/{row['id']}.json" if linked else None,
        "profile_availability": availability(candidate),
    }


def profile_record(candidate):
    post_id = candidate["row"]["id"]
    return {
        "schema_version": 1,
        "dataset": reddit.DATASET,
        "profile_id": post_id,
        "books": [
            {"book_id": f"REDDIT:{post_id}:{index}", "title": book["title"], "author": book["author"]}
            for index, book in enumerate(candidate["books"], start=1)
        ],
        "source_post_ids": candidate["source_post_ids"],
    }


def select(base, rows, development_ids, test_pool_ids, test_size, seed):
    pool, _ = candidates(rows)
    by_id = {candidate["row"]["id"]: candidate for candidate in pool}
    created = {row["id"]: _created(row) for row in rows}
    development_ids, test_pool_ids = list(development_ids), list(test_pool_ids)

    unknown = [pid for pid in development_ids + test_pool_ids if pid not in by_id]
    if unknown:
        raise ValueError(f"Not candidates (missing from the parquet or excluded by the basic filters): {unknown}")
    repeated = [pid for pid, count in Counter(development_ids + test_pool_ids).items() if count > 1]
    if repeated:
        raise ValueError(f"IDs repeated within or across development and the test pool: {repeated}")
    if len(development_ids) != SELECTIONS["development"]:
        raise ValueError(f"development needs exactly {SELECTIONS['development']} IDs, got {len(development_ids)}")
    development_strata = Counter(availability(by_id[pid]) for pid in development_ids)
    if any(development_strata[stratum] != SELECTIONS["development"] // 2 for stratum in STRATA):
        raise ValueError(f"development must be half PROFILE_LINKED and half QUERY_ONLY, got {dict(development_strata)}")
    if test_size > SELECTIONS["test"] or test_size % 2:
        raise ValueError(f"test size must be even and at most {SELECTIONS['test']}, got {test_size}")

    test_ids, reserve = [], {}
    for stratum in STRATA:
        stratum_ids = sorted(pid for pid in test_pool_ids if availability(by_id[pid]) == stratum)
        if len(stratum_ids) < test_size // 2:
            raise ValueError(f"test pool has {len(stratum_ids)} {stratum} IDs, needs {test_size // 2}")
        drawn = random.Random(f"{seed}:{stratum}").sample(stratum_ids, test_size // 2)
        test_ids += drawn
        reserve[stratum] = [pid for pid in stratum_ids if pid not in drawn]

    selections = {"development": development_ids, "test": test_ids}
    for pid in development_ids + test_ids:
        later = [source for source in by_id[pid]["source_post_ids"] if created[source] >= created[pid]]
        if later:
            raise ValueError(f"Profile of {pid} uses posts that are not earlier: {later}")
    existing = [f"{name}.jsonl" for name in SELECTIONS if (base / f"{name}.jsonl").exists()]
    if existing:
        raise ValueError(f"{existing} already exist and stay frozen; delete them explicitly to select again")

    records = {name: [selection_record(by_id[pid]) for pid in ids] for name, ids in selections.items()}
    for name, ids in selections.items():
        for pid in ids:
            if availability(by_id[pid]) == "PROFILE_LINKED":
                _write(base / PROFILES / f"{pid}.json", json.dumps(profile_record(by_id[pid]), ensure_ascii=False, indent=2) + "\n")
    for name, rows_out in records.items():
        _write(base / f"{name}.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows_out))
    return records, reserve


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def status(base, rows=None):
    pool, excluded = candidates(load_rows(base) if rows is None else rows)
    return {
        "submissions": sum(excluded.values()) + len(pool),
        "candidates": len(pool),
        "with_profile": sum(availability(c) == "PROFILE_LINKED" for c in pool),
        "excluded": dict(excluded.most_common()),
        "selections": {
            name: len((base / f"{name}.jsonl").read_text(encoding="utf-8").splitlines())
            if (base / f"{name}.jsonl").exists() else 0
            for name in SELECTIONS
        },
    }, pool


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="restore posts/0000.parquet from the pinned Hugging Face revision")
    download.add_argument("--force", action="store_true", help="replace an existing posts/0000.parquet")
    commands.add_parser("status", help="show counts")
    review = commands.add_parser("review", help="print a reproducible review sample")
    review.add_argument("--size", type=int, default=120, help="sample size, split evenly between the two strata")
    review.add_argument("--seed", type=int, default=42)
    selection = commands.add_parser("select", help="freeze development.jsonl and a seeded test.jsonl")
    selection.add_argument("--development", nargs="+", required=True, metavar="POST_ID")
    selection.add_argument("--test-pool", nargs="+", required=True, metavar="POST_ID")
    selection.add_argument("--test-size", type=int, default=SELECTIONS["test"])
    selection.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.command == "download":
        try:
            print(f"posts/0000.parquet: {download_parquet(SUGGESTMEABOOK, force=args.force)}")
        except (OSError, ValueError) as error:
            print(f"{type(error).__name__}: {error}", file=sys.stderr)
            return 1
        return 0
    if not (SUGGESTMEABOOK / POSTS).exists():
        print(f"Missing {POSTS}; run: uv run python scripts/datasets/reddit_dataset.py download", file=sys.stderr)
        return 1
    rows = load_rows(SUGGESTMEABOOK)
    if args.command == "select":
        try:
            records, reserve = select(SUGGESTMEABOOK, rows, args.development, args.test_pool, args.test_size, args.seed)
        except ValueError as error:
            print(f"ValueError: {error}", file=sys.stderr)
            return 1
        for name, rows_out in records.items():
            counts = Counter(row["profile_availability"] for row in rows_out)
            print(f"{name}.jsonl ({len(rows_out)}; {dict(counts)}): {' '.join(r['request_id'].split(':')[1] for r in rows_out)}")
        for stratum, ids in reserve.items():
            print(f"reserva {stratum} ({len(ids)}): {' '.join(ids)}")
    summary, pool = status(SUGGESTMEABOOK, rows)
    if args.command == "review":
        for candidate in review_sample(pool, args.size, args.seed):
            row = candidate["row"]
            date = datetime.fromtimestamp(_created(row), UTC).date().isoformat()
            print(f"## {row['id']} | {date} | {availability(candidate)} | livros antes do pedido: {len(candidate['books'])}")
            if candidate["books"]:
                print("   perfil: " + "; ".join(f"{b['title']} — {b['author']}" for b in candidate["books"][:8]))
            print(f"   {reddit.field_text(row['title'])}")
            body = " ".join(reddit.field_text(row["selftext"]).split())
            print(f"   {body[:600]}{' …' if len(body) > 600 else ''}")
    selections = " | ".join(f"{name}: {summary['selections'][name]}/{limit}" for name, limit in SELECTIONS.items())
    print(f"submissões no parquet: {summary['submissions']}")
    print(f"candidatos após filtros básicos: {summary['candidates']}  (com perfil derivado: {summary['with_profile']})")
    print(f"excluídos: {summary['excluded']}")
    print(selections)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
