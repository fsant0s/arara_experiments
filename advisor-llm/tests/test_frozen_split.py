from contextlib import contextmanager
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import historical_books_for_request, load_frozen_split


@contextmanager
def reddit_development_root(*, with_parquet=True):
    """The versioned Reddit development files, relocated with the project root.

    The 101 MB parquet is ignored by Git. The loader only checks that post_path
    exists and never reads it, so an empty placeholder represents it. BASE_DIR
    follows the copy, keeping the project-relative root datasets/suggestmeabook.
    """
    source = ROOT / "datasets" / "suggestmeabook"
    rows = [
        json.loads(line)
        for line in (source / "development.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    with tempfile.TemporaryDirectory() as directory:
        project = Path(directory).resolve()
        root = project / "datasets" / "suggestmeabook"
        for relative in ["development.jsonl", *(row["profile_path"] for row in rows if row["profile_path"])]:
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, root / relative)
        if with_parquet:
            for relative in {row["post_path"] for row in rows}:
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).touch()
        with patch("dataset.frozen_split.BASE_DIR", project):
            yield root


@contextmanager
def development_root(source):
    if source == "suggestmeabook":
        with reddit_development_root() as root:
            yield root
    else:
        yield ROOT / "datasets" / source


GOODREADS_PROFILE = {
    "user_id": 101,
    "name": "Private Reader Name",
    "about_me": "Private biography.",
    "details": "Private City",
    "recent_updates": [
        {
            "book_title": "Dune",
            "text": "Private Reader Name rated a book it was amazing Dune by Frank Herbert Want to Read",
        },
        {
            "book_title": "Emma",
            "text": "Private Reader Name started reading Emma by Jane Austen",
        },
    ],
}
REDDIT_PROFILE = {
    "schema_version": 1,
    "dataset": "REDDIT_SUGGESTMEABOOK",
    "profile_id": "abc123",
    "books": [{"book_id": "REDDIT:abc123:1", "title": "Eye of the Needle", "author": "Ken Follett"}],
    "source_post_ids": ["older1"],
}


def row(request_id, *, post_path, profile_path=None, title="Thriller recs", text=" Recommend a thriller. "):
    return {
        "request_id": request_id,
        "title": title,
        "text": text,
        "post_path": post_path,
        "profile_path": profile_path,
        "profile_availability": "PROFILE_LINKED" if profile_path else "QUERY_ONLY",
    }


def write_source(root, rows, *, profiles=None, split="development", posts=None):
    """Write a frozen source with the real layout: posts/, profiles/, <split>.jsonl."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for path in posts if posts is not None else {item["post_path"] for item in rows}:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("<html>post</html>", encoding="utf-8")
    for path, profile in (profiles or {}).items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(json.dumps(profile), encoding="utf-8")
    (root / f"{split}.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows),
        encoding="utf-8",
    )
    return root


def goodreads_rows():
    return [
        row("GOODREADS:1", post_path="posts/1-thriller-recs.html", profile_path="profiles/101.json"),
        row("GOODREADS:2", post_path="posts/2-horror.html", title="Horror", text="Any horror?"),
    ]


class FrozenSplitSourceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.root = Path(self.directory.name) / "source"

    def tearDown(self):
        self.directory.cleanup()

    def test_goodreads_profile_linked_derives_only_the_canonical_history(self):
        write_source(self.root, goodreads_rows(), profiles={"profiles/101.json": GOODREADS_PROFILE})

        split = load_frozen_split(self.root, "development")

        linked, query_only = split["requests"]
        self.assertEqual(split["dataset"], "GOODREADS")
        self.assertEqual(linked["source"]["record_id"], "1")
        self.assertEqual(linked["source"]["author_id"], "101")
        self.assertEqual(
            historical_books_for_request(linked, split["history_records"]),
            [{"book_id": "GOODREADS:101:1", "title": "Dune", "author": "Frank Herbert"}],
        )
        self.assertEqual(historical_books_for_request(query_only, split["history_records"]), [])
        self.assertIsNone(query_only["source"]["author_id"])
        self.assertEqual(set(split["profiles"]), {"1"})
        self.assertEqual(split["profiles"]["1"]["path"], "profiles/101.json")

    def test_reddit_canonical_profile_is_used_as_history(self):
        rows = [
            row("REDDIT_SUGGESTMEABOOK:abc123", post_path="posts/0000.parquet", profile_path="profiles/abc123.json"),
            row("REDDIT_SUGGESTMEABOOK:def456", post_path="posts/0000.parquet"),
        ]
        write_source(self.root, rows, profiles={"profiles/abc123.json": REDDIT_PROFILE})

        split = load_frozen_split(self.root, "development")

        self.assertEqual(split["dataset"], "REDDIT_SUGGESTMEABOOK")
        self.assertEqual(
            historical_books_for_request(split["requests"][0], split["history_records"]),
            REDDIT_PROFILE["books"],
        )
        self.assertEqual(split["history_records"][0], {
            "schema_version": 1,
            "dataset": "REDDIT_SUGGESTMEABOOK",
            "profile_id": "abc123",
            "books": REDDIT_PROFILE["books"],
        })

    def test_librarything_works_without_profiles_directory(self):
        rows = [row("LIBRARYTHING:339547", post_path="posts/339547-funny-fiction.html")]
        write_source(self.root, rows, split="test")

        split = load_frozen_split(self.root, "test")

        self.assertFalse((self.root / "profiles").exists())
        self.assertEqual(split["dataset"], "LIBRARYTHING")
        self.assertEqual(split["history_records"], [])
        self.assertEqual(split["profiles"], {})
        self.assertEqual(split["requests"][0]["profile_availability"], "QUERY_ONLY")

    def test_text_and_ids_are_preserved(self):
        write_source(self.root, goodreads_rows(), profiles={"profiles/101.json": GOODREADS_PROFILE})

        request = load_frozen_split(self.root, "development")["requests"][0]

        self.assertEqual(request["request"]["text"], " Recommend a thriller. ")
        self.assertEqual(request["request"]["title"], "Thriller recs")
        self.assertEqual(request["curation"]["evidence"], "GOODREADS:1")
        self.assertEqual(
            request["source"]["raw_record_path"],
            f"{self.root.relative_to(ROOT).as_posix()}/posts/1-thriller-recs.html",
        )

    def test_private_profile_fields_never_leave_the_loader(self):
        write_source(self.root, goodreads_rows(), profiles={"profiles/101.json": GOODREADS_PROFILE})

        split = load_frozen_split(self.root, "development")

        serialized = json.dumps(
            [split["requests"], split["history_records"]], ensure_ascii=False
        )
        for private in ("Private Reader Name", "Private biography.", "Private City", "Emma"):
            self.assertNotIn(private, serialized)

    def test_loading_is_deterministic_and_independent_of_root_spelling(self):
        write_source(self.root, goodreads_rows(), profiles={"profiles/101.json": GOODREADS_PROFILE})

        first = load_frozen_split(self.root, "development")
        second = load_frozen_split(os.path.relpath(self.root), "development")
        third = load_frozen_split(self.root / "posts" / "..", "development")

        self.assertEqual(first, second)
        self.assertEqual(first, third)
        self.assertEqual(len(first["sha256"]), 64)
        self.assertEqual(len(first["profiles"]["1"]["sha256"]), 64)


class FrozenSplitValidationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.root = Path(self.directory.name) / "source"

    def tearDown(self):
        self.directory.cleanup()

    def assert_invalid(self, rows, message, *, profiles=None, posts=None):
        write_source(self.root, rows, profiles=profiles, posts=posts)
        with self.assertRaisesRegex(ValueError, message):
            load_frozen_split(self.root, "development")

    def test_post_paths_must_be_relative_existing_files_inside_posts(self):
        for post_path in ("/tmp/post.html", "posts/../development.jsonl", "other/post.html", "posts"):
            with self.subTest(post_path=post_path):
                self.assert_invalid(
                    [row("LIBRARYTHING:1", post_path=post_path)],
                    "post_path must be a relative path inside posts/",
                    posts=[],
                )
        self.assert_invalid(
            [row("LIBRARYTHING:1", post_path="posts/missing.html")],
            "post_path does not exist",
            posts=[],
        )

    def test_profile_linked_requires_its_existing_profile(self):
        self.assert_invalid(
            [row("GOODREADS:1", post_path="posts/1.html", profile_path="profiles/101.json")],
            "profile_path does not exist",
        )
        self.assert_invalid(
            [row("GOODREADS:1", post_path="posts/1.html", profile_path="../profiles/101.json")],
            "profile_path must be a relative path inside profiles/",
        )
        missing_path = row("GOODREADS:1", post_path="posts/1.html")
        missing_path["profile_availability"] = "PROFILE_LINKED"
        self.assert_invalid([missing_path], "profile_path must be a non-empty string")

    def test_query_only_cannot_reference_a_profile(self):
        query_only = row("GOODREADS:1", post_path="posts/1.html", profile_path="profiles/101.json")
        query_only["profile_availability"] = "QUERY_ONLY"
        self.assert_invalid(
            [query_only],
            "must not reference a profile",
            profiles={"profiles/101.json": GOODREADS_PROFILE},
        )

    def test_profile_must_belong_to_its_file_and_yield_history(self):
        self.assert_invalid(
            [row("GOODREADS:1", post_path="posts/1.html", profile_path="profiles/202.json")],
            "user_id does not match 202",
            profiles={"profiles/202.json": GOODREADS_PROFILE},
        )
        self.assert_invalid(
            [row("GOODREADS:1", post_path="posts/1.html", profile_path="profiles/101.json")],
            "has no canonical history",
            profiles={"profiles/101.json": {**GOODREADS_PROFILE, "recent_updates": []}},
        )
        self.assert_invalid(
            [row("REDDIT_SUGGESTMEABOOK:abc123", post_path="posts/0000.parquet", profile_path="profiles/zzz.json")],
            "does not match REDDIT_SUGGESTMEABOOK:zzz",
            profiles={"profiles/zzz.json": REDDIT_PROFILE},
        )
        self.assert_invalid(
            [row("LIBRARYTHING:1", post_path="posts/1.html", profile_path="profiles/1.json")],
            "LIBRARYTHING has no profile format",
            profiles={"profiles/1.json": REDDIT_PROFILE},
        )

    def test_ids_must_be_unique_and_from_one_dataset(self):
        self.assert_invalid(
            [row("GOODREADS:1", post_path="posts/1.html"), row("GOODREADS:1", post_path="posts/2.html")],
            "Duplicate request_id",
        )
        self.assert_invalid(
            [row("GOODREADS:1", post_path="posts/1.html"), row("LIBRARYTHING:2", post_path="posts/2.html")],
            "Split mixes datasets",
        )
        self.assert_invalid([row("GOODREADS", post_path="posts/1.html")], "request_id must be DATASET:ID")

    def test_rows_must_have_exactly_the_six_frozen_fields(self):
        extra = {**row("GOODREADS:1", post_path="posts/1.html"), "author": "x"}
        self.assert_invalid([extra], "must have exactly the fields")

    def test_split_name_and_location_are_validated(self):
        write_source(self.root, [row("LIBRARYTHING:1", post_path="posts/1.html")])
        with self.assertRaisesRegex(ValueError, "split must be one of"):
            load_frozen_split(self.root, "validation")
        with self.assertRaisesRegex(ValueError, "Split does not exist"):
            load_frozen_split(self.root, "test")
        with tempfile.TemporaryDirectory() as outside:
            with self.assertRaisesRegex(ValueError, "inside the project directory"):
                load_frozen_split(outside, "development")


class RealFrozenSplitTests(unittest.TestCase):
    """The committed development splits load directly, without copies."""

    def test_development_splits_of_the_three_sources(self):
        expected = {
            "goodreads": ("GOODREADS", 5),
            "librarything": ("LIBRARYTHING", 0),
            "suggestmeabook": ("REDDIT_SUGGESTMEABOOK", 5),
        }
        for source, (dataset, linked_count) in expected.items():
            with self.subTest(source=source), development_root(source) as root:
                rows = [
                    json.loads(line)
                    for line in (root / "development.jsonl").read_text(encoding="utf-8").splitlines()
                ]
                split = load_frozen_split(root, "development")
                self.assertEqual(split["dataset_root"], f"datasets/{source}")
                self.assertEqual(split, load_frozen_split(root, "development"))
                self.assertEqual(split["dataset"], dataset)
                self.assertEqual(
                    [f"{r['source']['dataset']}:{r['source']['record_id']}" for r in split["requests"]],
                    [item["request_id"] for item in rows],
                )
                self.assertEqual(
                    [(r["request"]["title"], r["request"]["text"]) for r in split["requests"]],
                    [(item["title"], item["text"]) for item in rows],
                )
                linked = [r for r in split["requests"] if r["profile_availability"] == "PROFILE_LINKED"]
                self.assertEqual(len(linked), linked_count)
                for request in linked:
                    self.assertTrue(historical_books_for_request(request, split["history_records"]))
                self.assertEqual(len(split["profiles"]), linked_count)

    def test_reddit_split_requires_its_parquet(self):
        with reddit_development_root(with_parquet=False) as root:
            with self.assertRaisesRegex(ValueError, "post_path does not exist: posts/0000.parquet"):
                load_frozen_split(root, "development")


if __name__ == "__main__":
    unittest.main()
