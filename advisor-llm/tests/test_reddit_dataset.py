import importlib.util
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset.adapters import reddit

spec = importlib.util.spec_from_file_location("reddit_dataset", ROOT / "scripts/datasets/reddit_dataset.py")
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)


def row(post_id, created, author="reader_one", title="Looking for cozy fantasy", selftext="Something warm, please.", **overrides):
    values = {
        "id": post_id, "author": author, "created_utc": str(created), "title": title, "selftext": selftext,
        "permalink": f"/r/suggestmeabook/comments/{post_id}/x/", "removed_by_category": None, "over_18": "False",
        "is_self": "True", "distinguished": None, "stickied": "False",
    }
    values.update(overrides)
    return values


class RedditAdapterTests(unittest.TestCase):
    def test_exclusions_follow_platform_fields_before_text(self):
        self.assertEqual(reddit.exclusion_reason(row("a", 1, removed_by_category="moderator")), "REMOVED_BY_CATEGORY")
        self.assertEqual(reddit.exclusion_reason(row("a", 1, author="[deleted]")), "AUTHOR_DELETED_OR_BOT")
        self.assertEqual(reddit.exclusion_reason(row("a", 1, selftext="[removed]")), "EMPTY_OR_REMOVED_BODY")
        self.assertEqual(reddit.exclusion_reason(row("a", 1, selftext="A gift for my son who is 10")), "THIRD_PARTY")
        self.assertIsNone(reddit.exclusion_reason(row("a", 1)))

    def test_mentions_require_explicit_title_and_author(self):
        mentions = reddit.book_mentions(
            "I loved *The Hobbit* by J.R.R. Tolkien and The Name of the Wind by Patrick Rothfuss, "
            "but not anything by Stephen King.\nThe Giver of Stars by Jojo Moyes\nA Man Called Ove by Fredrik Backman"
        )
        self.assertEqual([(m["title"], m["author"]) for m in mentions], [
            ("The Hobbit", "J.R.R. Tolkien"), ("The Name of the Wind", "Patrick Rothfuss"),
            ("The Giver of Stars", "Jojo Moyes"), ("A Man Called Ove", "Fredrik Backman"),
        ])


class RedditDatasetTests(unittest.TestCase):
    def rows(self):
        return [
            row("p1", 100, selftext="Last year I read Dune by Frank Herbert."),
            row("p2", 200, title="Space opera please", selftext="Loved it, want more."),
            row("p3", 300, title="Space opera please", selftext="Loved  it, want more."),
            row("p4", 400, selftext="Then I read Hyperion by Dan Simmons."),
            row("p5", 150, author="someone_else", title="Horror?", selftext="Scary books please."),
            row("p6", 160, author="[deleted]", selftext="Read Neuromancer by William Gibson."),
        ]

    def test_candidates_dedupe_text_and_use_only_earlier_mentions(self):
        pool, excluded = rd.candidates(self.rows())
        by_id = {c["row"]["id"]: c for c in pool}
        self.assertEqual(sorted(by_id), ["p1", "p2", "p4", "p5"])
        self.assertEqual(excluded, {"DUPLICATE_TEXT": 1, "AUTHOR_DELETED_OR_BOT": 1})
        self.assertEqual(by_id["p1"]["books"], [])
        self.assertEqual([b["title"] for b in by_id["p2"]["books"]], ["Dune"])
        self.assertEqual(by_id["p2"]["source_post_ids"], ["p1"])
        self.assertEqual([b["title"] for b in by_id["p4"]["books"]], ["Dune"])
        self.assertEqual(rd.availability(by_id["p5"]), "QUERY_ONLY")
        self.assertEqual((by_id["p2"]["row"]["title"], by_id["p2"]["row"]["id"]), ("Space opera please", "p2"))

    def test_review_sample_is_reproducible_stratified_and_prefix_stable(self):
        pool = [{"row": {"id": f"q{n:03}"}, "books": []} for n in range(50)]
        pool += [{"row": {"id": f"l{n:03}"}, "books": [{"title": "Dune"}]} for n in range(50)]
        small = rd.review_sample(pool, 10, seed=42)
        self.assertEqual(small, rd.review_sample(list(reversed(pool)), 10, seed=42))
        self.assertEqual([rd.availability(c) for c in small], ["PROFILE_LINKED"] * 5 + ["QUERY_ONLY"] * 5)
        large = rd.review_sample(pool, 20, seed=42)
        self.assertEqual(large[:5], small[:5])
        self.assertEqual(large[10:15], small[5:])
        self.assertNotEqual(small, rd.review_sample(pool, 10, seed=7))


def selection_rows():
    rows = []
    for n in range(12):
        rows.append(row(f"e{n}", 10 + n, author=f"a{n}", title=f"Early request {n}", selftext=f"I loved Dune Saga {n} by Frank Herbert &amp; more."))
        rows.append(row(f"l{n}", 1000 + n, author=f"a{n}", title=f"Later request {n}", selftext=f"Now something like it, take {n}."))
    rows.append(row("f0", 5000, author="a0", title="Future post", selftext="Then I read Hyperion by Dan Simmons."))
    return rows


class RedditSelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name) / "datasets/suggestmeabook"
        self.rows = selection_rows()
        self.development = [f"l{n}" for n in range(5)] + [f"e{n}" for n in range(5)]
        self.pool = [f"l{n}" for n in range(5, 12)] + [f"e{n}" for n in range(5, 12)]

    def tearDown(self):
        self.tmp.cleanup()

    def test_select_freezes_balanced_splits_with_prior_only_profiles(self):
        records, reserve = rd.select(self.base, self.rows, self.development, self.pool, test_size=6, seed=42)
        development = [json.loads(line) for line in (self.base / "development.jsonl").read_text().splitlines()]
        test = [json.loads(line) for line in (self.base / "test.jsonl").read_text().splitlines()]
        self.assertEqual(development, records["development"])
        self.assertEqual([r["profile_availability"] for r in development].count("PROFILE_LINKED"), 5)
        self.assertEqual([r["profile_availability"] for r in test], ["PROFILE_LINKED"] * 3 + ["QUERY_ONLY"] * 3)
        test_ids = {r["request_id"].split(":")[1] for r in test}
        self.assertEqual(sorted(test_ids | set(reserve["PROFILE_LINKED"]) | set(reserve["QUERY_ONLY"])), sorted(self.pool))
        self.assertEqual(len(reserve["PROFILE_LINKED"]), 4)
        self.assertEqual(development[0], {
            "request_id": "REDDIT_SUGGESTMEABOOK:l0",
            "title": "Later request 0",
            "text": "Now something like it, take 0.",
            "post_path": "posts/0000.parquet",
            "profile_path": "profiles/l0.json",
            "profile_availability": "PROFILE_LINKED",
        })
        self.assertEqual(development[5]["profile_path"], None)
        self.assertEqual(development[5]["text"], "I loved Dune Saga 0 by Frank Herbert & more.")
        profile = json.loads((self.base / "profiles/l0.json").read_text())
        self.assertEqual(profile["books"], [{"book_id": "REDDIT:l0:1", "title": "Dune Saga 0", "author": "Frank Herbert"}])
        self.assertEqual(profile["source_post_ids"], ["e0"])
        self.assertEqual(sorted(p.stem for p in (self.base / "profiles").iterdir()),
                         sorted([f"l{n}" for n in range(5)] + [r["request_id"].split(":")[1] for r in test[:3]]))
        with self.assertRaises(ValueError):
            rd.select(self.base, self.rows, self.development, self.pool, test_size=6, seed=42)

        other = Path(self.tmp.name) / "again"
        _, reserve_again = rd.select(other, self.rows, self.development, self.pool, test_size=6, seed=42)
        self.assertEqual((other / "test.jsonl").read_text(), (self.base / "test.jsonl").read_text())
        self.assertEqual(reserve_again, reserve)

    def test_select_validates_before_writing(self):
        cases = [
            (["missing", *self.development[1:]], self.pool, 6),
            (self.development, [*self.pool, "l0"], 6),
            (self.development, [*self.pool, "l5"], 6),
            (self.development[:9], self.pool, 6),
            ([f"l{n}" for n in range(6)] + [f"e{n}" for n in range(4)], self.pool[1:], 6),
            (self.development, self.pool, 16),
            (self.development, self.pool, 5),
        ]
        for development, pool, size in cases:
            with self.assertRaises(ValueError):
                rd.select(self.base, self.rows, development, pool, test_size=size, seed=42)
        self.assertFalse(self.base.exists())


class RedditDownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name) / "datasets/suggestmeabook"
        self.data = b"PAR1 fake parquet bytes PAR1"
        self.urls = []

    def tearDown(self):
        self.tmp.cleanup()

    def opener(self, payload):
        def open_url(url):
            self.urls.append(url)
            return io.BytesIO(payload)
        return open_url

    def download(self, payload, **kwargs):
        return rd.download_parquet(
            self.base, opener=self.opener(payload), expected_bytes=len(self.data),
            expected_sha256=sha256(self.data).hexdigest(), **kwargs,
        )

    def test_download_writes_the_verified_parquet_at_the_canonical_path(self):
        target = self.download(self.data)
        self.assertEqual(target, self.base / "posts/0000.parquet")
        self.assertEqual(target.read_bytes(), self.data)
        self.assertEqual(sorted(p.name for p in target.parent.iterdir()), ["0000.parquet"])
        self.assertEqual(self.urls, [rd.PARQUET_URL])

    def test_download_never_overwrites_without_force(self):
        self.download(self.data)
        with self.assertRaises(ValueError):
            self.download(self.data)
        self.assertEqual(len(self.urls), 1)
        self.download(self.data, force=True)
        self.assertEqual(len(self.urls), 2)

    def test_mismatched_download_leaves_no_file_and_keeps_the_existing_one(self):
        with self.assertRaises(ValueError):
            self.download(b"truncated")
        self.assertFalse((self.base / "posts").exists() and any((self.base / "posts").iterdir()))
        self.download(self.data)
        with self.assertRaises(ValueError):
            self.download(b"PAR1 other bytes of same size PAR1"[: len(self.data)], force=True)
        self.assertEqual((self.base / "posts/0000.parquet").read_bytes(), self.data)
        self.assertEqual(sorted(p.name for p in (self.base / "posts").iterdir()), ["0000.parquet"])

    def test_source_is_pinned_and_commands_point_to_download_when_missing(self):
        self.assertIn("HuggingFaceGECLM/REDDIT_submissions/resolve/6b49af8dd414d1f8bcb3e2c8939dcade0aacf279/", rd.PARQUET_URL)
        self.assertTrue(rd.PARQUET_URL.endswith("/default/suggestmeabook/0000.parquet"))
        self.assertEqual(len(rd.PARQUET_SHA256), 64)
        original = rd.SUGGESTMEABOOK
        rd.SUGGESTMEABOOK = self.base
        try:
            self.assertEqual(rd.main(["status"]), 1)
        finally:
            rd.SUGGESTMEABOOK = original


if __name__ == "__main__":
    unittest.main()
