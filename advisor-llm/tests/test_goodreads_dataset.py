import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset.adapters import goodreads

spec = importlib.util.spec_from_file_location("goodreads_dataset", ROOT / "scripts/datasets/goodreads_dataset.py")
gd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gd)

FOLDER = "https://www.goodreads.com/topic/group_folder/1"
TOPIC = "https://www.goodreads.com/topic/show/"
TIME = "2026-11-13T00:00:00+00:00"


def topic_html(tid, slug, user_id, text, title="Recs", next_page=None, message=1, folder=True):
    pagination = f'<a class="next_page" rel="next" href="/topic/show/{tid}-{slug}?page={next_page}">next »</a>' if next_page else ""
    crumb = f'<a href="/topic/group_folder/1">Folder </a> &gt; {title}' if folder else title
    return f"""<html><head><title>Group - Folder : {title} Showing 1-2 of 3</title>
<link rel="canonical" href="https://www.goodreads.com/topic/show/{tid}-{slug}"></head><body>
<div class="bigText">{crumb} <br/></div>
<div class="comment u-anchorTarget" id="comment_9{tid}"><div class="u-anchorTarget" id="comment_number_{message}"></div>
<div class="brownBox"><div class="left commentHeaderLeft"><strong>message {message}:</strong> by
<span class="commentAuthor"><a href="https://www.goodreads.com/user/show/{user_id}-reader">Reader</a></span></div>
<div class="right" title="Feb 04, 2026 11:57AM"><a href="#c">Feb 04, 2026 11:57AM</a></div></div>
<div class="mediumText reviewText"><a class="commenterIcon" href="/user/show/{user_id}"><img alt="x"/></a>
  {text}<br/><br/></div></div>
<div class="comment" id="comment_8{tid}"><div id="comment_number_2"></div>
<div class="mediumText">Try Dune by Frank Herbert.</div></div>
{pagination}</body></html>"""


def later_page_html():
    return """<html><body><div class="comment" id="comment_777"><div id="comment_number_3"></div>
<div class="mediumText">Try Hyperion.</div></div><a class="previous_page" href="?page=1">« previous</a></body></html>"""


def folder_html(topic_paths, next_page=None):
    rows = "".join(f'<tr><td><a href="{path}">t</a></td><td>u</td></tr>' for path in topic_paths)
    pagination = f'<a class="next_page" href="/topic/group_folder/1?page={next_page}">next »</a>' if next_page else ""
    return f"<html><body><table>{rows}</table>{pagination}</body></html>"


def profile_html(user_id, rated=True):
    verb = "rated a book it was amazing" if rated else "is currently reading"
    return f"""<html><head><link rel="canonical" href="https://www.goodreads.com/user/show/{user_id}-reader"></head><body>
<div class="Updates"><div class="userReview"><a href="/user/show/{user_id}-reader">Reader</a> {verb}</div>
<a class="bookTitle" href="/book/show/1-dune">Dune</a> by <a class="authorName">Frank Herbert</a> Want to Read
<a class="updatedTimestamp">Nov 01, 2026</a></div></body></html>"""


class FakeFetch:
    def __init__(self, pages, failing=()):
        self.pages = pages
        self.failing = set(failing)
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        if url in self.failing:
            raise OSError(f"unreachable: {url}")
        return self.pages[url]


class GoodreadsParserTests(unittest.TestCase):
    def test_reads_only_the_opening_post(self):
        post = goodreads.topic_from_html(topic_html("102", "manual-topic", 3, "Any romance recs? No spice please."))
        self.assertEqual(post["url"], f"{TOPIC}102-manual-topic")
        self.assertEqual(post["title"], "Recs")
        self.assertEqual(post["author"]["user_id"], 3)
        self.assertEqual(post["author"]["date"], "Feb 04, 2026 11:57AM")
        self.assertEqual(post["author"]["text"], "Any romance recs? No spice please.")
        with self.assertRaises(ValueError):
            goodreads.topic_from_html(topic_html("102", "manual-topic", 3, "x", message=2))

    def test_title_unescapes_emoji_and_works_without_folder_link(self):
        emoji = goodreads.topic_from_html(topic_html("102", "t", 3, "x", title="Recs pls! &amp;#x1f64f;"))
        self.assertEqual(emoji["title"], "Recs pls! 🙏")
        bare = goodreads.topic_from_html(topic_html("102", "t", 3, "x", title="Old topic", folder=False))
        self.assertEqual(bare["title"], "Old topic")
        self.assertIsNone(bare["folder_url"])

    def test_merge_pages_keeps_every_message_in_one_document(self):
        first = topic_html("104", "long-topic", 5, "Horror recs?", next_page=2)
        merged = goodreads.merge_pages(first, [later_page_html()])
        self.assertEqual(merged.count('id="comment_number_'), 3)
        self.assertIsNone(goodreads.next_page_url(merged))
        self.assertEqual(goodreads.topic_from_html(merged), goodreads.topic_from_html(first))
        self.assertEqual(goodreads.merge_pages(first, []), first)


class GoodreadsDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name) / "datasets/goodreads"
        (self.base / "posts").mkdir(parents=True)
        (self.base / "profiles").mkdir(parents=True)
        (self.base / "posts/102-manual-topic.html").write_text(topic_html("102", "manual-topic", 3, "Any romance recs?"))
        (self.base / "profiles/3.json").write_text(json.dumps({"recent_updates": [
            {"text": "Reader rated a book it was amazing Dune by Frank Herbert Want to Read", "book_title": "Dune"}]}))

    def tearDown(self):
        self.tmp.cleanup()

    def site(self):
        return {
            FOLDER: folder_html(["/topic/show/102-manual-topic", "/topic/show/103-new-topic"], next_page=2),
            f"{FOLDER}?page=2": folder_html(["/topic/show/103-new-topic", "/topic/show/104-long-topic"]),
            f"{TOPIC}103-new-topic": topic_html("103", "new-topic", 4, "Gift ideas for my son who is 10?"),
            f"{TOPIC}104-long-topic": topic_html("104", "long-topic", 5, "Horror recs?", next_page=2),
            f"{TOPIC}104-long-topic?page=2": later_page_html(),
            "https://www.goodreads.com/user/show/4-reader": profile_html(4, rated=False),
            "https://www.goodreads.com/user/show/5-reader": profile_html(5),
        }

    def test_inventory_rejects_duplicates_and_unexpected_files(self):
        (self.base / "posts/.DS_Store").write_text("")
        self.assertEqual(sorted(gd.post_inventory(self.base)), ["102"])
        (self.base / "posts/102-renamed.html").write_text("x")
        with self.assertRaises(ValueError):
            gd.post_inventory(self.base)
        (self.base / "posts/102-renamed.html").unlink()
        (self.base / "posts/notes.json").write_text("{}")
        with self.assertRaises(ValueError):
            gd.post_inventory(self.base)

    def test_acquire_dedupes_merges_pages_and_resumes(self):
        fetch = FakeFetch(self.site(), failing={f"{TOPIC}103-new-topic", f"{TOPIC}104-long-topic?page=2"})
        first = gd.acquire(self.base, fetch, TIME, folders=(FOLDER,))
        self.assertEqual(first["topics_requested"], 3)
        self.assertEqual(first["posts_downloaded"], [])
        self.assertEqual(sorted(first["failures"]), [f"{TOPIC}103-new-topic", f"{TOPIC}104-long-topic"])
        self.assertNotIn(f"{TOPIC}102-manual-topic", fetch.calls)
        self.assertEqual(sorted(gd.post_inventory(self.base)), ["102"])

        resumed = FakeFetch(self.site())
        second = gd.acquire(self.base, resumed, TIME, folders=(FOLDER,))
        self.assertEqual(sorted(second["posts_downloaded"]), ["103", "104"])
        self.assertEqual(second["failures"], {})
        self.assertEqual(sorted(second["profiles_downloaded"]), ["4", "5"])
        self.assertNotIn("https://www.goodreads.com/user/show/3-reader", resumed.calls)
        files = gd.post_inventory(self.base)
        self.assertEqual(sorted(path.name for path in files.values()),
                         ["102-manual-topic.html", "103-new-topic.html", "104-long-topic.html"])
        self.assertEqual(files["104"].read_text().count('id="comment_number_'), 3)
        self.assertEqual(json.loads((self.base / "profiles/5.json").read_text())["fetched_at"], TIME)

        third = FakeFetch(self.site())
        gd.acquire(self.base, third, TIME, folders=(FOLDER,))
        self.assertEqual(third.calls, [FOLDER, f"{FOLDER}?page=2"])

    def test_acquire_explicit_topics_dedupes_by_id_without_crawling_folders(self):
        fetch = FakeFetch(self.site())
        result = gd.acquire(self.base, fetch, TIME, folders=(FOLDER,), topic_urls=[
            f"{TOPIC}102-manual-topic",
            f"{TOPIC}104-long-topic",
            f"{TOPIC}104-renamed-slug",
        ])
        self.assertEqual(result["topics_requested"], 2)
        self.assertEqual(result["posts_downloaded"], ["104"])
        self.assertEqual(result["profiles_downloaded"], ["5"])
        self.assertEqual(fetch.calls, [f"{TOPIC}104-long-topic", f"{TOPIC}104-long-topic?page=2",
                                       "https://www.goodreads.com/user/show/5-reader"])
        self.assertEqual(sorted(gd.post_inventory(self.base)), ["102", "104"])
        with self.assertRaises(ValueError):
            gd.acquire(self.base, fetch, TIME, topic_urls=["https://www.goodreads.com/user/show/5-reader"])

    def test_status_counts_posts_profiles_and_potential_requests(self):
        gd.acquire(self.base, FakeFetch(self.site()), TIME, folders=(FOLDER,))
        (self.base / "profiles/5.json").unlink()
        summary = gd.status(self.base)
        self.assertEqual(summary["posts"], 3)
        self.assertEqual(summary["profiles"], 2)
        self.assertEqual(summary["authors_without_profile"], 1)
        self.assertEqual(summary["excluded_by_screen"], {"THIRD_PARTY": 1})
        self.assertEqual(summary["potentially_adequate"], 2)
        self.assertEqual(summary["potentially_adequate_with_history"], 1)
        self.assertEqual(summary["selections"], {"development": 0, "test": 0})
        self.assertIn("development: 0/10 | test: 0/30", "\n".join(gd.status_lines(summary)))

    def add_posts(self, count):
        for n in range(count):
            tid = str(200 + n)
            (self.base / f"posts/{tid}-topic-{n}.html").write_text(topic_html(tid, f"topic-{n}", 50 + n, f"Fantasy recs number {n}?"))
        return [str(200 + n) for n in range(count)]

    def test_select_writes_pointer_records_without_copying_posts_or_profiles(self):
        ids = self.add_posts(11)
        (self.base / "profiles/50.json").write_text(json.dumps({"recent_updates": [{"text": "is currently reading", "book_title": "Dune"}]}))
        records = gd.select(self.base, ["102", *ids[:9]], [ids[9], ids[10]])
        development = [json.loads(line) for line in (self.base / "development.jsonl").read_text().splitlines()]
        test = [json.loads(line) for line in (self.base / "test.jsonl").read_text().splitlines()]
        self.assertEqual(development, records["development"])
        self.assertEqual(len(development), 10)
        self.assertEqual([row["request_id"] for row in test], ["GOODREADS:209", "GOODREADS:210"])
        self.assertEqual(development[0], {
            "request_id": "GOODREADS:102",
            "title": "Recs",
            "text": "Any romance recs?",
            "post_path": "posts/102-manual-topic.html",
            "profile_path": "profiles/3.json",
            "profile_availability": "PROFILE_LINKED",
        })
        self.assertEqual((development[1]["profile_path"], development[1]["profile_availability"]), (None, "QUERY_ONLY"))
        self.assertEqual((development[2]["profile_path"], development[2]["profile_availability"]), (None, "QUERY_ONLY"))
        self.assertEqual(sorted(path.name for path in self.base.iterdir()), ["development.jsonl", "posts", "profiles", "test.jsonl"])
        self.assertEqual(gd.status(self.base)["selections"], {"development": 10, "test": 2})

    def test_select_validates_ids_sizes_overlap_and_freezes_existing_files(self):
        ids = self.add_posts(42)
        cases = [
            (["999", *ids[:9]], [ids[10]]),
            (ids[:10], [ids[9]]),
            ([*ids[:9], ids[0]], [ids[10]]),
            (ids[:9], [ids[10]]),
            (ids[:10], ids[10:41]),
        ]
        for development, test in cases:
            with self.assertRaises(ValueError):
                gd.select(self.base, development, test)
        self.assertFalse((self.base / "development.jsonl").exists())
        gd.select(self.base, ids[:10], ids[10:40])
        with self.assertRaises(ValueError):
            gd.select(self.base, ids[:10], [ids[40]])
        self.assertEqual(len((self.base / "test.jsonl").read_text().splitlines()), 30)

    def test_fetcher_refuses_paths_outside_the_allowed_list(self):
        with self.assertRaises(ValueError):
            gd.http_fetcher(delay=0)("https://www.goodreads.com/review/list/1")


if __name__ == "__main__":
    unittest.main()
