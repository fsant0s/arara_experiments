import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset.adapters import librarything

spec = importlib.util.spec_from_file_location("librarything_dataset", ROOT / "scripts/datasets/librarything_dataset.py")
ltd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ltd)


def topic_page(topic_id="375165", title="Cold books", author="reader", text="I want novels set in cold places."):
    return f"""<html><head><title>{title} | Book Recommendations Requests | LibraryThing</title></head>
<body><section id="msgs">
<div class="fp"><h3 class="mh firstmsg"><a href="/topic/{topic_id}#1" class="b">1</a>
<span><a href="/profile/{author}">{author}</a></span><div class="mi">Nov 6, 2025, 8:54 am</div></h3>
<div class="mT">{text}<br/><br/>I loved <a href="/work/1/t/The-Terror">The Terror</a>.<div class="ed">Reply | More</div><div class="f"></div></div></div>
<div class="fp"><h3 class="mh"><a href="/topic/{topic_id}#2" class="b">2</a>
<span><a href="/profile/other">other</a></span><div class="mi">Nov 6, 2025, 9:58 am</div></h3>
<div class="mT">Try Dune by Frank Herbert.</div></div>
</section></body></html>"""


class LibraryThingParserTests(unittest.TestCase):
    def test_first_post_keeps_only_the_opening_message_as_one_line(self):
        post = librarything.first_post(topic_page())
        self.assertEqual(post["topic_id"], "375165")
        self.assertEqual(post["url"], "https://www.librarything.com/topic/375165")
        self.assertEqual(post["title"], "Cold books")
        self.assertEqual(post["group"], "Book Recommendations Requests")
        self.assertEqual(post["author"], "reader")
        self.assertEqual(post["text"], "I want novels set in cold places. I loved The Terror.")
        with self.assertRaises(ValueError):
            librarything.first_post("<html><title>Some page</title></html>")

    def test_file_stem_uses_topic_id_and_normalized_title(self):
        post = librarything.first_post(topic_page(title="Crime fiction where hero/protagonist is in therapy – café?"))
        self.assertEqual(librarything.topic_file_stem(post), "375165-crime-fiction-where-hero-protagonist-is-in-therapy-cafe")
        self.assertEqual(librarything.title_slug("✨✨"), "topic")
        self.assertLessEqual(len(librarything.title_slug("word " * 100)), 80)


class LibraryThingDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name) / "datasets/librarything"
        self.downloads = Path(self.tmp.name) / "Downloads"
        self.downloads.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, name, html):
        path = self.downloads / name
        path.write_text(html, encoding="utf-8")
        return path

    def test_import_copies_pages_byte_for_byte_and_dedupes_by_topic_id(self):
        first = self.save("Cold books | Book Recommendations Requests | LibraryThing.html", topic_page())
        again = self.save("Cold books (1).html", topic_page(text="Edited later."))
        other = self.save("caves.html", topic_page("377501", "Bad times in caves", "spelunker", "Cave horror please."))
        junk = self.save("notes.html", "<html><title>Not a topic</title></html>")
        result = ltd.import_pages(self.base, [first, again, other, junk])
        self.assertEqual(result["imported"], ["375165", "377501"])
        self.assertEqual(result["present"], ["375165"])
        self.assertEqual(list(result["rejected"]), [str(junk)])
        stored = ltd.post_inventory(self.base)
        self.assertEqual(stored["375165"].name, "375165-cold-books.html")
        self.assertEqual(stored["375165"].read_bytes(), first.read_bytes())
        self.assertEqual(ltd.import_pages(self.base, [first])["present"], ["375165"])

    def test_inventory_rejects_duplicates_and_status_counts_requests(self):
        ltd.import_pages(self.base, [
            self.save("a.html", topic_page()),
            self.save("b.html", topic_page("375166", "Gift", "aunt", "A gift for my son who is 10?")),
        ])
        summary = ltd.status(self.base)
        self.assertEqual(summary["posts"], 2)
        self.assertEqual(summary["potentially_adequate"], 1)
        self.assertEqual(summary["excluded_by_screen"], {"THIRD_PARTY": 1})
        self.assertEqual(summary["selections"], {"development": 0, "test": 0})
        (self.base / "posts/375165-renamed.html").write_text("x")
        with self.assertRaises(ValueError):
            ltd.post_inventory(self.base)


class LibraryThingSelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name) / "datasets/librarything"
        downloads = Path(self.tmp.name) / "Downloads"
        downloads.mkdir()
        self.ids = [str(500 + n) for n in range(42)]
        pages = []
        for tid in self.ids:
            page = downloads / f"{tid}.html"
            page.write_text(topic_page(tid, f"Topic {tid}", f"reader{tid}", "Fantasy recs?"), encoding="utf-8")
            pages.append(page)
        ltd.import_pages(self.base, pages)

    def tearDown(self):
        self.tmp.cleanup()

    def test_select_writes_query_only_pointer_records(self):
        records = ltd.select(self.base, self.ids[:10], self.ids[10:40])
        development = [json.loads(line) for line in (self.base / "development.jsonl").read_text().splitlines()]
        self.assertEqual(development, records["development"])
        self.assertEqual(development[0], {
            "request_id": "LIBRARYTHING:500",
            "title": "Topic 500",
            "text": "Fantasy recs? I loved The Terror.",
            "post_path": "posts/500-topic-500.html",
            "profile_path": None,
            "profile_availability": "QUERY_ONLY",
        })
        self.assertEqual(len((self.base / "test.jsonl").read_text().splitlines()), 30)
        self.assertEqual(ltd.status(self.base)["selections"], {"development": 10, "test": 30})
        self.assertEqual(sorted(path.name for path in self.base.iterdir()), ["development.jsonl", "posts", "test.jsonl"])

    def test_select_validates_ids_sizes_overlap_and_freezes_existing_files(self):
        ids = self.ids
        for development, test in [
            (["999", *ids[:9]], [ids[10]]),
            (ids[:10], [ids[9]]),
            ([*ids[:9], ids[0]], [ids[10]]),
            (ids[:9], [ids[10]]),
            (ids[:10], ids[10:41]),
        ]:
            with self.assertRaises(ValueError):
                ltd.select(self.base, development, test)
        self.assertFalse((self.base / "development.jsonl").exists())
        ltd.select(self.base, ids[:10], ids[10:40])
        with self.assertRaises(ValueError):
            ltd.select(self.base, ids[:10], [ids[41]])


if __name__ == "__main__":
    unittest.main()
