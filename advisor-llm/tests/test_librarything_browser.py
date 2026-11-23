import importlib.util
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "acquire_librarything_browser", ROOT / "scripts/datasets/acquire_librarything_browser.py"
)
browser = importlib.util.module_from_spec(spec)
spec.loader.exec_module(browser)

GROUP = "https://www.librarything.com/ngroups/23175/Book-Recommendations-Requests"
TOPIC = "https://www.librarything.com/topic/"
BLOCK_PAGE = (
    '<html><head><meta name="robots" content="noindex"><title>LibraryThing | High traffic</title></head>'
    '<body><div class="lt_block_card"></div><script src="/cdn-cgi/challenge-platform/x.js"></script></body></html>'
)


def topic_page(topic_id, group="Book Recommendations Requests", text="I want novels set in cold places."):
    return f"""<html><head><title>Topic {topic_id} | {group} | LibraryThing</title></head>
<body><section id="msgs"><div class="fp"><h3 class="mh firstmsg"><a href="/topic/{topic_id}#1">1</a>
<span><a href="/profile/reader{topic_id}">reader{topic_id}</a></span><div class="mi">Nov 6, 2025</div></h3>
<div class="mT">{text}</div></div></section></body></html>"""


def listing_page(topic_ids, next_page=None):
    rows = "".join(f'<tr><td><a href="/topic/{tid}">t{tid}</a> <a href="/topic/{tid}#999">last</a></td></tr>' for tid in topic_ids)
    pagination = f'<a href="{GROUP}?page={next_page}">next »</a>' if next_page else ""
    return f"<html><body><table>{rows}</table>{pagination}</body></html>"


class FakeLoader:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def __call__(self, url, wait_for=None):
        self.calls.append(url)
        status, html = self.pages[url]
        return {"status": status, "body": html.encode("utf-8"), "dom": html}


class LibraryThingBrowserTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name) / "datasets/librarything"
        (self.base / "posts").mkdir(parents=True)
        (self.base / "posts/100-already-here.html").write_text(topic_page("100"))

    def tearDown(self):
        self.tmp.cleanup()

    def site(self, **overrides):
        pages = {
            GROUP: (200, listing_page(["100", "101", "102"], next_page=2)),
            f"{GROUP}?page=2": (200, listing_page(["102", "103", "104"])),
            f"{TOPIC}101": (200, topic_page("101")),
            f"{TOPIC}102": (403, BLOCK_PAGE),
            f"{TOPIC}103": (200, topic_page("103", group="Other Group")),
            f"{TOPIC}104": (200, topic_page("104")),
        }
        pages.update(overrides)
        return pages

    def test_blocking_reason_recognizes_the_librarything_challenge(self):
        self.assertEqual(browser.blocking_reason(403, BLOCK_PAGE), "BLOCKED")
        self.assertEqual(browser.blocking_reason(200, '<div class="cf-turnstile"></div>'), "CAPTCHA")
        self.assertEqual(browser.blocking_reason(500, "<html></html>"), "HTTP_500")
        self.assertIsNone(browser.blocking_reason(200, topic_page("101")))

    def test_listing_helpers_dedupe_topic_links_and_follow_next(self):
        html = listing_page(["101", "102"], next_page=2)
        self.assertEqual(browser.listing_topic_ids(html), ["101", "102"])
        self.assertEqual(browser.next_listing_url(html, GROUP), f"{GROUP}?page=2")
        self.assertIsNone(browser.next_listing_url(listing_page(["101"]), GROUP))

    def test_acquire_saves_valid_group_topics_skips_blocked_and_resumes(self):
        loader = FakeLoader(self.site())
        report = browser.acquire(self.base, loader, GROUP, limit=50)
        self.assertEqual(report["listing_pages"], 2)
        self.assertEqual(report["attempted"], ["101", "102", "103", "104"])
        self.assertEqual(report["saved"], ["101", "104"])
        self.assertEqual(report["failed"], {f"{TOPIC}102": "BLOCKED"})
        self.assertEqual(report["other_group"], ["103"])
        self.assertEqual(report["stop"], "NO_MORE_TOPICS")
        self.assertNotIn(f"{TOPIC}100", loader.calls)
        self.assertEqual((self.base / "posts/101-topic-101.html").read_bytes(), topic_page("101").encode("utf-8"))
        self.assertFalse(any("102" in path.name for path in (self.base / "posts").iterdir()))

        resumed = FakeLoader(self.site(**{f"{TOPIC}102": (200, topic_page("102"))}))
        report = browser.acquire(self.base, resumed, GROUP, limit=50)
        self.assertEqual(report["saved"], ["102"])
        self.assertEqual([url for url in resumed.calls if "/topic/" in url], [f"{TOPIC}102", f"{TOPIC}103"])

    def test_acquire_stops_at_limit(self):
        report = browser.acquire(self.base, FakeLoader(self.site()), GROUP, limit=1)
        self.assertEqual((report["saved"], report["stop"]), (["101"], "LIMIT"))

    def test_acquire_stops_on_blocked_listing_captcha_or_persistent_failures(self):
        report = browser.acquire(self.base, FakeLoader(self.site(**{GROUP: (403, BLOCK_PAGE)})), GROUP, limit=50)
        self.assertEqual(report["stop"], f"LISTING_BLOCKED: {GROUP}")
        self.assertEqual(report["attempted"], [])

        captcha = '<html><div class="cf-turnstile"></div></html>'
        report = browser.acquire(self.base, FakeLoader(self.site(**{f"{TOPIC}101": (200, captcha)})), GROUP, limit=50)
        self.assertEqual(report["stop"], f"CAPTCHA: {TOPIC}101")
        self.assertEqual(report["saved"], [])

        blocked = {f"{TOPIC}{tid}": (403, BLOCK_PAGE) for tid in ("101", "102", "103")}
        report = browser.acquire(self.base, FakeLoader(self.site(**blocked)), GROUP, limit=50)
        self.assertTrue(report["stop"].startswith("PERSISTENT_FAILURE"))
        self.assertEqual(report["attempted"], ["101", "102", "103"])

    def test_delay_below_five_seconds_is_refused(self):
        with self.assertRaises(SystemExit):
            browser.main(["--delay", "1"])


if __name__ == "__main__":
    unittest.main()
