#!/usr/bin/env python3
"""Acquire LibraryThing group topics with a real, visible Chrome window.

Walks the group's topic listing in order, opens each topic not yet stored in
datasets/librarything/posts/, and saves the original HTML of pages that
validate as Talk topics of the group, one page at a time with at least
--delay seconds between page loads. The browser uses a fresh temporary
profile: no cookies or credentials are read, exported or stored.

Challenge, CAPTCHA and block pages are never saved and never worked around.
A page counts as blocked as soon as its first response is not the real page;
the script does not wait for a challenge to clear. A blocked listing or any
CAPTCHA stops the run; a blocked topic is recorded and skipped; consecutive
topic failures stop the run. A second run continues with missing topics only.
"""

import argparse
from pathlib import Path
import re
import sys
import time
from urllib.parse import urljoin

from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset.adapters.librarything import BASE_URL, GROUP_URL, first_post
from librarything_dataset import LIBRARYTHING, post_inventory, store_post


GROUP_NAME = "Book Recommendations Requests"
MIN_DELAY_SECONDS = 5
# Three consecutive topic failures, each at least MIN_DELAY_SECONDS apart, are
# treated as a persistent block or technical failure, not an isolated page.
MAX_CONSECUTIVE_FAILURES = 3
FIRST_MESSAGE = "section#msgs h3.firstmsg"

_TOPIC_LINK = re.compile(r"^(?:https?://(?:www\.)?librarything\.com)?/topic/(\d+)")
_CAPTCHA = re.compile(r"captcha|turnstile|hcaptcha|g-recaptcha", re.IGNORECASE)
_BLOCK = re.compile(
    r"high traffic|just a moment|attention required|lt_block_card|challenge-platform|cf-chl",
    re.IGNORECASE,
)
_NEXT_LABELS = {"next", "next »", "next page", "older", "older »", "older topics"}


def blocking_reason(status, html):
    if _CAPTCHA.search(html):
        return "CAPTCHA"
    if _BLOCK.search(html):
        return "BLOCKED"
    if status != 200:
        return f"HTTP_{status}"
    return None


def listing_topic_ids(html):
    ids = []
    for link in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        match = _TOPIC_LINK.match(link["href"])
        if match and match.group(1) not in ids:
            ids.append(match.group(1))
    return ids


def next_listing_url(html, current_url):
    soup = BeautifulSoup(html, "html.parser")
    link = soup.find("a", rel="next", href=True)
    if link is None:
        link = next(
            (a for a in soup.find_all("a", href=True) if a.get_text(" ", strip=True).lower() in _NEXT_LABELS),
            None,
        )
    if link is None or link["href"].startswith(("#", "javascript")):
        return None
    return urljoin(current_url, link["href"])


def read_topic(page):
    """(post, original bytes, None) for a valid topic page, else (None, None, reason)."""
    if page["status"] == 200:
        try:
            return first_post(page["body"].decode("utf-8", errors="replace")), page["body"], None
        except ValueError:
            pass
    text = page["body"].decode("utf-8", errors="replace")
    return None, None, blocking_reason(page["status"], text) or "INVALID"


def acquire(base, load, group_url, limit, group_name=GROUP_NAME):
    stored = set(post_inventory(base))
    report = {"listing_pages": 0, "attempted": [], "saved": [], "failed": {}, "other_group": [], "stop": None}
    seen = set()
    failures = 0
    url, visited = group_url, []
    while url is not None and url not in visited:
        visited.append(url)
        page = load(url)
        topics = listing_topic_ids(page["dom"]) if page["status"] == 200 else []
        if not topics:
            reason = blocking_reason(page["status"], page["body"].decode("utf-8", errors="replace")) or "NO_TOPICS"
            report["stop"] = f"LISTING_{reason}: {url}"
            return report
        report["listing_pages"] += 1
        for tid in topics:
            if tid in stored or tid in seen:
                continue
            seen.add(tid)
            topic_url = f"{BASE_URL}/topic/{tid}"
            report["attempted"].append(tid)
            post, data, reason = read_topic(load(topic_url, wait_for=FIRST_MESSAGE))
            if reason is not None:
                report["failed"][topic_url] = reason
                failures += 1
                if reason == "CAPTCHA":
                    report["stop"] = f"CAPTCHA: {topic_url}"
                    return report
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    report["stop"] = f"PERSISTENT_FAILURE: {failures} consecutive topic failures"
                    return report
                continue
            failures = 0
            if group_name and post["group"] != group_name:
                report["other_group"].append(tid)
                continue
            store_post(base, data, post)
            stored.add(tid)
            report["saved"].append(tid)
            if len(report["saved"]) >= limit:
                report["stop"] = "LIMIT"
                return report
        url = next_listing_url(page["dom"], url)
    report["stop"] = "NO_MORE_TOPICS"
    return report


class ChromeLoader:
    """Sequential page loads in a visible Chrome, at least `delay` seconds apart.

    With browser_per_page, every URL is opened directly in its own freshly
    launched browser, which is closed right after the page is read.
    """

    def __init__(self, playwright, delay, timeout_error, browser_per_page=False):
        self.playwright = playwright
        self.delay = delay
        self.timeout_error = timeout_error
        self.browser = None if browser_per_page else self._launch()
        self.last = None

    def _launch(self):
        return self.playwright.chromium.launch(channel="chrome", headless=False)

    def close(self):
        if self.browser is not None:
            self.browser.close()

    def __call__(self, url, wait_for=None):
        if self.last is not None:
            wait = self.last + self.delay - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        print(f"GET {url}", flush=True)
        browser = self.browser or self._launch()
        try:
            page = browser.new_context().new_page()
            response = page.goto(url, wait_until="domcontentloaded", timeout=60_000)
            status = response.status if response else None
            if status == 200:
                try:
                    if wait_for:
                        page.wait_for_selector(wait_for, timeout=20_000)
                    else:
                        page.wait_for_load_state("networkidle", timeout=20_000)
                except self.timeout_error:
                    pass
            result = {"status": status, "body": response.body() if response else b"", "dom": page.content()}
            page.context.close()
            return result
        except self.timeout_error as error:
            return {"status": None, "body": str(error).encode(), "dom": ""}
        finally:
            if self.browser is None:
                browser.close()
            self.last = time.monotonic()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group-url", default=GROUP_URL)
    parser.add_argument("--limit", type=int, default=50, help="new topics to save in this run")
    parser.add_argument("--delay", type=float, default=MIN_DELAY_SECONDS, help="seconds between page loads (minimum 5)")
    parser.add_argument("--browser-per-page", action="store_true", help="open every URL in its own fresh browser")
    args = parser.parse_args(argv)
    if args.delay < MIN_DELAY_SECONDS:
        parser.error(f"--delay must be at least {MIN_DELAY_SECONDS} seconds")
    if args.limit < 1:
        parser.error("--limit must be positive")

    from playwright.sync_api import TimeoutError as PlaywrightTimeout, sync_playwright

    with sync_playwright() as playwright:
        loader = ChromeLoader(playwright, args.delay, PlaywrightTimeout, args.browser_per_page)
        try:
            report = acquire(LIBRARYTHING, loader, args.group_url, args.limit)
        finally:
            loader.close()

    print(f"páginas de listagem lidas: {report['listing_pages']}")
    print(f"tópicos novos tentados: {len(report['attempted'])}")
    print(f"baixados: {len(report['saved'])}  {' '.join(report['saved'])}")
    print(f"de outro grupo (não salvos): {len(report['other_group'])}")
    print(f"falhas/bloqueios: {len(report['failed'])}")
    for url, reason in report["failed"].items():
        print(f"  {reason}: {url}")
    print(f"parada: {report['stop']}")
    return 0 if report["stop"] in ("LIMIT", "NO_MORE_TOPICS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
