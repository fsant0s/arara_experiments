#!/usr/bin/env python3
"""Goodreads dataset: datasets/goodreads/{posts/, profiles/, development.jsonl, test.jsonl}.

acquire  download or resume every topic of the configured group folders, or
         only the topics given with --topic, into posts/<topic_id>-<slug>.html
         (all pages in one file); missing author profiles go to
         profiles/<user_id>.json (existing profiles are never overwritten).
status   count posts, profiles, potentially adequate requests, and selections.
select   write development.jsonl (exactly 10) and test.jsonl (at most 30) from
         explicitly approved topic IDs; existing selections are never overwritten.
"""

import argparse
from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path
import re
import sys
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dataset.adapters.filters import text_exclusion_reason
from dataset.adapters.goodreads import (
    BASE_URL,
    DATASET,
    folder_topic_urls,
    merge_pages,
    next_page_url,
    positive_history_books,
    profile_from_html,
    topic_file_stem,
    topic_from_html,
    topic_id,
)


GOODREADS = ROOT / "datasets/goodreads"
POSTS = "posts"
PROFILES = "profiles"
# Booktok & Bookstagram > Book Recommendations
FOLDERS = ("https://www.goodreads.com/topic/group_folder/497587",)
SELECTIONS = {"development": 10, "test": 30}
MINIMUM_REQUESTS = 40
MAXIMUM_REQUESTS = 50

# Goodreads robots.txt allows these paths and declares a 5 s crawl delay.
ALLOWED_PATHS = ("/topic/group_folder/", "/topic/show/", "/user/show/")
DELAY_SECONDS = 5
USER_AGENT = "Mozilla/5.0 (compatible; research-dataset-collector)"

_POST_FILE = re.compile(r"^(\d+)-[\w-]+\.html$")


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def post_inventory(base):
    """Post files keyed by topic id; a topic stored twice is an error."""
    files = {}
    for path in sorted((base / POSTS).glob("*")):
        if path.name.startswith("."):
            continue
        match = _POST_FILE.match(path.name)
        if match is None:
            raise ValueError(f"Unexpected file in {POSTS}: {path.name}")
        if match.group(1) in files:
            raise ValueError(f"Topic {match.group(1)} stored twice: {files[match.group(1)].name}, {path.name}")
        files[match.group(1)] = path
    return files


def _fetch_topic(url, fetch):
    first = fetch(url)
    post = topic_from_html(first)
    pages = []
    seen = {url}
    html = first
    while (next_url := next_page_url(html)) is not None and next_url not in seen:
        seen.add(next_url)
        html = fetch(next_url)
        pages.append(html)
    return post, merge_pages(first, pages)


def acquire(base, fetch, timestamp, folders=FOLDERS, topic_urls=None):
    """Folders are crawled only when no explicit topic URLs are given."""
    discovered = {}
    failures = {}
    for url in topic_urls or ():
        discovered.setdefault(topic_id(url), url)
    for folder in folders if topic_urls is None else ():
        url, visited = folder, []
        while url is not None and url not in visited:
            visited.append(url)
            try:
                html = fetch(url)
            except (OSError, ValueError) as error:
                failures[url] = str(error)
                break
            for topic_url in folder_topic_urls(html):
                discovered.setdefault(topic_id(topic_url), topic_url)
            url = next_page_url(html)

    stored = post_inventory(base)
    posts_downloaded = []
    for tid, url in discovered.items():
        if tid in stored:
            continue
        try:
            post, html = _fetch_topic(url, fetch)
            if topic_id(post["url"]) != tid:
                raise ValueError(f"{url} resolved to topic {topic_id(post['url'])}")
        except (OSError, ValueError) as error:
            failures[url] = str(error)
            continue
        stored[tid] = base / POSTS / f"{topic_file_stem(post['url'])}.html"
        _write(stored[tid], html)
        posts_downloaded.append(tid)

    authors = {}
    for path in stored.values():
        author = topic_from_html(path.read_text(encoding="utf-8"))["author"]
        authors.setdefault(str(author["user_id"]), author["profile_url"])
    profiles_downloaded = []
    for user_id, url in authors.items():
        target = base / PROFILES / f"{user_id}.json"
        if target.exists():
            continue
        try:
            profile = profile_from_html(fetch(url), user_id)
        except (OSError, ValueError) as error:
            failures[url] = str(error)
            continue
        _write(target, json.dumps({**profile, "fetched_at": timestamp}, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        profiles_downloaded.append(user_id)

    return {
        "topics_requested": len(discovered),
        "posts_downloaded": posts_downloaded,
        "profiles_downloaded": profiles_downloaded,
        "failures": failures,
    }


def _profiles(base):
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in (base / PROFILES).glob("*.json")}


def _selection_path(base, name):
    return base / f"{name}.jsonl"


def status(base):
    posts = [topic_from_html(path.read_text(encoding="utf-8")) for path in post_inventory(base).values()]
    profiles = _profiles(base)
    screened = Counter()
    adequate = []
    for post in posts:
        text = post["author"]["text"].strip()
        reason = "EMPTY_BODY" if not text else text_exclusion_reason(post["title"], text)
        if reason:
            screened[reason] += 1
        else:
            adequate.append(str(post["author"]["user_id"]))
    authors = {str(post["author"]["user_id"]) for post in posts}
    return {
        "posts": len(posts),
        "profiles": len(profiles),
        "authors_without_profile": len(authors - set(profiles)),
        "potentially_adequate": len(adequate),
        "potentially_adequate_with_history": sum(
            bool(positive_history_books(user_id, profiles[user_id])) for user_id in adequate if user_id in profiles
        ),
        "potentially_adequate_authors": len(set(adequate)),
        "excluded_by_screen": dict(screened),
        "selections": {
            name: len(_selection_path(base, name).read_text(encoding="utf-8").splitlines())
            if _selection_path(base, name).exists() else 0
            for name in SELECTIONS
        },
    }


def status_lines(summary):
    selections = " | ".join(
        f"{name}: {summary['selections'][name]}/{limit}" for name, limit in SELECTIONS.items()
    )
    return [
        f"posts: {summary['posts']}",
        f"perfis: {summary['profiles']}  (autores de posts sem perfil: {summary['authors_without_profile']})",
        f"potencialmente adequados: {summary['potentially_adequate']}  "
        f"(com histórico de perfil: {summary['potentially_adequate_with_history']}; "
        f"autores distintos: {summary['potentially_adequate_authors']})",
        f"excluídos pela triagem determinística: {sum(summary['excluded_by_screen'].values())}  {summary['excluded_by_screen']}",
        f"{selections}  (meta: {MINIMUM_REQUESTS}-{MAXIMUM_REQUESTS} pedidos adequados)",
    ]


def selection_record(path, profiles):
    """One selected request; post and profile are referenced, never copied.

    profile_path is set only when the profile yields positively rated books;
    otherwise the request is QUERY_ONLY and profile_path is null.
    """
    post = topic_from_html(path.read_text(encoding="utf-8"))
    user_id = str(post["author"]["user_id"])
    books = positive_history_books(user_id, profiles[user_id]) if user_id in profiles else []
    return {
        "request_id": f"{DATASET}:{topic_id(post['url'])}",
        "title": post["title"],
        "text": post["author"]["text"],
        "post_path": f"{POSTS}/{path.name}",
        "profile_path": f"{PROFILES}/{user_id}.json" if books else None,
        "profile_availability": "PROFILE_LINKED" if books else "QUERY_ONLY",
    }


def select(base, development_ids, test_ids):
    selections = {"development": list(development_ids), "test": list(test_ids)}
    posts = post_inventory(base)
    unknown = [tid for ids in selections.values() for tid in ids if tid not in posts]
    if unknown:
        raise ValueError(f"IDs not found in {POSTS}/: {unknown}")
    counts = Counter(tid for ids in selections.values() for tid in ids)
    repeated = [tid for tid, count in counts.items() if count > 1]
    if repeated:
        raise ValueError(f"IDs repeated within or across development and test: {repeated}")
    if len(selections["development"]) != SELECTIONS["development"]:
        raise ValueError(f"development needs exactly {SELECTIONS['development']} IDs, got {len(selections['development'])}")
    if len(selections["test"]) > SELECTIONS["test"]:
        raise ValueError(f"test accepts at most {SELECTIONS['test']} IDs, got {len(selections['test'])}")
    existing = [_selection_path(base, name).name for name in SELECTIONS if _selection_path(base, name).exists()]
    if existing:
        raise ValueError(f"{existing} already exist and stay frozen; delete them explicitly to select again")
    profiles = _profiles(base)
    records = {name: [selection_record(posts[tid], profiles) for tid in ids] for name, ids in selections.items()}
    for name, rows in records.items():
        _write(_selection_path(base, name), "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return records


def http_fetcher(delay=DELAY_SECONDS):
    last = [0.0]

    def fetch(url):
        if not url.startswith(tuple(BASE_URL + path for path in ALLOWED_PATHS)):
            raise ValueError(f"URL outside the allowed Goodreads paths: {url}")
        wait = last[0] + delay - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        print(f"GET {url}", flush=True)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read().decode("utf-8", errors="replace")
        finally:
            last[0] = time.monotonic()

    return fetch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    acquisition = commands.add_parser("acquire", help="download or resume posts and profiles")
    acquisition.add_argument("--topic", nargs="+", metavar="TOPIC_URL", help="only these topics; no folder crawl")
    commands.add_parser("status", help="show counts")
    selection = commands.add_parser("select", help="write development.jsonl and test.jsonl from approved IDs")
    selection.add_argument("--development", nargs="+", required=True, metavar="TOPIC_ID")
    selection.add_argument("--test", nargs="+", required=True, metavar="TOPIC_ID")
    args = parser.parse_args(argv)
    try:
        if args.command == "select":
            records = select(GOODREADS, args.development, args.test)
            for name, rows in records.items():
                linked = sum(row["profile_availability"] == "PROFILE_LINKED" for row in rows)
                print(f"{name}.jsonl: {len(rows)} requests ({linked} PROFILE_LINKED)")
        elif args.command == "acquire":
            result = acquire(GOODREADS, http_fetcher(), datetime.now(UTC).isoformat(timespec="seconds"), topic_urls=args.topic)
            print(f"tópicos pedidos (únicos por topic_id): {result['topics_requested']}")
            print(f"posts baixados: {len(result['posts_downloaded'])}  perfis baixados: {len(result['profiles_downloaded'])}")
            for url, error in result["failures"].items():
                print(f"falha (rode acquire de novo para retomar): {url}: {error}")
        print("\n".join(status_lines(status(GOODREADS))))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
