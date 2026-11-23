"""Descriptive statistics of the forum threads behind the request datasets.

How a book recommendation request is answered in the forum it came from:
replies, distinct responders, suggested titles, whether the requester comes
back, and replies that ask something back. Counts come directly from the stored
pages; none of this reaches the Advisor or the User of the simulation.

Goodreads and LibraryThing keep each topic page with every message. The Reddit
parquet holds submissions only, so for Reddit only the comment count exists.

Definitions (fixed before any count was computed):
- topics: stored topics whose opening post passes the request screen used to
  build the splits; the 40 selected requests of each source are also reported,
  all of them, because the selection was approved by hand over the screen;
- reply: a message after the opening post; quoted text is ignored;
- suggested titles: distinct book links in replies by other people (Goodreads
  /book/show/, LibraryThing /work/); titles written without a link are missed,
  so this is a lower bound;
- mentioned titles: distinct explicit "Title by Author" mentions in replies by
  other people, with the rule that builds the Reddit profiles; reported apart
  from links, because a linked title may also be written out; a lower bound;
- the requester returns: at least one reply by the author of the request;
- question back: a reply by another person containing "?"; rhetorical questions
  and suggestions phrased as questions also count, so this is an upper bound;
- list-only topic: a topic with replies by other people, none of them a question.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import re
from statistics import mean, median
import sys

from bs4 import BeautifulSoup
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset.adapters.filters import text_exclusion_reason
from dataset.adapters.goodreads import topic_from_html
from dataset.adapters.librarything import first_post
from dataset.adapters.reddit import book_mentions


DATASETS = ROOT / "datasets"
_GOODREADS_MESSAGE = re.compile(r"^comment_\d+$")
_GOODREADS_USER = re.compile(r"/user/show/(\d+)")
_GOODREADS_BOOK = re.compile(r"/book/show/(\d+)")
_LIBRARYTHING_PROFILE = re.compile(r"^/profile/(.+)$")
_LIBRARYTHING_BOOK = re.compile(r"/work/(\d+)")


def _reply(author, body, book_pattern):
    if body is None:
        return {"author": author, "books": [], "mentions": [], "question": False}
    for quote in body.find_all("blockquote"):
        quote.decompose()
    books = {match.group(1) for link in body.find_all("a", href=True)
             for match in [book_pattern.search(link["href"])] if match}
    # Mentions never span lines, so line and block breaks must stay line breaks.
    for line_break in body.find_all("br"):
        line_break.replace_with("\n")
    for block in body.find_all(["p", "div", "li"]):
        block.append("\n")
    text = body.get_text()
    mentions = {m["title"].casefold() for line in text.splitlines() for m in book_mentions(line)}
    return {"author": author, "books": sorted(books), "mentions": sorted(mentions), "question": "?" in text}


def _goodreads_thread(path):
    html = path.read_text(encoding="utf-8")
    post = topic_from_html(html)
    replies = []
    for message in BeautifulSoup(html, "html.parser").find_all("div", class_="comment", id=_GOODREADS_MESSAGE)[1:]:
        author = message.select_one("span.commentAuthor a[href]")
        user = _GOODREADS_USER.search(author["href"]) if author else None
        replies.append(_reply(user.group(1) if user else None, message.find("div", class_="mediumText"), _GOODREADS_BOOK))
    return {"id": path.name.split("-", 1)[0], "title": post["title"], "text": post["author"]["text"].strip(),
            "author": str(post["author"]["user_id"]), "replies": replies}


def _librarything_author(header):
    profile = header.find("a", href=_LIBRARYTHING_PROFILE)
    return _LIBRARYTHING_PROFILE.match(profile["href"]).group(1) if profile else None


def _librarything_thread(path):
    html = path.read_text(encoding="utf-8")
    post = first_post(html)
    headers = BeautifulSoup(html, "html.parser").select("section#msgs h3.mh")
    opening = next(h for h in headers if "firstmsg" in (h.get("class") or []))
    replies = []
    for header in headers[headers.index(opening) + 1:]:
        body = header.find_next_sibling("div", class_="mT")
        if body is not None:
            for actions in body.find_all("div", class_=["ed", "f"]):
                actions.decompose()
        replies.append(_reply(_librarything_author(header), body, _LIBRARYTHING_BOOK))
    return {"id": post["topic_id"], "title": post["title"], "text": post["text"],
            "author": _librarything_author(opening), "replies": replies}


def _selected_ids(source, prefix):
    ids = set()
    for split in ("development", "test"):
        for line in (DATASETS / source / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                ids.add(json.loads(line)["request_id"].removeprefix(prefix))
    return ids


def _is_request(thread):
    return bool(thread["text"]) and text_exclusion_reason(thread["title"], thread["text"]) is None


def _thread_row(thread):
    others = [r for r in thread["replies"] if r["author"] != thread["author"]]
    return {
        "id": thread["id"],
        "replies": len(thread["replies"]),
        "responders": len({r["author"] for r in others}),
        "suggested_titles": len({b for r in others for b in r["books"]}),
        "mentioned_titles": len({m for r in others for m in r["mentions"]}),
        "requester_returns": any(r["author"] == thread["author"] for r in thread["replies"]),
        "replies_by_others": len(others),
        "questions_back": sum(r["question"] for r in others),
    }


def _summary(rows):
    answered = [r for r in rows if r["replies_by_others"]]
    replies_by_others = sum(r["replies_by_others"] for r in rows)
    return {
        "topics": len(rows),
        "topics_without_replies": sum(not r["replies"] for r in rows),
        "replies_median": median(r["replies"] for r in rows),
        "replies_mean": mean(r["replies"] for r in rows),
        "responders_median": median(r["responders"] for r in rows),
        "suggested_titles_median": median(r["suggested_titles"] for r in rows),
        "suggested_titles_mean": mean(r["suggested_titles"] for r in rows),
        "mentioned_titles_median": median(r["mentioned_titles"] for r in rows),
        "mentioned_titles_mean": mean(r["mentioned_titles"] for r in rows),
        "requester_returns": sum(r["requester_returns"] for r in rows),
        "replies_by_others": replies_by_others,
        "questions_back": sum(r["questions_back"] for r in rows),
        "question_reply_share": sum(r["questions_back"] for r in rows) / replies_by_others if replies_by_others else None,
        "topics_with_replies_by_others": len(answered),
        "list_only_topics": sum(not r["questions_back"] for r in answered),
    }


def _thread_source(source, prefix, parse):
    threads = [parse(p) for p in sorted((DATASETS / source / "posts").glob("*.html"))]
    rows = {t["id"]: {**_thread_row(t), "passes_screen": _is_request(t)} for t in threads}
    selected = _selected_ids(source, prefix)
    missing = selected - set(rows)
    if missing:
        raise SystemExit(f"{source}: selected requests without a stored topic: {sorted(missing)}")
    return {"stored_topics": len(threads),
            "all": _summary([r for r in rows.values() if r["passes_screen"]]),
            "selected": _summary([rows[i] for i in sorted(selected)]),
            "selected_failing_screen": sorted(i for i in selected if not rows[i]["passes_screen"]),
            "rows": list(rows.values())}


def _reddit_source():
    spec = importlib.util.spec_from_file_location("reddit_dataset", ROOT / "scripts" / "datasets" / "reddit_dataset.py")
    reddit_dataset = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reddit_dataset)
    base = DATASETS / "suggestmeabook"
    pool, _ = reddit_dataset.candidates(reddit_dataset.load_rows(base))
    table = pq.read_table(base / reddit_dataset.POSTS, columns=["id", "num_comments"]).to_pydict()
    comments = dict(zip(table["id"], table["num_comments"]))
    selected = _selected_ids("suggestmeabook", "REDDIT_SUGGESTMEABOOK:")

    def summary(ids):
        counts = [int(comments[i] or 0) for i in ids]
        return {"posts": len(counts), "comments_median": median(counts), "comments_mean": mean(counts),
                "posts_without_comments": sum(c == 0 for c in counts)}

    return {"all": summary([c["row"]["id"] for c in pool]), "selected": summary(sorted(selected))}


def _print(results):
    for source in ("goodreads", "librarything"):
        print(f"== {source}: {results[source]['stored_topics']} stored topics")
        for group in ("all", "selected"):
            s = results[source][group]
            share = f"{s['question_reply_share']:.0%}" if s["question_reply_share"] is not None else "-"
            print(f"  {group:8s} topics {s['topics']:3d} | no reply {s['topics_without_replies']:2d} | "
                  f"replies median {s['replies_median']} mean {s['replies_mean']:.1f} | responders median {s['responders_median']} | "
                  f"linked titles median {s['suggested_titles_median']} mean {s['suggested_titles_mean']:.1f} | "
                  f"'Title by Author' median {s['mentioned_titles_median']} mean {s['mentioned_titles_mean']:.1f} | "
                  f"requester returns {s['requester_returns']}/{s['topics']} | replies with '?' {s['questions_back']}/{s['replies_by_others']} ({share}) | "
                  f"list-only {s['list_only_topics']}/{s['topics_with_replies_by_others']}")
    for group in ("all", "selected"):
        s = results["suggestmeabook"][group]
        print(f"== suggestmeabook {group}: posts {s['posts']} | comments median {s['comments_median']} "
              f"mean {s['comments_mean']:.1f} | without comments {s['posts_without_comments']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", help="JSON file for the per-topic counts")
    args = parser.parse_args()
    results = {
        "goodreads": _thread_source("goodreads", "GOODREADS:", _goodreads_thread),
        "librarything": _thread_source("librarything", "LIBRARYTHING:", _librarything_thread),
        "suggestmeabook": _reddit_source(),
    }
    _print(results)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
