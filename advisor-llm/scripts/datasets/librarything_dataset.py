#!/usr/bin/env python3
"""LibraryThing dataset: datasets/librarything/{posts/, development.jsonl, test.jsonl}.

Topic pages come from a browser: either saved manually and imported here, or
fetched by scripts/datasets/acquire_librarything_browser.py (plain HTTP
clients receive a bot challenge, HTTP 403). Profiles are not
collected: rated libraries live under /catalog/, which robots.txt disallows,
so every request is QUERY_ONLY.

import   copy browser-saved topic pages into posts/<topic_id>-<slug>.html,
         skipping topics already stored (deduplicated by topic id).
status   count posts and potentially adequate requests.
select   write development.jsonl (exactly 10) and test.jsonl (at most 30) from
         explicitly approved topic IDs; existing selections are never overwritten.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dataset.adapters.filters import text_exclusion_reason
from dataset.adapters.librarything import DATASET, GROUP_URL, first_post, topic_file_stem


LIBRARYTHING = ROOT / "datasets/librarything"
POSTS = "posts"
SELECTIONS = {"development": 10, "test": 30}
MINIMUM_REQUESTS = 40
MAXIMUM_REQUESTS = 50

_POST_FILE = re.compile(r"^(\d+)-[a-z0-9-]+\.html$")


def post_inventory(base):
    """Post files keyed by topic id; a topic stored twice is an error."""
    files = {}
    for path in sorted((base / POSTS).glob("*")):
        if path.name.startswith("."):
            continue
        match = _POST_FILE.match(path.name)
        if match is None:
            raise ValueError(f"Unexpected file in {POSTS}/: {path.name}")
        if match.group(1) in files:
            raise ValueError(f"Topic {match.group(1)} stored twice: {files[match.group(1)].name}, {path.name}")
        files[match.group(1)] = path
    return files


def store_post(base, data, post):
    """Write the page bytes unchanged as posts/<topic_id>-<slug>.html."""
    target = base / POSTS / f"{topic_file_stem(post)}.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(target)
    return target


def import_pages(base, paths):
    stored = post_inventory(base)
    result = {"imported": [], "present": [], "rejected": {}}
    for path in map(Path, paths):
        try:
            data = path.read_bytes()
            post = first_post(data.decode("utf-8", errors="replace"))
        except (OSError, ValueError) as error:
            result["rejected"][str(path)] = str(error)
            continue
        if post["topic_id"] in stored:
            result["present"].append(post["topic_id"])
            continue
        stored[post["topic_id"]] = store_post(base, data, post)
        result["imported"].append(post["topic_id"])
    return result


def status(base):
    posts = [first_post(path.read_text(encoding="utf-8")) for path in post_inventory(base).values()]
    screened = Counter()
    adequate = []
    for post in posts:
        reason = "EMPTY_BODY" if not post["text"] else text_exclusion_reason(post["title"], post["text"])
        if reason:
            screened[reason] += 1
        else:
            adequate.append(post["author"])
    return {
        "posts": len(posts),
        "authors": len({post["author"] for post in posts}),
        "groups": dict(Counter(post["group"] for post in posts)),
        "potentially_adequate": len(adequate),
        "excluded_by_screen": dict(screened),
        "selections": {
            name: len((base / f"{name}.jsonl").read_text(encoding="utf-8").splitlines())
            if (base / f"{name}.jsonl").exists() else 0
            for name in SELECTIONS
        },
    }


def selection_record(path):
    """One selected request pointing to its post; LibraryThing has no profiles."""
    post = first_post(path.read_text(encoding="utf-8"))
    return {
        "request_id": f"{DATASET}:{post['topic_id']}",
        "title": post["title"],
        "text": post["text"],
        "post_path": f"{POSTS}/{path.name}",
        "profile_path": None,
        "profile_availability": "QUERY_ONLY",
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
    existing = [f"{name}.jsonl" for name in SELECTIONS if (base / f"{name}.jsonl").exists()]
    if existing:
        raise ValueError(f"{existing} already exist and stay frozen; delete them explicitly to select again")
    records = {name: [selection_record(posts[tid]) for tid in ids] for name, ids in selections.items()}
    for name, rows in records.items():
        target = base / f"{name}.jsonl"
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        temporary.replace(target)
    return records


def status_lines(summary):
    selections = " | ".join(f"{name}: {summary['selections'][name]}/{limit}" for name, limit in SELECTIONS.items())
    return [
        f"posts: {summary['posts']}  (autores distintos: {summary['authors']})  grupos: {summary['groups']}",
        "perfis: 0  (LibraryThing: todos os pedidos são QUERY_ONLY)",
        f"potencialmente adequados: {summary['potentially_adequate']}",
        f"excluídos pela triagem determinística: {sum(summary['excluded_by_screen'].values())}  {summary['excluded_by_screen']}",
        f"{selections}  (meta: {MINIMUM_REQUESTS}-{MAXIMUM_REQUESTS} pedidos adequados)",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    importing = commands.add_parser("import", help=f"import browser-saved topic pages (from {GROUP_URL})")
    importing.add_argument("files", nargs="+", type=Path, metavar="HTML_FILE")
    commands.add_parser("status", help="show counts")
    selection = commands.add_parser("select", help="write development.jsonl and test.jsonl from approved IDs")
    selection.add_argument("--development", nargs="+", required=True, metavar="TOPIC_ID")
    selection.add_argument("--test", nargs="+", required=True, metavar="TOPIC_ID")
    args = parser.parse_args(argv)
    try:
        if args.command == "select":
            for name, rows in select(LIBRARYTHING, args.development, args.test).items():
                print(f"{name}.jsonl: {len(rows)} requests (QUERY_ONLY)")
        elif args.command == "import":
            result = import_pages(LIBRARYTHING, args.files)
            print(f"importados: {len(result['imported'])}  já existentes: {len(result['present'])}")
            for path, error in result["rejected"].items():
                print(f"rejeitado: {path}: {error}")
        print("\n".join(status_lines(status(LIBRARYTHING))))
    except (OSError, ValueError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
