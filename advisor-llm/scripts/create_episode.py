import argparse
from hashlib import sha256
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import (
    historical_books_for_request,
    load_profile_history_records,
    load_request_records,
)
from experiment.preparation import (
    prepare_episode,
    write_prepared_episode,
)
from completion import (
    LlmCreditExhaustedError,
    llm_response_scope,
    use_llm_response_store,
)
from advisor.context.books.knowledge import use_google_books_response_store
from config import LLM_PROVIDER_NAMES, configure_llm_provider


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare one frozen episode from one eligible request."
    )
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--record-id", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replication-id", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--profile-histories",
        type=Path,
        help="Standardized profile-history inventory for PROFILE_LINKED requests.",
    )
    parser.add_argument(
        "--llm-provider",
        choices=LLM_PROVIDER_NAMES,
        default="openrouter",
    )
    parser.add_argument(
        "--llm-mode",
        choices=("live", "record", "replay"),
        default="live",
    )
    parser.add_argument("--llm-response-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def find_request(requests_path, record_id):
    request = next(
        (
            item
            for item in load_request_records(requests_path)
            if item["source"]["record_id"] == record_id
        ),
        None,
    )
    if request is None:
        raise ValueError(f"Request {record_id} is not in {requests_path}")
    if request["curation"]["decision"] != "INCLUDED":
        raise ValueError(f"Request {record_id} is not eligible")
    return request


def request_query(request):
    title = request["request"]["title"].strip()
    text = request["request"]["text"].strip()
    return f"{title}\n\n{text}" if title else text


def request_profile_id(request):
    source = request["source"]
    return source["author_id"] or f"{source['dataset']}:{source['record_id']}"


def request_history(request, history_records):
    if request["profile_availability"] != "PROFILE_LINKED":
        return []
    if history_records is None:
        raise ValueError("--profile-histories is required for PROFILE_LINKED requests")
    return historical_books_for_request(request, history_records)


def response_scope(request, seed, replication_id):
    source = request["source"]
    identity = (
        f"{source['dataset']}::{source['record_id']}::{seed}::{replication_id}"
    )
    return "prepare_" + sha256(identity.encode("utf-8")).hexdigest()


def main(argv=None):
    args = parse_args(argv)
    configure_llm_provider(args.llm_provider)
    if args.llm_mode == "replay" and args.llm_response_dir is None:
        print("--llm-response-dir is required in replay mode", file=sys.stderr)
        return 2
    if args.llm_mode == "live" and args.llm_response_dir is not None:
        print("--llm-response-dir is invalid in live mode", file=sys.stderr)
        return 2

    if not args.overwrite and args.output.exists():
        print(
            f"Prepared episode output already exists: {args.output}",
            file=sys.stderr,
        )
        return 2
    request = find_request(args.requests, args.record_id)
    history_records = (
        load_profile_history_records(args.profile_histories)
        if args.profile_histories is not None
        else None
    )
    response_dir = args.llm_response_dir
    if args.llm_mode == "record" and response_dir is None:
        response_dir = args.output.with_suffix(".llm_responses")

    try:
        with use_llm_response_store(args.llm_mode, response_dir):
            with use_google_books_response_store(
                args.llm_mode,
                None if args.llm_mode == "live" else response_dir / "google_books",
            ):
                with llm_response_scope(
                    response_scope(request, args.seed, args.replication_id)
                ):
                    episode, usage = prepare_episode(
                    episode_id=(
                        f"{request['source']['dataset'].lower()}-"
                        f"{request['source']['record_id']}-rep-{args.replication_id}"
                    ),
                    source=request["source"],
                    query=request_query(request),
                    profile_id=request_profile_id(request),
                    historical_books=[],
                    profile_history_books=request_history(request, history_records),
                    seed=args.seed,
                    replication_id=args.replication_id,
                )
        write_prepared_episode(
            args.output,
            episode,
            usage,
            overwrite=args.overwrite,
        )
    except LlmCreditExhaustedError as error:
        print(f"EPISODE PREPARATION STOPPED: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1

    cost = usage["llm_cost_usd"]
    print(f"episode: {args.output.resolve()}")
    print(f"llm_calls: {usage['llm_call_count']}")
    print(
        f"llm_cost_usd: {cost:.6f}"
        if cost is not None
        else "llm_cost_usd: unreported"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
