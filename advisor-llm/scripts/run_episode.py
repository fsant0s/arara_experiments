import argparse
from hashlib import sha256
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from experiment import load_run
from experiment.runner import (
    BUILTIN_POLICIES,
    execute_condition_file,
)
from experiment.recommender_ledger import RecommenderResponseLedger
from experiment.trace import print_trace
from completion import (
    LlmCreditExhaustedError,
    llm_response_scope,
    use_llm_response_store,
)
from config import LLM_PROVIDER_NAMES, configure_llm_provider


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Execute one frozen episode under one experimental condition."
    )
    parser.add_argument("episode", type=Path)
    parser.add_argument(
        "--condition",
        required=True,
        choices=BUILTIN_POLICIES,
    )
    parser.add_argument("--output", required=True, type=Path)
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
    parser.add_argument(
        "--recommender-response-ledger",
        type=Path,
        help="Directory shared by conditions for identical Recommender requests.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print the live session trace and action details.",
    )
    return parser.parse_args(argv)


def response_scope(episode_path, condition):
    identity = f"{episode_path.resolve()}::{condition}"
    return "run_" + sha256(identity.encode("utf-8")).hexdigest()


def main(argv=None):
    args = parse_args(argv)
    configure_llm_provider(args.llm_provider)
    if args.resume and args.overwrite:
        print("--resume and --overwrite cannot be combined", file=sys.stderr)
        return 2
    if args.output.exists() and args.resume:
        previous_run = load_run(args.output)
        if previous_run["terminal_status"] != "ERROR":
            print(f"Run output already completed: {args.output}", file=sys.stderr)
            return 2
        args.overwrite = True
    elif args.output.exists() and not args.overwrite:
        print(f"Run output already exists: {args.output}", file=sys.stderr)
        return 2
    if args.llm_mode == "replay" and args.llm_response_dir is None:
        print("--llm-response-dir is required in replay mode", file=sys.stderr)
        return 2
    if args.llm_mode == "live" and args.llm_response_dir is not None:
        print("--llm-response-dir is invalid in live mode", file=sys.stderr)
        return 2

    response_dir = args.llm_response_dir
    if args.llm_mode == "record" and response_dir is None:
        response_dir = args.output.with_suffix(".llm_responses")
    try:
        with use_llm_response_store(
            args.llm_mode,
            response_dir,
            allow_existing=args.resume and args.llm_mode == "record",
        ):
            with llm_response_scope(
                response_scope(args.episode, args.condition)
            ):
                run = execute_condition_file(
                    episode_path=args.episode,
                    output_path=args.output,
                    condition=args.condition,
                    overwrite=args.overwrite,
                    print_fn=print if args.trace else (lambda _: None),
                    trace_fn=print_trace if args.trace else None,
                    recommender_response_ledger=(
                        RecommenderResponseLedger(
                            args.recommender_response_ledger
                        )
                        if args.recommender_response_ledger is not None
                        else None
                    ),
                )
    except LlmCreditExhaustedError as error:
        print(f"EXPERIMENT STOPPED: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1

    usage = run["usage"]["condition_execution"]
    cost = usage["llm_cost_usd"]
    print(f"run: {args.output.resolve()}")
    print(f"status: {run['terminal_status']}")
    print(f"llm_calls: {usage['llm_call_count']}")
    print(
        f"llm_cost_usd: {cost:.6f}"
        if cost is not None
        else "llm_cost_usd: unreported"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
