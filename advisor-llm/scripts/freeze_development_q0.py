#!/usr/bin/env python3
"""Extract one immutable, reviewable Q0 artifact per manifest request."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.context.query_context import QueryContextSemanticError, extract_query_context
from completion import capture_cache_usage, capture_llm_usage, llm_response_scope, use_llm_response_store, usage_snapshot
from config import LLM_PROVIDER_NAMES, configure_llm_provider
from experiment.frozen_q0 import (
    EMPTY_Q0_CONTEXT,
    Q0_REVIEW_MODES,
    artifact_name,
    q0_sha256,
)
from experiment.snapshot import environment_version, source_sha256
from run_experiment import (
    file_sha256, frozen_split_location, load_experiment_inputs, load_manifest,
    request_query, requests_path, profile_histories_path, write_json,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--llm-provider", choices=LLM_PROVIDER_NAMES, default="openrouter")
    parser.add_argument("--llm-response-dir", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="Retry only identities with no gate artifact.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    configure_llm_provider(args.llm_provider)
    manifest = load_manifest(args.manifest)
    review_mode = manifest.get("q0_review_mode")
    if review_mode not in Q0_REVIEW_MODES:
        raise ValueError(
            "manifest must declare q0_review_mode as 'strict' or 'record_only'"
        )
    dataset_root, split = frozen_split_location(manifest, None, None)
    if dataset_root is None:
        request_path = requests_path(manifest, None)
        histories = profile_histories_path(manifest, None)
    else:
        request_path = histories = None
    inputs = load_experiment_inputs(
        manifest, requests_path_value=request_path,
        profile_histories_path_value=histories,
        dataset_root_value=dataset_root, split_value=split,
    )
    requests = [inputs["requests_by_id"][record_id] for record_id in manifest["selection"]["record_ids"]]
    manifest_sha256 = file_sha256(args.manifest)
    environment_sha256 = environment_version()["sha256"]
    source_hash = source_sha256()
    with use_llm_response_store("record", args.llm_response_dir, allow_existing=args.resume):
        for request in requests:
            path = args.output_dir / artifact_name(request["source"])
            if path.exists():
                if args.resume:
                    continue
                raise ValueError(f"Frozen Q0 identity already exists: {path}")
            events, cache_events = [], []
            try:
                with capture_llm_usage(events), capture_cache_usage(cache_events), llm_response_scope(
                    "frozenq0_" + artifact_name(request["source"]).removesuffix(".json")
                ):
                    context = extract_query_context(request_query(request))
            except QueryContextSemanticError as error:
                context = EMPTY_Q0_CONTEXT
                write_json(path, {
                    "schema_version": 1,
                    "source": request["source"],
                    "query": request_query(request),
                    "manifest_sha256": manifest_sha256,
                    "environment_version_sha256": environment_sha256,
                    "source_sha256": source_hash,
                    "context": context,
                    "q0_sha256": q0_sha256(
                        request["source"], request_query(request), context,
                        "SEMANTIC_FAILURE",
                    ),
                    "review_mode": review_mode,
                    "extraction_status": "SEMANTIC_FAILURE",
                    "review": (
                        "SEMANTIC_INVALID"
                        if review_mode == "strict" else "EXTRACTION_FAILURE"
                    ),
                    "note": str(error),
                    "usage": usage_snapshot(events, cache_events),
                })
                print(path)
                if review_mode == "strict":
                    raise
                continue
            write_json(path, {
                "schema_version": 1,
                "source": request["source"],
                "query": request_query(request),
                "context": context,
                "manifest_sha256": manifest_sha256,
                "environment_version_sha256": environment_sha256,
                "source_sha256": source_hash,
                "q0_sha256": q0_sha256(request["source"], request_query(request), context),
                "review_mode": review_mode,
                "extraction_status": "VALID",
                "review": "PENDING",
                "note": None,
                "usage": usage_snapshot(events, cache_events),
            })
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
