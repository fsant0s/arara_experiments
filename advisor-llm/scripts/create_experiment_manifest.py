import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import (
    PROFILE_AVAILABILITY,
    SPLITS,
    frozen_profile_inventory,
    load_frozen_split,
    load_request_records,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Select eligible curated requests and create an experiment manifest."
    )
    parser.add_argument("--requests", type=Path)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help="Frozen source directory read directly with --split, e.g. datasets/goodreads.",
    )
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--size", required=True, type=int)
    parser.add_argument(
        "--record-ids",
        nargs="+",
        help="Use these curated record_ids instead of random selection.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--replication-seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
    )
    parser.add_argument(
        "--profile-availability",
        choices=sorted(PROFILE_AVAILABILITY),
        help="Optionally select only one profile-availability condition.",
    )
    parser.add_argument(
        "--profile-histories",
        type=Path,
        help="Standardized profile-history inventory for PROFILE_LINKED requests.",
    )
    parser.add_argument(
        "--phase",
        choices=("DEVELOPMENT", "VALIDATION", "TEST"),
        help="Defaults to DEVELOPMENT, or to the frozen split.",
    )
    parser.add_argument("--recipient", default="SELF")
    parser.add_argument(
        "--q0-review-mode",
        choices=("strict", "record_only"),
        default="record_only",
        help="How a reviewed frozen Q0 set is admitted to a campaign.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def select_records(records, size, seed, profile_availability, record_ids=None):
    eligible = [
        record
        for record in records
        if record["curation"]["decision"] == "INCLUDED"
        and (
            profile_availability is None
            or record["profile_availability"] == profile_availability
        )
    ]
    if size < 1:
        raise ValueError("size must be positive")
    if record_ids is not None:
        if len(record_ids) != size:
            raise ValueError("size must match the number of record_ids")
        eligible_by_id = {record["source"]["record_id"]: record for record in eligible}
        missing = [record_id for record_id in record_ids if record_id not in eligible_by_id]
        if missing:
            raise ValueError(
                "record_ids are not eligible for the requested profile availability: "
                + ", ".join(missing)
            )
        return [eligible_by_id[record_id] for record_id in record_ids]
    if size > len(eligible):
        raise ValueError(
            "size exceeds the eligible inventory for the requested profile availability"
        )
    return random.Random(seed).sample(eligible, size)


def file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def relative_to_project(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError as error:
        raise ValueError("requests must be inside the project directory") from error


def create_manifest(
    records,
    *,
    requests_path=None,
    frozen_split=None,
    selection_seed,
    replication_seeds,
    phase,
    recipient,
    profile_histories_path=None,
    selection_method="uniform_random_without_replacement",
    q0_review_mode="record_only",
):
    datasets = {record["source"]["dataset"] for record in records}
    if len(datasets) != 1:
        raise ValueError("A manifest must contain requests from one dataset")
    if (
        not replication_seeds
        or any(isinstance(seed, bool) for seed in replication_seeds)
        or len(set(replication_seeds)) != len(replication_seeds)
    ):
        raise ValueError("replication_seeds must contain unique integers")
    if q0_review_mode not in {"strict", "record_only"}:
        raise ValueError("q0_review_mode must be 'strict' or 'record_only'")

    if frozen_split is None:
        source_inventory = {
            "path": relative_to_project(requests_path),
            "records": len(load_request_records(requests_path)),
            "sha256": file_sha256(requests_path),
        }
    else:
        source_inventory = {
            "dataset_root": frozen_split["dataset_root"],
            "split": frozen_split["split"],
            "path": frozen_split["path"],
            "records": len(frozen_split["requests"]),
            "sha256": frozen_split["sha256"],
            "profiles": frozen_profile_inventory(
                frozen_split, [record["source"]["record_id"] for record in records]
            ),
        }
    return {
        "schema_version": 1,
        "phase": phase,
        "dataset": datasets.pop(),
        "profile_availability": sorted(
            {record["profile_availability"] for record in records}
        ),
        "recipient": recipient,
        "q0_review_mode": q0_review_mode,
        "source_inventory": source_inventory,
        "selection": {
            "method": selection_method,
            "seed": selection_seed,
            "records": len(records),
            "record_ids": [record["source"]["record_id"] for record in records],
        },
        "replications": {
            "count": len(replication_seeds),
            "seeds": replication_seeds,
        },
        "planned_episodes": len(records) * len(replication_seeds),
        "profile_history_inventory": (
            None
            if profile_histories_path is None
            else {
                "path": relative_to_project(profile_histories_path),
                "sha256": file_sha256(profile_histories_path),
            }
        ),
    }


def write_manifest(path, manifest, overwrite):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Manifest already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv=None):
    args = parse_args(argv)
    try:
        if (args.requests is None) == (args.dataset_root is None):
            raise ValueError("Provide exactly one of --requests or --dataset-root")
        frozen_split = None
        if args.dataset_root is None:
            if args.split is not None:
                raise ValueError("--split requires --dataset-root")
            records = load_request_records(args.requests)
            phase = args.phase or "DEVELOPMENT"
        else:
            if args.split is None:
                raise ValueError("--dataset-root requires --split")
            if args.profile_histories is not None:
                raise ValueError("--dataset-root derives histories from its profiles")
            phase = args.split.upper()
            if args.phase not in (None, phase):
                raise ValueError(f"--phase must be {phase} for the {args.split} split")
            frozen_split = load_frozen_split(args.dataset_root, args.split)
            records = frozen_split["requests"]
        if frozen_split is not None and args.record_ids is None:
            # A frozen split is used whole, in file order: no further sampling.
            if args.profile_availability is not None:
                raise ValueError("A complete frozen split cannot be filtered by profile availability")
            if args.size != len(records):
                raise ValueError(
                    f"The {args.split} split has {len(records)} requests; --size must be {len(records)}"
                )
            selected = records
            selection_method = "complete_frozen_split"
            selection_seed = None
        else:
            selected = select_records(
                records,
                args.size,
                args.seed,
                args.profile_availability,
                args.record_ids,
            )
            selection_method = (
                "manual_record_ids"
                if args.record_ids
                else "uniform_random_without_replacement"
            )
            selection_seed = args.seed
        manifest = create_manifest(
            selected,
            requests_path=args.requests,
            frozen_split=frozen_split,
            selection_seed=selection_seed,
            replication_seeds=args.replication_seeds,
            phase=phase,
            recipient=args.recipient,
            profile_histories_path=args.profile_histories,
            selection_method=selection_method,
            q0_review_mode=args.q0_review_mode,
        )
        write_manifest(args.output, manifest, args.overwrite)
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1

    print(f"manifest: {args.output.resolve()}")
    print(f"dataset: {manifest['dataset']}")
    print(f"requests: {manifest['selection']['records']}")
    print(f"planned_episodes: {manifest['planned_episodes']}")
    print("record_ids: " + ", ".join(manifest["selection"]["record_ids"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
