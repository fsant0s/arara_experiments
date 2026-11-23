#!/usr/bin/env python3
"""Prove offline that a campaign's preserved artifacts survive the per-feature
query-context schema, and append a sealed equivalence certificate.

No provider call is made.  The proof has four parts:

1. Code: today's source differs from the recorded revision only in
   ALLOWED_SOURCE_CHANGES. Re-substituting their recorded versions reproduces
   the recorded source_sha256, so session, User, policy and prompt code are
   byte-identical; in query_context.py only QUERY_CONTEXT_SCHEMA changed.
2. Configuration: every preserved episode and run equals today's snapshot
   except identity fields; the environment differs only by the added
   query_context component.
3. Q0: feeding each recorded extractor output back through today's extractor
   sends requests that differ only in the revealed-preference schema and
   yields exactly the episode's frozen public Q0 context.
4. Binding: the certificate records every preserved file hash and today's
   environment, source and policy identities.
"""

import argparse
import ast
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import advisor.context.query_context as query_context_module
from advisor.context.query_context import extract_query_context
from config import configure_llm_provider
from create_episode import request_query, response_scope as preparation_scope
from dataset import load_frozen_split
from experiment.artifacts import load_episode, load_run
from experiment.environment_equivalence import (
    QUERY_CONTEXT_SCHEMA_EQUIVALENCE,
    append_certificate,
    as_recorded,
    canonical_sha256,
    seal,
    without_identities,
)
from experiment.runner import advisor_architecture_for_condition
from experiment.snapshot import (
    advisor_policy_snapshot,
    configuration_snapshot,
    environment_version,
    source_sha256,
)


ALLOWED_SOURCE_CHANGES = (
    "scripts/certify_query_context_equivalence.py",
    "scripts/probe_query_context_schema_provider.py",
    "scripts/run_experiment.py",
    "src/advisor/context/query_context.py",
    "src/experiment/environment_equivalence.py",
    "src/experiment/snapshot.py",
)
QUERY_CONTEXT_PATH = "src/advisor/context/query_context.py"
REASON = (
    "Only the query-context schema changed: per-feature value enums replace the "
    "union of all values. Every preserved Q0 was extracted from recorded outputs "
    "that today's schema and validators accept unchanged, through requests that "
    "differ only in that schema, yielding identical public Q0 content; session, "
    "User, policy, prompt and configuration code is byte-identical."
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--check", action="store_true",
        help="Verify and print the certificate without appending it.",
    )
    return parser.parse_args(argv)


def previous_sources(revision):
    sources = {}
    for path in ALLOWED_SOURCE_CHANGES:
        shown = subprocess.run(
            ["git", "show", f"{revision}:{path}"], cwd=ROOT, capture_output=True, check=False,
        )
        sources[path] = shown.stdout if shown.returncode == 0 else None
    return sources


def _assigns_query_context_schema(node):
    return isinstance(node, ast.Assign) and [
        target.id for target in node.targets if isinstance(target, ast.Name)
    ] == ["QUERY_CONTEXT_SCHEMA"]


def only_schema_changed(old_source, new_source):
    old_nodes = ast.parse(old_source).body
    new_nodes = ast.parse(new_source).body
    if len(old_nodes) != len(new_nodes):
        raise ValueError("query_context.py changed beyond QUERY_CONTEXT_SCHEMA")
    for old, new in zip(old_nodes, new_nodes):
        if ast.dump(old) != ast.dump(new) and not (
            _assigns_query_context_schema(old) and _assigns_query_context_schema(new)
        ):
            raise ValueError("query_context.py changed beyond QUERY_CONTEXT_SCHEMA")


def code_evidence(recorded_source_sha256, previous):
    if set(previous) != set(ALLOWED_SOURCE_CHANGES):
        raise ValueError("previous sources must cover exactly the allowed changes")
    if source_sha256(previous) != recorded_source_sha256:
        raise ValueError("Source files outside the allowed changes differ from the recording")
    if previous[QUERY_CONTEXT_PATH] is None:
        raise ValueError("The recorded revision has no query_context.py")
    only_schema_changed(previous[QUERY_CONTEXT_PATH], (ROOT / QUERY_CONTEXT_PATH).read_bytes())
    return {
        path: {
            "from_sha256": None if previous[path] is None else sha256(previous[path]).hexdigest(),
            "to_sha256": (
                sha256((ROOT / path).read_bytes()).hexdigest() if (ROOT / path).exists() else None
            ),
        }
        for path in ALLOWED_SOURCE_CHANGES
    }


def preserved_artifacts(output_dir, policies):
    """Episodes whose every planned policy run exists and ended without ERROR."""
    episodes, runs = {}, {}
    for path in sorted((output_dir / "episodes").glob("*.json")):
        episode = load_episode(path)
        run_paths = [output_dir / "runs" / policy / path.name for policy in policies]
        if not all(run_path.exists() for run_path in run_paths):
            continue
        loaded = [load_run(run_path) for run_path in run_paths]
        if any(run["terminal_status"] == "ERROR" for run in loaded):
            continue
        episodes[path] = episode
        runs.update(zip(run_paths, loaded))
    return episodes, runs


def configuration_evidence(episodes, runs):
    identities = set()
    for episode in episodes.values():
        recorded = episode["configuration"]
        expected = configuration_snapshot(
            recorded["models"],
            code_revision=recorded["code_revision"],
            behavior_parameters=recorded["parameters"]["user_behavior"],
        )
        if without_identities(recorded) != without_identities(expected):
            raise ValueError(f"Episode {episode['episode_id']} configuration differs beyond identities")
        old, new = recorded["environment_version"], as_recorded(expected["environment_version"])
        if "query_context" in old["components"] or {
            name: component for name, component in new["components"].items() if name != "query_context"
        } != old["components"]:
            raise ValueError("The environment differs beyond the added query_context component")
        identities.add((recorded["code_revision"], old["sha256"], recorded["source_sha256"]))
    episodes_by_id = {episode["episode_id"]: episode for episode in episodes.values()}
    for run in runs.values():
        episode = episodes_by_id[run["episode_id"]]
        recorded = run["configuration"]
        expected = configuration_snapshot(
            episode["configuration"]["models"],
            policy=run["condition"],
            advisor_architecture=advisor_architecture_for_condition(run["condition"]),
            behavior_parameters=episode["configuration"]["parameters"]["user_behavior"],
            frozen_environment_version=episode["configuration"]["environment_version"],
        )
        if (
            without_identities(recorded) != without_identities(expected)
            or recorded["environment_version"] != as_recorded(episode["configuration"]["environment_version"])
        ):
            raise ValueError(f"Run {run['condition']}/{run['episode_id']} differs beyond identities")
        identities.add((recorded["code_revision"], recorded["environment_version"]["sha256"], recorded["source_sha256"]))
    if len(identities) != 1:
        raise ValueError("Preserved artifacts do not share one recorded identity")
    code_revision, environment_sha256, recorded_source = identities.pop()
    if code_revision.endswith("+DIRTY"):
        raise ValueError("Preserved artifacts come from an unversioned working tree")
    return {
        "code_revision": code_revision,
        "environment_version": environment_sha256,
        "source_sha256": recorded_source,
    }


def _without_preference_items(kwargs):
    stripped = deepcopy(kwargs)
    del stripped["response_format"]["json_schema"]["schema"]["properties"]["revealed_preferences"]["items"]
    return stripped


def q0_evidence(output_dir, request, episodes):
    """Re-extract the recorded Q0 through today's extractor, offline."""
    first = min(episodes, key=lambda episode: episode["replication"]["replication_id"])
    for episode in episodes:
        for field in ("source", "request", "initial_environment"):
            if episode[field] != first[field]:
                raise ValueError(f"Replications of {first['episode_id']} differ in {field}")
    scope_dir = output_dir / "llm_responses" / preparation_scope(
        request, first["replication"]["seed"], first["replication"]["replication_id"],
    )
    records = sorted(
        (
            record
            for path in scope_dir.glob("*.jsonl")
            for record in map(json.loads, path.read_text(encoding="utf-8").splitlines())
            if record["request"].get("task") == "query_context" and record["status"] == "OK"
        ),
        key=lambda record: len(record["request"]["kwargs"]["messages"]),
    )
    if not records:
        raise ValueError(f"No recorded extractor output for {first['episode_id']}")
    providers = {record["request"]["provider"] for record in records}
    if len(providers) != 1:
        raise ValueError("Recorded extractor calls used more than one provider")
    configure_llm_provider(providers.pop())
    sent = []

    def create(**kwargs):
        sent.append(deepcopy(kwargs))
        if len(sent) > len(records):
            raise ValueError("Today's extractor needs more attempts than were recorded")
        stored = records[len(sent) - 1]["response"]
        return SimpleNamespace(
            model=stored.get("model"),
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=stored["content"]),
                finish_reason=stored.get("finish_reason"),
            )],
            usage=None,
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with patch.object(query_context_module, "create_llm_client", return_value=client):
        context = extract_query_context(request_query(request))
    if len(sent) != len(records):
        raise ValueError("Today's extractor used a different number of attempts")
    for recorded, today in zip(records, sent):
        if _without_preference_items(recorded["request"]["kwargs"]) != _without_preference_items(today):
            raise ValueError("Extractor requests differ beyond the revealed-preference schema")
    public = first["request"]
    if context != {
        "constraints": public["constraints"],
        "constraint_evidence": public["constraint_evidence"],
        "revealed_preferences": public["initially_revealed_preferences"],
        "revealed_preference_evidence": public["revealed_preference_evidence"],
        "revealed_preference_exclusion_evidence": public[
            "revealed_preference_exclusion_evidence"
        ],
    } or public["initially_incorporated_preferences"] != public["initially_revealed_preferences"]:
        raise ValueError(f"Re-extracted Q0 differs from {first['episode_id']}")
    return {
        "attempts": len(records),
        "response_sha256": [canonical_sha256(record) for record in records],
        "public_q0_sha256": canonical_sha256({
            "request": public, "initial_environment": first["initial_environment"],
        }),
    }


def build_certificate(output_dir, manifest, requests_by_id, previous):
    output_dir = Path(output_dir)
    policies = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))["policies"]
    episodes, runs = preserved_artifacts(output_dir, policies)
    if not episodes:
        raise ValueError("No preserved episode to certify")
    recorded = configuration_evidence(episodes, runs)
    source_changes = code_evidence(recorded["source_sha256"], previous)
    by_record = {}
    for episode in episodes.values():
        by_record.setdefault(episode["source"]["record_id"], []).append(episode)
    evidence = {
        record_id: q0_evidence(output_dir, requests_by_id[record_id], record_episodes)
        for record_id, record_episodes in sorted(by_record.items())
    }

    def file_hashes(paths):
        return {
            path.relative_to(output_dir).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)
        }

    return seal({
        "schema_version": 1,
        "kind": QUERY_CONTEXT_SCHEMA_EQUIVALENCE,
        "manifest_sha256": sha256(Path(manifest).read_bytes()).hexdigest(),
        "from": recorded,
        "to": {
            "environment_version": environment_version()["sha256"],
            "source_sha256": source_sha256(),
            "policy_snapshot": advisor_policy_snapshot()["sha256"],
        },
        "reason": REASON,
        "allowed_source_changes": source_changes,
        "episodes": file_hashes(episodes),
        "runs": file_hashes(runs),
        "query_context_evidence": evidence,
        "previous_artifacts": {
            name: sha256((output_dir / name).read_bytes()).hexdigest()
            for name in ("status.json", "summary.json")
            if (output_dir / name).exists()
        },
    })


def main(argv=None):
    args = parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    inventory = manifest["source_inventory"]
    split = load_frozen_split(ROOT / inventory["dataset_root"], inventory["split"])
    requests_by_id = {request["source"]["record_id"]: request for request in split["requests"]}
    revision = json.loads(next(
        path for path in sorted((args.output_dir / "episodes").glob("*.json"))
    ).read_text(encoding="utf-8"))["configuration"]["code_revision"]
    certificate = build_certificate(
        args.output_dir, args.manifest, requests_by_id, previous_sources(revision),
    )
    appended = False if args.check else append_certificate(args.output_dir, certificate)
    print(
        f"certificate {certificate['certificate_sha256']} | "
        f"{certificate['from']['environment_version'][:12]} -> {certificate['to']['environment_version'][:12]} | "
        f"episodes={len(certificate['episodes'])} runs={len(certificate['runs'])} | "
        f"{'appended' if appended else 'not appended'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
