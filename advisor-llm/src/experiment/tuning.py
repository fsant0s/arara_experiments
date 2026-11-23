"""Guards for an Advisor-only development tuning cycle.

This is deliberately a provenance guard, not a policy implementation.  It
permits a new Advisor policy to run against already frozen episodes only when
the environment and every shared runtime component remain unchanged.
"""

import ast
import json
from hashlib import sha256
from pathlib import Path
import subprocess

from .artifacts import load_episode, load_run


TUNING_RUN_KIND = "DEVELOPMENT_TUNING_CYCLE"

# This list is read from the committed tuning base, never from HEAD.  It is
# intentionally limited to infrastructure needed to create and assess a
# tuning cycle; it cannot contain policy behaviour.
ADVISOR_ONLY_INFRASTRUCTURE_ALLOWLIST = (
    "scripts/run_experiment.py",
    "scripts/analyze_development_campaign.py",
    # The runner records the policy-model override in each run.  Its code
    # remains inert unless a sealed Advisor-only tuning context supplies one.
    "src/experiment/runner.py",
    "src/experiment/snapshot.py",
    "src/experiment/tuning.py",
    "src/metrics/__init__.py",
    "src/metrics/development_diagnostics.py",
)

# This list is likewise read from the committed tuning base.  A later commit
# may change only these files and still be an Advisor-only policy cycle.
ADVISOR_ONLY_POLICY_ALLOWLIST = (
    "src/advisor/policy/llm_selector.py",
    "src/advisor/policy/guide_specialist.py",
    "src/advisor/policy/public_projections.py",
)


def stable_sha256(value):
    return sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def _read_json(path, label):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read tuning parent {label}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Tuning parent {label} must be an object")
    return value


def _git_output(arguments):
    try:
        return subprocess.run(
            ["git", *arguments],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("Advisor-only tuning requires an available Git repository") from error


def changed_runtime_paths_since(first_revision, second_revision):
    """Return every versioned runtime path changed between two revisions."""
    output = _git_output([
        "diff", "--no-renames", "--name-only", "--diff-filter=ACDMRT", first_revision,
        second_revision, "--", "src", "scripts", "pyproject.toml", "uv.lock",
        ".python-version",
    ])
    return frozenset(path for path in output.splitlines() if path)


def working_tree_is_clean():
    return not _git_output(["status", "--porcelain", "--untracked-files=all"]).strip()


def _git_revision_exists(revision):
    try:
        _git_output(["rev-parse", "--verify", f"{revision}^{{commit}}"])
    except ValueError:
        return False
    return True


def _is_ancestor(ancestor, descendant):
    try:
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", ancestor, descendant],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return True


def _allowlist_from_base(base_revision, name):
    source = _git_output(["show", f"{base_revision}:src/experiment/tuning.py"])
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise ValueError("Tuning base contains invalid guard source") from error
    for statement in tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == name
            for target in statement.targets
        ):
            continue
        try:
            value = ast.literal_eval(statement.value)
        except ValueError as error:
            raise ValueError("Tuning-base allowlists must be literal paths") from error
        if (
            not isinstance(value, (tuple, list))
            or not value
            or not all(isinstance(path, str) and path for path in value)
        ):
            raise ValueError("Tuning-base allowlist is invalid")
        return frozenset(value)
    raise ValueError(f"Tuning base does not define {name}")


def validate_advisor_only_changes(parent_revision, base_revision):
    if not working_tree_is_clean():
        raise ValueError(
            "Advisor-only tuning requires a clean working tree; commit the "
            "policy and runner changes before executing"
        )
    if not _git_revision_exists(base_revision) or not _is_ancestor(parent_revision, base_revision):
        raise ValueError("Tuning base must be a committed descendant of the parent")
    if not _is_ancestor(base_revision, "HEAD"):
        raise ValueError("Tuning base must be an ancestor of HEAD")
    infrastructure_allowlist = _allowlist_from_base(
        base_revision, "ADVISOR_ONLY_INFRASTRUCTURE_ALLOWLIST"
    )
    policy_allowlist = _allowlist_from_base(
        base_revision, "ADVISOR_ONLY_POLICY_ALLOWLIST"
    )
    infrastructure_changes = changed_runtime_paths_since(parent_revision, base_revision)
    # A fresh tuning base can follow earlier, already-reviewed policy cards.
    # The parent-to-base interval is still closed: it may contain only the
    # base's explicit infrastructure or policy paths, never shared runtime.
    disallowed_infrastructure = sorted(
        infrastructure_changes - infrastructure_allowlist - policy_allowlist
    )
    if disallowed_infrastructure:
        raise ValueError(
            "Tuning infrastructure changed shared or environment code: "
            + ", ".join(disallowed_infrastructure)
            + "; run all five policies in a new campaign instead"
        )
    policy_changes = changed_runtime_paths_since(base_revision, "HEAD")
    disallowed_policy = sorted(policy_changes - policy_allowlist)
    if disallowed_policy:
        raise ValueError(
            "Advisor-only tuning changed shared or environment code: "
            + ", ".join(disallowed_policy)
            + "; run all five policies in a new campaign instead"
        )
    return {
        "base_revision": base_revision,
        "infrastructure_paths": sorted(infrastructure_changes),
        "policy_paths": sorted(policy_changes),
    }


def _parent_episode_configuration(parent_episodes_dir, expected_episode_hashes):
    paths = sorted(Path(parent_episodes_dir).glob("*.json"))
    if not paths:
        raise ValueError("Tuning parent contains no frozen episodes")
    actual_hashes = {
        path.resolve(): sha256(path.read_bytes()).hexdigest() for path in paths
    }
    if set(actual_hashes) != set(expected_episode_hashes):
        raise ValueError("Tuning parent episode files differ from its summary")
    for path, expected_hash in expected_episode_hashes.items():
        if actual_hashes[path] != expected_hash:
            raise ValueError("Tuning parent episode hash differs from its summary")
    configurations = [load_episode(path).get("configuration") for path in paths]
    if not all(isinstance(configuration, dict) for configuration in configurations):
        raise ValueError("Tuning parent episode is missing configuration")
    first = configurations[0]
    required = ("code_revision", "source_sha256", "environment_version")
    if any(field not in first for field in required):
        raise ValueError("Tuning parent episode lacks reproducibility identity")
    for configuration in configurations[1:]:
        if any(configuration.get(field) != first.get(field) for field in required):
            raise ValueError("Tuning parent episodes do not share one identity")
    environment = first["environment_version"]
    if not isinstance(environment, dict) or not isinstance(environment.get("sha256"), str):
        raise ValueError("Tuning parent environment_version is invalid")
    if not isinstance(first["code_revision"], str) or first["code_revision"].endswith("+DIRTY"):
        raise ValueError("Tuning parent code revision must be a clean commit")
    return first, len(paths)


def _inventory_hashes(summary, *, key, root, label):
    records = summary.get(key)
    if not isinstance(records, list) or not records:
        raise ValueError(f"Tuning {label} summary has no {key} inventory")
    root = Path(root).resolve()
    expected = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"Tuning {label} {key} inventory is invalid")
        path_value = record.get("path")
        digest = record.get("sha256")
        if not isinstance(path_value, str) or not isinstance(digest, str):
            raise ValueError(f"Tuning {label} {key} inventory lacks a hash")
        recorded = Path(path_value)
        if ".." in recorded.parts:
            raise ValueError(f"Tuning {label} {key} inventory has an invalid path")
        if recorded.is_absolute():
            path = recorded.resolve()
            try:
                path.relative_to(root)
            except ValueError as error:
                raise ValueError(
                    f"Tuning {label} {key} inventory has an invalid path"
                ) from error
        else:
            positions = [
                index for index, part in enumerate(recorded.parts)
                if part == root.name
            ]
            if not positions or positions[-1] == len(recorded.parts) - 1:
                raise ValueError(f"Tuning {label} {key} inventory has an invalid path")
            path = root.joinpath(*recorded.parts[positions[-1] + 1:]).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError(
                f"Tuning {label} {key} inventory has an invalid path"
            ) from error
        if path in expected:
            raise ValueError(f"Tuning {label} {key} inventory has duplicate paths")
        expected[path] = digest
    return expected


def _verify_inventory_files(expected_hashes, root, *, key, label):
    root = Path(root).resolve()
    actual = {
        path.resolve(): sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*.json")
        if path.is_file()
    }
    if set(actual) != set(expected_hashes):
        raise ValueError(f"Tuning {label} {key} files differ from its summary")
    for path, expected_hash in expected_hashes.items():
        if actual[path] != expected_hash:
            raise ValueError(f"Tuning {label} {key} hash differs from its summary")


def load_verified_parent_episodes(parent_dir, *, tuning_context=None):
    """Load parent episodes only after checking the parent's sealed inventory."""
    parent_dir = Path(parent_dir).resolve()
    status = _read_json(parent_dir / "status.json", "status.json")
    if status.get("status") != "COMPLETED":
        raise ValueError("Tuning parent must have COMPLETED status")
    summary_path = parent_dir / "summary.json"
    if status.get("summary", {}).get("sha256") != sha256(summary_path.read_bytes()).hexdigest():
        raise ValueError("Tuning parent summary hash differs from its status")
    summary = _read_json(summary_path, "summary.json")
    if summary.get("artifact_status") != "COMPLETED":
        raise ValueError("Tuning parent summary is not completed")
    if summary.get("comparison_fingerprint") != status.get("comparison_fingerprint"):
        raise ValueError("Tuning parent summary does not match its status")
    episode_hashes = _inventory_hashes(
        summary, key="episodes", root=parent_dir / "episodes", label="parent"
    )
    configuration, episode_count = _parent_episode_configuration(
        parent_dir / "episodes", episode_hashes
    )
    episode_set_sha256 = stable_sha256([
        {
            "path": path.relative_to(parent_dir).as_posix(),
            "sha256": digest,
        }
        for path, digest in sorted(episode_hashes.items())
    ])
    if tuning_context is not None:
        expected = {
            "parent_output_dir": str(parent_dir),
            "parent_comparison_fingerprint": status.get("comparison_fingerprint"),
            "parent_frozen_q0_set_sha256": status.get("frozen_q0_set_sha256"),
            "parent_environment_sha256": configuration["environment_version"]["sha256"],
            "parent_source_sha256": configuration["source_sha256"],
            "parent_code_revision": configuration["code_revision"],
            "parent_episode_count": episode_count,
            "parent_episode_set_sha256": episode_set_sha256,
        }
        if any(tuning_context.get(field) != value for field, value in expected.items()):
            raise ValueError("Tuning cycle parent artifacts differ from its sealed identity")
    return {
        "status": status,
        "summary": summary,
        "episodes": {
            episode["episode_id"]: episode
            for path in sorted((parent_dir / "episodes").glob("*.json"))
            for episode in [load_episode(path)]
        },
        "configuration": configuration,
        "episode_set_sha256": episode_set_sha256,
    }


def load_verified_run_inventory(output_dir, *, label, tuning_context=None):
    """Verify a completed campaign's sealed run inventory before analysis."""
    output_dir = Path(output_dir).resolve()
    status = _read_json(output_dir / "status.json", f"{label} status.json")
    if status.get("status") != "COMPLETED":
        raise ValueError(f"Tuning {label} must have COMPLETED status")
    summary_path = output_dir / "summary.json"
    if status.get("summary", {}).get("sha256") != sha256(summary_path.read_bytes()).hexdigest():
        raise ValueError(f"Tuning {label} summary hash differs from its status")
    summary = _read_json(summary_path, f"{label} summary.json")
    if summary.get("artifact_status") != "COMPLETED":
        raise ValueError(f"Tuning {label} summary is not completed")
    if tuning_context is not None and status.get("tuning") != tuning_context:
        raise ValueError("Tuning cycle status differs from its sealed identity")
    run_hashes = _inventory_hashes(
        summary, key="runs", root=output_dir / "runs", label=label
    )
    _verify_inventory_files(
        run_hashes, output_dir / "runs", key="runs", label=label
    )
    return {
        "status": status,
        "summary": summary,
        "runs": {
            path: load_run(path)
            for path in sorted(run_hashes)
        },
    }


def directory_sha256(directory):
    """Hash every file by relative path and bytes, without following ambiguity."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Tuning recommender ledger is not a directory: {directory}")
    paths = sorted(path for path in directory.rglob("*") if path.is_file())
    if not paths:
        raise ValueError(f"Tuning recommender ledger is empty: {directory}")
    digest = sha256()
    for path in paths:
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_advisor_only_tuning_context(
    *,
    parent_dir,
    output_dir,
    manifest_sha256,
    policies,
    frozen_episodes_dir,
    frozen_q0_dir,
    recommender_response_ledger,
    cycle,
    base_revision,
    llm_mode,
    llm_response_dir,
    current_environment_sha256,
    advisor_policy_model=None,
):
    """Validate the parent and return metadata sealed into the child root."""
    if policies != ["LLM_ADVISOR_POLICY"]:
        raise ValueError(
            "Advisor-only tuning requires exactly --policies LLM_ADVISOR_POLICY"
        )
    if not isinstance(cycle, int) or isinstance(cycle, bool) or cycle < 1:
        raise ValueError("Advisor-only tuning requires --tuning-cycle >= 1")
    if not isinstance(base_revision, str) or not base_revision:
        raise ValueError("Advisor-only tuning requires --tuning-base-revision")
    if frozen_q0_dir is not None:
        raise ValueError(
            "Advisor-only tuning reuses frozen episodes and cannot accept --frozen-q0-dir"
        )
    parent_dir = Path(parent_dir)
    output_dir = Path(output_dir)
    parent_episodes_dir = parent_dir / "episodes"
    if frozen_episodes_dir is None or Path(frozen_episodes_dir).resolve() != parent_episodes_dir.resolve():
        raise ValueError(
            "Advisor-only tuning requires --frozen-episodes-dir "
            "<tuning-parent-dir>/episodes"
        )
    if output_dir.resolve() == parent_dir.resolve():
        raise ValueError("Advisor-only tuning requires a new output directory")
    if llm_mode != "record":
        raise ValueError("Advisor-only tuning requires --llm-mode record")
    if advisor_policy_model is not None and (
        not isinstance(advisor_policy_model, str) or not advisor_policy_model
    ):
        raise ValueError("Advisor-only tuning policy model must be a non-empty string")
    if llm_response_dir is None or Path(llm_response_dir).resolve() != (output_dir / "llm_responses").resolve():
        raise ValueError(
            "Advisor-only tuning responses must use <output-dir>/llm_responses"
        )
    parent_ledger = parent_dir / "recommender_ledger"
    if recommender_response_ledger is None:
        raise ValueError(
            "Advisor-only tuning requires --recommender-response-ledger as "
            "a copy of the parent ledger"
        )
    child_ledger = Path(recommender_response_ledger)
    expected_child_ledger = output_dir / "recommender_ledger"
    if child_ledger.resolve() != expected_child_ledger.resolve():
        raise ValueError(
            "Advisor-only tuning ledger must be <output-dir>/recommender_ledger"
        )
    parent_ledger_sha256 = directory_sha256(parent_ledger)

    status = _read_json(parent_dir / "status.json", "status.json")
    if status.get("status") != "COMPLETED":
        raise ValueError("Tuning parent must have COMPLETED status")
    parent_manifest = status.get("manifest", {})
    if parent_manifest.get("sha256") != manifest_sha256:
        raise ValueError("Advisor-only tuning manifest differs from its parent")
    comparison_fingerprint = status.get("comparison_fingerprint")
    frozen_q0_set_sha256 = status.get("frozen_q0_set_sha256")
    if not isinstance(comparison_fingerprint, str) or not isinstance(frozen_q0_set_sha256, str):
        raise ValueError("Tuning parent lacks its comparison or frozen-Q0 identity")

    summary = _read_json(parent_dir / "summary.json", "summary.json")
    summary_record = status.get("summary", {})
    if summary_record.get("sha256") != sha256((parent_dir / "summary.json").read_bytes()).hexdigest():
        raise ValueError("Tuning parent summary hash differs from its status")
    if summary.get("comparison_fingerprint") != comparison_fingerprint:
        raise ValueError("Tuning parent summary does not match its status")
    if "LLM_ADVISOR_POLICY" not in summary.get("policies", []):
        raise ValueError("Tuning parent did not run LLM_ADVISOR_POLICY")

    parent_episode_hashes = _inventory_hashes(
        summary, key="episodes", root=parent_dir / "episodes", label="parent"
    )
    configuration, episode_count = _parent_episode_configuration(
        parent_episodes_dir, parent_episode_hashes
    )
    parent_environment_sha256 = configuration["environment_version"]["sha256"]
    if parent_environment_sha256 != current_environment_sha256:
        raise ValueError(
            "Advisor-only tuning environment_version differs from its parent; "
            "run all five policies in a new campaign instead"
        )
    changes = validate_advisor_only_changes(
        configuration["code_revision"], base_revision
    )
    context = {
        "run_kind": TUNING_RUN_KIND,
        "cycle": cycle,
        "parent_output_dir": str(parent_dir.resolve()),
        "parent_comparison_fingerprint": comparison_fingerprint,
        "parent_frozen_q0_set_sha256": frozen_q0_set_sha256,
        "parent_environment_sha256": parent_environment_sha256,
        "parent_source_sha256": configuration["source_sha256"],
        "parent_code_revision": configuration["code_revision"],
        "parent_episode_count": episode_count,
        "parent_episode_set_sha256": stable_sha256([
            {
                "path": path.relative_to(parent_dir.resolve()).as_posix(),
                "sha256": digest,
            }
            for path, digest in sorted(parent_episode_hashes.items())
        ]),
        "parent_recommender_ledger_sha256": parent_ledger_sha256,
        "tuning_base_revision": changes["base_revision"],
        "infrastructure_paths_at_base": changes["infrastructure_paths"],
        "policy_paths_after_base": changes["policy_paths"],
        "advisor_policy_model": advisor_policy_model,
    }
    existing_status_path = output_dir / "status.json"
    if existing_status_path.exists():
        previous = _read_json(existing_status_path, "child status.json").get("tuning")
        if not isinstance(previous, dict):
            raise ValueError("Advisor-only tuning output lacks its original tuning identity")
        identity_fields = (
            "run_kind", "cycle", "parent_output_dir",
            "parent_comparison_fingerprint", "parent_frozen_q0_set_sha256",
            "parent_environment_sha256", "parent_source_sha256",
            "parent_code_revision", "parent_episode_set_sha256",
            "parent_recommender_ledger_sha256", "tuning_base_revision",
            "advisor_policy_model",
        )
        if any(previous.get(field) != context.get(field) for field in identity_fields):
            raise ValueError("Advisor-only tuning output is bound to a different parent")
        return context
    if directory_sha256(child_ledger) != parent_ledger_sha256:
        raise ValueError(
            "Advisor-only tuning ledger is not an exact copy of the parent ledger"
        )
    return context
