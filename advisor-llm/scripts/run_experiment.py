import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from completion import (
    LlmCreditExhaustedError,
    llm_response_scope,
    use_llm_response_store,
    usage_cost_totals,
)
from advisor.context.books.knowledge import use_google_books_response_store
from config import (
    LLM_PROVIDER_NAMES,
    USER_BEHAVIOR_PARAMETERS,
    configure_advisor_decision_provider,
    configure_llm_provider,
    user_behavior_parameters,
)
from experiment import load_episode, load_run
from experiment.preparation import (
    EpisodePreparationError,
    prepare_episode,
    replicate_episode,
    write_prepared_episode,
)
from experiment.runner import (
    BUILTIN_POLICIES,
    LLM_ADVISOR_POLICY,
    advisor_architecture_for_condition,
    execute_condition_file,
    with_user_behavior,
)
from experiment.recommender_ledger import RecommenderResponseLedger
from experiment.environment_equivalence import (
    as_recorded,
    applicable_certificate,
    certifies,
    load_certificates,
    without_identities,
)
from experiment.snapshot import (
    advisor_policy_snapshot,
    configuration_snapshot,
    environment_version,
    source_sha256,
)
from experiment.frozen_q0 import Q0_REVIEW_MODES, artifact_name, load_approved_q0_set, q0_hashes
from experiment.tuning import build_advisor_only_tuning_context
from experiment.trace import print_trace
from user import attention_request_key, attention_stratum_for_seed
from metrics import (
    calculate_condition_metrics,
    calculate_paired_policy_metrics,
    calculate_run_metrics,
)

from create_episode import (
    find_request,
    request_history,
    request_profile_id,
    request_query,
    response_scope as preparation_response_scope,
)
from dataset import (
    SPLITS,
    frozen_profile_inventory,
    load_frozen_split,
    load_profile_history_records,
)
from run_episode import response_scope as execution_response_scope


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Prepare paired episodes from an experimental manifest and run "
            "them under the selected policies."
        )
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--requests",
        type=Path,
        help="Curated request inventory. Defaults to source_inventory.path.",
    )
    parser.add_argument(
        "--profile-histories",
        type=Path,
        help="Profile-history inventory. Defaults to the manifest when present.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help="Frozen source directory. Defaults to source_inventory.dataset_root.",
    )
    parser.add_argument(
        "--split",
        choices=SPLITS,
        help="Frozen split. Defaults to source_inventory.split.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--tuning-parent-dir",
        type=Path,
        help=(
            "Completed five-policy campaign whose frozen episodes are reused "
            "for an Advisor-only development tuning cycle."
        ),
    )
    parser.add_argument(
        "--tuning-cycle",
        type=int,
        help="Positive sequential identifier required with --tuning-parent-dir.",
    )
    parser.add_argument(
        "--tuning-base-revision",
        help=(
            "Committed, reviewed tuning-infrastructure base. Changes after it "
            "may only touch the Advisor policy allowlist frozen in that commit."
        ),
    )
    parser.add_argument(
        "--tuning-policy-model",
        help=(
            "Optional model override for only the Advisor Planner and Guide "
            "during a sealed Advisor-only tuning cycle."
        ),
    )
    parser.add_argument(
        "--frozen-episodes-dir",
        type=Path,
        help=(
            "Prepared episodes to execute unchanged; supply again with --resume "
            "to retry runs without preparing a new environment."
        ),
    )
    parser.add_argument(
        "--frozen-q0-dir",
        type=Path,
        help="Directory of human-approved Q0 artifacts; disables live Q0 extraction.",
    )
    parser.add_argument(
        "--llm-provider",
        choices=LLM_PROVIDER_NAMES,
        default="openrouter",
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        required=True,
        choices=BUILTIN_POLICIES,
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
    parser.add_argument(
        "--advisor-llm-provider",
        choices=LLM_PROVIDER_NAMES,
        help=(
            "Provider for the Advisor's Planner, Guide and Item Detail tasks; "
            "preparation and Query keep --llm-provider."
        ),
    )
    parser.add_argument(
        "--accept-frozen-environment-change",
        action="store_true",
        help=(
            "Execute frozen episodes although today's environment hash differs "
            "(for example after a provider change); recorded in status and summary."
        ),
    )
    parser.add_argument(
        "--accept-frozen-q0-source-change",
        action="store_true",
        help=(
            "Use frozen Q0 artifacts extracted under an earlier source revision "
            "when their manifest, environment version and review mode still "
            "match; recorded in status and summary."
        ),
    )
    parser.add_argument(
        "--user-behavior-from-config",
        action="store_true",
        help=(
            "Execute frozen episodes under config.USER_BEHAVIOR_PARAMETERS "
            "instead of the User behavior frozen at preparation."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--keep-changed-runs",
        action="store_true",
        help=(
            "With --resume, keep existing runs written under a different code or "
            "policy configuration and execute only the missing runs with the "
            "current one; each kept run is recorded in status and summary."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print the live session trace and action details for each run.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help=(
            "Validate the manifest and its inputs offline, print the plan, and "
            "stop before preparing any episode or writing --output-dir."
        ),
    )
    return parser.parse_args(argv)


def load_manifest(path):
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load manifest: {error}") from error

    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    if manifest.get("schema_version") != 1:
        raise ValueError("manifest.schema_version must be 1")
    selection = manifest.get("selection")
    if not isinstance(selection, dict):
        raise ValueError("manifest.selection must be an object")
    record_ids = selection.get("record_ids")
    if (
        not isinstance(record_ids, list)
        or not record_ids
        or not all(isinstance(record_id, str) and record_id for record_id in record_ids)
        or len(set(record_ids)) != len(record_ids)
    ):
        raise ValueError("manifest.selection.record_ids must be unique strings")
    if selection.get("records") != len(record_ids):
        raise ValueError("manifest.selection.records must match record_ids")

    replications = manifest.get("replications")
    if not isinstance(replications, dict):
        raise ValueError("manifest.replications must be an object")
    seeds = replications.get("seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or not all(isinstance(seed, int) and not isinstance(seed, bool) for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("manifest.replications.seeds must be unique integers")
    if replications.get("count") != len(seeds):
        raise ValueError("manifest.replications.count must match seeds")
    if manifest.get("planned_episodes") != len(record_ids) * len(seeds):
        raise ValueError(
            "manifest.planned_episodes must equal record_ids × replication seeds"
        )

    inventory = manifest.get("source_inventory")
    if not isinstance(inventory, dict) or not isinstance(inventory.get("path"), str):
        raise ValueError("manifest.source_inventory.path must be a string")
    return manifest




def requests_path(manifest, override):
    if override is not None:
        return Path(override)
    inventory_path = Path(manifest["source_inventory"]["path"])
    if inventory_path.is_absolute() or ".." in inventory_path.parts:
        raise ValueError("manifest.source_inventory.path must be project-relative")
    return ROOT / inventory_path


def profile_histories_path(manifest, override):
    if override is not None:
        return Path(override)
    inventory = manifest.get("profile_history_inventory")
    if inventory is None:
        return None
    if not isinstance(inventory, dict) or not isinstance(inventory.get("path"), str):
        raise ValueError("manifest.profile_history_inventory.path must be a string")
    inventory_path = Path(inventory["path"])
    if inventory_path.is_absolute() or ".." in inventory_path.parts:
        raise ValueError(
            "manifest.profile_history_inventory.path must be project-relative"
        )
    return ROOT / inventory_path


def frozen_split_location(manifest, root_override, split_override):
    inventory = manifest["source_inventory"]
    if "dataset_root" not in inventory:
        if root_override is not None or split_override is not None:
            raise ValueError(
                "--dataset-root and --split require a manifest created from a frozen split"
            )
        return None, None
    root = Path(inventory["dataset_root"])
    if root.is_absolute() or ".." in root.parts:
        raise ValueError("manifest.source_inventory.dataset_root must be project-relative")
    return (
        Path(root_override) if root_override is not None else ROOT / root,
        split_override or inventory["split"],
    )


def file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def terminal_preparation_failure_path(output_dir, request):
    source = request["source"]
    key = stable_sha256({
        "dataset": source["dataset"],
        "record_id": source["record_id"],
    })
    return Path(output_dir) / "preparation_failures" / f"{key}.json"


def _load_terminal_preparation_failure(path, *, request, manifest_hash):
    try:
        failure = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read terminal preparation failure {path}: {error}") from error
    source = request["source"]
    expected = {
        "classification": "SEMANTIC_Q0",
        "record_id": source["record_id"],
        "source": source,
        "manifest_sha256": manifest_hash,
        "environment_version_sha256": environment_version()["sha256"],
        "source_sha256": source_sha256(),
    }
    if any(failure.get(field) != value for field, value in expected.items()):
        raise ValueError(
            "Terminal Q0 preparation failure does not match the current "
            "reproducibility snapshot; use a new output directory"
        )
    return failure


def _terminal_preparation_failure_record(
    *, request, seed, replication_id, manifest_hash, error,
):
    return {
        "schema_version": 1,
        "classification": "SEMANTIC_Q0",
        "record_id": request["source"]["record_id"],
        "source": request["source"],
        "manifest_sha256": manifest_hash,
        "environment_version_sha256": environment_version()["sha256"],
        "source_sha256": source_sha256(),
        "seed": seed,
        "replication_id": replication_id,
        "type": error.error_type,
        "message": str(error),
        "usage": error.usage,
    }


def validate_inventory(manifest, path):
    expected_hash = manifest["source_inventory"].get("sha256")
    if expected_hash is not None and file_sha256(path) != expected_hash:
        raise ValueError("Request inventory does not match manifest.source_inventory.sha256")


def validate_profile_histories(manifest, path):
    inventory = manifest.get("profile_history_inventory")
    if inventory is None:
        return
    if path is None:
        raise ValueError("Profile-history inventory is required by the manifest")
    expected_hash = inventory.get("sha256")
    if expected_hash is not None and file_sha256(path) != expected_hash:
        raise ValueError(
            "Profile-history inventory does not match "
            "manifest.profile_history_inventory.sha256"
        )


def validate_frozen_split(manifest, frozen_split):
    inventory = manifest["source_inventory"]
    if manifest.get("dataset") != frozen_split["dataset"]:
        raise ValueError("manifest.dataset does not match the frozen split source")
    if inventory.get("sha256") != frozen_split["sha256"]:
        raise ValueError("Frozen split does not match manifest.source_inventory.sha256")
    record_ids = manifest["selection"]["record_ids"]
    split_ids = [request["source"]["record_id"] for request in frozen_split["requests"]]
    missing = [record_id for record_id in record_ids if record_id not in split_ids]
    if missing:
        raise ValueError(f"Manifest record_ids are not in the frozen split: {missing}")
    if (
        manifest["selection"].get("method") == "complete_frozen_split"
        and record_ids != split_ids
    ):
        raise ValueError(
            "A complete_frozen_split manifest must list every split request in file order"
        )
    if inventory.get("profiles") != frozen_profile_inventory(frozen_split, record_ids):
        raise ValueError("Frozen profiles do not match manifest.source_inventory.profiles")


def episode_name(request, seed, replication_id):
    source = request["source"]
    identity = json.dumps(
        {
            "dataset": source["dataset"],
            "record_id": source["record_id"],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return (
        f"episode_{sha256(identity.encode('utf-8')).hexdigest()}_"
        f"seed{seed}_rep{replication_id}.json"
    )


def episode_id(request, replication_id):
    source = request["source"]
    return f"{source['dataset'].lower()}-{source['record_id']}-rep-{replication_id}"


def validate_resumed_episode(
    episode,
    request,
    seed,
    replication_id,
    *,
    certificate=None,
    relative_path=None,
    file_sha256_value=None,
):
    source = request["source"]
    if episode["episode_id"] != episode_id(request, replication_id):
        raise ValueError("Existing episode does not match the requested replication")
    if episode["source"]["dataset"] != source["dataset"]:
        raise ValueError("Existing episode does not match the requested dataset")
    if episode["source"]["record_id"] != source["record_id"]:
        raise ValueError("Existing episode does not match the requested record")
    if episode["replication"]["seed"] != seed:
        raise ValueError("Existing episode does not match the requested seed")
    if episode["replication"]["replication_id"] != replication_id:
        raise ValueError("Existing episode does not match the requested replication")
    if "preparation_usage" not in episode:
        raise ValueError("Existing episode is missing preparation_usage")
    configuration = episode["configuration"]
    if not {"working_tree_sha256", "source_sha256", "environment_version"} <= set(configuration):
        raise ValueError(
            "Existing episode predates the reproducibility snapshot; "
            "prepare a new episode instead of resuming it"
        )
    expected_configuration = configuration_snapshot(
        configuration["models"],
        code_revision=configuration["code_revision"],
        behavior_parameters=configuration["parameters"]["user_behavior"],
    )
    if _same_execution_configuration(configuration, expected_configuration):
        return None
    if certifies(
        certificate, "episodes", relative_path, file_sha256_value, configuration,
    ) and without_identities(configuration) == without_identities(expected_configuration):
        return {"certified_equivalence": certificate["certificate_sha256"]}
    raise ValueError(
        "Existing episode does not match the current reproducibility "
        "snapshot; use a new output directory"
    )


def validate_frozen_episode(
    episode, request, seed, replication_id, accept_environment_change=False,
):
    source = request["source"]
    if episode["episode_id"] != episode_id(request, replication_id):
        raise ValueError("Frozen episode does not match the requested replication")
    if episode["source"].get("dataset") != source["dataset"]:
        raise ValueError("Frozen episode does not match the requested dataset")
    if episode["source"].get("record_id") != source["record_id"]:
        raise ValueError("Frozen episode does not match the requested record")
    if episode["replication"]["seed"] != seed:
        raise ValueError("Frozen episode does not match the requested seed")
    if "preparation_usage" not in episode:
        raise ValueError("Frozen episode is missing preparation_usage")
    # A frozen Q0 is reusable only under the environment that produced it.
    expected = environment_version(
        advisor_model=episode["configuration"]["models"].get("ADVISOR")
    )
    if (
        episode["configuration"]["environment_version"].get("sha256") != expected["sha256"]
        and not accept_environment_change
    ):
        raise ValueError(
            "Frozen episode environment_version differs from the current "
            "environment; prepare a new Q0"
        )


def validate_frozen_environment(episode, frozen_episode):
    for field in ("source", "request", "initial_environment"):
        if episode[field] != frozen_episode[field]:
            raise ValueError(
                "Replications of one request must share the same frozen "
                f"{field}; use a new output directory"
            )


def validate_resumed_run(
    run,
    episode,
    policy,
    *,
    certificate=None,
    relative_path=None,
    file_sha256_value=None,
    advisor_policy_model=None,
    accept_configuration_change=False,
):
    if run["episode_id"] != episode["episode_id"]:
        raise ValueError("Existing run does not match its prepared episode")
    if run["condition"] != policy:
        raise ValueError("Existing run does not match the requested policy")
    expected_configuration = configuration_snapshot(
        episode["configuration"]["models"],
        policy=policy,
        advisor_architecture=advisor_architecture_for_condition(policy),
        advisor_policy_task_models=(
            {"selector": advisor_policy_model, "guide_specialist": advisor_policy_model}
            if advisor_policy_model is not None else None
        ),
        behavior_parameters=episode["configuration"]["parameters"][
            "user_behavior"
        ],
        # A run executes against the canonical environment already frozen in
        # its episode. Rebuilding this value from today's snapshot would turn
        # a representational snapshot migration into a false configuration
        # mismatch on resume.
        frozen_environment_version=episode["configuration"][
            "environment_version"
        ],
    )
    if _same_execution_configuration(run.get("configuration"), expected_configuration):
        return None
    if certifies(
        certificate, "runs", relative_path, file_sha256_value, run.get("configuration", {}),
    ) and without_identities(run["configuration"]) == without_identities(expected_configuration):
        return {"certified_equivalence": certificate["certificate_sha256"]}
    if accept_configuration_change:
        return {
            "kept_changed_run": {
                "run_source_sha256": (run.get("configuration") or {}).get("source_sha256"),
                "current_source_sha256": expected_configuration.get("source_sha256"),
            },
        }
    raise ValueError(
        "Existing run does not match the current reproducibility snapshot; "
        "use a new output directory"
    )


def frozen_q0_source_binding(frozen_q0_dir, requests, accept_source_change):
    """Return the source hash frozen Q0 artifacts must carry, and the change record.

    A Q0 depends on the environment, not on Advisor or session code. When the
    change is accepted, artifacts extracted under one earlier source revision
    are used unchanged; manifest, environment and review mode are still checked.
    """
    current = source_sha256()
    if not accept_source_change:
        return current, None
    recorded = set()
    for request in requests:
        path = Path(frozen_q0_dir) / artifact_name(request["source"])
        try:
            recorded.add(json.loads(path.read_text(encoding="utf-8")).get("source_sha256"))
        except (OSError, json.JSONDecodeError):
            continue
    if not recorded or recorded == {current}:
        return current, None
    if len(recorded) != 1:
        raise ValueError("Frozen Q0 artifacts must share one recorded source revision")
    (recorded_source,) = recorded
    return recorded_source, {
        "recorded_source_sha256": recorded_source,
        "current_source_sha256": current,
        "scope": (
            "The frozen Q0 artifacts were extracted under an earlier source "
            "revision with the same manifest, environment version and review "
            "mode; they are used unchanged."
        ),
    }


def _same_execution_configuration(actual, expected):
    return (
        _same_static_configuration(actual, expected)
        and actual.get("source_sha256") == expected.get("source_sha256")
    )


def _same_static_configuration(actual, expected):
    if not isinstance(actual, dict):
        return False
    # Artifacts are JSON.  A snapshot reconstructed in memory can contain
    # tuples (for example FEATURE_DOMAINS), which JSON faithfully records as
    # lists.  Compare the artifact representation, not Python container types.
    actual_environment = as_recorded(actual.get("environment_version"))
    expected_environment = as_recorded(expected.get("environment_version"))
    return (
        actual.get("models") == expected.get("models")
        and as_recorded(actual.get("parameters")) == as_recorded(expected.get("parameters"))
        and actual_environment == expected_environment
        and actual.get("policy") == expected.get("policy")
        and actual.get("policy_configuration") == expected.get("policy_configuration")
    )
def usage_total(usages):
    fields = (
        "llm_call_count",
        "llm_total_tokens",
        "llm_duration_seconds",
        "llm_cost_usd",
        "llm_input_cost_usd",
        "llm_output_cost_usd",
        "llm_total_cost_usd",
        "cache_hit_count",
        "cache_miss_count",
    )
    total = {}
    for field in fields:
        values = [usage.get(field) for usage in usages]
        total[field] = sum(values) if all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in values
        ) else None
    for field in ("llm_by_actor", "llm_by_task", "llm_by_model"):
        groups = {}
        for usage in usages:
            for name, values in usage.get(field, {}).items():
                if not isinstance(values, dict):
                    continue
                target = groups.setdefault(name, {})
                for metric, value in values.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        target[metric] = target.get(metric, 0) + value
        total[field] = groups
    return total


def usage_message(usage):
    cost = usage.get("llm_cost_usd")
    cost_text = (
        f"${cost:.6f}"
        if isinstance(cost, (int, float)) and not isinstance(cost, bool)
        else "unreported"
    )
    return (
        f"calls={usage.get('llm_call_count', 'unreported')} | "
        f"tokens={usage.get('llm_total_tokens', 'unreported')} | "
        f"cost={cost_text}"
    )


def run_message(run):
    message = (
        f"status={run['terminal_status']} | "
        f"{usage_message(run['usage']['condition_execution'])}"
    )
    lazy_environment = run["usage"].get("shared_lazy_environment", {})
    if lazy_environment.get("llm_call_count", 0):
        message += f" | shared_lazy_environment: {usage_message(lazy_environment)}"
    return message


def paired_rerun_required(run):
    """Return whether an ERROR must restart every arm of its frozen episode."""
    failure = run.get("final_state", {}).get("technical_failure", {})
    return bool(
        run.get("terminal_status") == "ERROR"
        and isinstance(failure, dict)
        and failure.get("paired_rerun_required")
    )


def policy_message(metrics):
    runs = metrics["run_metrics"]
    calls = sum(
        item["llm_call_count"]
        for item in runs
        if isinstance(item["llm_call_count"], int)
    )
    modeled_cost = sum(
        item["modeled_policy_cost_usd"]
        for item in runs
        if isinstance(item["modeled_policy_cost_usd"], (int, float))
    )
    paid_cost = sum(
        item["actually_paid_cost_usd"]
        for item in runs
        if isinstance(item["actually_paid_cost_usd"], (int, float))
    )
    shared_lazy_environment_cost = sum(
        item.get("shared_lazy_environment_cost_usd", 0.0)
        for item in runs
        if isinstance(item.get("shared_lazy_environment_cost_usd"), (int, float))
    )
    completion = metrics["choice_completion_rate"]
    completion_text = (
        f"{completion:.3f}"
        if isinstance(completion, (int, float))
        else "unreported"
    )
    return (
        f"runs={metrics['session_count']} | completion={completion_text} | "
        f"errors={metrics['technical_error_count']} | calls={calls} | "
        f"policy_cost=${modeled_cost:.6f} | "
        f"shared_lazy_environment_cost=${shared_lazy_environment_cost:.6f} | "
        f"physical_receipt=${paid_cost:.6f}"
    )


def write_summary(path, summary, overwrite):
    if path.exists() and not overwrite:
        raise FileExistsError(f"Experiment summary already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, summary)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def stable_sha256(value):
    return sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def validate_tuning_output_identity(status_path, tuning_context):
    """Prevent a tuning root from being resumed as an ordinary experiment."""
    status_path = Path(status_path)
    if not status_path.exists():
        return
    existing_status = json.loads(status_path.read_text(encoding="utf-8"))
    existing_tuning = existing_status.get("tuning")
    if existing_tuning is not None:
        if tuning_context is None:
            raise ValueError(
                "This output directory is an Advisor-only tuning cycle and "
                "requires its original tuning arguments"
            )
        if existing_tuning != tuning_context:
            raise ValueError(
                "This output directory is bound to a different Advisor-only "
                "tuning identity"
            )
    elif tuning_context is not None:
        raise ValueError(
            "Advisor-only tuning requires a new output directory or one "
            "already bound to the same tuning identity"
        )


def comparison_fingerprint(manifest_hash, request_hash, profile_history_hash, episodes):
    configurations = []
    for episode in episodes:
        configuration = episode.get("configuration", {})
        configurations.append({
            "models": configuration.get("models"),
            "parameters": configuration.get("parameters"),
            "environment_version": configuration.get("environment_version"),
            "policy_configuration": configuration.get("policy_configuration"),
            "code_revision": configuration.get("code_revision"),
            "source_sha256": configuration.get("source_sha256"),
        })
    return stable_sha256({
        "manifest_sha256": manifest_hash,
        "request_inventory_sha256": request_hash,
        "profile_history_inventory_sha256": profile_history_hash,
        "episode_configurations": configurations,
    })


def canonical_profile_access_summary(runs):
    totals = {}
    for run in runs:
        for operation, count in calculate_run_metrics(run).get(
            "canonical_profile_access_counts", {}
        ).items():
            totals[operation] = totals.get(operation, 0) + count
    return dict(sorted(totals.items()))


def load_experiment_inputs(
    manifest,
    *,
    requests_path_value=None,
    profile_histories_path_value=None,
    dataset_root_value=None,
    split_value=None,
):
    """Validate the manifest against its request and profile inputs."""
    if dataset_root_value is None:
        validate_inventory(manifest, requests_path_value)
        validate_profile_histories(manifest, profile_histories_path_value)
        history_records = (
            load_profile_history_records(profile_histories_path_value)
            if profile_histories_path_value is not None
            else None
        )
        requests_by_id = None
        request_inventory = {
            "path": str(requests_path_value),
            "sha256": file_sha256(requests_path_value),
        }
        profile_inventory = (
            None
            if profile_histories_path_value is None
            else {
                "path": str(profile_histories_path_value),
                "sha256": file_sha256(profile_histories_path_value),
            }
        )
    else:
        frozen_split = load_frozen_split(dataset_root_value, split_value)
        validate_frozen_split(manifest, frozen_split)
        history_records = frozen_split["history_records"]
        requests_by_id = {
            request["source"]["record_id"]: request
            for request in frozen_split["requests"]
        }
        request_inventory = {
            "dataset_root": frozen_split["dataset_root"],
            "split": frozen_split["split"],
            "path": frozen_split["path"],
            "sha256": frozen_split["sha256"],
        }
        profiles = frozen_profile_inventory(
            frozen_split, manifest["selection"]["record_ids"]
        )
        profile_inventory = {"profiles": profiles, "sha256": stable_sha256(profiles)}

    return {
        "history_records": history_records,
        "requests_by_id": requests_by_id,
        "request_inventory": request_inventory,
        "profile_inventory": profile_inventory,
    }


def preflight_lines(manifest, inputs, policies):
    record_ids = manifest["selection"]["record_ids"]
    request_inventory = inputs["request_inventory"]
    profile_inventory = inputs["profile_inventory"]
    if profile_inventory is None:
        profiles = "none"
    elif "profiles" in profile_inventory:
        profiles = (
            f"{len(profile_inventory['profiles'])} used "
            f"(sha256 {profile_inventory['sha256']})"
        )
    else:
        profiles = f"{profile_inventory['path']} (sha256 {profile_inventory['sha256']})"
    return [
        "PREFLIGHT OK: offline validation only; no episode was prepared.",
        f"dataset: {manifest['dataset']} | phase: {manifest.get('phase')}",
        f"inventory: {request_inventory['path']} (sha256 {request_inventory['sha256']})",
        f"profiles: {profiles}",
        f"requests: {len(record_ids)} | seeds: {manifest['replications']['seeds']}",
        f"episodes: {manifest['planned_episodes']} | "
        f"runs: {manifest['planned_episodes'] * len(policies)} ({', '.join(policies)})",
    ]


def run_experiment(
    *,
    manifest_path,
    requests_path_value=None,
    output_dir,
    policies,
    llm_mode,
    llm_response_dir,
    resume,
    overwrite,
    profile_histories_path_value=None,
    dataset_root_value=None,
    split_value=None,
    trace=False,
    recommender_response_ledger=None,
    frozen_episodes_dir=None,
    frozen_q0_dir=None,
    tuning_context=None,
    user_behavior_override=None,
    accept_frozen_environment_change=False,
    keep_changed_runs=False,
    accept_frozen_q0_source_change=False,
):
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    if not policies or len(set(policies)) != len(policies):
        raise ValueError("policies must contain unique registered policy identifiers")
    if any(policy not in BUILTIN_POLICIES for policy in policies):
        raise ValueError("policies must contain registered policy identifiers")
    if resume and overwrite:
        raise ValueError("--resume and --overwrite cannot be used together")
    if keep_changed_runs and not resume:
        raise ValueError("--keep-changed-runs requires --resume")
    if accept_frozen_q0_source_change and frozen_q0_dir is None:
        raise ValueError("--accept-frozen-q0-source-change requires --frozen-q0-dir")
    frozen_episodes_dir = (
        None if frozen_episodes_dir is None else Path(frozen_episodes_dir)
    )
    frozen_q0_dir = None if frozen_q0_dir is None else Path(frozen_q0_dir)
    if frozen_q0_dir is not None and frozen_episodes_dir is not None:
        raise ValueError("--frozen-q0-dir is incompatible with --frozen-episodes-dir")
    if tuning_context is not None and policies != [LLM_ADVISOR_POLICY]:
        raise ValueError(
            "Advisor-only tuning requires exactly --policies LLM_ADVISOR_POLICY"
        )
    if tuning_context is not None and (
        frozen_q0_dir is not None or frozen_episodes_dir is None
    ):
        raise ValueError(
            "Advisor-only tuning requires frozen episodes only, without --frozen-q0-dir"
        )
    advisor_policy_model = (
        tuning_context.get("advisor_policy_model")
        if tuning_context is not None else None
    )
    manifest = load_manifest(manifest_path)
    inputs = load_experiment_inputs(
        manifest,
        requests_path_value=requests_path_value,
        profile_histories_path_value=profile_histories_path_value,
        dataset_root_value=dataset_root_value,
        split_value=split_value,
    )
    history_records = inputs["history_records"]
    requests_by_id = inputs["requests_by_id"]
    request_inventory = inputs["request_inventory"]
    profile_inventory = inputs["profile_inventory"]
    summary_path = output_dir / "summary.json"
    status_path = output_dir / "status.json"
    if summary_path.exists() and not (overwrite or resume):
        raise FileExistsError(f"Experiment summary already exists: {summary_path}")
    validate_tuning_output_identity(status_path, tuning_context)
    if user_behavior_override is not None:
        if frozen_episodes_dir is None:
            raise ValueError("A User behavior override requires --frozen-episodes-dir")
        if tuning_context is not None:
            raise ValueError("A User behavior override is invalid in an Advisor-only tuning cycle")
        user_behavior_override = user_behavior_parameters(user_behavior_override)
    frozen_environment_change = None
    if accept_frozen_environment_change:
        if frozen_episodes_dir is None:
            raise ValueError(
                "Accepting a frozen environment change requires --frozen-episodes-dir"
            )
        if tuning_context is not None:
            raise ValueError(
                "Accepting a frozen environment change is invalid in an Advisor-only tuning cycle"
            )
        frozen_environment_change = {
            "current_environment_sha256": environment_version()["sha256"],
            "scope": (
                "The frozen initial environment is executed unchanged; Books, "
                "Recommender responses and Query contexts prepared during "
                "execution use the current configuration."
            ),
        }
    if status_path.exists():
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if existing.get("user_behavior_override") != user_behavior_override:
            raise ValueError(
                "This output directory is bound to a different User behavior override"
            )
        if existing.get("frozen_environment_change") != frozen_environment_change:
            raise ValueError(
                "This output directory is bound to a different frozen environment change"
            )

    response_dir = llm_response_dir
    if llm_mode == "record" and response_dir is None:
        response_dir = output_dir / "llm_responses"
    query_cache_dir = None if frozen_q0_dir is not None else output_dir / "query_context_cache"
    response_ledger = (
        RecommenderResponseLedger(recommender_response_ledger)
        if recommender_response_ledger is not None
        else None
    )

    preparation_usages = []
    runs_by_policy = {policy: [] for policy in policies}
    episode_outputs = []
    preparation_failures = []
    terminal_preparation_failures = []
    run_failures = []
    excluded_episodes = []
    paired_rerun_episodes = []
    certified_equivalences = []
    kept_changed_runs = []
    # Preserved artifacts from another version are accepted only through a
    # certificate issued for exactly today's environment, source and policy.
    certificate = (
        applicable_certificate(
            load_certificates(output_dir),
            environment_sha256=environment_version()["sha256"],
            source_sha256=source_sha256(),
            policy_sha256=advisor_policy_snapshot()["sha256"],
        )
        if resume else None
    )
    prepared_episodes = []
    run_outputs = []
    record_ids = manifest["selection"]["record_ids"]
    seeds = manifest["replications"]["seeds"]
    total_episodes = len(record_ids) * len(seeds)
    total_runs = total_episodes * len(policies)
    completed_episodes = 0
    print_fn = print if trace else (lambda _: None)
    trace_fn = print_trace if trace else None

    manifest_hash = file_sha256(manifest_path)
    request_hash = request_inventory["sha256"]
    profile_history_hash = (
        None if profile_inventory is None else profile_inventory["sha256"]
    )
    selected_requests = [
        find_request(requests_path_value, record_id)
        if requests_by_id is None else requests_by_id[record_id]
        for record_id in record_ids
    ]
    frozen_q0_contexts = None
    frozen_q0_set_sha256 = None
    frozen_q0_review_mode = None
    frozen_q0_source_change = None
    if frozen_q0_dir is not None:
        frozen_q0_review_mode = manifest.get("q0_review_mode")
        if frozen_q0_review_mode not in Q0_REVIEW_MODES:
            raise ValueError(
                "A frozen Q0 campaign requires manifest.q0_review_mode "
                "('strict' or 'record_only')"
            )
        q0_source_sha256, frozen_q0_source_change = frozen_q0_source_binding(
            frozen_q0_dir, selected_requests, accept_frozen_q0_source_change,
        )
        frozen_q0_contexts, frozen_q0_set_sha256, frozen_q0_records, frozen_q0_usages = load_approved_q0_set(
            frozen_q0_dir,
            requests=selected_requests,
            query_for_request=request_query,
            manifest_sha256=manifest_hash,
            environment_sha256=environment_version()["sha256"],
            source_sha256=q0_source_sha256,
            review_mode=frozen_q0_review_mode,
        )
        if status_path.exists():
            existing_status = json.loads(status_path.read_text(encoding="utf-8"))
            previous_set = existing_status.get("frozen_q0_set_sha256")
            if previous_set != frozen_q0_set_sha256:
                raise ValueError("This output directory is bound to a different frozen Q0 set")
            if existing_status.get("frozen_q0_review_mode") != frozen_q0_review_mode:
                raise ValueError("This output directory is bound to a different frozen Q0 review mode")
            if existing_status.get("frozen_q0_source_change") != frozen_q0_source_change:
                raise ValueError("This output directory is bound to a different frozen Q0 source change")
        frozen_q0_hashes = q0_hashes(frozen_q0_records)
    elif status_path.exists():
        existing_status = json.loads(status_path.read_text(encoding="utf-8"))
        if existing_status.get("frozen_q0_set_sha256"):
            raise ValueError("This output directory requires its original --frozen-q0-dir")
    if frozen_q0_dir is None:
        frozen_q0_records = []
        frozen_q0_usages = []
        frozen_q0_hashes = {}
    preparation_usages.extend(frozen_q0_usages)
    write_json(status_path, {
        "schema_version": 1,
        "status": "IN_PROGRESS",
        "manifest": {"path": str(manifest_path), "sha256": manifest_hash},
        "planned": {
            "episode_count": total_episodes,
            "run_count": total_runs,
            "policies": list(policies),
        },
        **({"frozen_q0_set_sha256": frozen_q0_set_sha256} if frozen_q0_set_sha256 else {}),
        **({"frozen_q0_review_mode": frozen_q0_review_mode} if frozen_q0_review_mode else {}),
        **(
            {"frozen_q0_source_change": frozen_q0_source_change}
            if frozen_q0_source_change is not None else {}
        ),
        **({"tuning": tuning_context} if tuning_context is not None else {}),
        **(
            {"user_behavior_override": user_behavior_override}
            if user_behavior_override is not None else {}
        ),
        **(
            {"frozen_environment_change": frozen_environment_change}
            if frozen_environment_change is not None else {}
        ),
    })

    print(
        f"Experiment: {manifest.get('dataset', 'unspecified')} | "
        f"requests={len(record_ids)} | replications={len(seeds)} | "
        f"policies={', '.join(policies)}"
    )
    print(f"Plan: {total_episodes} episode(s) | {total_runs} condition run(s)")

    with use_llm_response_store(
        llm_mode,
        response_dir,
        allow_existing=resume and llm_mode == "record",
    ), use_google_books_response_store(
        llm_mode,
        None if llm_mode == "live" else response_dir / "google_books",
        allow_existing=resume and llm_mode == "record",
    ):
        for record_id in record_ids:
            request = selected_requests[record_ids.index(record_id)]
            request_attention_key = attention_request_key(
                profile_id=request_profile_id(request),
                source=request["source"],
                request={
                    "query": request_query(request),
                    "recipient": manifest.get("recipient", "SELF"),
                },
                eligible_prior_history=request_history(request, history_records),
            )
            frozen_episode = None
            terminal_failure_path = terminal_preparation_failure_path(output_dir, request)
            terminal_failure = (
                _load_terminal_preparation_failure(
                    terminal_failure_path,
                    request=request,
                    manifest_hash=manifest_hash,
                )
                if terminal_failure_path.exists()
                else None
            )
            if terminal_failure is not None:
                terminal_preparation_failures.append(terminal_failure)
            frozen_preparation_failed = terminal_failure is not None
            for replication_id, seed in enumerate(seeds, start=1):
                attention_stratum = attention_stratum_for_seed(
                    request_key=request_attention_key,
                    seed=seed,
                    seeds=seeds,
                )
                completed_episodes += 1
                episode_path = output_dir / "episodes" / episode_name(
                    request,
                    seed,
                    replication_id,
                )
                frozen_episode_path = (
                    None
                    if frozen_episodes_dir is None
                    else frozen_episodes_dir / episode_path.name
                )
                print(
                    f"[{completed_episodes}/{total_episodes}] "
                    f"record={record_id} | seed={seed}"
                )
                if frozen_preparation_failed:
                    preparation_failures.append({
                        "record_id": record_id,
                        "seed": seed,
                        "replication_id": replication_id,
                        "status": "PREPARATION_ERROR",
                        "type": (
                            "TERMINAL_Q0_INVALID"
                            if terminal_failure is not None
                            else "FROZEN_ENVIRONMENT_UNAVAILABLE"
                        ),
                        "classification": (
                            "SEMANTIC_Q0"
                            if terminal_failure is not None
                            else "RETRYABLE_PREPARATION"
                        ),
                        "message": (
                            "The shared frozen environment has a terminal invalid Q0."
                            if terminal_failure is not None
                            else "The first replication could not prepare the shared "
                            "frozen environment."
                        ),
                        "usage": (
                            terminal_failure["usage"]
                            if terminal_failure is not None and replication_id == 1
                            else usage_total([])
                        ),
                    })
                    continue
                if frozen_episode_path is not None:
                    if not frozen_episode_path.exists():
                        raise ValueError(
                            f"Frozen episode does not exist: {frozen_episode_path}"
                        )
                    episode = load_episode(frozen_episode_path)
                    validate_frozen_episode(
                        episode, request, seed, replication_id,
                        accept_environment_change=accept_frozen_environment_change,
                    )
                    if user_behavior_override is not None:
                        episode = with_user_behavior(episode, user_behavior_override)
                    preparation_usage = episode["preparation_usage"]
                    episode_path = frozen_episode_path
                    print(
                        "  episode: frozen environment reused | "
                        f"{usage_message(preparation_usage)}"
                    )
                elif episode_path.exists() and resume:
                    episode = load_episode(episode_path)
                    migration = validate_resumed_episode(
                        episode,
                        request,
                        seed,
                        replication_id,
                        certificate=certificate,
                        relative_path=episode_path.relative_to(output_dir).as_posix(),
                        file_sha256_value=file_sha256(episode_path),
                    )
                    if migration is not None:
                        certified_equivalences.append({
                            "artifact": "EPISODE",
                            "record_id": record_id,
                            "seed": seed,
                            "replication_id": replication_id,
                            **migration,
                        })
                    if frozen_episode is not None:
                        validate_frozen_environment(episode, frozen_episode)
                    preparation_usage = episode["preparation_usage"]
                    print(f"  episode: reused | {usage_message(preparation_usage)}")
                elif episode_path.exists() and not overwrite:
                    raise FileExistsError(
                        f"Prepared episode output already exists: {episode_path}"
                    )
                else:
                    if frozen_episode is None:
                        print("  episode: preparing frozen request environment...")
                        try:
                            with llm_response_scope(
                                preparation_response_scope(request, seed, replication_id)
                            ):
                                episode, preparation_usage = prepare_episode(
                                    episode_id=episode_id(request, replication_id),
                                    source=request["source"],
                                    query=request_query(request),
                                    profile_id=request_profile_id(request),
                                    historical_books=[],
                                    profile_history_books=request_history(
                                        request,
                                        history_records,
                                    ),
                                    seed=seed,
                                    replication_id=replication_id,
                                    recipient=manifest.get("recipient", "SELF"),
                                    query_cache_dir=query_cache_dir,
                                    frozen_query_context=(
                                        None if frozen_q0_contexts is None
                                        else frozen_q0_contexts[record_id]
                                    ),
                                    recommender_response_ledger=response_ledger,
                                    attention_stratum=attention_stratum,
                                )
                        except EpisodePreparationError as error:
                            frozen_preparation_failed = True
                            failure = {
                                "record_id": record_id,
                                "seed": seed,
                                "replication_id": replication_id,
                                "status": "PREPARATION_ERROR",
                                "type": error.error_type,
                                "classification": error.failure_class,
                                "message": str(error),
                                "usage": error.usage,
                            }
                            preparation_failures.append(failure)
                            if error.terminal:
                                terminal_failure = _terminal_preparation_failure_record(
                                    request=request,
                                    seed=seed,
                                    replication_id=replication_id,
                                    manifest_hash=manifest_hash,
                                    error=error,
                                )
                                write_json(terminal_failure_path, terminal_failure)
                                terminal_preparation_failures.append(terminal_failure)
                            print(f"  episode: preparation failed | {error.error_type}: {error}")
                            continue
                    else:
                        print("  episode: replicating frozen request environment...")
                        episode = replicate_episode(
                            frozen_episode,
                            episode_id=episode_id(request, replication_id),
                            seed=seed,
                            replication_id=replication_id,
                            attention_stratum=attention_stratum,
                        )
                        preparation_usage = usage_total([])
                    if frozen_q0_contexts is not None:
                        episode["q0_sha256"] = frozen_q0_hashes[record_id]
                    write_prepared_episode(
                        episode_path,
                        episode,
                        preparation_usage,
                        overwrite=overwrite,
                    )
                    print(f"  episode: ready | {usage_message(preparation_usage)}")
                if frozen_episode is None:
                    frozen_episode = episode
                preparation_usages.append(preparation_usage)
                episode_outputs.append({
                    "record_id": record_id,
                    "seed": seed,
                    "replication_id": replication_id,
                    "path": str(episode_path),
                    "sha256": (
                        file_sha256(episode_path)
                        if episode_path.exists()
                        else None
                    ),
                })
                prepared_episodes.append(episode)

                # A persistent transport failure is not a policy outcome.
                # On resume, restart every arm from this same prepared Q0
                # instead of retaining a sibling run from an incomparable
                # partial execution.
                restart_all_policies = False
                if resume:
                    for policy in policies:
                        existing_path = (
                            output_dir / "runs" / policy / episode_path.name
                        )
                        if existing_path.exists() and paired_rerun_required(
                            load_run(existing_path)
                        ):
                            restart_all_policies = True
                            break
                if restart_all_policies:
                    print("  episode: re-executing all paired policies after transport failure...")

                for policy in policies:
                    run_path = output_dir / "runs" / policy / episode_path.name
                    if run_path.exists() and resume and restart_all_policies:
                        print(f"  {policy}: re-running paired technical retry...")
                        with llm_response_scope(
                            execution_response_scope(episode_path, policy)
                        ):
                            run = execute_condition_file(
                                episode_path=episode_path,
                                output_path=run_path,
                                condition=policy,
                                advisor_policy_model=advisor_policy_model,
                                overwrite=True,
                                print_fn=print_fn,
                                trace_fn=trace_fn,
                                recommender_response_ledger=response_ledger,
                                user_behavior_override=user_behavior_override,
                            )
                        print(f"  {policy}: done | {run_message(run)}")
                    elif run_path.exists() and resume:
                        run = load_run(run_path)
                        migration = validate_resumed_run(
                            run,
                            episode,
                            policy,
                            certificate=certificate,
                            relative_path=run_path.relative_to(output_dir).as_posix(),
                            file_sha256_value=file_sha256(run_path),
                            advisor_policy_model=advisor_policy_model,
                            accept_configuration_change=keep_changed_runs,
                        )
                        if migration is not None and "kept_changed_run" in migration:
                            kept_changed_runs.append({
                                "record_id": record_id,
                                "seed": seed,
                                "replication_id": replication_id,
                                "policy": policy,
                                **migration["kept_changed_run"],
                            })
                        elif migration is not None:
                            certified_equivalences.append({
                                "artifact": "RUN",
                                "record_id": record_id,
                                "seed": seed,
                                "replication_id": replication_id,
                                "policy": policy,
                                **migration,
                            })
                        if run["terminal_status"] == "ERROR":
                            print(f"  {policy}: retrying technical failure...")
                            with llm_response_scope(
                                execution_response_scope(episode_path, policy)
                            ):
                                run = execute_condition_file(
                                    episode_path=episode_path,
                                    output_path=run_path,
                                    condition=policy,
                                    advisor_policy_model=advisor_policy_model,
                                    overwrite=True,
                                    print_fn=print_fn,
                                    trace_fn=trace_fn,
                                    recommender_response_ledger=response_ledger,
                                    user_behavior_override=user_behavior_override,
                                )
                            print(f"  {policy}: done | {run_message(run)}")
                        else:
                            print(f"  {policy}: reused | {run_message(run)}")
                    elif run_path.exists() and not overwrite:
                        raise FileExistsError(
                            f"Run output already exists: {run_path}"
                        )
                    else:
                        print(f"  {policy}: running...")
                        with llm_response_scope(
                            execution_response_scope(episode_path, policy)
                        ):
                            run = execute_condition_file(
                                episode_path=episode_path,
                                output_path=run_path,
                                condition=policy,
                                advisor_policy_model=advisor_policy_model,
                                overwrite=overwrite,
                                print_fn=print_fn,
                                trace_fn=trace_fn,
                                recommender_response_ledger=response_ledger,
                                user_behavior_override=user_behavior_override,
                            )
                        print(f"  {policy}: done | {run_message(run)}")
                    runs_by_policy[policy].append(run)
                    if run["terminal_status"] == "ERROR":
                        run_failures.append({
                            "record_id": record_id,
                            "seed": seed,
                            "replication_id": replication_id,
                            "policy": policy,
                            "failure": run["final_state"].get(
                                "technical_failure",
                                {},
                            ),
                        })
                    run_outputs.append({
                        "record_id": record_id,
                        "seed": seed,
                        "replication_id": replication_id,
                        "policy": policy,
                        "path": str(run_path),
                        "sha256": (
                            file_sha256(run_path)
                            if run_path.exists()
                            else None
                        ),
                    })
                    failure = run.get("final_state", {}).get(
                        "technical_failure", {}
                    )
                    if failure.get("paired_rerun_required"):
                        paired_rerun_episodes.append({
                            "record_id": record_id,
                            "seed": seed,
                            "replication_id": replication_id,
                            "episode_id": episode["episode_id"],
                            "reason": (
                                "SHARED_TRANSPORT_FAILURE"
                                if failure.get("shared_transport_failure")
                                else "CONDITION_TRANSPORT_FAILURE"
                            ),
                            "failure": failure,
                        })
                        for completed_policy in policies:
                            runs_by_policy[completed_policy] = [
                                item for item in runs_by_policy[completed_policy]
                                if item.get("episode_id") != episode["episode_id"]
                            ]
                        run_outputs[:] = [
                            item for item in run_outputs
                            if not (
                                item["record_id"] == record_id
                                and item["seed"] == seed
                                and item["replication_id"] == replication_id
                            )
                        ]
                        run_failures[:] = [
                            item for item in run_failures
                            if not (
                                item["record_id"] == record_id
                                and item["seed"] == seed
                                and item["replication_id"] == replication_id
                            )
                        ]
                        # Preserve exactly one technical record: it makes the
                        # status IN_PROGRESS and tells a later --resume to
                        # re-execute the complete paired episode.
                        run_failures.append({
                            "record_id": record_id,
                            "seed": seed,
                            "replication_id": replication_id,
                            "policy": policy,
                            "failure": failure,
                        })
                        print("  episode: paired re-execution required after transport failure")
                        break

    preparation_usage = usage_total(preparation_usages)
    policy_execution_usage = {
        policy: usage_total([
            run["usage"]["condition_execution"]
            for run in runs
        ])
        for policy, runs in runs_by_policy.items()
    }
    shared_lazy_environment_usage = {
        policy: usage_total([
            run["usage"].get("shared_lazy_environment", usage_total([]))
            for run in runs
        ])
        for policy, runs in runs_by_policy.items()
    }
    paid_shared_lazy_environment_usage = {
        policy: usage_total([
            run["usage"].get("paid_shared_lazy_environment", usage_total([]))
            for run in runs
        ])
        for policy, runs in runs_by_policy.items()
    }
    paid_execution_usage = {
        policy: usage_total([
            run["usage"]["actually_paid"] for run in runs
        ])
        for policy, runs in runs_by_policy.items()
    }

    episode_by_id = {
        episode["episode_id"]: episode
        for episode in prepared_episodes
        if isinstance(episode.get("episode_id"), str)
    }
    q0_diagnostic_records = None
    panel_record_ids = None
    panel_policy_metrics = None
    panel_paired_policy_comparisons = None
    if frozen_q0_contexts is not None:
        q0_diagnostic_records = {
            "review_mode": frozen_q0_review_mode,
            "records": frozen_q0_records,
            "human_disagreement_record_ids": sorted(
                record["record_id"]
                for record in frozen_q0_records
                if record.get("review") == "REJECTED"
            ),
            "extraction_failure_record_ids": sorted(
                record["record_id"]
                for record in frozen_q0_records
                if record.get("extraction_status") == "SEMANTIC_FAILURE"
            ),
        }
        agreement_ids = {
            record["record_id"]
            for record in frozen_q0_records
            if (
                record.get("review") == "APPROVED"
                and record.get("extraction_status") == "VALID"
            )
        }
        panel_record_ids = {
            "full_panel": set(record_ids),
            "human_agreement": agreement_ids,
        }
        panel_policy_metrics = {}
        panel_paired_policy_comparisons = {}
        for panel, panel_ids in panel_record_ids.items():
            panel_runs_by_policy = {
                policy: [
                    run for run in runs
                    if episode_by_id.get(run.get("episode_id"), {}).get(
                        "source", {}
                    ).get("record_id") in panel_ids
                ]
                for policy, runs in runs_by_policy.items()
            }
            panel_run_outputs = [
                output for output in run_outputs
                if output["record_id"] in panel_ids
            ]
            panel_episodes = {
                episode_id: episode
                for episode_id, episode in episode_by_id.items()
                if episode.get("source", {}).get("record_id") in panel_ids
            }
            panel_policy_metrics[panel] = {
                policy: calculate_condition_metrics(runs, panel_episodes)
                for policy, runs in panel_runs_by_policy.items()
            }
            panel_paired_policy_comparisons[panel] = calculate_paired_policy_metrics(
                panel_runs_by_policy, panel_run_outputs,
            )
    summary = {
        "schema_version": 1,
        "manifest": {
            "path": str(manifest_path),
            "sha256": manifest_hash,
        },
        "requests": request_inventory,
        "profile_histories": profile_inventory,
        "frozen_episode_source": (
            None if frozen_episodes_dir is None else str(frozen_episodes_dir)
        ),
        "policies": list(policies),
        **({"tuning": tuning_context} if tuning_context is not None else {}),
        "resumed": resume,
        **(
            {"user_behavior_override": user_behavior_override}
            if user_behavior_override is not None else {}
        ),
        **(
            {"frozen_environment_change": frozen_environment_change}
            if frozen_environment_change is not None else {}
        ),
        **(
            {"frozen_q0_source_change": frozen_q0_source_change}
            if frozen_q0_source_change is not None else {}
        ),
        "episodes": episode_outputs,
        "runs": run_outputs,
        "preparation_failures": preparation_failures,
        "terminal_preparation_failures": terminal_preparation_failures,
        "run_failures": run_failures,
        "excluded_episodes": excluded_episodes,
        "paired_rerun_episodes": paired_rerun_episodes,
        "certified_equivalences": certified_equivalences,
        "kept_changed_runs": kept_changed_runs,
        **({"frozen_q0_diagnostics": q0_diagnostic_records}
           if q0_diagnostic_records is not None else {}),
        "environment_equivalence_certificate": (
            None if certificate is None else certificate["certificate_sha256"]
        ),
        "preparation_usage": preparation_usage,
        "cost_accounting": {
            "shared_preparation": preparation_usage,
            # This is a modeled environmental allocation. A frozen lazy Query
            # unit may appear for every arm that consumed it, but is billed
            # physically only once in `actually_paid`.
            "shared_lazy_environment_by_policy": shared_lazy_environment_usage,
            "physical_lazy_materialization_by_policy": (
                paid_shared_lazy_environment_usage
            ),
            "marginal_policy_execution": policy_execution_usage,
            "actually_paid": paid_execution_usage,
            "experiment_paid_total": usage_cost_totals([
                preparation_usage,
                *paid_execution_usage.values(),
            ]),
            "canonical_profile_access": {
                "classification": "SIMULATOR_RESOURCE_NOT_LLM_COST",
                "prepared_profile_count": sum(
                    len(episode.get("initial_environment", {}).get("books", []))
                    for episode in prepared_episodes
                    if episode.get("replication", {}).get("replication_id") == 1
                ),
                "operation_counts_by_policy": {
                    policy: canonical_profile_access_summary(runs)
                    for policy, runs in runs_by_policy.items()
                },
                "note": (
                    "Canonical profiles are prepared environment data. "
                    "Their LLM preparation cost is accounted only in shared_preparation."
                ),
            },
        },
        "policy_metrics": {
            policy: calculate_condition_metrics(
                runs,
                episode_by_id,
            )
            for policy, runs in runs_by_policy.items()
        },
        **({
            "reporting_panels": {
                panel: {"record_ids": sorted(panel_ids)}
                for panel, panel_ids in panel_record_ids.items()
            },
            "panel_policy_metrics": panel_policy_metrics,
            "panel_paired_policy_comparisons": panel_paired_policy_comparisons,
        } if panel_record_ids is not None else {}),
    }
    summary["comparison_fingerprint"] = comparison_fingerprint(
        manifest_hash,
        request_hash,
        profile_history_hash,
        prepared_episodes,
    )
    summary["paired_policy_comparisons"] = calculate_paired_policy_metrics(
        runs_by_policy,
        run_outputs,
    )
    summary["artifact_status"] = (
        "BLOCKED_BY_TERMINAL_PREPARATION_FAILURE"
        if terminal_preparation_failures
        else "IN_PROGRESS"
        if preparation_failures or run_failures
        else (
            "COMPLETED_WITH_EXCLUDED_EPISODES"
            if excluded_episodes
            else "COMPLETED"
        )
    )
    write_summary(summary_path, summary, overwrite or resume)
    write_json(status_path, {
        "schema_version": 1,
        "status": summary["artifact_status"],
        "manifest": {"path": str(manifest_path), "sha256": manifest_hash},
        "summary": {
            "path": str(summary_path),
            "sha256": file_sha256(summary_path),
        },
        "comparison_fingerprint": summary["comparison_fingerprint"],
        "preparation_failure_count": len(preparation_failures),
        "terminal_preparation_failure_count": len(terminal_preparation_failures),
        "run_failure_count": len(run_failures),
        "excluded_episode_count": len(excluded_episodes),
        "paired_rerun_episode_count": len(paired_rerun_episodes),
        "certified_equivalence_count": len(certified_equivalences),
        "kept_changed_run_count": len(kept_changed_runs),
        **({"frozen_q0_set_sha256": frozen_q0_set_sha256} if frozen_q0_set_sha256 else {}),
        **({"frozen_q0_review_mode": frozen_q0_review_mode} if frozen_q0_review_mode else {}),
        **(
            {"frozen_q0_source_change": frozen_q0_source_change}
            if frozen_q0_source_change is not None else {}
        ),
        **({"tuning": tuning_context} if tuning_context is not None else {}),
        **(
            {"user_behavior_override": user_behavior_override}
            if user_behavior_override is not None else {}
        ),
        **(
            {"frozen_environment_change": frozen_environment_change}
            if frozen_environment_change is not None else {}
        ),
    })
    return summary_path, summary


def main(argv=None):
    args = parse_args(argv)
    configure_llm_provider(args.llm_provider)
    if args.advisor_llm_provider is not None:
        configure_advisor_decision_provider(args.advisor_llm_provider)
    if args.llm_mode == "replay" and args.llm_response_dir is None:
        print("--llm-response-dir is required in replay mode", file=sys.stderr)
        return 2
    if args.llm_mode == "live" and args.llm_response_dir is not None:
        print("--llm-response-dir is invalid in live mode", file=sys.stderr)
        return 2
    if args.resume and args.overwrite:
        print("--resume and --overwrite cannot be used together", file=sys.stderr)
        return 2
    tuning_arguments = (
        args.tuning_parent_dir,
        args.tuning_cycle,
        args.tuning_base_revision,
    )
    if any(argument is None for argument in tuning_arguments) and any(
        argument is not None for argument in tuning_arguments
    ):
        print(
            "--tuning-parent-dir, --tuning-cycle and --tuning-base-revision "
            "must be supplied together",
            file=sys.stderr,
        )
        return 2
    if args.tuning_policy_model is not None and args.tuning_parent_dir is None:
        print(
            "--tuning-policy-model requires an Advisor-only tuning cycle",
            file=sys.stderr,
        )
        return 2
    try:
        manifest = load_manifest(args.manifest)
        dataset_root, split = frozen_split_location(
            manifest, args.dataset_root, args.split
        )
        if dataset_root is None:
            inventory = requests_path(manifest, args.requests)
            histories = profile_histories_path(manifest, args.profile_histories)
        elif args.requests is not None or args.profile_histories is not None:
            raise ValueError(
                "A frozen-split manifest is read with --dataset-root and --split, "
                "not --requests or --profile-histories"
            )
        else:
            inventory = histories = None
        tuning_context = None
        if args.tuning_parent_dir is not None:
            tuning_context = build_advisor_only_tuning_context(
                parent_dir=args.tuning_parent_dir,
                output_dir=args.output_dir,
                manifest_sha256=file_sha256(args.manifest),
                policies=args.policies,
                frozen_episodes_dir=args.frozen_episodes_dir,
                frozen_q0_dir=args.frozen_q0_dir,
                recommender_response_ledger=args.recommender_response_ledger,
                cycle=args.tuning_cycle,
                base_revision=args.tuning_base_revision,
                llm_mode=args.llm_mode,
                llm_response_dir=args.llm_response_dir,
                current_environment_sha256=environment_version()["sha256"],
                advisor_policy_model=args.tuning_policy_model,
            )
        if args.preflight:
            if len(set(args.policies)) != len(args.policies):
                raise ValueError("policies must contain unique registered policy identifiers")
            inputs = load_experiment_inputs(
                manifest,
                requests_path_value=inventory,
                profile_histories_path_value=histories,
                dataset_root_value=dataset_root,
                split_value=split,
            )
            for line in preflight_lines(manifest, inputs, args.policies):
                print(line)
            if tuning_context is not None:
                print(
                    "tuning: Advisor-only cycle "
                    f"{tuning_context['cycle']} from "
                    f"{tuning_context['parent_output_dir']}"
                )
            return 0
        summary_path, summary = run_experiment(
            manifest_path=args.manifest,
            requests_path_value=inventory,
            profile_histories_path_value=histories,
            dataset_root_value=dataset_root,
            split_value=split,
            output_dir=args.output_dir,
            policies=args.policies,
            llm_mode=args.llm_mode,
            llm_response_dir=args.llm_response_dir,
            recommender_response_ledger=args.recommender_response_ledger,
            resume=args.resume,
            overwrite=args.overwrite,
            trace=args.trace,
            frozen_episodes_dir=args.frozen_episodes_dir,
            frozen_q0_dir=args.frozen_q0_dir,
            tuning_context=tuning_context,
            user_behavior_override=(
                USER_BEHAVIOR_PARAMETERS if args.user_behavior_from_config else None
            ),
            accept_frozen_environment_change=args.accept_frozen_environment_change,
            keep_changed_runs=args.keep_changed_runs,
            accept_frozen_q0_source_change=args.accept_frozen_q0_source_change,
        )
    except LlmCreditExhaustedError as error:
        print(f"EXPERIMENT STOPPED: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1

    print(f"summary: {summary_path.resolve()}")
    print(f"episodes: {len(summary['episodes'])}")
    print(f"preparation: {usage_message(summary['preparation_usage'])}")
    for policy, metrics in summary["policy_metrics"].items():
        print(f"{policy}: {policy_message(metrics)}")
    if summary["artifact_status"] == "COMPLETED_WITH_CODE_MIGRATION":
        print(
            "PILOT COMPLETED WITH CODE MIGRATION: do not use it for causal "
            "inference; consult summary.json for migrated artifacts.",
            file=sys.stderr,
        )
    elif summary["artifact_status"] == "BLOCKED_BY_TERMINAL_PREPARATION_FAILURE":
        print(
            "EXPERIMENT BLOCKED: a Q0 was semantically invalid after its retry; "
            "do not resume this output directory. Fix the environment and use a new output directory.",
            file=sys.stderr,
        )
        return 1
    elif summary["artifact_status"] != "COMPLETED":
        print(
            "EXPERIMENT INCOMPLETE: consult status.json and summary.json for "
            "preparation or execution failures.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
