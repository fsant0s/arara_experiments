from copy import deepcopy
from hashlib import sha256
import inspect
import json
from pathlib import Path
import subprocess

from advisor.policy.guide_specialist import (
    GUIDE_SPECIALIST_SYSTEM_PROMPT,
    guide_specialist_response_schema,
)
from advisor.policy.item_detail import (
    select_common_item_detail_feature,
)
from advisor.policy.llm_selector import (
    PLANNER_SYSTEM_PROMPT,
    planner_response_schema,
)
from config import (
    ADVISOR_LLM,
    ADVISOR_QUERY_REFORMULATION_ENABLED,
    LLM_MAX_RETRIES,
    LLM_REQUEST_TIMEOUT_SECONDS,
    RECOMMENDER_LLMS,
    STRUCTURED_OUTPUT_PARAMETERS,
    USER_LLM,
    user_behavior_parameters,
    current_llm_provider,
    llm_task_provider,
    llm_options,
    llm_provider_base_url,
    llm_provider_configuration,
    use_llm_provider,
)
from environment_determinants import environment_determinants
from .artifacts import MODEL1_SNAPSHOT_CONTRACT
ROOT = Path(__file__).resolve().parents[2]


def current_code_revision():
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return revision + ("+DIRTY" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "UNVERSIONED"


def working_tree_sha256():
    try:
        diff = subprocess.run(
            ["git", "diff", "--binary", "HEAD"],
            check=True,
            capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return sha256(diff).hexdigest() if diff else None


def source_sha256(substitutions=None):
    """Hash src/, scripts/ and the lock files.

    ``substitutions`` maps a project-relative path to the bytes it should
    contribute instead, or to None when the path must be absent; it lets an
    equivalence proof recompute a recorded hash from earlier file versions.
    """
    paths = []
    for directory in (ROOT / "src", ROOT / "scripts"):
        paths.extend(
            path for path in directory.rglob("*.py") if path.is_file()
        )
    paths.extend(
        path for path in (ROOT / "pyproject.toml", ROOT / "uv.lock")
        if path.is_file()
    )
    contents = {
        path.relative_to(ROOT).as_posix(): path.read_bytes() for path in paths
    }
    for relative_path, content in (substitutions or {}).items():
        if content is None:
            contents.pop(relative_path, None)
        else:
            contents[relative_path] = content

    digest = sha256()
    for relative_path in sorted(contents):
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(contents[relative_path])
        digest.update(b"\0")
    return digest.hexdigest()


def _prompt_snapshot(prompt):
    return {
        "sha256": sha256(prompt.encode("utf-8")).hexdigest(),
        "text": prompt,
    }


def _schema_implementation_snapshot(factory):
    source = inspect.getsource(factory)
    return {
        "sha256": sha256(source.encode("utf-8")).hexdigest(),
        "implementation": f"{factory.__module__}.{factory.__name__}",
    }


def advisor_policy_snapshot(model=None, *, task_models=None):
    """Freeze the Advisor-only contract without changing environment identity."""
    if task_models is not None and (
        not isinstance(task_models, dict)
        or not all(
            task in {"selector", "guide_specialist"}
            and isinstance(task_model, str)
            and task_model
            for task, task_model in task_models.items()
        )
    ):
        raise ValueError("Advisor policy task models are invalid")
    roles = {
        "planner": {
            "task": "selector",
            "prompt": _prompt_snapshot(PLANNER_SYSTEM_PROMPT),
            "schema": _schema_implementation_snapshot(planner_response_schema),
            "decision_rule": "A2_PLANNER_ACTION_AND_AUDITABLE_INTENT",
        },
        "guide_specialist": {
            "task": "guide_specialist",
            "prompt": _prompt_snapshot(GUIDE_SPECIALIST_SYSTEM_PROMPT),
            "schema": _schema_implementation_snapshot(
                guide_specialist_response_schema,
            ),
            "decision_rule": "A2_GUIDE_FIXED_ACTION_PARAMETERIZATION",
        },
        "item_detail_common_rule": {
            "task": "LOCAL_DETERMINISTIC",
            "prompt": _prompt_snapshot(
                "Select the first effective detail feature in canonical FEATURE_DOMAINS order."
            ),
            "schema": _schema_implementation_snapshot(
                select_common_item_detail_feature,
            ),
            "decision_rule": "M3_FIRST_EFFECTIVE_DETAIL_FEATURE",
        },
    }
    options = {}
    for role, role_snapshot in roles.items():
        task = role_snapshot["task"]
        if task == "LOCAL_DETERMINISTIC":
            options[role] = {"provider": "LOCAL", "model": None}
            continue
        provider = llm_task_provider(ADVISOR_LLM, task)
        with use_llm_provider(provider):
            options[role] = {
                "provider": provider,
                **llm_options(
                    ADVISOR_LLM,
                    model=(task_models or {}).get(task, model),
                    task=task,
                ),
            }
    canonical = json.dumps(
        {"roles": roles, "options": options},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "sha256": sha256(canonical.encode("utf-8")).hexdigest(),
        "roles": roles,
        "options": options,
    }


def _model_identifiers(models):
    identifiers = []
    for actor, model in sorted(models.items()):
        if isinstance(model, str):
            identifiers.append({
                "actor": actor,
                "identifier": model,
                "immutability": "NOT_DECLARED_BY_PROVIDER",
            })
        elif isinstance(model, list):
            identifiers.extend({
                "actor": actor,
                "identifier": item,
                "immutability": "NOT_DECLARED_BY_PROVIDER",
            } for item in model if isinstance(item, str))
    return identifiers


def _effective_execution_models(models):
    """Record per-task overrides even when executing a frozen episode."""
    effective_models = deepcopy(models)
    advisor_task_models = effective_models.get("ADVISOR_TASK_MODELS")
    if not isinstance(advisor_task_models, dict):
        return effective_models
    for task in advisor_task_models:
        with use_llm_provider(llm_task_provider(ADVISOR_LLM, task)):
            advisor_task_models[task] = llm_options(
                ADVISOR_LLM,
                task=task,
            )["model"]
    return effective_models


def environment_version(advisor_model=None):
    """Freeze the shared environment: canonical-book truth and the public Q0.

    Recommender and policy configuration is separately frozen in the episode
    snapshot.  It must not change the identity of already established Book
    knowledge, profiling, extraction, hard-constraint semantics, or the public
    query context extracted for Q0.
    """
    components = environment_determinants(advisor_model)
    canonical = json.dumps(
        components,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "sha256": sha256(canonical.encode("utf-8")).hexdigest(),
        "components": components,
    }


def configuration_snapshot(
    models,
    *,
    code_revision=None,
    policy=None,
    behavior_parameters=None,
    memory=None,
    advisor_architecture=None,
    advisor_policy_task_models=None,
    frozen_environment_version=None,
):
    models = _effective_execution_models(models)
    provider_configuration = deepcopy(llm_provider_configuration())
    provider_configuration.pop("api_key_env", None)
    provider_configuration.pop("base_url", None)
    provider_configuration.pop("base_url_env", None)
    provider_configuration.update({
        "name": current_llm_provider(),
        "base_url": llm_provider_base_url(),
        "timeout": LLM_REQUEST_TIMEOUT_SECONDS,
        "max_retries": LLM_MAX_RETRIES,
    })
    snapshot = {
        "simulation_contract": MODEL1_SNAPSHOT_CONTRACT,
        "models": deepcopy(models),
        "model_identifiers": _model_identifiers(models),
        "parameters": {
            "advisor": deepcopy(ADVISOR_LLM),
            "user": deepcopy(USER_LLM),
            "recommenders": deepcopy(RECOMMENDER_LLMS),
            "structured_output": deepcopy(STRUCTURED_OUTPUT_PARAMETERS),
            "llm_provider": provider_configuration,
            "user_behavior": user_behavior_parameters(behavior_parameters),
            "advisor_query_reformulation_enabled": ADVISOR_QUERY_REFORMULATION_ENABLED,
        },
        "code_revision": code_revision or current_code_revision(),
        "working_tree_sha256": working_tree_sha256(),
        "source_sha256": source_sha256(),
        "environment_version": deepcopy(
            frozen_environment_version
            if frozen_environment_version is not None
            else environment_version()
        ),
        "llm_determinism": {
            "local_seed_controls": (
                "user preference sampling, acceptance reserve, and local decisions"
            ),
            "provider_calls": "NOT_DETERMINISTIC_FROM_LOCAL_SEED",
            "model_identifier_kind": "PROVIDER_IDENTIFIER_RECORDED_AS_SUPPLIED",
        },
    }
    if memory is not None:
        snapshot["parameters"]["memory"] = deepcopy(memory)
    if policy is not None:
        snapshot["policy"] = policy
        if advisor_policy_task_models is not None:
            snapshot["parameters"]["advisor_policy_task_models"] = deepcopy(
                advisor_policy_task_models
            )
        snapshot["policy_configuration"] = advisor_policy_snapshot(
            models.get("ADVISOR"),
            task_models=advisor_policy_task_models,
        )
    if advisor_architecture is not None:
        snapshot["parameters"]["advisor_architecture"] = advisor_architecture
    return snapshot
