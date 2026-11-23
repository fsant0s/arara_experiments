from hashlib import sha256
import json
import math
from pathlib import Path

from feature_space import FEATURE_DOMAINS
from config import user_behavior_parameters
from user import (
    attention_budget_from_quantile,
    attention_quantile,
    quantile_from_record,
    validate_attention_stratum,
    user_realization_key,
)


# Model 1 changes the User realization, private attention ledger, and the
# meaning of the frozen configuration.  A prepared episode from an earlier
# contract cannot be replayed as if it had been produced under this one.
SCHEMA_VERSION = 2
MODEL1_SNAPSHOT_CONTRACT = "MODEL1_V1"


def _json_copy(value, name):
    try:
        return json.loads(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be JSON serializable") from error


def _mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _required_fields(value, name, fields):
    missing = set(fields) - set(value)
    if missing:
        raise ValueError(f"{name} is missing fields: {sorted(missing)}")


def _nonempty_string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _validate_configuration(configuration, name):
    configuration = _mapping(configuration, name)
    _required_fields(
        configuration,
        name,
        {
            "models",
            "parameters",
            "code_revision",
            "environment_version",
            "simulation_contract",
        },
    )
    if configuration["simulation_contract"] != MODEL1_SNAPSHOT_CONTRACT:
        raise ValueError(
            f"{name}.simulation_contract must be "
            f"{MODEL1_SNAPSHOT_CONTRACT}; prepare Q0 again under Model 1"
        )
    _mapping(configuration["models"], f"{name}.models")
    parameters = _mapping(configuration["parameters"], f"{name}.parameters")
    if "user_behavior" not in parameters:
        raise ValueError(f"{name}.parameters is missing user_behavior")
    user_behavior_parameters(parameters["user_behavior"])
    _nonempty_string(configuration["code_revision"], f"{name}.code_revision")

    if "working_tree_sha256" in configuration:
        fingerprint = configuration["working_tree_sha256"]
        if fingerprint is not None:
            _nonempty_string(fingerprint, f"{name}.working_tree_sha256")
    if "source_sha256" in configuration:
        _nonempty_string(configuration["source_sha256"], f"{name}.source_sha256")
    environment_version = _mapping(
        configuration["environment_version"], f"{name}.environment_version"
    )
    _required_fields(
        environment_version,
        f"{name}.environment_version",
        {"sha256", "components"},
    )
    _nonempty_string(
        environment_version["sha256"],
        f"{name}.environment_version.sha256",
    )
    components = _mapping(
        environment_version["components"],
        f"{name}.environment_version.components",
    )
    expected_environment_hash = sha256(
        json.dumps(
            components,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if environment_version["sha256"] != expected_environment_hash:
        raise ValueError(
            f"{name}.environment_version.sha256 does not match components"
        )
    if "prompts" in configuration:
        prompts = _mapping(configuration["prompts"], f"{name}.prompts")
        for prompt_name, prompt in prompts.items():
            prompt = _mapping(prompt, f"{name}.prompts.{prompt_name}")
            _required_fields(
                prompt,
                f"{name}.prompts.{prompt_name}",
                {"sha256", "text"},
            )
            _nonempty_string(
                prompt["sha256"],
                f"{name}.prompts.{prompt_name}.sha256",
            )
            _nonempty_string(
                prompt["text"],
                f"{name}.prompts.{prompt_name}.text",
            )
            expected_hash = sha256(
                prompt["text"].encode("utf-8"),
            ).hexdigest()
            if prompt["sha256"] != expected_hash:
                raise ValueError(
                    f"{name}.prompts.{prompt_name}.sha256 does not match text"
                )
    if "policy" in configuration:
        _nonempty_string(configuration["policy"], f"{name}.policy")
    return configuration


def _validate_episode(record):
    record = _mapping(record, "episode")
    _required_fields(
        record,
        "episode",
        {
            "schema_version",
            "episode_id",
            "source",
            "request",
            "replication",
            "user",
            "initial_environment",
            "configuration",
        },
    )
    if record["schema_version"] != SCHEMA_VERSION:
        if record["schema_version"] < SCHEMA_VERSION:
            raise ValueError(
                "Episode snapshot predates Model 1 "
                f"(schema_version={record['schema_version']}); "
                "prepare Q0 again under the current contract"
            )
        raise ValueError(
            f"Unsupported episode schema_version: {record['schema_version']}"
        )
    _nonempty_string(record["episode_id"], "episode.episode_id")

    source = _mapping(record["source"], "episode.source")
    _required_fields(
        source,
        "episode.source",
        {"dataset", "record_id", "author_id", "request_date"},
    )
    _nonempty_string(source["dataset"], "episode.source.dataset")
    _nonempty_string(source["record_id"], "episode.source.record_id")

    request = _mapping(record["request"], "episode.request")
    _required_fields(
        request,
        "episode.request",
        {
            "query",
            "recipient",
            "constraints",
            "constraint_evidence",
            "initially_revealed_preferences",
            "initially_incorporated_preferences",
        },
    )
    _nonempty_string(request["query"], "episode.request.query")
    _mapping(request["constraints"], "episode.request.constraints")
    constraint_evidence = _mapping(
        request["constraint_evidence"],
        "episode.request.constraint_evidence",
    )
    if set(constraint_evidence) != set(request["constraints"]):
        raise ValueError(
            "episode.request.constraint_evidence must cover every constraint"
        )
    if any(
        not isinstance(evidence, str) or not evidence
        or evidence not in request["query"]
        for evidence in constraint_evidence.values()
    ):
        raise ValueError(
            "episode.request.constraint_evidence must quote the query"
        )
    initially_revealed_preferences = _mapping(
        request["initially_revealed_preferences"],
        "episode.request.initially_revealed_preferences",
    )
    for feature, values in initially_revealed_preferences.items():
        if (
            feature not in FEATURE_DOMAINS
            or not isinstance(values, list)
            or not values
            or len(values) != len(set(values))
            or any(value not in FEATURE_DOMAINS[feature] for value in values)
        ):
            raise ValueError(
                "episode.request.initially_revealed_preferences must contain "
                "non-empty canonical value lists"
            )
    incorporated_preferences = _mapping(
        request["initially_incorporated_preferences"],
        "episode.request.initially_incorporated_preferences",
    )
    if incorporated_preferences != initially_revealed_preferences:
        raise ValueError(
            "episode.request.initially_incorporated_preferences must match "
            "the preferences revealed in the initial query"
        )

    replication = _mapping(record["replication"], "episode.replication")
    _required_fields(
        replication,
        "episode.replication",
        {"replication_id", "seed"},
    )
    if (
        not isinstance(replication["replication_id"], int)
        or isinstance(replication["replication_id"], bool)
    ):
        raise ValueError("episode.replication.replication_id must be an integer")
    if not isinstance(replication["seed"], int) or isinstance(
        replication["seed"],
        bool,
    ):
        raise ValueError("episode.replication.seed must be an integer")

    user = _mapping(record["user"], "episode.user")
    _required_fields(
        user,
        "episode.user",
        {
            "profile_id",
            "eligible_prior_history",
            "latent_preferences",
            "preference_initialization",
            "preference_generation",
            "choice_acceptance_k",
            "user_realization_key",
            "attention_budget_quantile",
            "attention_budget",
            "attention_stratum",
        },
    )
    if not isinstance(user["eligible_prior_history"], list):
        raise ValueError("episode.user.eligible_prior_history must be an array")
    latent_preferences = _mapping(
        user["latent_preferences"],
        "episode.user.latent_preferences",
    )
    if set(latent_preferences) != set(FEATURE_DOMAINS):
        raise ValueError(
            "episode.user.latent_preferences must contain every canonical feature"
        )
    for feature, value in latent_preferences.items():
        if value not in FEATURE_DOMAINS[feature]:
            raise ValueError(
                f"episode.user.latent_preferences.{feature} is invalid"
            )
    acceptance_k = user["choice_acceptance_k"]
    if (
        not isinstance(acceptance_k, int)
        or isinstance(acceptance_k, bool)
        or not 0 <= acceptance_k <= len(FEATURE_DOMAINS)
    ):
        raise ValueError(
            "episode.user.choice_acceptance_k must be an integer in "
            f"[0, {len(FEATURE_DOMAINS)}]"
        )
    _nonempty_string(
        user["user_realization_key"],
        "episode.user.user_realization_key",
    )
    quantile = quantile_from_record(user["attention_budget_quantile"])
    expected_attention_budget = attention_budget_from_quantile(quantile)
    if user["attention_budget"] != expected_attention_budget:
        raise ValueError(
            "episode.user.attention_budget must match its frozen quantile"
        )
    if user["attention_stratum"] not in {"T1", "T2", "T3", "UNSTRATIFIED"}:
        raise ValueError("episode.user.attention_stratum is invalid")
    validate_attention_stratum(
        stratum=user["attention_stratum"],
        budget=user["attention_budget"],
    )
    expected_realization_key = user_realization_key(
        profile_id=user["profile_id"],
        source=record["source"],
        request=record["request"],
        eligible_prior_history=user["eligible_prior_history"],
        seed=replication["seed"],
    )
    if user["user_realization_key"] != expected_realization_key:
        raise ValueError(
            "episode.user.user_realization_key does not match the frozen "
            "profile/request identity and replication seed"
        )

    initialization = _mapping(
        user["preference_initialization"],
        "episode.user.preference_initialization",
    )
    if set(initialization) != set(FEATURE_DOMAINS):
        raise ValueError(
            "episode.user.preference_initialization must contain every "
            "canonical feature"
        )
    for feature, feature_initialization in initialization.items():
        feature_initialization = _mapping(
            feature_initialization,
            f"episode.user.preference_initialization.{feature}",
        )
        probabilities = _mapping(
            feature_initialization.get("probabilities"),
            f"episode.user.preference_initialization.{feature}.probabilities",
        )
        expected_support = set(
            initially_revealed_preferences.get(
                feature,
                FEATURE_DOMAINS[feature],
            )
        )
        if (
            not probabilities
            or set(probabilities) != expected_support
            or any(
                not isinstance(probability, (int, float))
                or isinstance(probability, bool)
                or probability <= 0
                for probability in probabilities.values()
            )
            or not math.isclose(sum(probabilities.values()), 1.0)
        ):
            raise ValueError(
                f"episode.user.preference_initialization.{feature}.probabilities "
                "must be a probability distribution over canonical values"
            )
        if latent_preferences[feature] not in probabilities:
            raise ValueError(
                f"episode.user.latent_preferences.{feature} must belong to "
                "the frozen preference distribution"
            )
        if (
            "sampled_value" in feature_initialization
            and feature_initialization["sampled_value"]
            != latent_preferences[feature]
        ):
            raise ValueError(
                f"episode.user.preference_initialization.{feature}.sampled_value "
                "must match the frozen latent preference"
            )
        if "allowed_values" in feature_initialization:
            allowed_values = feature_initialization["allowed_values"]
            if (
                not isinstance(allowed_values, list)
                or len(allowed_values) != len(set(allowed_values))
                or set(allowed_values) != expected_support
            ):
                raise ValueError(
                    f"episode.user.preference_initialization.{feature}.allowed_values "
                    "must match the query-conditioned support"
                )
    generation = _mapping(
        user["preference_generation"],
        "episode.user.preference_generation",
    )
    expected_generation = {
        "model": "INDEPENDENT_CONDITIONAL_CATEGORICAL",
        "correlations": "NOT_MODELED",
        "history_prior": "LAPLACE_SMOOTHED_PER_FEATURE",
        "query_conditioning": "RESTRICT_SUPPORT_TO_REVEALED_VALUES",
    }
    if generation != expected_generation:
        raise ValueError(
            "episode.user.preference_generation must identify the "
            "approved independent preference model"
        )

    environment = _mapping(
        record["initial_environment"],
        "episode.initial_environment",
    )
    _required_fields(
        environment,
        "episode.initial_environment",
        {
            "recommender_outputs",
            "books",
            "exposures",
        },
    )
    for field in (
        "recommender_outputs",
        "books",
        "exposures",
    ):
        if not isinstance(environment[field], list):
            raise ValueError(
                f"episode.initial_environment.{field} must be an array"
            )

    _validate_configuration(record["configuration"], "episode.configuration")
    if "preparation_usage" in record:
        _mapping(record["preparation_usage"], "episode.preparation_usage")
    return record


def _validate_run(record):
    record = _mapping(record, "run")
    _required_fields(
        record,
        "run",
        {
            "schema_version",
            "episode_id",
            "condition",
            "events",
            "terminal_status",
            "final_state",
            "usage",
        },
    )
    if record["schema_version"] != SCHEMA_VERSION:
        if record["schema_version"] < SCHEMA_VERSION:
            raise ValueError(
                "Run artifact predates Model 1 "
                f"(schema_version={record['schema_version']}); "
                "do not compare it with a Model 1 run"
            )
        raise ValueError(f"Unsupported run schema_version: {record['schema_version']}")
    _nonempty_string(record["episode_id"], "run.episode_id")
    _nonempty_string(record["condition"], "run.condition")
    _nonempty_string(record["terminal_status"], "run.terminal_status")
    if not isinstance(record["events"], list):
        raise ValueError("run.events must be an array")
    for expected_id, event in enumerate(record["events"], start=1):
        event = _mapping(event, f"run.events[{expected_id - 1}]")
        _required_fields(
            event,
            f"run.events[{expected_id - 1}]",
            {"event_id", "type", "request_id", "user_step", "data"},
        )
        if event["event_id"] != expected_id:
            raise ValueError("run event_id values must be sequential from 1")
        _nonempty_string(event["type"], f"run.events[{expected_id - 1}].type")
        if event["request_id"] is not None:
            _nonempty_string(
                event["request_id"],
                f"run.events[{expected_id - 1}].request_id",
            )
        if (
            not isinstance(event["user_step"], int)
            or isinstance(event["user_step"], bool)
            or event["user_step"] < 0
        ):
            raise ValueError(
                f"run.events[{expected_id - 1}].user_step must be a "
                "non-negative integer"
            )
        _mapping(event["data"], f"run.events[{expected_id - 1}].data")
    _mapping(record["final_state"], "run.final_state")
    if "configuration" in record:
        _validate_configuration(record["configuration"], "run.configuration")

    usage = _mapping(record["usage"], "run.usage")
    _required_fields(
        usage,
        "run.usage",
        {"shared_preparation", "condition_execution", "actually_paid"},
    )
    for field in ("shared_preparation", "condition_execution", "actually_paid"):
        _mapping(usage[field], f"run.usage.{field}")
    return record


def create_episode(
    *,
    episode_id,
    source,
    request,
    replication,
    user,
    initial_environment,
    configuration,
    preparation_usage=None,
):
    user = dict(user)
    if "user_realization_key" not in user:
        # Fixtures and programmatic callers may omit this derived field, but
        # persisted episodes never do.  Loading an old artifact still fails
        # validation instead of silently changing its User realization.
        user["user_realization_key"] = user_realization_key(
            profile_id=user.get("profile_id"),
            source=source,
            request=request,
            eligible_prior_history=user.get("eligible_prior_history", []),
            seed=replication.get("seed"),
        )
    if "attention_stratum" not in user:
        # Programmatic fixtures can omit deterministic derived fields; written
        # prepared episodes always carry their frozen realization explicitly.
        user["attention_stratum"] = "UNSTRATIFIED"
    if "attention_budget_quantile" not in user:
        quantile = attention_quantile(
            user_realization_key=user["user_realization_key"],
            stratum=user["attention_stratum"],
        )
        user["attention_budget_quantile"] = {
            "numerator": quantile.numerator,
            "denominator": quantile.denominator,
        }
    if "attention_budget" not in user:
        user["attention_budget"] = attention_budget_from_quantile(
            quantile_from_record(user["attention_budget_quantile"])
        )
    record = {
        "schema_version": SCHEMA_VERSION,
        "episode_id": episode_id,
        "source": source,
        "request": request,
        "replication": replication,
        "user": user,
        "initial_environment": initial_environment,
        "configuration": configuration,
    }
    if preparation_usage is not None:
        record["preparation_usage"] = preparation_usage
    return _validate_episode(_json_copy(record, "episode"))


def create_run(
    *,
    episode_id,
    condition,
    events,
    terminal_status,
    final_state,
    usage,
    configuration=None,
):
    record = {
        "schema_version": SCHEMA_VERSION,
        "episode_id": episode_id,
        "condition": condition,
        "events": events,
        "terminal_status": terminal_status,
        "final_state": final_state,
        "usage": usage,
    }
    if configuration is not None:
        record["configuration"] = configuration
    return _validate_run(_json_copy(record, "run"))


def _write(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(
            record,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def write_episode(path, episode):
    _write(path, _validate_episode(_json_copy(episode, "episode")))


def write_run(path, run):
    _write(path, _validate_run(_json_copy(run, "run")))


def _load(path, name):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load {name}: {error}") from error


def load_episode(path):
    return _validate_episode(_load(path, "episode"))


def load_run(path):
    return _validate_run(_load(path, "run"))
