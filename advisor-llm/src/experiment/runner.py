from copy import deepcopy
from functools import partial
from pathlib import Path

from completion import LlmCreditExhaustedError, LlmReplayError, LlmRequestTimeoutError
from openai import APIError, APIStatusError
from requests import RequestException
from advisor.context.books.knowledge import ExternalDependencyError
from completion import capture_cache_usage
from completion import capture_llm_usage
from config import ADVISOR_QUERY_REFORMULATION_ENABLED, user_behavior_parameters
from session import run_prepared_episode
from recommenders import RecommenderTransportError

from advisor.policy import (
    select_always_silent_action,
    select_heuristic_action,
    select_fixed_priority_action,
    select_uniform_valid_action,
)
from advisor.policy.llm_selector import select_llm_advisor_action_with_model
from .artifacts import create_run, load_episode, write_run
from .snapshot import configuration_snapshot
from completion import paid_usage, usage_cost_totals, usage_snapshot


NO_ADVISOR = "NO_ADVISOR"
ALWAYS_SILENT = "ALWAYS_SILENT"
UNIFORM_ACTION_POLICY = "UNIFORM_ACTION_POLICY"
FIXED_PRIORITY_POLICY = "FIXED_PRIORITY_POLICY"
HEURISTIC_ACTION_POLICY = "HEURISTIC_ACTION_POLICY"
LLM_ADVISOR_POLICY = "LLM_ADVISOR_POLICY"

BUILTIN_POLICIES = (
    NO_ADVISOR,
    ALWAYS_SILENT,
    UNIFORM_ACTION_POLICY,
    FIXED_PRIORITY_POLICY,
    HEURISTIC_ACTION_POLICY,
    LLM_ADVISOR_POLICY,
)
_CONDITION_POLICY = object()


SHARED_ENVIRONMENT_TRANSPORT_ERRORS = (
    ExternalDependencyError,
    RecommenderTransportError,
)
ADVISOR_TRANSPORT_ERRORS = (
    LlmRequestTimeoutError,
    LlmReplayError,
    APIError,
    RequestException,
)


def _http_status_code(error):
    if isinstance(error, APIStatusError):
        return error.status_code
    if isinstance(error, RequestException):
        response = getattr(error, "response", None)
        return getattr(response, "status_code", None)
    return None


def is_provider_configuration_failure(error):
    """Return whether a deterministic client/schema error must abort a run."""
    status_code = _http_status_code(error)
    return (
        isinstance(status_code, int)
        and 400 <= status_code < 500
        and status_code not in {408, 429}
    )


def _technical_failure(error, *, condition, shared_environment):
    if shared_environment:
        if isinstance(error, RecommenderTransportError):
            actor = "RECOMMENDER"
            task = "RECOMMENDER_RESPONSE"
        else:
            actor = "ENVIRONMENT"
            task = "BOOK_KNOWLEDGE"
        scope = "SHARED_ENVIRONMENT"
    else:
        actor = "ADVISOR" if condition == LLM_ADVISOR_POLICY else "CONDITION"
        task = "ADVISOR_POLICY"
        scope = "CONDITION"
    return {
        "type": (
            "TIMEOUT" if isinstance(error, LlmRequestTimeoutError)
            else type(error).__name__
        ),
        "message": str(error),
        "failure_scope": scope,
        "actor": actor,
        "task": task,
        "shared_transport_failure": shared_environment,
        # The orchestrator removes all condition results for this frozen
        # episode and re-executes every arm together on --resume.
        "paired_rerun_required": True,
    }


def advisor_architecture_for_condition(condition):
    if condition == LLM_ADVISOR_POLICY:
        return "PLANNER_GUIDE_SPECIALIST"
    return None


def _empty_usage():
    return usage_snapshot([], [])


def _shared_lazy_environment_usage(state):
    units = state.get("shared_lazy_environment_units", [])
    if not isinstance(units, list):
        raise ValueError("shared_lazy_environment_units must be a list")
    events = []
    records = []
    for unit in units:
        if not isinstance(unit, dict):
            raise ValueError("Shared lazy environment unit must be an object")
        usage = unit.get("usage")
        if not isinstance(usage, dict) or not isinstance(
            usage.get("llm_events"), list,
        ):
            raise ValueError("Shared lazy environment unit lacks recorded usage")
        events.extend(deepcopy(usage["llm_events"]))
        records.append({
            "scope": deepcopy(unit.get("scope")),
            "materialized": bool(unit.get("materialized")),
            "usage": deepcopy(usage),
        })
    return {
        **usage_snapshot(events, []),
        "units": records,
    }


def _condition_usage_without_shared_lazy_events(state, llm_events, cache_events):
    indexes = _shared_lazy_environment_event_indexes(state)
    return usage_snapshot(
        [event for index, event in enumerate(llm_events) if index not in indexes],
        cache_events,
    )


def _shared_lazy_environment_event_indexes(state):
    indexes = set()
    for unit in state.get("shared_lazy_environment_units", []):
        if not isinstance(unit, dict) or not unit.get("materialized"):
            continue
        event_indexes = unit.get("event_indexes", [])
        if not isinstance(event_indexes, list) or not all(
            isinstance(index, int) and not isinstance(index, bool)
            for index in event_indexes
        ):
            raise ValueError("Shared lazy environment event indexes are invalid")
        indexes.update(event_indexes)
    return indexes


def _run_usage(
    shared_preparation,
    shared_lazy_environment,
    condition_execution,
    actually_paid,
    *,
    paid_shared_lazy_environment=None,
    paid_condition_execution=None,
):
    if paid_shared_lazy_environment is None:
        paid_shared_lazy_environment = _empty_usage()
    if paid_condition_execution is None:
        paid_condition_execution = actually_paid
    return {
        "shared_preparation": deepcopy(shared_preparation),
        "shared_lazy_environment": deepcopy(shared_lazy_environment),
        "condition_execution": condition_execution,
        "actually_paid": actually_paid,
        # `actually_paid` is the physical provider receipt for this arm.  The
        # two fields below partition it so reports can show a lazy Query unit
        # once, without charging it to the policy decision that consumed it.
        "paid_shared_lazy_environment": paid_shared_lazy_environment,
        "paid_condition_execution": paid_condition_execution,
        "episode_modeled_cost": usage_cost_totals([
            shared_preparation,
            shared_lazy_environment,
            condition_execution,
        ]),
        "episode_paid_cost": usage_cost_totals([
            shared_preparation,
            actually_paid,
        ]),
    }


def _model_arguments(episode):
    models = episode["configuration"]["models"]
    advisor_model = models.get("ADVISOR")
    if advisor_model is not None and not isinstance(advisor_model, str):
        raise ValueError("configuration.models.ADVISOR must be a string")

    recommender_models = models.get("RECOMMENDERS")
    if recommender_models is None:
        recommender_models = [
            models[key]
            for key in sorted(models)
            if key.startswith("R") and key[1:].isdigit()
        ] or None
    if recommender_models is not None and (
        not isinstance(recommender_models, list)
        or not all(isinstance(model, str) for model in recommender_models)
    ):
        raise ValueError(
            "configuration.models.RECOMMENDERS must be an array of strings"
        )
    return advisor_model, recommender_models


def _advisor_policy_task_models(advisor_policy_model):
    if advisor_policy_model is None:
        return None
    if not isinstance(advisor_policy_model, str) or not advisor_policy_model:
        raise ValueError("advisor_policy_model must be a non-empty string")
    return {
        "selector": advisor_policy_model,
        "guide_specialist": advisor_policy_model,
    }


def _final_state(state):
    final_state = deepcopy(state)
    final_state.pop("evaluation_events", None)
    return final_state


def with_user_behavior(episode, parameters):
    """Execute a frozen episode under explicitly supplied User behavior.

    The prepared environment is unchanged; each run records the parameters it
    actually used in its configuration snapshot.
    """
    episode = deepcopy(episode)
    episode["configuration"]["parameters"]["user_behavior"] = (
        user_behavior_parameters(parameters)
    )
    return episode


def execute_condition(
    episode,
    condition,
    *,
    advisor_policy=_CONDITION_POLICY,
    advisor_policy_model=None,
    shared_preparation_usage=None,
    print_fn=lambda _: None,
    trace_fn=None,
    recommender_response_ledger=None,
    user_behavior_override=None,
):
    if not isinstance(condition, str) or not condition.strip():
        raise ValueError("condition must be a non-empty string")
    if user_behavior_override is not None:
        episode = with_user_behavior(episode, user_behavior_override)
    policy_task_models = _advisor_policy_task_models(advisor_policy_model)
    if policy_task_models is not None and condition != LLM_ADVISOR_POLICY:
        raise ValueError("advisor_policy_model is only valid for LLM_ADVISOR_POLICY")
    if advisor_policy is _CONDITION_POLICY:
        if condition == LLM_ADVISOR_POLICY:
            selected_policy = (
                _CONDITION_POLICY if advisor_policy_model is None
                else partial(
                    select_llm_advisor_action_with_model,
                    policy_model=advisor_policy_model,
                )
            )
        elif condition == NO_ADVISOR:
            selected_policy = None
        elif condition == ALWAYS_SILENT:
            selected_policy = select_always_silent_action
        elif condition == UNIFORM_ACTION_POLICY:
            selected_policy = select_uniform_valid_action
        elif condition == FIXED_PRIORITY_POLICY:
            selected_policy = select_fixed_priority_action
        elif condition == HEURISTIC_ACTION_POLICY:
            selected_policy = select_heuristic_action
        else:
            raise ValueError(
                f"Unknown built-in policy: {condition}. "
                "Supply advisor_policy for a custom condition."
            )
    elif advisor_policy is not None and not callable(advisor_policy):
        raise ValueError("advisor_policy must be callable or None")
    else:
        selected_policy = advisor_policy

    if shared_preparation_usage is None:
        shared_preparation_usage = episode.get(
            "preparation_usage",
            usage_snapshot([], []),
        )
    elif not isinstance(shared_preparation_usage, dict):
        raise ValueError("shared_preparation_usage must be an object")

    advisor_model, recommender_models = _model_arguments(episode)
    llm_events = []
    cache_events = []
    arguments = {
        "recommender_models": recommender_models,
        "advisor_model": advisor_model,
        "print_fn": print_fn,
        "trace_fn": trace_fn,
    }
    if selected_policy is not _CONDITION_POLICY:
        arguments["advisor_policy"] = selected_policy
    if recommender_response_ledger is not None:
        arguments["recommender_response_ledger"] = recommender_response_ledger
    arguments["allow_query_reformulation"] = ADVISOR_QUERY_REFORMULATION_ENABLED
    try:
        with (
            capture_llm_usage(llm_events),
            capture_cache_usage(cache_events),
        ):
            state = run_prepared_episode(episode, **arguments)
    except LlmCreditExhaustedError:
        raise
    except (APIError, RequestException) as error:
        if is_provider_configuration_failure(error):
            status_code = _http_status_code(error)
            raise ValueError(
                "Provider configuration failure (HTTP "
                f"{status_code}) during {condition}; aborting instead of "
                "recording a transport exclusion"
            ) from error
        condition_usage = usage_snapshot(llm_events, cache_events)
        return create_run(
            episode_id=episode["episode_id"],
            condition=condition,
            events=[],
            terminal_status="ERROR",
            final_state={
                "technical_failure": _technical_failure(
                    error, condition=condition, shared_environment=False,
                ),
            },
            configuration=configuration_snapshot(
                episode["configuration"]["models"],
                policy=condition,
                advisor_architecture=advisor_architecture_for_condition(condition),
                advisor_policy_task_models=policy_task_models,
                behavior_parameters=episode["configuration"]["parameters"][
                    "user_behavior"
                ],
                frozen_environment_version=episode["configuration"]["environment_version"],
            ),
            usage=_run_usage(
                shared_preparation_usage,
                _empty_usage(),
                condition_usage,
                paid_usage(llm_events),
            ),
        )
    except ADVISOR_TRANSPORT_ERRORS as error:
        condition_usage = usage_snapshot(llm_events, cache_events)
        return create_run(
            episode_id=episode["episode_id"],
            condition=condition,
            events=[],
            terminal_status="ERROR",
            final_state={
                "technical_failure": _technical_failure(
                    error, condition=condition, shared_environment=False,
                ),
            },
            configuration=configuration_snapshot(
                episode["configuration"]["models"],
                policy=condition,
                advisor_architecture=advisor_architecture_for_condition(condition),
                advisor_policy_task_models=policy_task_models,
                behavior_parameters=episode["configuration"]["parameters"][
                    "user_behavior"
                ],
                frozen_environment_version=episode["configuration"]["environment_version"],
            ),
            usage=_run_usage(
                shared_preparation_usage,
                _empty_usage(),
                condition_usage,
                paid_usage(llm_events),
            ),
        )
    except SHARED_ENVIRONMENT_TRANSPORT_ERRORS as error:
        condition_usage = usage_snapshot(llm_events, cache_events)
        return create_run(
            episode_id=episode["episode_id"],
            condition=condition,
            events=[],
            terminal_status="ERROR",
            final_state={
                "technical_failure": _technical_failure(
                    error, condition=condition, shared_environment=True,
                ),
            },
            configuration=configuration_snapshot(
                episode["configuration"]["models"],
                policy=condition,
                advisor_architecture=advisor_architecture_for_condition(condition),
                advisor_policy_task_models=policy_task_models,
                behavior_parameters=episode["configuration"]["parameters"][
                    "user_behavior"
                ],
                frozen_environment_version=episode["configuration"][
                    "environment_version"
                ],
            ),
            usage=_run_usage(
                shared_preparation_usage,
                _empty_usage(),
                condition_usage,
                paid_usage(llm_events),
            ),
        )

    shared_lazy_environment = _shared_lazy_environment_usage(state)
    shared_lazy_event_indexes = _shared_lazy_environment_event_indexes(state)
    condition_usage = _condition_usage_without_shared_lazy_events(
        state, llm_events, cache_events,
    )
    return create_run(
        episode_id=episode["episode_id"],
        condition=condition,
        events=state["evaluation_events"],
        terminal_status=state["status"],
        final_state=_final_state(state),
        configuration=configuration_snapshot(
            episode["configuration"]["models"],
            policy=condition,
            advisor_architecture=advisor_architecture_for_condition(condition),
            advisor_policy_task_models=policy_task_models,
            behavior_parameters=episode["configuration"]["parameters"][
                "user_behavior"
            ],
            frozen_environment_version=episode["configuration"][
                "environment_version"
            ],
        ),
        usage=_run_usage(
            shared_preparation_usage,
            shared_lazy_environment,
            condition_usage,
            paid_usage(llm_events),
            paid_shared_lazy_environment=paid_usage([
                event for index, event in enumerate(llm_events)
                if index in shared_lazy_event_indexes
            ]),
            paid_condition_execution=paid_usage([
                event for index, event in enumerate(llm_events)
                if index not in shared_lazy_event_indexes
            ]),
        ),
    )


def execute_condition_file(
    episode_path,
    output_path,
    condition,
    *,
    advisor_policy=_CONDITION_POLICY,
    advisor_policy_model=None,
    shared_preparation_usage=None,
    overwrite=False,
    print_fn=lambda _: None,
    trace_fn=None,
    recommender_response_ledger=None,
    user_behavior_override=None,
):
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Run output already exists: {output_path}")
    episode = load_episode(episode_path)
    run = execute_condition(
        episode,
        condition,
        advisor_policy=advisor_policy,
        advisor_policy_model=advisor_policy_model,
        shared_preparation_usage=shared_preparation_usage,
        print_fn=print_fn,
        trace_fn=trace_fn,
        recommender_response_ledger=recommender_response_ledger,
        user_behavior_override=user_behavior_override,
    )
    write_run(output_path, run)
    return run
