from copy import deepcopy
from pathlib import Path

from advisor import (
    extract_query_context,
    extract_recommendation_batch,
    profile_recommended_books,
)
from advisor.context.books.enrichment import enrich_book
from advisor.context.books.errors import EnvironmentContentError
from advisor.context.books.knowledge import UnresolvedBookIdentityError
from advisor.context.query_context import QueryContextSemanticError
from completion import LlmCreditExhaustedError, capture_cache_usage
from config import (
    ADVISOR_LLM,
    BOOK_ENRICHMENT_CACHE_DIR,
    llm_task_provider,
    llm_options,
    use_llm_provider,
)
from completion import capture_llm_usage
from recommenders import (
    classify_recommender_outputs,
    partition_recommender_outputs,
    run_recommenders,
)
from user import (
    User,
    quantile_record,
    user_realization_key,
)

from .artifacts import create_episode, write_episode
from .snapshot import configuration_snapshot, environment_version
from completion import usage_snapshot


class EpisodePreparationError(RuntimeError):
    def __init__(self, error, usage):
        super().__init__(str(error))
        self.error_type = type(error).__name__
        self.usage = usage
        self.failure_class = (
            "SEMANTIC_Q0"
            if isinstance(error, QueryContextSemanticError)
            else "RETRYABLE_PREPARATION"
        )

    @property
    def terminal(self):
        return self.failure_class == "SEMANTIC_Q0"


def _episode_models(
    user,
    advisor_model,
    recommender_models,
    recommender_outputs,
):
    advisor_task_models = {}
    for task in ADVISOR_LLM["task_parameters"]:
        with use_llm_provider(llm_task_provider(ADVISOR_LLM, task)):
            advisor_task_models[task] = llm_options(
                ADVISOR_LLM,
                task=task,
            )["model"]
    models = {
        "USER": user.model,
        "RECOMMENDERS": (
            list(recommender_models)
            if recommender_models is not None
            else [output["model"] for output in recommender_outputs]
        ),
        "ADVISOR_TASK_MODELS": advisor_task_models,
    }
    if advisor_model is not None:
        models["ADVISOR"] = advisor_model
    return models


def _build_episode(
    *,
    episode_id,
    source,
    query,
    profile_id,
    historical_books,
    profile_history_books,
    seed,
    replication_id,
    recipient="SELF",
    advisor_model=None,
    recommender_models=None,
    user_model=None,
    query_cache_dir=None,
    frozen_query_context=None,
    book_cache_dir=BOOK_ENRICHMENT_CACHE_DIR,
    code_revision=None,
    recommender_response_ledger=None,
    attention_stratum="UNSTRATIFIED",
):
    frozen_environment_version = environment_version(advisor_model=advisor_model)
    canonical_profile_registry = {}
    constraint_assessment_registry = {}
    excluded_profile_history_books = []
    query_context = (
        deepcopy(frozen_query_context)
        if frozen_query_context is not None
        else extract_query_context(
            query,
            model=advisor_model,
            cache_dir=query_cache_dir,
        )
    )
    if historical_books and profile_history_books:
        raise ValueError(
            "Provide either historical_books or profile_history_books, not both"
        )
    if profile_history_books:
        historical_books = []
        for book in profile_history_books:
            history_book = {
                **book,
                "author": book["author"] or "unknown",
            }
            try:
                historical_books.append(enrich_book(
                    history_book,
                    model=advisor_model,
                    cache_dir=book_cache_dir,
                    environment_version=frozen_environment_version["sha256"],
                )[0])
            except UnresolvedBookIdentityError as error:
                excluded_profile_history_books.append({
                    "book_id": history_book.get("book_id"),
                    "title": history_book.get("title"),
                    "author": history_book.get("author"),
                    "reason": str(error),
                })

    request = {
        "query": query,
        "recipient": recipient,
        "constraints": query_context["constraints"],
        "constraint_evidence": query_context["constraint_evidence"],
        "initially_revealed_preferences": query_context[
            "revealed_preferences"
        ],
        "initially_incorporated_preferences": query_context[
            "revealed_preferences"
        ],
    }
    realization_key = user_realization_key(
        profile_id=profile_id,
        source=source,
        request=request,
        eligible_prior_history=historical_books,
        seed=seed,
    )
    user = User(
        historical_books=historical_books,
        user_id=profile_id,
        model=user_model,
        seed=seed,
        user_realization_key=realization_key,
        attention_stratum=attention_stratum,
    )
    user.start_session(query_context["revealed_preferences"])

    recommender_arguments = {"models": recommender_models}
    if recommender_response_ledger is not None:
        recommender_arguments.update({
            "response_ledger": recommender_response_ledger,
            "ledger_scope": {
                "episode_id": episode_id,
                "query_key": "Q0",
                "environment_version": frozen_environment_version["sha256"],
            },
        })
    recommender_outputs = run_recommenders(query, **recommender_arguments)
    recommender_outputs, unavailable_recommender_outputs = (
        partition_recommender_outputs(recommender_outputs)
    )
    unresolved_books = []
    environment_content_failure = None
    try:
        extracted = (
            extract_recommendation_batch(
                recommender_outputs,
                model=advisor_model,
                request_id="Q01",
                query_constraints=query_context["constraints"],
            )
            if recommender_outputs
            else {"books": []}
        )
        books = profile_recommended_books(
            extracted["books"],
            query_context["constraints"],
            query_constraint_evidence=query_context["constraint_evidence"],
            model=advisor_model,
            book_cache_dir=book_cache_dir,
            unresolved_books=unresolved_books,
            environment_version=frozen_environment_version["sha256"],
            canonical_profile_registry=canonical_profile_registry,
            constraint_assessment_registry=constraint_assessment_registry,
        )
    except EnvironmentContentError as error:
        extracted = {"books": []}
        books = []
        environment_content_failure = {
            "reason": "ENVIRONMENT_CONTENT_UNUSABLE",
            "stage": error.stage or "unknown",
            "message": str(error),
        }
    if extracted["books"] and not books and unresolved_books:
        environment_content_failure = {
            "reason": "ENVIRONMENT_CONTENT_UNUSABLE",
            "stage": "book_enrichment",
            "message": "No extracted Book could be enriched.",
        }
    recommender_outputs = classify_recommender_outputs(
        recommender_outputs,
        extracted["books"],
    )
    exposures = [
        exposure
        for book in books
        for exposure in book.get("exposures", [])
    ]
    return create_episode(
        episode_id=episode_id,
        source=source,
        request=request,
        replication={"replication_id": replication_id, "seed": seed},
        user={
            "profile_id": str(profile_id),
            "eligible_prior_history": historical_books,
            "latent_preferences": user.initial_latent_preferences,
            "preference_initialization": user.preference_initialization,
            "preference_generation": user.preference_generation,
            "choice_acceptance_k": user.choice_acceptance_k,
            "user_realization_key": user.user_realization_key,
            "attention_budget_quantile": quantile_record(
                user.attention_budget_quantile
            ),
            "attention_budget": user.attention_budget,
            "attention_stratum": user.attention_stratum,
        },
        initial_environment={
            "recommender_outputs": recommender_outputs,
            "books": books,
            "exposures": exposures,
            "unresolved_books": unresolved_books,
            "excluded_profile_history_books": excluded_profile_history_books,
            "unavailable_recommender_outputs": unavailable_recommender_outputs,
            "environment_content_failure": environment_content_failure,
        },
        configuration=configuration_snapshot(
            _episode_models(
                user,
                advisor_model,
                recommender_models,
                recommender_outputs,
            ),
            code_revision=code_revision,
            frozen_environment_version=frozen_environment_version,
        ),
    )


def prepare_episode(
    *,
    episode_id,
    source,
    query,
    profile_id,
    historical_books,
    seed,
    replication_id,
    profile_history_books=None,
    recipient="SELF",
    advisor_model=None,
    recommender_models=None,
    user_model=None,
    query_cache_dir=None,
    frozen_query_context=None,
    book_cache_dir=BOOK_ENRICHMENT_CACHE_DIR,
    code_revision=None,
    recommender_response_ledger=None,
    attention_stratum="UNSTRATIFIED",
):
    llm_events = []
    cache_events = []
    with (
        capture_llm_usage(llm_events),
        capture_cache_usage(cache_events),
    ):
        try:
            episode = _build_episode(
                episode_id=episode_id,
                source=source,
                query=query,
                profile_id=profile_id,
                historical_books=historical_books,
                profile_history_books=profile_history_books or [],
                seed=seed,
                replication_id=replication_id,
                recipient=recipient,
                advisor_model=advisor_model,
                recommender_models=recommender_models,
                user_model=user_model,
                query_cache_dir=query_cache_dir,
                frozen_query_context=frozen_query_context,
                book_cache_dir=book_cache_dir,
                code_revision=code_revision,
                recommender_response_ledger=recommender_response_ledger,
                attention_stratum=attention_stratum,
            )
        except LlmCreditExhaustedError:
            raise
        except Exception as error:
            raise EpisodePreparationError(
                error,
                usage_snapshot(llm_events, cache_events),
            ) from error
    return episode, usage_snapshot(llm_events, cache_events)


def replicate_episode(
    frozen_episode,
    *,
    episode_id,
    seed,
    replication_id,
    profile_id=None,
    historical_books=None,
    user_model=None,
    attention_stratum="UNSTRATIFIED",
):
    """Create a User replication inside an already prepared request environment."""
    request = frozen_episode["request"]
    frozen_user = frozen_episode["user"]
    historical_books = (
        frozen_user["eligible_prior_history"]
        if historical_books is None
        else historical_books
    )
    profile_id = frozen_user["profile_id"] if profile_id is None else profile_id
    realization_key = user_realization_key(
        profile_id=profile_id,
        source=frozen_episode["source"],
        request=request,
        eligible_prior_history=historical_books,
        seed=seed,
    )
    user = User(
        historical_books=historical_books,
        user_id=profile_id,
        model=user_model,
        seed=seed,
        user_realization_key=realization_key,
        attention_stratum=attention_stratum,
    )
    user.start_session(request["initially_revealed_preferences"])

    configuration = deepcopy(frozen_episode["configuration"])
    configuration["models"]["USER"] = user.model
    return create_episode(
        episode_id=episode_id,
        source=deepcopy(frozen_episode["source"]),
        request=deepcopy(request),
        replication={"replication_id": replication_id, "seed": seed},
        user={
            "profile_id": str(profile_id),
            "eligible_prior_history": deepcopy(historical_books),
            "latent_preferences": user.initial_latent_preferences,
            "preference_initialization": user.preference_initialization,
            "preference_generation": user.preference_generation,
            "choice_acceptance_k": user.choice_acceptance_k,
            "user_realization_key": user.user_realization_key,
            "attention_budget_quantile": quantile_record(
                user.attention_budget_quantile
            ),
            "attention_budget": user.attention_budget,
            "attention_stratum": user.attention_stratum,
        },
        initial_environment=deepcopy(frozen_episode["initial_environment"]),
        configuration=configuration,
    )


def write_prepared_episode(
    episode_path,
    episode,
    preparation_usage,
    *,
    overwrite=False,
):
    episode_path = Path(episode_path)
    if episode_path.exists() and not overwrite:
        raise FileExistsError(
            f"Prepared episode output already exists: {episode_path}"
        )
    prepared_episode = deepcopy(episode)
    prepared_episode["preparation_usage"] = preparation_usage
    write_episode(episode_path, prepared_episode)
    return episode_path
