from pathlib import Path
from contextlib import contextmanager
from dotenv import load_dotenv
import os


BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
BOOK_ENRICHMENT_CACHE_DIR = BASE_DIR / "cache" / "book_enrichment"
BOOK_LOOKUP_CACHE_DIR = BASE_DIR / "cache" / "book_lookup"

load_dotenv(ENV_PATH, override=True)

GOOGLE_BOOKS_API_KEY = os.environ["GOOGLE_BOOKS_API_KEY"]
LLM_REQUEST_TIMEOUT_SECONDS = 90.0
# One initial request plus at most two automatic retries for transient
# transport failures. This affects reliability only, not the simulation model.
LLM_MAX_RETRIES = 2
# The selector's largest observed queue in the development run had 19 Book
# identifiers. A 600-character reason covers the observed p95 explanation.
# Seven A2 Planner calls reached the former 1,024-token ceiling before
# serializing a complete structured decision. The Planner therefore receives
# 2,048 tokens. The Guide specialist receives the same: in the Goodreads test
# run with grounded book talks, three of its calls spent all 1,024 tokens on
# reasoning and returned no parameters.
SELECTOR_REASON_MAX_CHARACTERS = 600
PLANNER_MAX_OUTPUT_TOKENS = 2048
GUIDE_SPECIALIST_MAX_OUTPUT_TOKENS = 2048
ITEM_DETAIL_MAX_OUTPUT_TOKENS = 128

# Baseline simulation scenario. These are not estimates of human behavior.
# Change this single block before preparing a new experiment; prepared episodes
# retain their own frozen copy. Do not tune values after inspecting results.
# Sensitivity candidates, when budget permits a separately pre-specified run:
# episode_horizon_steps: 30, 60; abandonment_scale: 0.5, 1.5.
USER_BEHAVIOR_PARAMETERS = {
    "episode_horizon_steps": 45,
    "abandonment_reference_steps": 70,
    "abandonment_scale": 1.0,
    # Exploratory "impatient User" scenario. None disables a rule. Episodes
    # frozen before these rules existed carry neither key and run without them.
    # A: the User abandons when the Advisor asks one more preference question
    # after this many consecutive questions without a Guide, endorsement, or
    # Query. Each test scenario sets its own value; the earlier scenario used 8,
    # the most restrictive published CRS simulator patience cap.
    "max_consecutive_preference_questions": 6,
    # B: the User abandons instead of processing one more Book after this many
    # consecutive new Books that did not enter the shortlist; a shortlisted Book
    # resets the count, because unproductive reading, not reading itself, tires.
    # Each test scenario sets its own value; the earlier scenario used 5, the
    # small-list condition of the choice-overload studies (Bollen et al., 2010).
    "max_consecutive_unproductive_books": 3,
}
# QUERY_REFORMULATION is withdrawn from every arm: in the Model 1 runs it
# was chosen only when no queued Book matched the requested preference, which
# almost never happened, and its sessions mostly ended with attention exhausted.
ADVISOR_QUERY_REFORMULATION_ENABLED = False
OPTIONAL_USER_BEHAVIOR_LIMITS = (
    "max_consecutive_preference_questions",
    "max_consecutive_unproductive_books",
)


def user_behavior_parameters(parameters=None):
    parameters = dict(
        USER_BEHAVIOR_PARAMETERS if parameters is None else parameters
    )
    required = set(USER_BEHAVIOR_PARAMETERS) - set(OPTIONAL_USER_BEHAVIOR_LIMITS)
    if not required <= set(parameters) <= set(USER_BEHAVIOR_PARAMETERS):
        raise ValueError(
            "user behavior parameters must contain exactly: "
            + ", ".join(sorted(required))
            + " (optionally: "
            + ", ".join(OPTIONAL_USER_BEHAVIOR_LIMITS)
            + ")"
        )
    for name in OPTIONAL_USER_BEHAVIOR_LIMITS:
        value = parameters.get(name)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer or None")
    for name in (
        "episode_horizon_steps",
        "abandonment_reference_steps",
    ):
        if (
            not isinstance(parameters[name], int)
            or isinstance(parameters[name], bool)
            or parameters[name] < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
    for name in required - {
        "episode_horizon_steps",
        "abandonment_reference_steps",
    }:
        value = parameters[name]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or value < 0
        ):
            raise ValueError(f"{name} must be a non-negative number")
    return parameters

LLM_PROVIDERS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "verify": True,
        "request_extra_body": {
            "usage": {"include": True},
        },
        "structured_output_extra_body": {
            "provider": {"require_parameters": True},
        },
    },
    "litellm": {
        "base_url_env": "LITELLM_BASE_URL",
        "api_key_env": "LITELLM_API_KEY",
        "verify": False,
        # The proxy caches identical requests by default, which returns one
        # sample for every Planner vote and reuses answers across runs.
        "request_extra_body": {"cache": {"no-cache": True, "no-store": True}},
        "structured_output_extra_body": {},
    },
}
LLM_PROVIDER_NAMES = tuple(LLM_PROVIDERS)
_llm_provider = "openrouter"

ADVISOR_LLM = {
    "actor": "ADVISOR",
    "models": {
        "openrouter": "openai/gpt-5.4",
        "litellm": "claude-sonnet-4.6-m2",
    },
    "parameters": {
        "max_tokens": 4096,
    },
    "task_parameters": {
        "query_context": {
            # Bedrock rejects the Q0 schema for Sonnet and Haiku as a strict
            # grammar that is too large; Opus 4.8 accepts it.
            "models": {
                "openrouter": "openai/gpt-5.4",
                "litellm": "claude-opus-4.8-m2",
            },
            "max_tokens": 4096,
            # OpenRouter-only extension; Bedrock rejects the field.
            "provider_extra_body": {
                "openrouter": {"reasoning": {"effort": "low"}},
            },
        },
        "selector": {
            "models": {
                "openrouter": "openai/gpt-5.4-mini",
                "litellm": "claude-sonnet-4.6-m2",
            },
            "max_tokens": PLANNER_MAX_OUTPUT_TOKENS,
            # OpenRouter-only extension; Bedrock rejects the field.
            "provider_extra_body": {
                "openrouter": {"reasoning": {"effort": "low"}},
            },
        },
        "item_detail": {
            "models": {
                "openrouter": "openai/gpt-5.4-mini",
                "litellm": "claude-sonnet-4.6-m2",
            },
            "max_tokens": ITEM_DETAIL_MAX_OUTPUT_TOKENS,
        },
        "guide_specialist": {
            "models": {
                "openrouter": "openai/gpt-5.4-mini",
                "litellm": "claude-sonnet-4.6-m2",
            },
            "max_tokens": GUIDE_SPECIALIST_MAX_OUTPUT_TOKENS,
            # OpenRouter-only extension; Bedrock rejects the field.
            "provider_extra_body": {
                "openrouter": {"reasoning": {"effort": "low"}},
            },
        },
        "book_constraint_assessment": {
            "models": {
                "openrouter": "openai/gpt-5.4-mini",
                "litellm": "claude-sonnet-4.6-m2",
            },
            "max_tokens": 4096,
        },
        "book_knowledge": {
            "models": {
                "openrouter": "openai/gpt-5.4-mini",
                "litellm": "claude-sonnet-4.6-m2",
            },
            "max_tokens": 4096,
        },
        "book_profile": {
            "models": {
                "openrouter": "openai/gpt-5.4-nano",
                "litellm": "claude-sonnet-4.6-m2",
            },
            "max_tokens": 4096,
        },
        "book_extraction": {
            "models": {
                "openrouter": "openai/gpt-5.4",
                "litellm": "claude-sonnet-4.6-m2",
            },
            "max_tokens": 8192,
        },
        "query_reformulation": {
            "models": {
                "openrouter": "openai/gpt-5.4",
                "litellm": "claude-sonnet-4.6-m2",
            },
            "max_tokens": 2048,
        },
        "query_reformulation_validation": {
            "models": {
                "openrouter": "openai/gpt-5.4",
                "litellm": "claude-sonnet-4.6-m2",
            },
            "max_tokens": 2048,
        },
    },
    # The experiment provider remains responsible for preparation, User, and
    # Recommenders. Only the Advisor's decision service is routed separately.
    "task_providers": {
        "selector": "openrouter",
        "item_detail": "openrouter",
        "guide_specialist": "openrouter",
    },
}

USER_LLM = {
    "actor": "USER",
    "models": {
        "openrouter": "openai/gpt-5.4-mini",
        "litellm": "claude-haiku-4.5-m2",
    },
    "parameters": {
        "max_tokens": 4096,
    },
    "task_parameters": {
        "book_knowledge": {
            "models": {
                "openrouter": "openai/gpt-5.4-mini",
                "litellm": "claude-haiku-4.5-m2",
            },
            "max_tokens": 4096,
        },
        "book_profile": {
            "models": {
                "openrouter": "openai/gpt-5.4-nano",
                "litellm": "claude-haiku-4.5-m2",
            },
            "max_tokens": 4096,
        },
    },
}

RECOMMENDER_LLMS = [
    {
        "actor": "R1",
        "recommender_id": "R1",
        "models": {
            "openrouter": "anthropic/claude-sonnet-4.6",
            "litellm": "claude-sonnet-4.6-m2",
        },
        "parameters": {
            "max_tokens": 2048,
        },
        "task_parameters": {
            "initial_recommendation": {"max_tokens": 2048},
        },
    },
    {
        "actor": "R2",
        "recommender_id": "R2",
        "models": {
            "openrouter": "google/gemini-3.8-flash",
            "litellm": "mistral-large-3-m2",
        },
        "parameters": {
            "max_tokens": 2048,
        },
        "task_parameters": {
            "initial_recommendation": {"max_tokens": 2048},
        },
    },
    {
        "actor": "R3",
        "recommender_id": "R3",
        "models": {
            "openrouter": "openai/gpt-5.4-mini",
            "litellm": "gpt-oss-120b-m2",
        },
        "parameters": {
            "max_tokens": 2048,
        },
        "task_parameters": {
            "initial_recommendation": {"max_tokens": 2048},
        },
    },
]

STRUCTURED_OUTPUT_PARAMETERS = {
    "type": "json_schema",
    "strict": True,
}


def configure_llm_provider(provider):
    if provider not in LLM_PROVIDERS:
        raise ValueError(f"Unknown LLM provider: {provider}")
    global _llm_provider
    _llm_provider = provider


@contextmanager
def use_llm_provider(provider):
    """Temporarily route one well-defined task to another provider."""
    previous_provider = current_llm_provider()
    configure_llm_provider(provider)
    try:
        yield
    finally:
        configure_llm_provider(previous_provider)


ADVISOR_DECISION_TASKS = ("selector", "item_detail", "guide_specialist")


def configure_advisor_decision_provider(provider):
    """Route only the Advisor's decision tasks; preparation is unchanged."""
    if provider not in LLM_PROVIDERS:
        raise ValueError(f"Unknown LLM provider: {provider}")
    for task in ADVISOR_DECISION_TASKS:
        ADVISOR_LLM["task_providers"][task] = provider


def current_llm_provider():
    return _llm_provider


def llm_task_provider(configuration, task):
    if task not in configuration.get("task_parameters", {}):
        raise ValueError(f"Unknown LLM task configuration: {task}")
    provider = configuration.get("task_providers", {}).get(
        task,
        current_llm_provider(),
    )
    if provider not in LLM_PROVIDERS:
        raise ValueError(f"Unknown LLM provider: {provider}")
    return provider


def llm_provider_configuration():
    return LLM_PROVIDERS[_llm_provider]


def llm_provider_base_url():
    configuration = llm_provider_configuration()
    return (
        configuration.get("base_url")
        or os.environ[configuration["base_url_env"]]
    ).rstrip("/")


def _configured_model(configuration):
    models = configuration.get("models")
    if models is None:
        return configuration["model"]
    if _llm_provider not in models:
        raise ValueError(
            f"No {_llm_provider} model configured for {configuration['actor']}"
        )
    return models[_llm_provider]


def llm_options(configuration, model=None, task=None):
    parameters = dict(configuration.get("parameters", {}))
    configured_model = None
    if task is not None:
        task_parameters = configuration.get("task_parameters", {})
        if task not in task_parameters:
            raise ValueError(f"Unknown LLM task configuration: {task}")
        task_options = dict(task_parameters[task])
        provider_extra_body = task_options.pop("provider_extra_body", {})
        if _llm_provider in provider_extra_body:
            task_options["extra_body"] = provider_extra_body[_llm_provider]
        task_models = task_options.pop("models", None)
        task_model = task_options.pop("model", None)
        if task_models is not None:
            if _llm_provider not in task_models:
                raise ValueError(
                    f"No {_llm_provider} model configured for "
                    f"{configuration['actor']}/{task}"
                )
            configured_model = task_models[_llm_provider]
        elif task_model is not None:
            configured_model = task_model
        parameters.update(task_options)
    if configured_model is None:
        configured_model = _configured_model(configuration)
    return {
        "model": model or configured_model,
        **parameters,
    }
