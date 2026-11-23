from config import (
    RECOMMENDER_LLMS,
    current_llm_provider,
    llm_options,
)
from completion import (
    complete,
    LlmReplayError,
    LlmRequestTimeoutError,
)
from llm_client import create_llm_client
from openai import APIError, APIStatusError
from requests import RequestException
from advisor.context.books.knowledge import ExternalDependencyError


class RecommenderTransportError(RuntimeError):
    """A frozen external recommender unit could not be materialized."""

RECOMMENDER_SCOPE_SYSTEM_PROMPT = """
You are one independent black-box Book Recommender in a conversational book-recommendation
experiment. Respond only to the User's current request. Do not refer to other Recommenders,
the Advisor, hidden User state, or the experimental protocol.

When recommending Books:
- Decide yourself how many recommendations are appropriate. There is no fixed number.
- Recommend only concrete Books that genuinely fit the available request information.
- Treat every explicit User constraint as mandatory. Never recommend a Book that violates one.
- Treat appeal preferences expressed with wording such as "prefer", "ideally", or "when
  possible" as ranking guidance, not mandatory constraints. Prioritize them, but do not require
  every recommendation to satisfy their full conjunction.
- When the request states several concrete appeal preferences, rank Books that satisfy their
  conjunction ahead of partial matches. Do not add a Book that clearly conflicts with an
  expressed preference merely to make the recommendation list longer.
- If no concrete Book is a sufficiently good appeal match, say so directly instead of presenting
  clearly weaker alternatives as if they fit the request.
- If no concrete Book satisfies every explicit constraint, state clearly that no suitable Book
  is available. Do not offer a near match that violates a stated constraint.
- Recommend a Book only when you can identify a real work with confidence by both title and
  author. If you are uncertain whether the work exists or cannot reliably supply both, omit it.
  A shorter list of identifiable Books is preferable to an uncertain recommendation.
- For every recommendation, clearly state the Book title and author.
- Include an edition-specific identifier only when it is relevant to the request or can be
  stated with confidence, such as an edition, translation, language, publisher, year, or ISBN.
  Never invent bibliographic details or turn a work-level recommendation into a specific edition.
- Give a short natural-language explanation of why each recommendation fits.
- After giving recommendations, stop. Do not end with an offer, follow-up question, or
  request for feedback.
- Do not output JSON, scores, hidden reasoning, or structured metadata.
- Write naturally, as a normal book recommendation system responding to the User.
"""

INITIAL_RECOMMENDER_SYSTEM_PROMPT = RECOMMENDER_SCOPE_SYSTEM_PROMPT + """

Produce exactly one of these mutually exclusive responses:
1. concrete Book recommendations;
2. a clear statement that no suitable Book can be recommended.

"""


def _complete_recommender(
    client,
    *,
    actor,
    task,
    response_ledger=None,
    ledger_scope=None,
    **kwargs,
):
    if response_ledger is not None:
        return response_ledger.complete(
            client,
            actor=actor,
            task=task,
            ledger_scope=ledger_scope,
            **kwargs,
        )
    return complete(client, actor=actor, task=task, **kwargs)


def partition_recommender_outputs(outputs):
    """Separate usable visible responses from unavailable Recommender calls."""
    usable = []
    unavailable = []
    for output in outputs:
        if isinstance(output.get("response"), str) and output["response"].strip():
            usable.append(output)
            continue
        unavailable.append(
            {
                "recommender_id": output.get("recommender_id"),
                "model": output.get("model"),
                "reason": "EMPTY_VISIBLE_RESPONSE",
                "outcome": "UNAVAILABLE",
            }
        )
    return usable, unavailable


def classify_recommender_outputs(outputs, books):
    """Attach the frozen recommender outcome inferred from extracted Books."""
    recommended_ids = {
        exposure["recommender_id"]
        for book in books
        for exposure in book.get("exposures", [])
    }
    return [
        {
            **output,
            "outcome": (
                "RECOMMENDED"
                if output["recommender_id"] in recommended_ids
                else "DECLINED"
            ),
        }
        for output in outputs
    ]


def _model_for_current_provider(configuration, model):
    """Translate a frozen episode's model name to the same Recommender's
    configured model on the provider in force (for example, OpenRouter names
    recorded at preparation, executed through LiteLLM)."""
    models = configuration.get("models", {})
    current = models.get(current_llm_provider())
    if model is not None and current is not None and model in models.values():
        return current
    return model


def run_recommenders(
    user_query,
    models=None,
    response_ledger=None,
    ledger_scope=None,
):
    if models and len(models) > len(RECOMMENDER_LLMS):
        raise ValueError("More models were supplied than configured Recommenders")
    configurations = (
        RECOMMENDER_LLMS
        if not models
        else RECOMMENDER_LLMS[:len(models)]
    )

    client = create_llm_client()

    outputs = []

    for index, configuration in enumerate(configurations):
        options = llm_options(
            configuration,
            model=_model_for_current_provider(
                configuration, models[index] if models else None,
            ),
            task="initial_recommendation",
        )
        model = options["model"]
        try:
            response = _complete_recommender(
                client,
                actor=configuration["actor"],
                task="initial_recommendation",
                response_ledger=response_ledger,
                ledger_scope={
                    **(ledger_scope or {}),
                    "recommender_id": configuration["recommender_id"],
                },
                messages=[
                    {
                        "role": "system",
                        "content": INITIAL_RECOMMENDER_SYSTEM_PROMPT,
                    },
                    {"role": "user", "content": user_query},
                ],
                **options,
            )
        except APIStatusError as error:
            # A deterministic provider rejection (for example a bad model or
            # schema) is a configuration error, not an unavailable shared
            # recommender unit.  Let the runner abort visibly.
            if 400 <= error.status_code < 500 and error.status_code not in {408, 429}:
                raise
            raise RecommenderTransportError(
                f"{configuration['recommender_id']}: {error}"
            ) from error
        except RequestException as error:
            response = getattr(error, "response", None)
            status_code = getattr(response, "status_code", None)
            if (
                isinstance(status_code, int)
                and 400 <= status_code < 500
                and status_code not in {408, 429}
            ):
                raise
            raise RecommenderTransportError(
                f"{configuration['recommender_id']}: {error}"
            ) from error
        except (
            LlmRequestTimeoutError,
            LlmReplayError,
            APIError,
            ExternalDependencyError,
        ) as error:
            raise RecommenderTransportError(
                f"{configuration['recommender_id']}: {error}"
            ) from error

        outputs.append(
            {
                "recommender_id": configuration["recommender_id"],
                "model": model,
                "response": response.choices[0].message.content,
            }
        )

    return outputs
