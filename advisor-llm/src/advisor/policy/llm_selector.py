import json
from copy import deepcopy
from hashlib import sha256

from config import (
    ADVISOR_LLM,
    SELECTOR_REASON_MAX_CHARACTERS,
    current_llm_provider,
    llm_options,
    llm_task_provider,
    use_llm_provider,
)
from completion import (
    complete,
    complete_request_snapshot,
    parse_json_object,
    response_usage,
)
from llm_client import create_llm_client
from ..advisor_context import (
    build_guide_specialist_context,
    build_planner_context,
)
from ..action_mask import ADVISOR_ACTIONS, TRIGGER_TYPES
from .guide_specialist import (
    guide_intent_audit,
    select_llm_guide_specialist,
    structural_guide_selection,
)
from .public_projections import (
    with_guide_public_projection,
    with_planner_public_projection,
)
from .structural_parameters import structural_selection
from ..selector_contract import (
    GUIDE_INTENT_OBJECTIVES,
    PLANNER_CONTINGENCY_OBSERVATIONS,
    PLANNER_CONTINGENCY_OBSERVATIONS_BY_ACTION,
    assert_advisor_context,
    assert_internal_deliberation_context,
)


PUBLIC_BOTTLENECKS = (
    "MISSING_PREFERENCE",
    "QUEUE_ORDERING",
    "CANDIDATE_SET",
    "NO_USEFUL_INTERVENTION",
)

# An odd size gives a majority whenever two of the three valid samples agree.
# A three-way split is resolved deterministically by the first valid sample.
PLANNER_VOTE_SIZE = 3

PLANNER_SYNTHETIC_EXAMPLES = (
    {
        "label": "SEPARATE_TIED_LEADERS",
        "facts": {
            "leader_book_ids": ["SYNTHETIC_BOOK_A", "SYNTHETIC_BOOK_B"],
            "unrevealed_leader_response_groups": [{
                "feature_id": "feature_alpha",
                "leader_book_ids_by_value": {
                    "left": ["SYNTHETIC_BOOK_A"],
                    "right": ["SYNTHETIC_BOOK_B"],
                },
            }],
            "leader_split_feature_id": "feature_alpha",
            "available_actions": ["PREFERENCE_ELICITATION", "GUIDED_REVIEW"],
        },
        "response": {
            "selection": {
                "action": "PREFERENCE_ELICITATION",
                "feature_id": "feature_alpha",
            },
            "intent": None,
            "plan": {
                "public_bottleneck": "MISSING_PREFERENCE",
                "contingencies": [{
                    "on": "PREFERENCE_RESPONSE",
                    "reassess_among": ["GUIDED_REVIEW"],
                }],
            },
            "reason": "The tied public leaders differ on feature_alpha.",
        },
    },
    {
        "label": "ENDORSE_PUBLIC_LEADER",
        "facts": {
            "leader_book_ids": ["SYNTHETIC_BOOK_C"],
            "unrevealed_leader_response_groups": [],
            "endorse_book_ids": ["SYNTHETIC_BOOK_C"],
            "grounding_feature_ids_by_book": {"SYNTHETIC_BOOK_C": ["feature_alpha"]},
            "available_actions": ["ENDORSE_BOOK", "GUIDED_REVIEW", "STAY_SILENT"],
        },
        "response": {
            "selection": {
                "action": "ENDORSE_BOOK",
                "feature_id": "",
                "book_id": "SYNTHETIC_BOOK_C",
            },
            "intent": None,
            "plan": {
                "public_bottleneck": "QUEUE_ORDERING",
                "contingencies": [{
                    "on": "USER_PAUSED",
                    "reassess_among": ["ENDORSE_BOOK", "STAY_SILENT"],
                }],
            },
            "reason": "A single public leader is best supported by the revealed preferences.",
        },
    },
    {
        "label": "GUIDE_TO_GROUND_A_BOOK_TALK",
        "facts": {
            "leader_book_ids": ["SYNTHETIC_BOOK_F"],
            "unrevealed_leader_response_groups": [],
            "endorse_book_ids": [],
            "available_actions": ["GUIDED_REVIEW", "STAY_SILENT"],
        },
        "response": {
            "selection": {"action": "GUIDED_REVIEW", "feature_id": ""},
            "intent": {"objective": "REVEAL_NEW_FACTS"},
            "plan": {
                "public_bottleneck": "QUEUE_ORDERING",
                "contingencies": [
                    {
                        "on": "USER_PAUSED",
                        "reassess_among": ["ENDORSE_BOOK", "GUIDED_REVIEW"],
                    },
                    {
                        "on": "CHOICE_FAILED",
                        "reassess_among": ["ENDORSE_BOOK", "GUIDED_REVIEW"],
                    },
                ],
            },
            "reason": "No unseen Book shows a revealed preference yet; matching facts give the best supported Books a visible reason for a book talk.",
        },
    },
    {
        "label": "ENDORSE_AFTER_GUIDE",
        "facts": {
            "request_reason": "USER_PAUSED",
            "previous_action": "GUIDED_REVIEW",
            "leader_book_ids": ["SYNTHETIC_BOOK_G"],
            "unrevealed_leader_response_groups": [],
            "endorse_book_ids": ["SYNTHETIC_BOOK_G"],
            "grounding_feature_ids_by_book": {"SYNTHETIC_BOOK_G": ["feature_beta"]},
            "available_actions": ["ENDORSE_BOOK", "GUIDED_REVIEW", "STAY_SILENT"],
        },
        "response": {
            "selection": {
                "action": "ENDORSE_BOOK",
                "feature_id": "",
                "book_id": "SYNTHETIC_BOOK_G",
            },
            "intent": None,
            "plan": {
                "public_bottleneck": "QUEUE_ORDERING",
                "contingencies": [{
                    "on": "CHOICE_FAILED",
                    "reassess_among": ["ENDORSE_BOOK", "GUIDED_REVIEW"],
                }],
            },
            "reason": "The Guide gave this leader a visible matching fact, so a book talk about it is now justified.",
        },
    },
    {
        "label": "ENDORSE_NEXT_AFTER_CHOICE_FAILED",
        "facts": {
            "request_reason": "CHOICE_FAILED",
            "set_aside_book_ids": ["SYNTHETIC_BOOK_C"],
            "leader_book_ids": ["SYNTHETIC_BOOK_E"],
            "endorse_book_ids": ["SYNTHETIC_BOOK_E"],
            "grounding_feature_ids_by_book": {"SYNTHETIC_BOOK_E": ["feature_alpha"]},
            "available_actions": ["ENDORSE_BOOK", "GUIDED_REVIEW", "STAY_SILENT"],
        },
        "response": {
            "selection": {
                "action": "ENDORSE_BOOK",
                "feature_id": "",
                "book_id": "SYNTHETIC_BOOK_E",
            },
            "intent": None,
            "plan": {
                "public_bottleneck": "QUEUE_ORDERING",
                "contingencies": [{
                    "on": "CHOICE_FAILED",
                    "reassess_among": ["ENDORSE_BOOK", "STAY_SILENT"],
                }],
            },
            "reason": "The endorsed Book was set aside; the best supported remaining Book is next.",
        },
    },
    {
        "label": "RETURN_INITIATIVE_WHEN_NOTHING_CHANGES",
        "facts": {
            "leader_book_ids": ["SYNTHETIC_BOOK_D"],
            "unrevealed_leader_response_groups": [],
            "available_actions": ["STAY_SILENT"],
        },
        "response": {
            "selection": {"action": "STAY_SILENT", "feature_id": ""},
            "intent": None,
            "plan": {
                "public_bottleneck": "NO_USEFUL_INTERVENTION",
                "contingencies": [{
                    "on": "USER_PAUSED",
                    "reassess_among": ["STAY_SILENT"],
                }],
            },
            "reason": "No available intervention changes the public decision.",
        },
    },
)


def planner_synthetic_examples_text():
    """Render abstract format-and-decision examples for the Planner prompt."""
    return "\n\n".join(
        "<synthetic_example " + example["label"] + ">\n"
        + "FACTS\n"
        + json.dumps(example["facts"], ensure_ascii=False, sort_keys=True)
        + "\nRESPONSE\n"
        + json.dumps(example["response"], ensure_ascii=False, sort_keys=True)
        + "\n</synthetic_example>"
        for example in PLANNER_SYNTHETIC_EXAMPLES
    )

_PLANNER_COMMON_SYSTEM_PROMPT = """
# Role and boundary
You are the internal PLANNER for one conversational book-recommendation turn. Select exactly one
executable Advisor action. You know ADVISOR_CATALOG but never the User's latent preferences,
utility, reserve, draws, numeric attention, or a future recommender response. A canonical catalog
fact becomes User evidence only after it is presented and its Book is processed.

# Inputs and evidence
SESSION contains the current queue, revealed preferences, public horizon feasibility,
planning_facts, action_outcomes, and the factual result of the last intervention. ACTION_CARDS
contain mechanics, consequence_projection, and prediction_boundary for every action. Treat their
certain effects as guaranteed, conditional effects as possible, and unknown results as unknowable.
Use projections as deterministic facts, not action scores. Keep canonical catalog facts, presented
exposures, processed exposures, incorporated evidence, and Advisor reference corrections separate.
ITEM_DETAIL is not an Advisor action: it is a later, User-initiated generic request during CHOOSE.
# Action semantics
- STAY_SILENT: costs nothing, preserves the queue, and returns initiative; after CHOICE_FAILED with
  no unseen Book, it ends the episode.
- PREFERENCE_ELICITATION: asks one unrevealed feature domain, records its answer, preserves the
  queue, reveals no Book fact, and costs one interaction.
- GUIDED_REVIEW: applies one complete permutation of GUIDE_ORDER_DOMAIN and presents one selected,
  previously undisclosed canonical feature for every eligible Book with a non-empty disclosure
  domain. Presentation updates disclosure state only; it neither incorporates evidence nor changes
  preference, status, utility, processing permission, or a prior choice. A presented fact that
  matches a revealed preference gives its Book a visible reason for a later book talk. It costs
  one interaction.
- ENDORSE_BOOK: a librarian's book talk, given only for a reason the reader can already see. Its
  Action Card offers the unseen eligible Books whose public description (a recommender claim or a
  presented fact) already shows a revealed preference; grounding_feature_ids_by_book names that
  reason. It places the selected Book at the head of the queue and presents every previously
  undisclosed canonical fact of that Book. The User incorporates those facts when processing it,
  so the User can settle that Book without detail requests. It costs one interaction and returns
  initiative to the User.

# Planning procedure
Locate one public bottleneck: MISSING_PREFERENCE, QUEUE_ORDERING, or NO_USEFUL_INTERVENTION.
Compare intervention with returning initiative to the User. Use the factual previous-intervention
record and action_outcomes as negative evidence against repeating action and parameters with no
relevant public change. State only a verifiable immediate effect; later effects are conditional.

Choose the action whose public effect best supports the next User decision. Do not claim that an
unknown preference answer, processing event, or choice will occur. Only a new
PREFERENCE_ELICITATION answer reopens an Advisor decision immediately. Guide and endorsement never
unlock processing. Never create a silence cycle. Emit one action only; after a real observation,
reassess from the updated public state.

# Public decision rubric
PUBLIC_BOOK_PROJECTION is a deterministic summary of already visible canonical Book facts and
explicitly revealed preferences. It is not a prediction of acceptance. Apply this order:
1. If several leader_book_ids remain, or weak_leader is true (a single leader that matches at most
   one revealed preference), and leader_split_feature_id is not null, choose
   PREFERENCE_ELICITATION for leader_split_feature_id before recommending a Book.
2. Otherwise recommend one Book: choose ENDORSE_BOOK for the unseen eligible Book that the
   revealed preferences support best among those its Action Card offers. When several are equally
   supported, keep the one that comes first in the current queue.
3. After the User pauses, is stuck, or fails a choice while ENDORSE_BOOK is available, endorse
   the best supported remaining Book rather than staying silent.
4. When ENDORSE_BOOK is unavailable because no unseen Book shows a revealed preference yet, choose
   GUIDED_REVIEW: its matching facts give the best supported Books a visible reason for a book
   talk at the next opportunity. After a Guide, repeat it only when it would put a different Book
   first.
5. Choose STAY_SILENT when no available intervention changes a useful public next decision.
Respect the public action costs: each intervention costs one interaction. Do not infer a private
attention realization or assume an answer, a candidate, or a choice. Reassess only after an actual
public observation.

# Reader tolerance (general librarian knowledge)
Readers tire. A long uninterrupted run of preference questions, or browsing many Books without
settling on one, often ends a session without any choice. This is a population norm, not a fact
about this User: you never know this User's limits. Use SESSION interaction_counts
(processed_book_count) and your own recent questions to judge how much patience has been used.
- Before a recommendation, a few questions that separate tied leaders are worth asking: a
  recommendation whose Book is uncertain spends the User's reading on a weak Book. Do not stop
  asking while rule 1 applies.
- A complete book talk lets the reader decide about one Book at once; checking details one by one
  costs the reader much more. Recommend the Book you can best support, not merely the next one.
- When an endorsed Book is set aside, the reader still trusts a new, better supported
  recommendation; move on to the next best supported Book.
- Never ask a question that cannot change a later public action merely to gather information.
- interaction_counts.effort_units is the User's effort already spent. When it is high and a strong
  leader exists, prefer ENDORSE_BOOK to another question: the remaining effort is what confirms a
  choice.

# Policy preferences within the public contract
- ENDORSE_BOOK: select book_id from its Action Card. Base the choice on the revealed preferences
  that the Book's canonical facts match in PUBLIC_BOOK_PROJECTION; never on a guess about private
  preferences.
- GUIDED_REVIEW: do not select Guide merely to confirm claims that are already public. When public
  facts and revealed preferences support a different head of the queue, prefer the high-level
  intent CHANGE_NEXT_BOOK. Use REVEAL_NEW_FACTS only for an undisclosed fact that is useful to the
  User now; a matching fact that makes a Book endorsable is useful now.
- PREFERENCE_ELICITATION: ask only when an unrevealed feature separates the current public
  leaders, or a weak single leader from the next tier. Do not ask when one strong leader remains,
  no unrevealed feature separates the split contenders, or no possible answer can change a later
  public action or its parameter.
- STAY_SILENT: prefer silence when returning initiative allows useful processing of the existing
  queue. Do not use it instead of a clearly informative public intervention.

Only `selection.action`, its allowed `selection.feature_id`, and for ENDORSE_BOOK its allowed
`selection.book_id` are executable Planner fields. `intent`, `plan`, and `reason` are auditable
explanations: they do not execute a future action, restrict a later domain, or replace the Action
Card. Never use private User state or a fixed action sequence.

# 5. Structured contingent plan and JSON contract
Include a short `intent` and `plan` with the executable selection. `intent` is null for
STAY_SILENT, PREFERENCE_ELICITATION, and ENDORSE_BOOK. For GUIDED_REVIEW it has only one
high-level objective: CHANGE_NEXT_BOOK, REVEAL_NEW_FACTS, or CORRECT_RECOMMENDER_CLAIMS. It never
contains a Book ID, feature ID, order, or text instruction; the Guide specialist independently
chooses all Guide parameters. Plan records the public bottleneck and zero or
more contingent observations. Neither is an action queue, permission to execute anything later, or
a prediction of a preference answer, processing event, or choice. A contingency only
says which available actions to reassess after a real observation.
PREFERENCE_ELICITATION=PREFERENCE_RESPONSE only when the answer is new. STAY_SILENT,
GUIDED_REVIEW, and ENDORSE_BOOK return initiative to the User, so their observations may be
USER_PAUSED, USER_STUCK, or CHOICE_FAILED.

Return JSON only:
{"selection":{"action":"VALID_ACTION","feature_id":"ID or empty string"},"intent":null,"plan":{"public_bottleneck":"ONE_PUBLIC_BOTTLENECK","contingencies":[{"on":"PUBLIC_OBSERVATION","reassess_among":["VALID_ACTIONS"]}]},"reason":"short public rationale"}

For GUIDED_REVIEW only, replace intent=null with {"objective":"ONE_GUIDE_OBJECTIVE"}.
For ENDORSE_BOOK only, the selection also contains "book_id" from its Action Card.

Use feature_id only for PREFERENCE_ELICITATION, and choose it from that Action Card. It must be
empty for GUIDED_REVIEW, ENDORSE_BOOK, and STAY_SILENT. Keep reason short and operational;
do not repeat catalog facts; use at most 600 characters.
"""

PLANNER_SYSTEM_PROMPT = (
    _PLANNER_COMMON_SYSTEM_PROMPT
    + """

Do not choose a Guide order or Guide feature: the Guide specialist selects
them after this Planner decision. ITEM_DETAIL is User-initiated and its feature
is selected by the common deterministic environment rule, never by a Planner
or specialist.

# Synthetic decision examples
These are abstract structural examples. They are not Book requests, titles,
authors, or instructions tied to a particular dataset.
"""
    + planner_synthetic_examples_text()
    + """
"""
).strip()


def _select_llm_planner_once(
    *,
    valid_actions,
    trigger_type,
    advisor_context=None,
    request_reason=None,
    model=None,
    **_,
):
    """Make one Planner call without selecting Guide or ITEM_DETAIL parameters.

    This is the A2 Planner entry point. ``select_llm_advisor_action`` consumes
    a GUIDE class decision through the specialist before the session receives
    any executable parameters.
    """
    if advisor_context is None:
        raise ValueError("LLM Planner requires an advisor_context")
    assert_internal_deliberation_context(advisor_context, role="PLANNER")
    requested_actions = set(valid_actions)
    invalid_actions = requested_actions - set(ADVISOR_ACTIONS)
    if invalid_actions:
        raise ValueError(f"Unknown Advisor actions: {sorted(invalid_actions)}")
    ordered_actions = [
        action for action in ADVISOR_ACTIONS if action in requested_actions
    ]
    if not ordered_actions:
        raise ValueError("valid_actions must contain at least one action")
    if trigger_type not in TRIGGER_TYPES:
        raise ValueError(f"Invalid trigger_type: {trigger_type}")

    planner_context = with_planner_public_projection(
        build_planner_context(advisor_context)
    )
    current_decision = {
        "turn": {
            "trigger_type": trigger_type,
            "request_reason": request_reason,
        },
        "advisor_context": planner_context,
    }
    decision_input = {"current_decision": current_decision}
    assert_advisor_context(decision_input)
    feature_ids = _preference_feature_ids(planner_context)
    if "PREFERENCE_ELICITATION" in ordered_actions and not feature_ids:
        ordered_actions = [
            action for action in ordered_actions
            if action != "PREFERENCE_ELICITATION"
        ]
    if (
        request_reason in SILENCE_EXCLUDED_REQUEST_REASONS
        and "STAY_SILENT" in ordered_actions
        and len(ordered_actions) > 1
        and _guide_changes_next_book(planner_context, ordered_actions)
    ):
        ordered_actions = [
            action for action in ordered_actions if action != "STAY_SILENT"
        ]
    query_feature_ids = _query_feature_ids(planner_context)
    endorse_book_ids = _endorse_book_ids(planner_context)

    provider = llm_task_provider(ADVISOR_LLM, "selector")
    with use_llm_provider(provider):
        selected_model = llm_options(
            ADVISOR_LLM, model=model, task="selector",
        )["model"]
        options = llm_options(ADVISOR_LLM, model=selected_model, task="selector")
        if current_llm_provider() == "openrouter":
            options["metadata"] = _selector_openrouter_metadata(current_decision)
        messages = _selector_messages(
            current_decision,
            system_prompt=PLANNER_SYSTEM_PROMPT,
        )
        schema = planner_response_schema(
            valid_actions=ordered_actions,
            feature_ids=feature_ids,
            query_feature_ids=query_feature_ids,
            endorse_book_ids=endorse_book_ids,
        )
        request_snapshot = complete_request_snapshot(
            actor=ADVISOR_LLM["actor"],
            task="selector",
            context=current_decision,
            messages=messages,
            schema_name="advisor_planner_decision",
            schema=schema,
            options=options,
            decision_rule="A2_PLANNER_ACTION_AND_AUDITABLE_INTENT",
        )
        response = complete(
            create_llm_client(),
            actor=ADVISOR_LLM["actor"],
            task="selector",
            messages=messages,
            **options,
            schema_name="advisor_planner_decision",
            schema=schema,
        )
    raw = response.choices[0].message.content
    usage = response_usage(response)
    finish_reason = getattr(response.choices[0], "finish_reason", None)
    validation = validate_planner_output(
        raw,
        valid_actions=ordered_actions,
        feature_ids=feature_ids,
        query_feature_ids=query_feature_ids,
        endorse_book_ids=endorse_book_ids,
        book_ids=[
            book["book_id"]
            for book in planner_context.get("advisor_catalog", [])
            if isinstance(book, dict) and isinstance(book.get("book_id"), str)
        ],
    )
    if _is_truncated_output(finish_reason):
        validation = {
            **validation,
            "validation_status": "INVALID",
            "validation_reason": "TRUNCATED_OUTPUT",
            "validation_violations": ["TRUNCATED_OUTPUT"],
        }
    validation = _apply_planner_public_invariants(
        validation, planner_context,
    )
    attempt = {
        "attempt": 1,
        "stage": "PLANNER_SELECTION",
        "validation_status": validation["validation_status"],
        "validation_reason": validation["validation_reason"],
        "validation_violations": validation["validation_violations"],
        "response_sha256": sha256(str(raw).encode("utf-8")).hexdigest(),
        "usage": usage,
        "finish_reason": finish_reason,
        "truncated": _is_truncated_output(finish_reason),
    }
    retry_snapshot = None
    attempts = [attempt]
    retry_specs = {
        "QUERY_CANDIDATE_SET_SATISFIED": {
            "action": "QUERY_REFORMULATION",
            "stage": "PLANNER_QUERY_INVARIANT_RETRY",
            "marker": "QUERY_INVARIANT_RETRY",
            "message": (
                "The prior QUERY_REFORMULATION is unavailable: an unseen "
                "eligible Book already matches its exact public preference. "
                "Choose one remaining action; do not select "
                "QUERY_REFORMULATION."
            ),
            "decision_rule": "A2_PLANNER_QUERY_INVARIANT_RETRY",
        },
        "PREFERENCE_LEADER_SEPARATION_REQUIRED": {
            "action": "PREFERENCE_ELICITATION",
            "stage": "PLANNER_PREFERENCE_INVARIANT_RETRY",
            "marker": "PREFERENCE_INVARIANT_RETRY",
            "message": (
                "The prior PREFERENCE_ELICITATION is unavailable: it must ask "
                "an unrevealed feature that separates multiple current public "
                "leaders. Choose one remaining action; do not select "
                "PREFERENCE_ELICITATION."
            ),
            "decision_rule": "A2_PLANNER_PREFERENCE_INVARIANT_RETRY",
        },
    }
    retry_spec = retry_specs.get(validation["validation_reason"])
    if retry_spec is not None:
        retry_actions = [
            action for action in ordered_actions
            if action != retry_spec["action"]
        ]
        if not retry_actions:
            raise ValueError("Planner invariant retry requires another action")
        retry_messages = [
            *messages,
            {
                "role": "user",
                "content": (
                    f"{retry_spec['marker']}\n{retry_spec['message']}"
                ),
            },
        ]
        retry_schema = planner_response_schema(
            valid_actions=retry_actions,
            feature_ids=feature_ids,
            query_feature_ids=(
                query_feature_ids
                if "QUERY_REFORMULATION" in retry_actions else []
            ),
            endorse_book_ids=endorse_book_ids,
        )
        retry_snapshot = complete_request_snapshot(
            actor=ADVISOR_LLM["actor"],
            task="selector",
            context=current_decision,
            messages=retry_messages,
            schema_name=(
                "advisor_planner_"
                + retry_spec["marker"].casefold()
            ),
            schema=retry_schema,
            options=options,
            decision_rule=retry_spec["decision_rule"],
        )
        with use_llm_provider(provider):
            retry_response = complete(
                create_llm_client(),
                actor=ADVISOR_LLM["actor"],
                task="selector",
                messages=retry_messages,
                **options,
                schema_name=(
                    "advisor_planner_"
                    + retry_spec["marker"].casefold()
                ),
                schema=retry_schema,
            )
        raw = retry_response.choices[0].message.content
        usage = response_usage(retry_response)
        finish_reason = getattr(retry_response.choices[0], "finish_reason", None)
        validation = validate_planner_output(
            raw,
            valid_actions=retry_actions,
            feature_ids=feature_ids,
            query_feature_ids=(
                query_feature_ids
                if "QUERY_REFORMULATION" in retry_actions else []
            ),
            endorse_book_ids=endorse_book_ids,
            book_ids=[
                book["book_id"]
                for book in planner_context.get("advisor_catalog", [])
                if isinstance(book, dict) and isinstance(book.get("book_id"), str)
            ],
        )
        if _is_truncated_output(finish_reason):
            validation = {
                **validation,
                "validation_status": "INVALID",
                "validation_reason": "TRUNCATED_OUTPUT",
                "validation_violations": ["TRUNCATED_OUTPUT"],
            }
        validation = _apply_planner_public_invariants(
            validation, planner_context,
        )
        attempts.append({
            "attempt": 2,
            "stage": retry_spec["stage"],
            "validation_status": validation["validation_status"],
            "validation_reason": validation["validation_reason"],
            "validation_violations": validation["validation_violations"],
            "response_sha256": sha256(str(raw).encode("utf-8")).hexdigest(),
            "usage": usage,
            "finish_reason": finish_reason,
            "truncated": _is_truncated_output(finish_reason),
        })
    if validation["validation_status"] != "VALID":
        return {
            "action": "STAY_SILENT",
            "feature_id": "",
            "intent": None,
            "plan": None,
            "reason": None,
            "planner_proposal": None,
            "planner_audit": validation.get("planner_audit", {}),
            "policy": "LLM_ADVISOR_PLANNER_POLICY",
            "decision_input": decision_input,
            "planner_request_snapshot": request_snapshot,
            "planner_retry_request_snapshot": retry_snapshot,
            "model": selected_model,
            "invalid_selection_fallback": True,
            "validation_status": "INVALID",
            "validation_reason": validation["validation_reason"],
            "validation_attempts": attempts,
            "attempt_count": len(attempts),
            "logical_call_count": len(attempts),
            "selection_origin": "INVALID_PLANNER_FALLBACK",
            "selection_mode": "LLM_PLANNER",
        }

    parsed = validation["parsed"]
    proposal = {
        "action": parsed["action"],
        "feature_id": parsed["feature_id"],
        "book_id": parsed["book_id"],
        "intent": deepcopy(parsed["intent"]),
        "plan": deepcopy(parsed["plan"]),
        "reason": parsed["reason"],
    }
    return {
        **proposal,
        "planner_proposal": deepcopy(proposal),
        "planner_audit": validation["planner_audit"],
        "policy": "LLM_ADVISOR_PLANNER_POLICY",
        "decision_input": decision_input,
        "planner_request_snapshot": request_snapshot,
        "planner_retry_request_snapshot": retry_snapshot,
        "model": selected_model,
        "invalid_selection_fallback": False,
        "validation_status": "VALID",
        "validation_reason": None,
        "validation_attempts": attempts,
        "attempt_count": len(attempts),
        "logical_call_count": len(attempts),
        "selection_origin": "LLM_PLANNER",
        "selection_mode": "LLM_PLANNER",
    }


def _planner_vote_key(selection):
    return (selection["action"], selection["feature_id"], selection.get("book_id", ""))


def select_llm_planner(
    *,
    valid_actions,
    trigger_type,
    advisor_context=None,
    request_reason=None,
    model=None,
    **kwargs,
):
    """Select a Planner action by an adaptive vote of independent samples.

    Two samples are drawn first; the third is drawn only when they are not both
    valid with the same executable selection (in development, 95% of
    three-sample votes were unanimous).  Audit fields do not vote.  The
    earliest valid response for the winning executable action and feature
    supplies them, which keeps a three-way tie deterministic without inventing
    another policy criterion.
    """
    if (
        not isinstance(PLANNER_VOTE_SIZE, int)
        or PLANNER_VOTE_SIZE < 1
        or PLANNER_VOTE_SIZE % 2 == 0
    ):
        raise ValueError("Planner vote size must be a positive odd integer")
    def draw():
        return _select_llm_planner_once(
            valid_actions=valid_actions,
            trigger_type=trigger_type,
            advisor_context=advisor_context,
            request_reason=request_reason,
            model=model,
            **kwargs,
        )

    samples = [draw() for _ in range(min(PLANNER_VOTE_SIZE, 2))]
    early_agreement = (
        PLANNER_VOTE_SIZE > 1
        and all(sample.get("validation_status") == "VALID" for sample in samples)
        and len({_planner_vote_key(sample) for sample in samples}) == 1
    )
    if not early_agreement:
        samples.extend(draw() for _ in range(PLANNER_VOTE_SIZE - len(samples)))
    valid_samples = [
        (sample_number, sample)
        for sample_number, sample in enumerate(samples, start=1)
        if sample.get("validation_status") == "VALID"
    ]
    votes = {}
    for sample_number, sample in valid_samples:
        votes.setdefault(_planner_vote_key(sample), []).append(
            (sample_number, sample)
        )
    all_attempts = []
    for sample_number, sample in enumerate(samples, start=1):
        for attempt in sample.get("validation_attempts", []):
            all_attempts.append({
                **deepcopy(attempt),
                "attempt": len(all_attempts) + 1,
                "planner_vote_sample": sample_number,
            })
    request_snapshots = [
        deepcopy(sample["planner_request_snapshot"])
        for sample in samples
    ]
    retry_snapshots = [
        deepcopy(sample["planner_retry_request_snapshot"])
        for sample in samples
        if sample.get("planner_retry_request_snapshot") is not None
    ]
    vote_rows = [
        {
            "action": key[0],
            "feature_id": key[1],
            "book_id": key[2],
            "vote_count": len(voted_samples),
            "sample_numbers": [number for number, _ in voted_samples],
        }
        for key, voted_samples in sorted(votes.items())
    ]
    if not valid_samples:
        result = deepcopy(samples[0])
        result.update({
            "planner_request_snapshot": request_snapshots[0],
            "planner_request_snapshots": request_snapshots,
            "planner_retry_request_snapshot": (
                retry_snapshots[0] if retry_snapshots else None
            ),
            "planner_retry_request_snapshots": retry_snapshots,
            "validation_attempts": all_attempts,
            "attempt_count": len(all_attempts),
            "logical_call_count": len(all_attempts),
            "planner_vote": {
                "vote_size": PLANNER_VOTE_SIZE,
                "valid_sample_count": 0,
                "outcome": "NO_VALID_SAMPLE",
                "selections": vote_rows,
            },
        })
        return result

    winning_key, winning_samples = min(
        votes.items(),
        key=lambda item: (-len(item[1]), item[1][0][0]),
    )
    winner_sample_number, winner = winning_samples[0]
    result = deepcopy(winner)
    result.update({
        "planner_request_snapshot": request_snapshots[0],
        "planner_request_snapshots": request_snapshots,
        "planner_retry_request_snapshot": (
            retry_snapshots[0] if retry_snapshots else None
        ),
        "planner_retry_request_snapshots": retry_snapshots,
        "validation_attempts": all_attempts,
        "attempt_count": len(all_attempts),
        "logical_call_count": len(all_attempts),
        "planner_vote": {
            "vote_size": PLANNER_VOTE_SIZE,
            "valid_sample_count": len(valid_samples),
            "sample_count": len(samples),
            "outcome": (
                "SINGLE_SAMPLE" if PLANNER_VOTE_SIZE == 1
                else "EARLY_AGREEMENT" if early_agreement
                else (
                    "MAJORITY" if len(winning_samples) > 1
                    else "THREE_WAY_TIE_FIRST_VALID"
                )
            ),
            "winning_sample_number": winner_sample_number,
            "winning_action": winning_key[0],
            "winning_feature_id": winning_key[1],
            "winning_book_id": winning_key[2],
            "selections": vote_rows,
        },
    })
    return result


def _a2_role_call_counts(*, planner=1, guide_specialist=0):
    return {
        "planner": planner,
        "guide_specialist": guide_specialist,
        "item_detail_specialist": 0,
    }


def select_llm_advisor_action(
    *,
    valid_actions,
    trigger_type,
    advisor_context=None,
    request_reason=None,
    model=None,
    **_,
):
    """Execute the A2 Planner → Guide-specialist policy contract.

    The function only produces a final selection.  The session remains the
    sole state mutator, so a malformed specialist response cannot partially
    apply a GUIDE.
    """
    planner = select_llm_planner(
        valid_actions=valid_actions,
        trigger_type=trigger_type,
        advisor_context=advisor_context,
        request_reason=request_reason,
        model=model,
    )
    common = {
        "planner_proposal": deepcopy(planner.get("planner_proposal")),
        "planner_audit": deepcopy(planner.get("planner_audit", {})),
        "selection_mode": "LLM_PLANNER_GUIDE_SPECIALIST",
        "policy": "LLM_ADVISOR_POLICY",
    }
    planner_calls = planner.get("logical_call_count", 1)
    if planner.get("validation_status") != "VALID":
        return {
            **planner,
            **common,
            "guide_order": [],
            "guide_feature_ids": {},
            "guide_specialist_selection": None,
            "role_call_counts": _a2_role_call_counts(planner=planner_calls),
            "final_selection_source": "INVALID_PLANNER_FALLBACK",
            "failure_origin": "PLANNER",
            "failure_consequence": "STAY_SILENT",
            "parameter_source": "PLANNER",
        }

    if planner["action"] != "GUIDED_REVIEW":
        singleton = structural_selection(planner["action"], advisor_context or {})
        return {
            **planner,
            **common,
            "guide_order": [],
            "guide_feature_ids": {},
            "guide_specialist_selection": None,
            "role_call_counts": _a2_role_call_counts(planner=planner_calls),
            "final_selection_source": "PLANNER",
            "parameter_source": (
                "STRUCTURAL_SINGLETON" if singleton is not None else "PLANNER"
            ),
            "structural_singleton_reason": (
                singleton.get("structural_singleton_reason")
                if singleton is not None else None
            ),
        }

    guide_context = with_guide_public_projection(
        build_guide_specialist_context(
            advisor_context,
            trigger_type=trigger_type,
            request_reason=request_reason,
            planner_intent=planner.get("intent"),
        )
    )
    specialist = structural_guide_selection(guide_context)
    if specialist is None:
        specialist = select_llm_guide_specialist(guide_context, model=model)
        specialist = {**specialist, "selection_origin": "LLM_GUIDE_SPECIALIST"}
        specialist_calls = 1
    else:
        specialist = {
            **specialist,
            "validation_status": "VALID",
            "validation_reason": None,
            "attempt_count": 0,
            "logical_call_count": 0,
            "validation_attempts": [],
        }
        specialist_calls = 0
    # This audit is deliberately observational.  An unsatisfied intention
    # cannot mask an otherwise valid parameterization.
    intent_audit = guide_intent_audit(
        planner.get("intent"), specialist, guide_context,
    )
    specialist_record = {
        key: deepcopy(value)
        for key, value in specialist.items()
        if key not in {"action", "reason", "impossible"}
    }
    specialist_record["received_intent"] = deepcopy(planner.get("intent"))
    if specialist["validation_status"] != "VALID":
        return {
            **planner,
            **common,
            "action": "STAY_SILENT",
            "feature_id": "",
            "guide_order": [],
            "guide_feature_ids": {},
            "reason": None,
            "plan": None,
            "guide_specialist_selection": specialist_record,
            "guide_specialist_context": guide_context,
            "guide_intent_audit": intent_audit,
            "role_call_counts": _a2_role_call_counts(
                planner=planner_calls,
                guide_specialist=specialist_calls,
            ),
            "invalid_selection_fallback": True,
            "validation_status": "INVALID",
            "validation_reason": specialist["validation_reason"],
            "validation_attempts": [
                *planner.get("validation_attempts", []),
                *specialist.get("validation_attempts", []),
            ],
            "attempt_count": (
                planner.get("attempt_count", 0)
                + specialist.get("attempt_count", 0)
            ),
            "logical_call_count": (
                planner_calls + specialist.get("logical_call_count", 0)
            ),
            "selection_origin": "INVALID_GUIDE_SPECIALIST_FALLBACK",
            "final_selection_source": "INVALID_GUIDE_SPECIALIST_FALLBACK",
            "failure_origin": "GUIDE_SPECIALIST",
            "failure_consequence": "STAY_SILENT",
            "parameter_source": "GUIDE_SPECIALIST",
        }
    return {
        **planner,
        **common,
        "guide_order": list(specialist["guide_order"]),
        "guide_feature_ids": dict(specialist["guide_feature_ids"]),
        "guide_specialist_selection": specialist_record,
        "guide_specialist_context": guide_context,
        "guide_intent_audit": intent_audit,
        "role_call_counts": _a2_role_call_counts(
            planner=planner_calls,
            guide_specialist=specialist_calls,
        ),
        # A Guide decision is one Advisor decision implemented by two roles.
        # Keep their attempts together so the decision-level trace and metrics
        # cannot make a valid Guide appear cheaper than an invalid one.
        "validation_attempts": [
            *planner.get("validation_attempts", []),
            *specialist.get("validation_attempts", []),
        ],
        "attempt_count": (
            planner.get("attempt_count", 0)
            + specialist.get("attempt_count", 0)
        ),
        "logical_call_count": (
            planner_calls + specialist.get("logical_call_count", 0)
        ),
        "output_truncated": any(
            bool(attempt.get("truncated"))
            for attempt in [
                *planner.get("validation_attempts", []),
                *specialist.get("validation_attempts", []),
            ]
            if isinstance(attempt, dict)
        ),
        "final_selection_source": "GUIDE_SPECIALIST",
        # ``selection_origin`` retains the implementation detail (for
        # example LLM_GUIDE_SPECIALIST).  The execution trace exposes the
        # stable, cross-policy parameter source instead.
        "parameter_source": (
            "STRUCTURAL_SINGLETON"
            if specialist["selection_origin"] == "STRUCTURAL_SINGLETON"
            else "GUIDE_SPECIALIST"
        ),
        "structural_singleton_reason": (
            specialist.get("structural_singleton_reason")
            if specialist["selection_origin"] == "STRUCTURAL_SINGLETON"
            else None
        ),
    }


def select_llm_advisor_action_with_model(*, policy_model, **kwargs):
    """Run the Planner and Guide under one explicit policy-only model.

    Query reformulation and Item Detail are session actions, not Planner/Guide
    decisions.  They retain the frozen episode's Advisor model.
    """
    if not isinstance(policy_model, str) or not policy_model:
        raise ValueError("Advisor policy model must be a non-empty string")
    # The session supplies the frozen episode model to every Advisor policy.
    # This explicit tuning wrapper replaces it only for Planner and Guide.
    kwargs.pop("model", None)
    return select_llm_advisor_action(model=policy_model, **kwargs)


def _guide_intent_schema():
    return {
        "type": "object",
        "properties": {
            "objective": {
                "type": "string",
                "enum": list(GUIDE_INTENT_OBJECTIVES),
            },
        },
        "required": ["objective"],
        "additionalProperties": False,
    }


def _planner_intent_schema(action=None):
    if action == "GUIDED_REVIEW":
        return _guide_intent_schema()
    if action is not None:
        return {"type": "null"}
    # LiteLLM/OpenRouter cannot use the action-discriminated schema below.
    # The deterministic validator still enforces the action-specific branch.
    return {"anyOf": [{"type": "null"}, _guide_intent_schema()]}


def _planner_audit_plan_schema():
    return {
        "type": "object",
        "properties": {
            "public_bottleneck": {
                "type": "string",
                "enum": list(PUBLIC_BOTTLENECKS),
            },
            "contingencies": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "on": {
                            "type": "string",
                            "enum": list(PLANNER_CONTINGENCY_OBSERVATIONS),
                        },
                        "reassess_among": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": list(ADVISOR_ACTIONS),
                            },
                            "minItems": 1,
                        },
                    },
                    "required": ["on", "reassess_among"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["public_bottleneck", "contingencies"],
        "additionalProperties": False,
    }


def planner_response_schema(
    *, valid_actions, feature_ids, query_feature_ids=None, endorse_book_ids=None,
):
    """Schema for the A2 Planner: action plus only small feature or Book parameters."""
    feature_ids = list(dict.fromkeys(feature_ids))
    query_feature_ids = list(dict.fromkeys(query_feature_ids or []))
    endorse_book_ids = list(dict.fromkeys(endorse_book_ids or []))
    branches = []

    empty_feature_actions = [
        action
        for action in ("STAY_SILENT", "GUIDED_REVIEW")
        if action in valid_actions
    ]
    if empty_feature_actions:
        branches.append({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": empty_feature_actions},
                "feature_id": {"type": "string", "enum": [""]},
            },
            "required": ["action", "feature_id"],
            "additionalProperties": False,
        })
    if "PREFERENCE_ELICITATION" in valid_actions:
        if not feature_ids:
            raise ValueError("PREFERENCE_ELICITATION requires feature_ids")
        branches.append({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["PREFERENCE_ELICITATION"]},
                "feature_id": {"type": "string", "enum": feature_ids},
            },
            "required": ["action", "feature_id"],
            "additionalProperties": False,
        })
    if "QUERY_REFORMULATION" in valid_actions:
        if not query_feature_ids:
            raise ValueError("QUERY_REFORMULATION requires query_feature_ids")
        branches.append({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["QUERY_REFORMULATION"]},
                "feature_id": {"type": "string", "enum": query_feature_ids},
            },
            "required": ["action", "feature_id"],
            "additionalProperties": False,
        })
    if "ENDORSE_BOOK" in valid_actions:
        if not endorse_book_ids:
            raise ValueError("ENDORSE_BOOK requires endorse_book_ids")
        branches.append({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["ENDORSE_BOOK"]},
                "feature_id": {"type": "string", "enum": [""]},
                "book_id": {"type": "string", "enum": endorse_book_ids},
            },
            "required": ["action", "feature_id", "book_id"],
            "additionalProperties": False,
        })
    if not branches:
        raise ValueError("valid_actions must contain a Planner action")
    return {
        "type": "object",
        "properties": {
            # Strict structured outputs require the root to remain a closed
            # object. Nesting the action-discriminated union keeps the model
            # from constructing a structurally valid QUERY with an ASK-only
            # feature, while leaving audit fields independent and nonblocking.
            "selection": {"anyOf": branches},
            "intent": _planner_intent_schema(),
            "plan": _planner_audit_plan_schema(),
            "reason": _reason_schema(),
        },
        "required": ["selection", "intent", "plan", "reason"],
        "additionalProperties": False,
    }


def _selector_messages(current_decision, system_prompt=None):
    advisor_context = current_decision["advisor_context"]
    static_catalog, dynamic_context = _split_cacheable_advisor_context(
        advisor_context,
    )
    static_catalog_content = "ADVISOR_CATALOG\n" + json.dumps(
        static_catalog,
        ensure_ascii=False,
        sort_keys=True,
    )
    if current_llm_provider() == "litellm":
        static_catalog_content = [{
            "type": "text",
            "text": static_catalog_content,
            "cache_control": {"type": "ephemeral"},
        }]
    if system_prompt is not None and (
        not isinstance(system_prompt, str) or not system_prompt.strip()
    ):
        raise ValueError("system_prompt must be a non-empty string")
    return [
        {
            "role": "system",
            "content": PLANNER_SYSTEM_PROMPT if system_prompt is None else system_prompt,
        },
        {
            "role": "user",
            "content": static_catalog_content,
        },
        {
            "role": "user",
            "content": "CURRENT_DECISION\n" + json.dumps(
                {
                    "turn": current_decision["turn"],
                    "advisor_context": dynamic_context,
                },
                ensure_ascii=False,
            ),
        },
    ]


def _selector_openrouter_metadata(current_decision):
    """Keep OpenRouter on the provider holding this catalog's prompt cache."""
    static_catalog, _ = _split_cacheable_advisor_context(
        current_decision["advisor_context"],
    )
    serialized_catalog = json.dumps(
        static_catalog,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "session_id": "advisor-selector-" + sha256(
            serialized_catalog.encode("utf-8")
        ).hexdigest(),
    }


def _split_cacheable_advisor_context(advisor_context):
    static_catalog = []
    dynamic_catalog = []
    guide_domain = set(
        advisor_context.get("session", {}).get("guide_order_domain", [])
    )
    for book in advisor_context["advisor_catalog"]:
        static_catalog.append({
            field: book.get(field)
            for field in (
                "book_id",
                "title",
                "author",
                "canonical_features",
            )
        })
        dynamic_catalog.append({
            "book_id": book.get("book_id"),
            "guide_eligible": book.get("book_id") in guide_domain,
            "hard_constraint_violations": book.get(
                "hard_constraint_violations", []
            ),
            "exposures": book.get("exposures", []),
            "user_incorporated_evidence": book.get(
                "user_incorporated_evidence", {}
            ),
            "advisor_reference_corrections": book.get(
                "advisor_reference_corrections", {}
            ),
            "user_feedback": book.get("user_feedback"),
        })
    return (
        {"books": static_catalog},
        {
            "session": advisor_context["session"],
            "catalog_state": dynamic_catalog,
            "action_cards": advisor_context["action_cards"],
            "public_book_projection": advisor_context.get(
                "public_book_projection"
            ),
        },
    )


def _valid_guide_intent(value):
    if (
        not isinstance(value, dict)
        or set(value) != {"objective"}
        or value["objective"] not in GUIDE_INTENT_OBJECTIVES
    ):
        return None
    normalized = {"objective": value["objective"]}
    try:
        assert_advisor_context({"planner_intent": normalized})
    except ValueError:
        return None
    return normalized


def _valid_planner_audit_plan(value, *, action):
    if not isinstance(value, dict) or set(value) != {
        "public_bottleneck", "contingencies",
    }:
        return None
    if value["public_bottleneck"] not in PUBLIC_BOTTLENECKS:
        return None
    contingencies = value["contingencies"]
    if not isinstance(contingencies, list):
        return None
    for contingency in contingencies:
        if not isinstance(contingency, dict) or set(contingency) != {
            "on", "reassess_among",
        }:
            return None
        if contingency["on"] not in (
            PLANNER_CONTINGENCY_OBSERVATIONS_BY_ACTION[action]
        ):
            return None
        reassess = contingency["reassess_among"]
        if (
            not isinstance(reassess, list)
            or not reassess
            or len(set(reassess)) != len(reassess)
            or any(action not in ADVISOR_ACTIONS for action in reassess)
        ):
            return None
    if len({contingency["on"] for contingency in contingencies}) != len(
        contingencies
    ):
        return None
    try:
        assert_advisor_context({"planner_plan": value})
    except ValueError:
        return None
    return {
        "public_bottleneck": value["public_bottleneck"],
        "contingencies": [
            {
                "on": contingency["on"],
                "reassess_among": list(contingency["reassess_among"]),
            }
            for contingency in contingencies
        ],
    }


def _planner_audit(parsed):
    """Normalize non-executable Planner fields without rejecting a decision."""
    audit = {
        "status": "VALID",
        "violations": [],
        "invalid_fields": [],
    }
    reason = parsed.get("reason")
    if (
        not isinstance(reason, str)
        or not reason.strip()
        or len(reason.strip()) > SELECTOR_REASON_MAX_CHARACTERS
    ):
        audit["violations"].append("INVALID_REASON")
        audit["invalid_fields"].append("reason")
        reason = None
    else:
        reason = reason.strip()

    raw_intent = parsed.get("intent")
    if parsed["action"] == "GUIDED_REVIEW":
        intent = _valid_guide_intent(raw_intent)
    else:
        intent = None
    if (
        (parsed["action"] == "GUIDED_REVIEW" and intent is None)
        or (
            parsed["action"] != "GUIDED_REVIEW"
            and ("intent" not in parsed or raw_intent is not None)
        )
    ):
        audit["violations"].append("AUDIT_FIELD_INVALID")
        audit["invalid_fields"].append("intent")

    plan = parsed.get("plan")
    plan = _valid_planner_audit_plan(plan, action=parsed["action"])
    if plan is None:
        audit["violations"].append("AUDIT_FIELD_INVALID")
        audit["invalid_fields"].append("plan")
        plan = None
    if audit["violations"]:
        audit["status"] = "INVALID"
    return {
        "reason": reason,
        "intent": intent,
        "plan": plan,
        "audit": audit,
    }


def validate_planner_output(
    raw,
    *,
    valid_actions,
    feature_ids,
    query_feature_ids=None,
    book_ids=None,
    endorse_book_ids=None,
):
    """Validate Planner execution fields; audit fields never invalidate them."""
    query_feature_ids = query_feature_ids or []
    endorse_book_ids = list(endorse_book_ids or [])
    book_ids = list(dict.fromkeys(book_ids or []))
    empty = {
        "validation_status": "INVALID",
        "validation_reason": None,
        "validation_violations": [],
        "invalid_action": None,
        "parsed": None,
        "planner_audit": {},
    }
    if raw is None or (isinstance(raw, str) and raw.strip().upper() == "NONE"):
        return {
            **empty,
            "validation_reason": "REFUSAL",
            "validation_violations": ["REFUSAL"],
        }
    try:
        parsed = dict(parse_json_object(raw))
    except ValueError:
        return {
            **empty,
            "validation_reason": "INVALID_JSON",
            "validation_violations": ["INVALID_JSON"],
        }
    # The wire schema nests the action-discriminated union so strict providers
    # can reject incompatible action/feature pairs.
    if "selection" not in parsed:
        return {
            **empty,
            "validation_reason": "MISSING_FIELD",
            "validation_violations": ["MISSING_FIELD"],
        }
    allowed_wire_fields = {"selection", "intent", "plan", "reason"}
    extra_wire_fields = sorted(set(parsed) - allowed_wire_fields)
    if extra_wire_fields:
        return {
            **empty,
            "validation_reason": "EXTRA_FIELD",
            "validation_violations": ["EXTRA_FIELD"],
        }
    selection = parsed["selection"]
    if not isinstance(selection, dict):
        return {
            **empty,
            "validation_reason": "INCOMPATIBLE_PARAMETER",
            "validation_violations": ["INCOMPATIBLE_PARAMETER"],
        }
    required_selection_fields = {"action", "feature_id"} | (
        {"book_id"} if selection.get("action") == "ENDORSE_BOOK" else set()
    )
    if required_selection_fields - set(selection):
        return {
            **empty,
            "validation_reason": "MISSING_FIELD",
            "validation_violations": ["MISSING_FIELD"],
        }
    if set(selection) - required_selection_fields:
        return {
            **empty,
            "validation_reason": "EXTRA_FIELD",
            "validation_violations": ["EXTRA_FIELD"],
        }
    parsed = {
        "action": selection["action"],
        "feature_id": selection["feature_id"],
        "book_id": selection.get("book_id", ""),
        "intent": parsed.get("intent"),
        "plan": parsed.get("plan"),
        "reason": parsed.get("reason"),
    }
    action = parsed["action"]
    feature_id = parsed["feature_id"]
    base = {
        **empty,
        "invalid_action": action if isinstance(action, str) else None,
    }
    if action not in valid_actions:
        return {
            **base,
            "validation_reason": "INVALID_ACTION",
            "validation_violations": ["INVALID_ACTION"],
        }
    if not isinstance(feature_id, str):
        return {
            **base,
            "validation_reason": "INCOMPATIBLE_PARAMETER",
            "validation_violations": ["INCOMPATIBLE_PARAMETER"],
        }
    if action == "PREFERENCE_ELICITATION":
        valid_feature = feature_id in feature_ids
    elif action == "QUERY_REFORMULATION":
        valid_feature = feature_id in query_feature_ids
    elif action == "ENDORSE_BOOK":
        valid_feature = feature_id == "" and parsed["book_id"] in endorse_book_ids
    else:
        valid_feature = feature_id == ""
    if not valid_feature:
        return {
            **base,
            "validation_reason": (
                "INVALID_FEATURE"
                if action in {"PREFERENCE_ELICITATION", "QUERY_REFORMULATION"}
                else "INCOMPATIBLE_PARAMETER"
            ),
            "validation_violations": [
                "INVALID_FEATURE"
                if action in {"PREFERENCE_ELICITATION", "QUERY_REFORMULATION"}
                else "INCOMPATIBLE_PARAMETER"
            ],
        }
    audited = _planner_audit(parsed)
    return {
        **base,
        "validation_status": "VALID",
        "validation_reason": None,
        "validation_violations": [],
        "parsed": {
            "action": action,
            "feature_id": feature_id,
            "book_id": parsed["book_id"],
            "intent": audited["intent"],
            "plan": audited["plan"],
            "reason": audited["reason"],
        },
        "planner_audit": audited["audit"],
    }


def _reason_schema():
    return {
        "type": "string",
        "minLength": 1,
        "maxLength": SELECTOR_REASON_MAX_CHARACTERS,
    }


def _is_truncated_output(finish_reason):
    return isinstance(finish_reason, str) and finish_reason.lower() in {
        "length",
        "max_tokens",
        "max_output_tokens",
    }


def _preference_feature_ids(advisor_context):
    projection = advisor_context.get("public_book_projection", {})
    leader_split_feature_id = projection.get("leader_split_feature_id")
    for card in advisor_context.get("action_cards", []):
        if card.get("action") == "PREFERENCE_ELICITATION":
            allowed_values = list(
                card.get("parameters", {})
                .get("feature_id", {})
                .get("allowed_values", [])
            )
            if leader_split_feature_id is None:
                return []
            if leader_split_feature_id not in allowed_values:
                raise ValueError(
                    "Leader split feature is not available for preference elicitation"
                )
            return [leader_split_feature_id]
    return []


# After the User pauses, is stuck, or fails a choice, silence only repeats the
# queue that has just stopped the User. When the public projection shows that
# a Guide would put another Book next, the Planner is not offered silence.
SILENCE_EXCLUDED_REQUEST_REASONS = frozenset({
    "USER_PAUSED",
    "USER_STUCK",
    "CHOICE_FAILED",
})


def _guide_changes_next_book(advisor_context, ordered_actions):
    """Whether the documented Guide ordering would change the next queued Book."""
    if "GUIDED_REVIEW" not in ordered_actions:
        return False
    session = advisor_context.get("session", {})
    queue = session.get("current_process_queue", [])
    projection = advisor_context.get("public_book_projection", {})
    rows = projection.get("books", [])
    if not isinstance(queue, list) or not queue or not isinstance(rows, list):
        return False
    position = {
        book_id: index
        for index, book_id in enumerate(projection.get("eligible_book_ids", []))
    }
    guide_order = sorted(
        (row for row in rows if row.get("book_id") in position),
        key=lambda row: (
            -row["matching_revealed_preference_count"],
            position[row["book_id"]],
        ),
    )
    queued = set(queue)
    next_after_guide = next(
        (row["book_id"] for row in guide_order if row["book_id"] in queued),
        None,
    )
    return next_after_guide is not None and next_after_guide != queue[0]


def _endorse_book_ids(advisor_context):
    for card in advisor_context.get("action_cards", []):
        if card.get("action") == "ENDORSE_BOOK":
            return list(card["parameters"]["book_id"]["allowed_values"])
    return []


def _query_feature_ids(advisor_context):
    for card in advisor_context.get("action_cards", []):
        if card.get("action") == "QUERY_REFORMULATION":
            return list(card.get("parameters", {}).get("feature_id", {}).get(
                "allowed_values", []
            ))
    return []


def _query_has_candidate_set_bottleneck(advisor_context, feature_id):
    """Whether a finite Query can add a missing public candidate set.

    This mirrors the documented CANDIDATE_SET rule using only the Planner's
    public queue, exact revealed preference, and deterministic response groups.
    It deliberately lives in the LLM selector rather than the shared action
    mask: other policies retain their existing behavior.
    """
    session = advisor_context.get("session", {})
    queue = session.get("current_process_queue", [])
    revealed = session.get("revealed_preferences", {})
    values = revealed.get(feature_id)
    # This is a one-sided safety check: block Query only when public facts
    # prove it redundant.  Some valid decision contexts have no queue,
    # exact preference, or response-group projection yet; they cannot justify
    # a crash or a silent prohibition of a still-available Query.
    if not isinstance(queue, list) or values is None:
        return True
    if not isinstance(values, (list, tuple)):
        raise ValueError("Query invariant requires an exact preference sequence")
    if len(values) != 1 or not isinstance(values[0], str):
        return True
    if not queue:
        return True
    preference_card = next(
        (
            card for card in advisor_context.get("action_cards", [])
            if card.get("action") == "PREFERENCE_ELICITATION"
        ),
        None,
    )
    groups = (
        preference_card or {}
    ).get("consequence_projection", {}).get(
        "response_groups_by_feature", {}
    ).get(feature_id, {}).get("matching_book_ids_by_answer", {})
    matching_book_ids = groups.get(values[0], [])
    if not isinstance(matching_book_ids, list):
        return True
    return not bool(matching_book_ids)


def _apply_planner_public_invariants(validation, advisor_context):
    """Reject otherwise valid selections that contradict public decision facts."""
    if validation["validation_status"] != "VALID":
        return validation
    parsed = validation["parsed"]
    if (
        parsed["action"] == "QUERY_REFORMULATION"
        and not _query_has_candidate_set_bottleneck(
            advisor_context, parsed["feature_id"],
        )
    ):
        return {
            **validation,
            "validation_status": "INVALID",
            "validation_reason": "QUERY_CANDIDATE_SET_SATISFIED",
            "validation_violations": ["QUERY_CANDIDATE_SET_SATISFIED"],
        }
    if (
        parsed["action"] == "PREFERENCE_ELICITATION"
        and not _preference_separates_public_leaders(
            advisor_context, parsed["feature_id"],
        )
    ):
        return {
            **validation,
            "validation_status": "INVALID",
            "validation_reason": "PREFERENCE_LEADER_SEPARATION_REQUIRED",
            "validation_violations": ["PREFERENCE_LEADER_SEPARATION_REQUIRED"],
        }
    return validation


def _preference_separates_public_leaders(advisor_context, feature_id):
    """Whether an ASK has the public justification required by the rubric."""
    projection = advisor_context.get("public_book_projection")
    if not isinstance(projection, dict):
        raise ValueError("Preference invariant requires a public Book projection")
    leader_book_ids = projection.get("leader_book_ids")
    response_groups = projection.get("unrevealed_leader_response_groups")
    if (
        not isinstance(leader_book_ids, list)
        or not all(isinstance(book_id, str) for book_id in leader_book_ids)
        or not isinstance(response_groups, list)
    ):
        raise ValueError("Preference invariant requires a valid public Book projection")
    return (
        isinstance(projection.get("leader_split_feature_id"), str)
        and projection["leader_split_feature_id"] == feature_id
        and (len(leader_book_ids) > 1 or projection.get("weak_leader") is True)
        and any(
        isinstance(group, dict) and group.get("feature_id") == feature_id
        for group in response_groups
        )
    )


def _guide_feature_domains(advisor_context):
    for card in advisor_context.get("action_cards", []):
        if card.get("action") == "GUIDED_REVIEW":
            return {
                book_id: list(domain)
                for book_id, domain in card.get("parameters", {}).get(
                    "guide_feature_ids", {}
                ).get("domains_by_book", {}).items()
            }
    return {}
