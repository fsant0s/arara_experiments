from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
import json
import math
import random
from hashlib import sha256

from config import USER_LLM, llm_options
from feature_space import FEATURE_DOMAINS, normalize_revealed_preferences

from .architecture_a import architecture_a_scores
from .attention import (
    attention_budget_from_quantile,
    attention_quantile,
    quantile_from_record,
    validate_attention_stratum,
)
from .history import build_user_feature_statistics


FEATURE_COUNT = len(FEATURE_DOMAINS)
if any(FEATURE_COUNT % len(domain) for domain in FEATURE_DOMAINS.values()):
    raise ValueError(
        "R1 exact score requires every feature-domain size to divide the "
        "feature count"
    )
UTILITY_SCORE_DENOMINATOR = FEATURE_COUNT * FEATURE_COUNT
TRIAGE_EXPECTED_SCORE = sum(
    FEATURE_COUNT // len(domain)
    for domain in FEATURE_DOMAINS.values()
)


SET_ASIDE_HARD_CONSTRAINT = "HARD_CONSTRAINT"
SET_ASIDE_ROBUST_CHOICE_REJECTION = "ROBUST_CHOICE_REJECTION"
SET_ASIDE_FORCED_CHOICE_REJECTION = "FORCED_CHOICE_REJECTION"
SET_ASIDE_TRIAGE_EXPECTED_UTILITY = "TRIAGE_EXPECTED_UTILITY"


@lru_cache(maxsize=1)
def choice_match_cdf():
    """Exact Poisson-binomial CDF for independent canonical feature matches."""
    probabilities = [Fraction(1, len(domain)) for domain in FEATURE_DOMAINS.values()]
    mass = [Fraction(1)]
    for probability in probabilities:
        next_mass = [Fraction(0)] * (len(mass) + 1)
        for matches, value in enumerate(mass):
            next_mass[matches] += value * (1 - probability)
            next_mass[matches + 1] += value * probability
        mass = next_mass
    cumulative = []
    total = Fraction(0)
    for value in mass:
        total += value
        cumulative.append(total)
    return tuple(cumulative)


def acceptance_quantile_to_k(probability):
    """Map an episode quantile to the exact R1 Poisson-binomial reserve."""
    if (
        not isinstance(probability, (int, float))
        or isinstance(probability, bool)
        or not 0.0 <= probability <= 1.0
    ):
        raise ValueError("acceptance quantile must be a number in [0, 1]")
    quantile = Fraction(str(probability))
    for matches, cumulative_probability in enumerate(choice_match_cdf()):
        if cumulative_probability >= quantile:
            return matches
    raise AssertionError("choice-match CDF must end at one")


PREFERENCE_GENERATION = {
    "model": "INDEPENDENT_CONDITIONAL_CATEGORICAL",
    "correlations": "NOT_MODELED",
    "history_prior": "LAPLACE_SMOOTHED_PER_FEATURE",
    "query_conditioning": "RESTRICT_SUPPORT_TO_REVEALED_VALUES",
}


def user_realization_key(
    *,
    profile_id,
    source,
    request,
    eligible_prior_history,
    seed,
):
    """Return the frozen private realization identity for one replication.

    The key deliberately combines the frozen profile and request identities
    with the replication seed.  It is simulator-private: callers persist it
    in an episode snapshot, but never expose it to an Advisor policy.
    """
    payload = {
        "contract": "USER_REALIZATION_V1",
        "profile_id": str(profile_id),
        "source": source,
        "request": request,
        "eligible_prior_history": eligible_prior_history,
        "seed": seed,
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


class User:
    def __init__(
        self,
        latent_preferences=None,
        book_states=None,
        user_id=None,
        historical_books=None,
        model=None,
        seed=42,
        choice_acceptance_k=None,
        choice_acceptance_key=None,
        user_realization_key=None,
        attention_stratum="UNSTRATIFIED",
        attention_budget=None,
        attention_budget_quantile_record=None,
        debug=False,
    ):
        latent_preferences = dict(latent_preferences or {})
        for feature, value in latent_preferences.items():
            if feature not in FEATURE_DOMAINS or value not in FEATURE_DOMAINS[feature]:
                raise ValueError(f"Invalid value for {feature}: {value}")

        self.user_id = str(user_id) if user_id is not None else None
        self._preset_latent_preferences = latent_preferences
        self._initial_book_states = dict(book_states or {})
        self.historical_books = list(historical_books or [])
        self.model = model or llm_options(USER_LLM)["model"]
        self.historical_statistics = build_user_feature_statistics(
            self.historical_books
        )
        self.seed = seed
        if user_realization_key is None:
            # Direct unit-level construction has no frozen episode identity.
            # Keep it deterministic while all experiment construction supplies
            # the explicit, profile/request-scoped key above.
            legacy_scope = (
                str(choice_acceptance_key)
                if choice_acceptance_key is not None
                else self.user_id or "anonymous"
            )
            user_realization_key = f"LEGACY:{legacy_scope}:{seed}"
        if not isinstance(user_realization_key, str) or not user_realization_key:
            raise ValueError("user_realization_key must be a non-empty string")
        self.user_realization_key = user_realization_key
        self.continuation_rng = random.Random(
            f"{self.user_realization_key}:process_continuation:v1"
        )
        self.abandonment_rng = random.Random(
            f"{self.user_realization_key}:abandonment:v1"
        )
        if choice_acceptance_k is None:
            acceptance_quantile = random.Random(
                f"{self.user_realization_key}:choice_acceptance_k"
            ).random()
            choice_acceptance_k = acceptance_quantile_to_k(acceptance_quantile)
        if (
            not isinstance(choice_acceptance_k, int)
            or isinstance(choice_acceptance_k, bool)
            or not 0 <= choice_acceptance_k <= FEATURE_COUNT
        ):
            raise ValueError(
                f"choice_acceptance_k must be an integer in [0, {FEATURE_COUNT}]"
            )
        self.choice_acceptance_k = choice_acceptance_k
        self.attention_stratum = attention_stratum
        if attention_budget_quantile_record is None:
            self.attention_budget_quantile = attention_quantile(
                user_realization_key=self.user_realization_key,
                stratum=attention_stratum,
            )
        else:
            self.attention_budget_quantile = quantile_from_record(
                attention_budget_quantile_record
            )
        expected_budget = attention_budget_from_quantile(
            self.attention_budget_quantile
        )
        if attention_budget is None:
            attention_budget = expected_budget
        if (
            not isinstance(attention_budget, int)
            or isinstance(attention_budget, bool)
            or attention_budget < 1
            or attention_budget != expected_budget
        ):
            raise ValueError("attention_budget must match its frozen quantile")
        self.attention_budget = attention_budget
        validate_attention_stratum(
            stratum=self.attention_stratum,
            budget=self.attention_budget,
        )
        self.uniform_action_rng = random.Random(
            f"{self.user_realization_key}:uniform_action_policy"
        )
        self.debug = debug
        self.latent_preferences = {}
        self.revealed_preferences = {}
        self.preference_beliefs = {}
        self.initial_latent_preferences = {}
        self.initial_revealed_preferences = {}
        self.initial_preference_beliefs = {}
        self.preference_initialization = {}
        self.preference_generation = dict(PREFERENCE_GENERATION)
        self.book_states = {}
        self.session_started = False

    def start_session(self, query_revealed_preferences=None):
        if self.session_started:
            raise RuntimeError("User session preferences are already initialized")

        normalized_revealed = normalize_revealed_preferences(
            dict(query_revealed_preferences or {})
        )

        profile_rng = random.Random(
            f"{self.user_realization_key}:preferences"
        )
        latent_preferences = {}
        preference_beliefs = {}
        initialization = {}

        for feature, domain in FEATURE_DOMAINS.items():
            allowed_values = normalized_revealed.get(feature, domain)
            statistics = self.historical_statistics[feature]
            preset = self._preset_latent_preferences.get(feature)

            total = sum(
                statistics["probabilities"][value]
                for value in allowed_values
            )
            probabilities = {
                value: statistics["probabilities"][value] / total
                for value in allowed_values
            }

            if len(allowed_values) == 1:
                selected = allowed_values[0]
                source = "QUERY"
            elif preset in allowed_values:
                selected = preset
                source = "PRESET_LATENT"
            else:
                selected = profile_rng.choices(
                    list(allowed_values),
                    weights=[probabilities[value] for value in allowed_values],
                    k=1,
                )[0]
                source = (
                    "USER_HISTORY"
                    if statistics["books"]
                    else "UNIFORM_FALLBACK"
                )

            latent_preferences[feature] = selected
            preference_beliefs[feature] = probabilities
            initialization[feature] = {
                "feature": feature,
                "source": source,
                "allowed_values": list(allowed_values),
                "historical_books": list(statistics["books"]),
                "counts": dict(statistics["counts"]),
                "probabilities": probabilities,
                "sampled_value": selected,
                "seed": self.seed,
            }

        self.latent_preferences = latent_preferences
        self.revealed_preferences = normalized_revealed
        self.preference_beliefs = preference_beliefs
        self.initial_latent_preferences = dict(latent_preferences)
        self.initial_revealed_preferences = dict(normalized_revealed)
        self.initial_preference_beliefs = {
            feature: dict(probabilities)
            for feature, probabilities in preference_beliefs.items()
        }
        self.preference_initialization = initialization
        self.session_started = True

        for book_id, state in self._initial_book_states.items():
            visible_features = dict(state.get("visible_features", {}))
            feature_evidence = {
                feature: {
                    "values": list(record.get("values", [])),
                    "conflicted": bool(record.get("conflicted", False)),
                    "reference_value": record.get("reference_value"),
                }
                for feature, record in state.get("feature_evidence", {}).items()
            }
            for feature, value in visible_features.items():
                if feature not in FEATURE_DOMAINS:
                    raise ValueError(f"Invalid visible feature: {feature}")
                if value == "unresolved":
                    feature_evidence.setdefault(
                        feature,
                        {
                            "values": [],
                            "conflicted": True,
                            "reference_value": None,
                        },
                    )
                elif value in FEATURE_DOMAINS[feature]:
                    feature_evidence.setdefault(
                        feature,
                        {
                            "values": [value],
                            "conflicted": False,
                            "reference_value": None,
                        },
                    )
                else:
                    raise ValueError(f"Invalid visible feature: {feature}={value}")
            self.book_states[book_id] = {
                "status": state.get("status", "UNPROCESSED"),
                "visible_features": visible_features,
                "feature_evidence": feature_evidence,
                "perceived_utility": self.perceived_utility(visible_features),
                "hard_constraint_violated": state.get(
                    "hard_constraint_violated",
                    False,
                ),
                "set_aside_cause": state.get("set_aside_cause"),
                # A temporary hard constraint may mask a prior choice
                # rejection. Keep the latter internally so re-evaluation
                # after the constraint is lifted follows its original rule.
                "choice_rejection_cause": state.get(
                    "choice_rejection_cause",
                    (
                        state.get("set_aside_cause")
                        if state.get("set_aside_cause") in {
                            SET_ASIDE_ROBUST_CHOICE_REJECTION,
                            SET_ASIDE_FORCED_CHOICE_REJECTION,
                        }
                        else None
                    ),
                ),
            }

    def print_debug_state(self, print_fn=print):
        if not self.debug:
            return
        self._require_started()
        print_fn("\nUSER SIMULATOR")
        print_fn(f"user_id = {self.user_id}")
        print_fn(f"model = {self.model}")
        print_fn(f"seed = {self.seed}")
        print_fn("SESSION LATENT PREFERENCES")
        print_fn(str(self.initial_latent_preferences))
        print_fn("QUERY-REVEALED PREFERENCES")
        print_fn(str(self.initial_revealed_preferences))
        print_fn("PREFERENCE INITIALIZATION")
        for feature, record in self.preference_initialization.items():
            print_fn(f"\n{feature}")
            print_fn(f"source = {record['source']}")
            print_fn(f"allowed_values = {record['allowed_values']}")
            for book in record["historical_books"]:
                print_fn(
                    f"historical_book = {book['title']} | "
                    f"{feature}={book['value']}"
                )
            print_fn(f"counts = {record['counts']}")
            print_fn(f"probabilities = {record['probabilities']}")
            print_fn(f"sampled_value = {record['sampled_value']}")

    def _require_started(self):
        if not self.session_started:
            raise RuntimeError("User session preferences are not initialized")

    def exact_revealed_preferences(self):
        return {
            feature: values[0]
            for feature, values in self.revealed_preferences.items()
            if len(values) == 1
        }

    def articulated_feature_ids(self):
        """Return dimensions whose preference is currently usable by the User."""
        return frozenset(self.exact_revealed_preferences())

    def architecture_a_scores(self, visible_book_features):
        """Compute the private Model-1 interval without changing state."""
        self._require_started()
        return architecture_a_scores(
            self.latent_preferences,
            visible_book_features,
            self.articulated_feature_ids(),
        )

    def refresh_perceived_utilities(self):
        """Refresh scores after articulation without re-evaluating book status.

        A new preference changes what the User can evaluate, but preference
        revelation by itself must not reopen a Book that was set aside.
        """
        self._require_started()
        for book_state in self.book_states.values():
            book_state["perceived_utility"] = self.perceived_utility(
                book_state["visible_features"]
            )

    def articulate_evidence(self, evidence):
        """Make exact effective evidence usable without changing book status."""
        newly_revealed = {}
        for feature, value in evidence.items():
            if value not in FEATURE_DOMAINS.get(feature, ()):
                continue
            preference = self.latent_preferences[feature]
            if self.revealed_preferences.get(feature) == (preference,):
                continue
            self.reveal_preference(feature, preference)
            newly_revealed[feature] = preference
        return newly_revealed

    def reveal_preference(self, feature, value):
        self._require_started()
        if feature not in FEATURE_DOMAINS or value not in FEATURE_DOMAINS[feature]:
            raise ValueError(f"Invalid revealed preference for {feature}: {value}")
        if self.latent_preferences[feature] != value:
            raise ValueError(
                f"Revealed preference conflicts with latent preference: "
                f"{feature}={value}"
            )
        allowed_values = self.revealed_preferences.get(
            feature,
            FEATURE_DOMAINS[feature],
        )
        if value not in allowed_values:
            raise ValueError(
                f"Revealed preference conflicts with the query: {feature}={value}"
            )
        self.revealed_preferences[feature] = (value,)
        self.preference_beliefs[feature] = {value: 1.0}
        self.refresh_perceived_utilities()

    def feature_preference_uncertainty(self, feature):
        self._require_started()
        if feature not in FEATURE_DOMAINS:
            raise ValueError(f"Unknown preference feature: {feature}")

        probabilities = self.preference_beliefs[feature].values()
        entropy = -sum(
            probability * math.log(probability)
            for probability in probabilities
            if probability > 0
        )
        return entropy / math.log(len(FEATURE_DOMAINS[feature]))

    def preference_uncertainties(self):
        self._require_started()
        return {
            feature: self.feature_preference_uncertainty(feature)
            for feature in FEATURE_DOMAINS
        }

    def preference_uncertainty(self):
        uncertainties = self.preference_uncertainties()
        return sum(uncertainties.values()) / len(uncertainties)

    def preference_resolution(self, feature):
        self._require_started()
        if feature not in FEATURE_DOMAINS:
            raise ValueError(f"Unknown preference feature: {feature}")
        return dict(self.preference_initialization[feature])

    def _book_state(self, book_id):
        self._require_started()
        return self.book_states.setdefault(
            book_id,
            self._empty_book_state(),
        )

    def _empty_book_state(self):
        return {
            "status": "UNPROCESSED",
            "visible_features": {},
            "feature_evidence": {},
            "perceived_utility": self.perceived_utility({}),
            "hard_constraint_violated": False,
            "set_aside_cause": None,
            "choice_rejection_cause": None,
        }

    def _resolve_book_evidence_update(self, book_state, evidence, reference):
        """Apply evidence semantics to copies and return the observable delta."""
        visible_features = deepcopy(book_state.get("visible_features", {}))
        feature_evidence = deepcopy(book_state.get("feature_evidence", {}))
        new_evidence = {}

        for feature, value in evidence.items():
            if feature not in FEATURE_DOMAINS or value not in FEATURE_DOMAINS[feature]:
                raise ValueError(f"Invalid visible feature: {feature}={value}")

            record = feature_evidence.setdefault(
                feature,
                {
                    "values": [],
                    "conflicted": False,
                    "reference_value": None,
                },
            )
            previous_value = visible_features.get(feature)

            if reference:
                record["reference_value"] = value
            elif value not in record["values"]:
                record["values"].append(value)
                if len(record["values"]) > 1:
                    record["conflicted"] = True

            if record["reference_value"] is not None:
                visible_value = record["reference_value"]
            elif record["conflicted"]:
                visible_value = "unresolved"
            else:
                visible_value = record["values"][0]

            if previous_value != visible_value:
                visible_features[feature] = visible_value
                new_evidence[feature] = visible_value

        return visible_features, feature_evidence, new_evidence

    def evaluate_book(self, book_id, hard_constraint_violated=None):
        book_state = self._book_state(book_id)

        if hard_constraint_violated is not None:
            book_state["hard_constraint_violated"] = bool(
                hard_constraint_violated
            )

        if book_state["status"] == "CHOSEN":
            return "CHOSEN"

        scores = self.architecture_a_scores(book_state["visible_features"])
        lower_score = scores["S_L"]
        upper_score = scores["S_U"]
        expected_score = scores["S_E"]
        choice_rejection_cause = book_state.get("choice_rejection_cause")

        if book_state["hard_constraint_violated"]:
            book_state["status"] = "SET_ASIDE"
            book_state["set_aside_cause"] = SET_ASIDE_HARD_CONSTRAINT
            return book_state["status"]

        robust_rejection_blocks_reentry = (
            choice_rejection_cause == SET_ASIDE_ROBUST_CHOICE_REJECTION
            and upper_score <= FEATURE_COUNT * self.choice_acceptance_k
        )
        forced_rejection_blocks_reentry = (
            choice_rejection_cause == SET_ASIDE_FORCED_CHOICE_REJECTION
            and expected_score <= FEATURE_COUNT * self.choice_acceptance_k
        )
        if robust_rejection_blocks_reentry or forced_rejection_blocks_reentry:
            book_state["status"] = "SET_ASIDE"
            book_state["set_aside_cause"] = choice_rejection_cause
            return book_state["status"]

        triage_accepts = (
            expected_score > TRIAGE_EXPECTED_SCORE
            or lower_score > FEATURE_COUNT * self.choice_acceptance_k
        )
        if triage_accepts:
            book_state["status"] = "SHORTLISTED"
            book_state["set_aside_cause"] = None
            # A durable choice rejection expires only after an actual return
            # to the consideration set, never merely because its gate opened.
            book_state["choice_rejection_cause"] = None
        else:
            book_state["status"] = "SET_ASIDE"
            if choice_rejection_cause in {
                SET_ASIDE_ROBUST_CHOICE_REJECTION,
                SET_ASIDE_FORCED_CHOICE_REJECTION,
            }:
                book_state["set_aside_cause"] = choice_rejection_cause
            else:
                book_state["set_aside_cause"] = SET_ASIDE_TRIAGE_EXPECTED_UTILITY

        return book_state["status"]

    def set_choice_rejection(self, book_id, forced=False):
        """Record a terminal rejection before later evidence can re-evaluate it."""
        book_state = self._book_state(book_id)
        if book_state["status"] == "CHOSEN":
            raise ValueError("A chosen Book cannot be rejected")
        book_state["status"] = "SET_ASIDE"
        book_state["set_aside_cause"] = (
            SET_ASIDE_FORCED_CHOICE_REJECTION
            if forced
            else SET_ASIDE_ROBUST_CHOICE_REJECTION
        )
        book_state["choice_rejection_cause"] = book_state["set_aside_cause"]

    def update_book_evidence(
        self,
        book_id,
        evidence,
        hard_constraint_violated=None,
        reference=False,
        reevaluate=True,
        articulate=True,
    ):
        book_state = self._book_state(book_id)
        (
            visible_features,
            feature_evidence,
            new_evidence,
        ) = self._resolve_book_evidence_update(
            book_state,
            evidence,
            reference,
        )
        book_state["visible_features"] = visible_features
        book_state["feature_evidence"] = feature_evidence

        if articulate and new_evidence:
            self.articulate_evidence(new_evidence)

        if new_evidence:
            book_state["perceived_utility"] = self.perceived_utility(
                visible_features
            )

        hard_constraint_changed = False
        if hard_constraint_violated is not None:
            hard_constraint_changed = (
                book_state["hard_constraint_violated"]
                != bool(hard_constraint_violated)
            )
            book_state["hard_constraint_violated"] = bool(
                hard_constraint_violated
            )

        if reevaluate and (
            new_evidence or hard_constraint_changed
        ) and book_state["status"] in {"SHORTLISTED", "SET_ASIDE"}:
            self.evaluate_book(book_id)

        return new_evidence

    def perceived_utility(self, visible_book_features):
        """Expected feature-match utility using uniform Book feature priors."""
        return self.perceived_utility_score(
            visible_book_features
        ) / UTILITY_SCORE_DENOMINATOR

    def perceived_utility_score(self, visible_book_features):
        """Expected utility in exact integer units of 1 / 144."""
        return self.architecture_a_scores(visible_book_features)["S_E"]
