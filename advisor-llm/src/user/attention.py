"""Private, reproducible attention realizations for Model 1."""

from fractions import Fraction
from hashlib import sha256
import json
import random


GEOMETRIC_TAIL = Fraction(23, 24)
QUANTILE_DENOMINATOR = 1 << 53
ATTENTION_STRATA = ("T1", "T2", "T3")


def attention_request_key(*, profile_id, source, request, eligible_prior_history):
    """Stable request identity, deliberately independent of replication seed."""
    payload = {
        "contract": "USER_ATTENTION_STRATUM_V1",
        "profile_id": str(profile_id),
        "source": source,
        "request": request,
        "eligible_prior_history": eligible_prior_history,
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def attention_cdf(budget):
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise ValueError("attention budget must be a non-negative integer")
    return Fraction(1) - GEOMETRIC_TAIL ** budget


def attention_stratum_for_seed(*, request_key, seed, seeds):
    """Assign T1/T2/T3 reproducibly when precisely three replications exist.

    Single-replication smoke tests remain valid but are intentionally not
    described as stratified estimates.
    """
    unique_seeds = sorted(set(seeds))
    if len(unique_seeds) != 3 or len(seeds) != 3:
        return "UNSTRATIFIED"
    if seed not in unique_seeds:
        raise ValueError("seed must belong to the replication seed set")
    strata = list(ATTENTION_STRATA)
    random.Random(f"{request_key}:attention_strata:v1").shuffle(strata)
    return dict(zip(unique_seeds, strata))[seed]


def _quantile_bounds(stratum):
    if stratum == "UNSTRATIFIED":
        return Fraction(0), Fraction(1)
    if stratum == "T1":
        return Fraction(0), attention_cdf(9)
    if stratum == "T2":
        return attention_cdf(9), attention_cdf(26)
    if stratum == "T3":
        return attention_cdf(26), Fraction(1)
    raise ValueError("unknown attention stratum")


def attention_quantile(*, user_realization_key, stratum):
    lower, upper = _quantile_bounds(stratum)
    draw = random.Random(
        f"{user_realization_key}:attention_budget"
    ).getrandbits(53)
    return lower + (upper - lower) * Fraction(draw, QUANTILE_DENOMINATOR)


def attention_budget_from_quantile(quantile):
    if not isinstance(quantile, Fraction) or not Fraction(0) <= quantile < 1:
        raise ValueError("attention budget quantile must be an exact value in [0, 1)")
    budget = 1
    while attention_cdf(budget) <= quantile:
        budget += 1
    return budget


def validate_attention_stratum(*, stratum, budget):
    if stratum == "UNSTRATIFIED":
        return
    if stratum == "T1" and 1 <= budget <= 9:
        return
    if stratum == "T2" and 10 <= budget <= 26:
        return
    if stratum == "T3" and budget >= 27:
        return
    raise ValueError("attention budget does not belong to its frozen stratum")


def quantile_record(quantile):
    if not isinstance(quantile, Fraction):
        raise ValueError("attention budget quantile must be a Fraction")
    return {"numerator": quantile.numerator, "denominator": quantile.denominator}


def quantile_from_record(record):
    if not isinstance(record, dict) or set(record) != {"numerator", "denominator"}:
        raise ValueError("attention_budget_quantile must be a numerator/denominator object")
    numerator = record["numerator"]
    denominator = record["denominator"]
    if (
        not isinstance(numerator, int)
        or isinstance(numerator, bool)
        or not isinstance(denominator, int)
        or isinstance(denominator, bool)
        or denominator <= 0
    ):
        raise ValueError("attention budget quantile record is invalid")
    quantile = Fraction(numerator, denominator)
    if not Fraction(0) <= quantile < 1:
        raise ValueError("attention budget quantile must be in [0, 1)")
    return quantile
