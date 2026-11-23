"""Canonical ordering for the configured independent Recommenders."""


def recommender_id_order(recommender_id):
    """Return the numeric component of a canonical ``R<number>`` identifier."""
    if (
        not isinstance(recommender_id, str)
        or not recommender_id.startswith("R")
        or not recommender_id[1:].isdigit()
    ):
        raise ValueError(f"Invalid recommender_id: {recommender_id}")
    return int(recommender_id[1:])


def recommender_sort_key(recommender_id):
    """Sort canonical IDs numerically and incomplete structural contexts last."""
    try:
        return 0, recommender_id_order(recommender_id)
    except ValueError:
        return 1, "" if recommender_id is None else str(recommender_id)


def exposure_order(exposure):
    """Return the single cross-module order for an Exposure."""
    return exposure["rank"], recommender_id_order(exposure["recommender_id"])
