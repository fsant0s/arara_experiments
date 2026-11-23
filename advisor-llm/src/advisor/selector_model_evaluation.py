"""Frozen ITEM_DETAIL contexts read from recorded runs for offline provider probes.

Only public contexts are returned; nothing changes User state, calls
Recommenders, or creates a counterfactual episode.
"""

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import json

from .selector_contract import assert_advisor_context


_CURRENT_CONTEXT_CONTRACT_VERSION = "A2_CURRENT"


def extract_frozen_item_detail_contexts(runs_dir, contexts_per_stratum):
    """Extract deterministic User-initiated ITEM_DETAIL contexts.

    These are intentionally separate from Advisor-decision contexts: the User
    fixes the Book before the specialist is called, so treating them as a
    Planner decision would manufacture an action opportunity that never
    exists in the session.
    """
    if not isinstance(contexts_per_stratum, int) or contexts_per_stratum < 1:
        raise ValueError("contexts_per_stratum must be a positive integer")
    groups = defaultdict(list)
    for path in sorted(Path(runs_dir).glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        for event_index, event in enumerate(run.get("events", [])):
            if event.get("type") not in {
                "ITEM_DETAIL_RESPONSE_INTEGRATED", "ITEM_DETAIL_UNANSWERED",
            }:
                continue
            data = event.get("data", {})
            if data.get("advisor_context_contract_version") != (
                _CURRENT_CONTEXT_CONTRACT_VERSION
            ):
                continue
            detail_context = data.get("detail_context")
            if not isinstance(detail_context, dict):
                continue
            assert_advisor_context({"item_detail_context": detail_context})
            feature_ids = detail_context.get("effective_detail_feature_ids", [])
            if not isinstance(feature_ids, list):
                continue
            candidate = {
                "context_kind": "ITEM_DETAIL",
                "source": {
                    "run_file": path.name,
                    "episode_id": run.get("episode_id"),
                    "event_id": event.get("event_id"),
                    "event_index": event_index,
                },
                "detail_context": deepcopy(detail_context),
                "recorded_selection": {
                    "feature_id": data.get("feature"),
                    "validation_status": (
                        data.get("selection", {}).get("validation_status")
                        if isinstance(data.get("selection"), dict) else None
                    ),
                },
            }
            groups[tuple(feature_ids)].append(candidate)
    return [
        candidate
        for domain in sorted(groups, key=lambda value: tuple(value))
        for candidate in groups[domain][:contexts_per_stratum]
    ]
