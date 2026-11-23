"""Fair principal control: return initiative without an intervention."""


ALWAYS_SILENT_POLICY = "ALWAYS_SILENT"


def select_always_silent_action(**_):
    """Select the visible no-intervention action without reading private state."""
    return {
        "action": "STAY_SILENT",
        "feature_id": "",
        "guide_order": [],
        "guide_feature_ids": {},
        "policy": ALWAYS_SILENT_POLICY,
        "selection_origin": "ALWAYS_SILENT",
        "parameter_source": "ALWAYS_SILENT_RULE",
    }
