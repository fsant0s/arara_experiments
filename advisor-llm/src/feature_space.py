MACRO_FEATURE_DOMAINS = {
    "pace": ("slow", "moderate", "fast"),
    "characterization": ("character_driven", "plot_driven"),
    "storyline": ("simple", "complex"),
    "frame": ("realistic", "fantastical"),
}

MICRO_FEATURE_DOMAINS = {
    "dialogue_density": ("low", "moderate", "high"),
    "action_intensity": ("low", "moderate", "high"),
    "point_of_view": ("single", "multiple"),
    "character_focus": ("individual", "relationships", "ensemble"),
    "narrative_structure": ("linear", "nonlinear", "layered", "varied"),
    "story_treatment": ("straightforward", "complex", "unconventional", "varied"),
    "background_detail": ("sparse", "moderate", "rich"),
    "mood": ("light", "neutral", "dark"),
}

FEATURE_DOMAINS = {**MACRO_FEATURE_DOMAINS, **MICRO_FEATURE_DOMAINS}

FEATURE_DEFINITIONS = {
    "pace": (
        "how quickly the Book's narrative progresses: slow is unhurried and "
        "lingering; moderate is steady; fast is brisk and rapid."
    ),
    "characterization": (
        "what drives the Book: character_driven means characters' inner lives and "
        "development drive it; plot_driven means events and plot progression drive it."
    ),
    "storyline": (
        "complexity of the Book's plot: simple is a single, easy-to-follow line; "
        "complex is an intricate plot or several interwoven plotlines."
    ),
    "frame": (
        "nature of the premise and setting: realistic could happen in the real world; "
        "fantastical includes speculative, supernatural, or invented elements."
    ),
    "dialogue_density": "proportion of the Book's text that is dialogue: low, moderate, or high.",
    "action_intensity": (
        "prominence of physical or external action such as fights, chases, or danger: "
        "low, moderate, or high."
    ),
    "point_of_view": "number of narrative viewpoints: single is one viewpoint; multiple is several viewpoints.",
    "character_focus": (
        "what the Book centers: individual is one protagonist; relationships is the "
        "bonds between a few characters; ensemble is a large cast sharing the focus."
    ),
    "narrative_structure": (
        "arrangement of events in the telling: linear is chronological; nonlinear is "
        "out of order; layered is nested or parallel frames or timelines; varied mixes arrangements."
    ),
    "story_treatment": (
        "manner in which the story is told: straightforward is a conventional, direct "
        "telling; complex is a demanding, intricate telling; unconventional is an experimental "
        "or atypical form or style; varied mixes manners."
    ),
    "background_detail": "amount of description of setting, world, history, or context: sparse, moderate, or rich.",
    "mood": (
        "emotional atmosphere of the Book: light is upbeat or comforting; neutral is "
        "neither light nor dark; dark is grim, disturbing, or frightening."
    ),
}

FEATURE_INFERENCE_RULES = (
    "A judgment about an element's quality does not reveal its amount.",
    "The number or density of events reveals neither storyline complexity nor background_detail.",
    "A topic, theme, or genre label does not reveal mood.",
    "Humor alone does not reveal mood.",
    "A style or genre label does not reveal character_focus.",
    "The quality or outcome of a plot does not by itself reveal story_treatment.",
    "An unpredictable outcome reveals neither story_treatment nor storyline.",
)


def feature_definitions_text():
    lines = [
        f"- {feature} ({' | '.join(FEATURE_DOMAINS[feature])}): "
        f"{FEATURE_DEFINITIONS[feature]}"
        for feature in FEATURE_DOMAINS
    ]
    return "\n".join([
        *lines,
        "Inference rules:",
        *(f"- {rule}" for rule in FEATURE_INFERENCE_RULES),
    ])


def normalize_revealed_preferences(preferences):
    if not isinstance(preferences, dict):
        raise ValueError("revealed_preferences must be an object")

    normalized = {}
    for feature, values in preferences.items():
        if feature not in FEATURE_DOMAINS or not isinstance(values, (list, tuple)):
            raise ValueError(f"Invalid revealed preference: {feature}={values}")

        domain = FEATURE_DOMAINS[feature]
        if (
            not values
            or any(value not in domain for value in values)
            or len(values) != len(set(values))
        ):
            raise ValueError(f"Invalid revealed preference: {feature}={values}")

        ordered_values = tuple(value for value in domain if value in values)
        if len(ordered_values) < len(domain):
            normalized[feature] = ordered_values

    return normalized
