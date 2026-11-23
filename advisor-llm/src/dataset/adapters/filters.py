import re


_THIRD_PARTY = re.compile(
    r"\b(for (my|a|our) (son|daughter|kid|kids|child|children|mom|mother|dad|"
    r"father|wife|husband|boyfriend|girlfriend|bf|gf|partner|friend|brother|"
    r"sister|grand(ma|pa|mother|father)|grandson|granddaughter|niece|nephew|"
    r"cousin|students?|class|aunt|uncle|coworker|boss)|gift|present for|"
    r"birthday present|year[- ]old (son|daughter|boy|girl|grandson|"
    r"granddaughter)|my (son|daughter|kid|child|grandson|granddaughter) "
    r"(is|wants|loves|likes|has))",
    re.IGNORECASE,
)
_KNOWN_ITEM = re.compile(
    r"(what('?s| is) the (name|title)|trying to (find|remember)|"
    r"can'?t remember|looking for a book i read|tip of my tongue|"
    r"\bidentify\b|help me find (a|the|this) book)",
    re.IGNORECASE,
)
_META_TITLE = re.compile(
    r"^\s*(\[meta\]|meta:|mod post|announcement|weekly|monthly|survey|"
    r"giveaway|ama\b)",
    re.IGNORECASE,
)


def text_exclusion_reason(title, body):
    """Deterministic pre-curation screen shared by all request sources."""
    title = title or ""
    if _META_TITLE.search(title):
        return "META_POST"
    text = f"{title} {body or ''}"
    if _KNOWN_ITEM.search(text):
        return "KNOWN_ITEM"
    if _THIRD_PARTY.search(text):
        return "THIRD_PARTY"
    return None
