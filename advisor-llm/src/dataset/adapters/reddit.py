import re

from dataset.adapters.filters import text_exclusion_reason


DATASET = "REDDIT_SUGGESTMEABOOK"
COLUMNS = (
    "id",
    "author",
    "created_utc",
    "title",
    "selftext",
    "permalink",
    "removed_by_category",
    "over_18",
    "is_self",
    "distinguished",
    "stickied",
)

# Mentions never span line breaks; "." belongs to a name only as an initial,
# and the pronoun "I" is never a name token.
_NAME_TOKEN = r"(?:(?:[A-Z]\.)+|(?!I\b|I['’])[A-Z][\w'’-]*)"
_NAME = rf"{_NAME_TOKEN}(?:[ \t]+(?:(?:de|van|von|le|la)[ \t]+)?{_NAME_TOKEN}){{0,3}}"
_SMALL = r"(?:of|the|and|a|an|in|on|to|for|with|at|from|is|are)"
_TITLE_WORD = r"[A-Z0-9][\w'’:&,.!?-]*"
_EMPHASIZED_MENTION = re.compile(
    r"(?:\*\*|\*|_|\"|“)(?P<title>[^*_\"“”\n]{2,80}?)(?:\*\*|\*|_|\"|”)"
    rf"[ \t]*,?[ \t]+by[ \t]+(?P<author>{_NAME})"
)
_PLAIN_MENTION = re.compile(
    rf"(?P<title>{_TITLE_WORD}(?:[ \t]+(?:{_TITLE_WORD}|{_SMALL})){{0,9}})"
    rf"[ \t]*,?[ \t]+by[ \t]+(?P<author>{_NAME})"
)
_GENERIC_TITLES = {
    "anything", "something", "book", "books", "series", "stuff", "novel",
    "novels", "recommendations", "suggestions", "it", "this", "that", "one",
}


def field_text(value):
    return "" if value in (None, "None") else str(value)


def exclusion_reason(row):
    """Return the first deterministic exclusion reason, or None for a candidate."""
    if field_text(row["removed_by_category"]):
        return "REMOVED_BY_CATEGORY"
    if field_text(row["author"]) in ("", "[deleted]", "AutoModerator"):
        return "AUTHOR_DELETED_OR_BOT"
    if field_text(row["selftext"]).strip() in ("", "[removed]", "[deleted]"):
        return "EMPTY_OR_REMOVED_BODY"
    if field_text(row["distinguished"]) or field_text(row["stickied"]) == "True":
        return "MODERATOR_OR_STICKY"
    if field_text(row["over_18"]) == "True":
        return "NSFW"
    if field_text(row["is_self"]) == "False":
        return "LINK_POST"
    return text_exclusion_reason(field_text(row["title"]), field_text(row["selftext"]))


def book_mentions(text):
    """Extract explicit "Title by Author" mentions; never infer unnamed books."""
    mentions = []
    seen = set()
    masked = _EMPHASIZED_MENTION.sub(" | ", text)
    for match in [*_EMPHASIZED_MENTION.finditer(text), *_PLAIN_MENTION.finditer(masked)]:
        title = " ".join(match.group("title").strip(" ,.:;-").split())
        author = " ".join(match.group("author").strip(" ,.:;-").split())
        key = title.casefold()
        if len(title) < 2 or key in _GENERIC_TITLES or key in seen:
            continue
        seen.add(key)
        mentions.append({"title": title, "author": author})
    return mentions


def prior_history_books(author_posts, request_created_utc):
    """Books mentioned in the same author's posts strictly before the request.

    author_posts are time-sorted (created_utc, post_id, book_mentions) tuples.
    """
    books = []
    seen = set()
    source_ids = []
    for created_utc, post_id, mentions in author_posts:
        if created_utc >= request_created_utc:
            break
        found = False
        for mention in mentions:
            key = mention["title"].casefold()
            if key in seen:
                continue
            seen.add(key)
            books.append(mention)
            found = True
        if found:
            source_ids.append(post_id)
    return books, source_ids
