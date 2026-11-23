import unicodedata


def normalized_book_identity(book):
    """Stable semantic identity used by session, enrichment, and metrics."""
    def normalize(value, fallback=""):
        return " ".join(
            unicodedata.normalize("NFKC", str(value or fallback))
            .casefold()
            .split()
        )

    title = normalize(book.get("title"))
    if not title:
        return None
    return {
        "title": title,
        "author": normalize(book.get("author"), "unknown"),
        "edition_hint": normalize(book.get("edition_hint")) or None,
    }


def book_identity_key(book):
    identity = normalized_book_identity(book)
    if identity is None:
        return None
    return identity["title"], identity["author"], identity["edition_hint"]
