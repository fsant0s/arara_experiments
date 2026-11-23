from collections import Counter

from feature_space import FEATURE_DOMAINS


def build_user_feature_statistics(profiled_books):
    statistics = {}

    for feature, domain in FEATURE_DOMAINS.items():
        books = [
            {
                "book_id": book.get("book_id"),
                "title": book.get("title"),
                "author": book.get("author"),
                "value": book.get("features", {}).get(feature),
            }
            for book in profiled_books
            if book.get("features", {}).get(feature) in domain
        ]
        counts = Counter(book["value"] for book in books)
        denominator = sum(counts.values()) + len(domain)
        statistics[feature] = {
            "books": books,
            "counts": {value: counts[value] for value in domain},
            "probabilities": {
                value: (counts[value] + 1) / denominator
                for value in domain
            },
        }

    return statistics
