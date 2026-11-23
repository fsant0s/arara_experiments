import json


def _book_summary(book):
    return {
        "book_id": book["book_id"],
        "title": book["title"],
        "author": book.get("author"),
    }


def constraint_filter_opportunity(books, query_constraints):
    if not query_constraints:
        return None

    received = []
    filtered = []
    remaining = []
    for book in books:
        if "advisor_constraint_violations" not in book:
            raise ValueError(
                "Semantic Book constraint assessment is required before "
                "CONSTRAINT_FILTER"
            )
        summary = _book_summary(book)
        received.append(summary)
        violations = list(book["advisor_constraint_violations"])
        assessments = {
            assessment.get("name"): assessment
            for assessment in book.get("constraint_assessments", [])
            if isinstance(assessment, dict)
        }
        unknown = set(violations) - set(query_constraints)
        if unknown:
            raise ValueError(
                "Book constraint assessment contains unknown constraints: "
                f"{sorted(unknown)}"
            )
        if violations:
            if any(
                assessments.get(name, {}).get("outcome") != "MISMATCH"
                or assessments[name].get("book_evidence") is None
                for name in violations
            ):
                raise ValueError(
                    "CONSTRAINT_FILTER requires evidenced MISMATCH assessments"
                )
            filtered.append({
                **summary,
                "violated_constraints": [
                    {
                        "name": name,
                        "value": query_constraints[name],
                        "query_evidence": assessments[name].get(
                            "query_evidence"
                        ),
                        "book_evidence": assessments[name]["book_evidence"],
                    }
                    for name in violations
                ],
            })
        else:
            remaining.append(summary)

    if not filtered:
        return None
    return {
        "received_books": received,
        "filtered_books": filtered,
        "remaining_books": remaining,
        "received_book_count": len(received),
        "filtered_book_count": len(filtered),
        "remaining_book_count": len(remaining),
    }


def constraint_filter_is_valid(books, query_constraints):
    return constraint_filter_opportunity(books, query_constraints) is not None


def _book_label(book):
    author = book.get("author")
    return f"{book['title']} by {author}" if author else book["title"]


def _constraint_label(constraint):
    value = json.dumps(constraint["value"], ensure_ascii=False, sort_keys=True)
    return f"{constraint['name']}={value}"


def _evidence_label(evidence):
    return (
        f"{evidence['source']}.{evidence['field']}: "
        f"{json.dumps(evidence['support'], ensure_ascii=False)}"
    )


def run_constraint_filter(books, query_constraints):
    opportunity = constraint_filter_opportunity(books, query_constraints)
    if opportunity is None:
        raise ValueError(
            "CONSTRAINT_FILTER requires at least one Book that violates a "
            "hard constraint"
        )

    lines = [
        f"You received {opportunity['received_book_count']} Books:",
        *(
            f"- {_book_label(book)}"
            for book in opportunity["received_books"]
        ),
        "",
        f"I filtered {opportunity['filtered_book_count']} Books:",
    ]
    for book in opportunity["filtered_books"]:
        reasons = ", ".join(
            f"{_constraint_label(constraint)} ({_evidence_label(constraint['book_evidence'])})"
            for constraint in book["violated_constraints"]
        )
        lines.append(f"- {_book_label(book)} — contradicted by {reasons}")

    lines.extend([
        "",
        (
            f"{opportunity['remaining_book_count']} Books remain after the filter "
            "(no contradiction was established):"
        ),
    ])
    if opportunity["remaining_books"]:
        lines.extend(
            f"- {_book_label(book)}"
            for book in opportunity["remaining_books"]
        )
    else:
        lines.append("- None")

    return {
        **opportunity,
        "response": "\n".join(lines),
        "decision_progress": True,
        "user_turns": 0,
    }
