# Project Instructions

This project implements an LLM-based Advisor for conversational book recommendation.

## General rules

- Read the relevant project files before modifying code.
- Before changing a module, inspect its callers, tests, related state structures, and downstream dependencies.
- After every modification, review the impacted project areas again and verify that the change did not introduce inconsistencies elsewhere.
- Do not modify the scientific design silently. If code and the current design disagree, report the inconsistency first.
- Do not introduce arbitrary thresholds, heuristics, similarity cutoffs, or magic numbers without explicit justification.
- Prefer deterministic logic when the behavior is already formally defined.
- Keep implementations simple and direct.
- Avoid unnecessary abstractions, decorators, helper layers, and excessive comments.
- Use existing project conventions.
- Prefer `uv` for running the project.
- Do not create filenames such as `v2`, `v3`, or similar. Modify the canonical file and let Git handle versioning.

## Architecture rules

- Recommenders are independent black-box agents.
- The Advisor never sends messages directly to Recommenders.
- Advisor actions are not stages of a fixed pipeline.
- A completed visible Advisor action does not automatically trigger another Advisor action.
- Initiative returns to the User after the active action finishes.
- PREFERENCE_ELICITATION, ENDORSE_BOOK, GUIDED_REVIEW and STAY_SILENT are independent action types; QUERY_REFORMULATION is withdrawn from every arm.

## Current workflow

Before implementing a requested change:

1. inspect the relevant implementation;
2. inspect related tests and callers;
3. identify possible cross-module impact;
4. make the smallest coherent change;
5. run relevant tests;
6. inspect impacted code again after the change;
7. report any remaining inconsistency.