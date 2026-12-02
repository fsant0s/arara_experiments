# Source code

The code separates three actors with explicit information boundaries:
- **the Recommenders**, black boxes that answer a request once;
- **the Reader**, a simulated user with a private state;
- **the advisor**, guided by VERA or by a comparison strategy.

The environment in `session.py` mediates every exchange. It gives the advisor, whatever its strategy, only the public state, never the Reader's private state.

## Environment

| Module | Role |
|---|---|
| `session.py` | Runs one session turn by turn. It applies the Reader's steps and the advisor's actions, discloses catalog facts and records public events apart from private ones. |
| `recommenders.py`, `recommender_identity.py` | The independent Recommenders and their canonical order. |
| `feature_space.py` | The categorical features and their value domains. |
| `book_identity.py` | The stable identity of a book across Recommenders, enrichment and metrics. |
| `environment_determinants.py` | The inventory of code and data that defines an environment version. |

## Reader

| Module | Role |
|---|---|
| `user/user.py` | Latent taste, revealed and articulated preferences, acceptance reserve and book states. |
| `user/architecture_a.py` | The lower, upper and expected scores of a book under partial evidence. |
| `user/policy.py` | The Reader's decisions: answering questions, reading, shortlisting, choosing, asking for help and leaving. |
| `user/attention.py` | Private, reproducible attention realizations. |
| `user/history.py` | The feature statistics of a reading history, from which the taste prior is estimated. |

## Advisory strategies

| Module | Role |
|---|---|
| `advisor/policy/llm_selector.py` | VERA's planner: the prompt with the public decision rubric and the adaptive majority vote. |
| `advisor/policy/guide_specialist.py` | VERA's evidence selector, which chooses the catalog fact that a guided review presents for each book with one available. |
| `advisor/policy/public_projections.py` | VERA's match counts (step 1): leaders, weak leader and split feature; the review order follows from the same counts. |
| `advisor/policy/always_silent.py` | Silent. |
| `advisor/policy/fixed_priority.py` | Fixed. |
| `advisor/policy/uniform_valid_action.py` | Uniform. |
| `advisor/policy/deterministic_heuristic.py` | Heuristic. |
| `advisor/policy/item_detail.py` | Answers to detail requests that the Reader initiates. |
| `advisor/actions/` | The mechanics of preference elicitation, guided review and book endorsement. `query_reformulation.py` is not used by any strategy in the article. |
| `advisor/action_mask.py`, `advisor/policy/structural_parameters.py` | The available actions and their parameters at each decision point. |
| `advisor/advisor_context.py`, `advisor/selector_contract.py` | The context given to the advisor and the check that rejects any private field before a context is sent. |
| `advisor/canonical_evidence.py` | The catalog facts disclosed during a session. |

## Episode construction

| Module | Role |
|---|---|
| `advisor/context/query_context.py` | Extraction of the request-derived public context: explicit constraints and revealed preferences. |
| `advisor/context/books/` | Book consolidation: extraction of books and claims from the Recommenders' answers, identification in Google Books and Open Library, canonical profiles and constraint assessment. |
| `dataset/` | Source adapters, the shared deterministic screen and the loading of frozen splits and reading histories. |
| `experiment/` | The campaign runner, episode preparation, frozen Q0 artifacts, the shared Recommender ledger, code and environment hashes, environment equivalence, traces and the guards of the development tuning cycle. |

## Outcomes and infrastructure

| Module | Role |
|---|---|
| `metrics/` | Offline outcomes, such as robust correct choice, correct choice and feasibility, and campaign diagnostics. None of them reaches the advisor or the Reader. |
| `config.py` | Model, provider and behavior parameters. It loads `.env`. |
| `llm_client.py`, `completion.py` | LLM calls through ARARA's OpenAI-compatible client, with recorded responses, usage and cost, which make replay without new calls possible. |
