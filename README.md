# ARARA Experiments

Experimental monorepo for the **ARARA** (Adaptive Recommender Agent with Reflection and Action) framework.

## Projects

| Folder | Description |
|--------|-------------|
| [`advisor-llm/`](./advisor-llm/) | **VERA** — an LLM-based advisor that helps readers choose among books proposed by independent LLM recommenders. Code and data of the article *VERA: Helping Readers Choose Books under Recommendation Overload*. |
| [`pilot/`](./pilot/) | **Pilot experiment** — first evaluation of the ARARA framework using Neo4j, multi-agent orchestration, and structured recommendation scenarios across books and movies. |
| [`datasets/`](./datasets/) | **Shared data** — datasets used across experiments. Not duplicated per project. |

## Repository Structure

```
arara_experiments/
├── advisor-llm/      # VERA advisor experiment
│   ├── pyproject.toml
│   ├── README.md
│   ├── .venv/         # Local env (includes editable ../../arara)
│   ├── src/           # Environment, Reader simulator, VERA and comparison advisors
│   ├── datasets/      # Request datasets and frozen splits
│   ├── manifests/     # Frozen experiment manifests
│   ├── scripts/       # Dataset collection, episode construction and runs
│   ├── analysis/      # Offline replay and forum statistics
│   └── tests/         # Test suite
│
├── pilot/             # First ARARA experiment
│   ├── pyproject.toml
│   ├── README.md
│   ├── .venv/         # Local env (includes editable ../../arara)
│   ├── modules/       # Book and movie recommendation modules
│   ├── tools/         # LLM tool wrappers
│   └── test/          # Test scripts
│
├── datasets/          # Shared datasets (not duplicated)
│   └── README.md
│
└── .gitignore
```

## Setup

Each project has its **own** virtual environment under `advisor-llm/.venv` and `pilot/.venv`. Create or refresh them with [uv](https://github.com/astral-sh/uv) from each folder:

```bash
cd advisor-llm && uv sync
cd ../pilot && uv venv && uv sync
```

**advisor-llm** and **pilot** install the **Arara** framework as an editable dependency from a sibling folder `arara/` (same parent directory as `arara_experiments/`). If your layout differs, edit `[tool.uv.sources]` in the project's `pyproject.toml`.

Activate per project:

```bash
source advisor-llm/.venv/bin/activate   # advisor-llm only
source pilot/.venv/bin/activate      # pilot only
```

## Environment Variables

Copy `.env.example` to `.env` (if available) and fill in your API keys:

```bash
OPENAI_API_KEY=sk-...
```
