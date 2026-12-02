# VERA: Helping Readers Choose Books under Recommendation Overload

This project contains the code, the request datasets and the experiment pipeline of the article *VERA: Helping Readers Choose Books under Recommendation Overload*. It is part of the ARARA experiments repository. Run every command below from the `advisor-llm/` folder.

VERA is an LLM-based advisory strategy. It guides an advisor that helps a Reader choose among books proposed by independent LLM Recommenders. At each decision point, VERA chooses among four actions:

- preference elicitation;
- guided review;
- book endorsement;
- non-intervention.

It decides by applying an explicit decision rubric to the public state of the session. It never generates candidates, never sends messages to the Recommenders and never observes the Reader's private state.

The evaluation uses simulated Readers built from real book requests posted on Goodreads, LibraryThing and r/suggestmeabook. It compares VERA with four comparison strategies on the same fixed episodes.

## Repository layout

| Path | Content |
|---|---|
| `src/` | The environment, the Reader simulator, VERA and the comparison strategies ([src/README.md](src/README.md)). |
| `datasets/` | The three request datasets and their frozen splits ([datasets/README.md](datasets/README.md)). |
| `manifests/` | The frozen experiment manifests, one per split and source. |
| `scripts/` | Entry points for dataset collection, episode construction and experiment runs. |
| `analysis/` | The offline replay (validation, ablation, sensitivity) and the forum-thread statistics. |
| `docs/paper/stats/` | The scripts that compute the tables and statistics of the article. |
| `tests/` | The test suite. It makes no network calls. |
| `EXPERIMENT_PLAN.md` | The experimental contract, in Portuguese. |

## Setup

You need Python 3.12.6, [uv](https://docs.astral.sh/uv/) and a clone of [ARARA](https://github.com/fsant0s/arara) next to the `arara_experiments/` folder. `uv sync` installs ARARA as an editable dependency from `../../arara`.

```bash
git clone https://github.com/fsant0s/arara.git ../../arara
git -C ../../arara checkout dec547e
uv sync
cp .env.example .env
```

VERA and the environment create their LLM clients through ARARA's OpenAI-compatible client (`src/llm_client.py`). The test suite passes with ARARA commit `dec547e`. ARARA pins older versions of `openai`, `ipykernel`, `pandas` and `psutil`, and, through `transformers` 4.46.2, of `huggingface-hub`. `pyproject.toml` overrides these pins with the requirements of this project and of its `datasets` and `ipython` dependencies.

`src/config.py` loads `.env` on import. The book metadata lookup requires `GOOGLE_BOOKS_API_KEY`. Runs that call an LLM also need the keys of their provider:
- OpenRouter: `OPENROUTER_API_KEY`;
- LiteLLM: `LITELLM_API_KEY` and `LITELLM_BASE_URL`.

The offline analyses and the test suite make no provider calls.

The r/suggestmeabook posts are not stored in Git. This command restores them from a pinned Hugging Face revision and verifies their size and SHA-256:

```bash
uv run python scripts/datasets/reddit_dataset.py download
```

## Advisory strategies

| Name in the article | Code identifier |
|---|---|
| VERA | `LLM_ADVISOR_POLICY` |
| Silent | `ALWAYS_SILENT` |
| Fixed | `FIXED_PRIORITY_POLICY` |
| Uniform | `UNIFORM_ACTION_POLICY` |
| Heuristic | `HEURISTIC_ACTION_POLICY` |

## Running a campaign

A campaign runs the five strategies on the same episodes of one split and source. Each manifest in `manifests/<split>/<source>.json` fixes the requests and the replica seeds 42, 43 and 44. In the commands below, `C` is the campaign directory and `S` the source: `goodreads`, `librarything` or `suggestmeabook`.

1. Extract the request-derived public context of every request. A human reviewer then marks each valid extraction as approved or rejected.

   ```bash
   uv run python scripts/freeze_development_q0.py --manifest manifests/<split>/$S.json \
     --output-dir $C/$S/frozen_q0 --llm-provider openrouter --llm-response-dir $C/$S/q0_gate_responses
   ```

2. Build the episodes and run the five strategies. Record mode stores every LLM response, so the campaign can be replayed without new calls.

   ```bash
   uv run python scripts/run_experiment.py --manifest manifests/<split>/$S.json \
     --policies LLM_ADVISOR_POLICY ALWAYS_SILENT FIXED_PRIORITY_POLICY UNIFORM_ACTION_POLICY HEURISTIC_ACTION_POLICY \
     --llm-provider openrouter --llm-mode record --llm-response-dir $C/$S/llm_responses \
     --recommender-response-ledger $C/$S/recommender_ledger --output-dir $C/$S --frozen-q0-dir $C/$S/frozen_q0
   ```

Options of `run_experiment.py`:
- `--preflight` validates the manifest, the split, the profiles and their hashes offline, then stops.
- `--resume` continues an interrupted campaign.
- `--frozen-episodes-dir` runs strategies on episodes that were already prepared.
- `--trace` prints every session.

`scripts/render_selector_trace.py` renders recorded runs as HTML reports. `EXPERIMENT_PLAN.md` describes the full protocol, including the development tuning cycle.

## Reproducing the analyses of the article

The analyses run offline, without LLM calls, on the recorded campaigns: the episodes, the runs and the recorded LLM responses. These campaigns, about 3.5 GB, are not stored in Git. In the commands below, `E` and `R` are the episode and run directories of one source, and `O` is the replay output that the analysis scripts read:

```bash
uv run python analysis/offline_replay/replay.py validate --episodes E --runs R
uv run python analysis/offline_replay/replay.py ablation --episodes E --runs R --output O
uv run python analysis/offline_replay/replay.py sensitivity --episodes E --runs R --output O
uv run python docs/paper/stats/analytic_table.py
uv run python docs/paper/stats/clustered_tests.py
uv run python docs/paper/stats/counterfactual_process.py
uv run python docs/paper/stats/community_decomposition.py
uv run python docs/paper/stats/make_tables.py
uv run python docs/paper/stats/make_appendix.py
uv run --no-project --with matplotlib python -I docs/paper/figures/Results/results_figures.py
uv run python analysis/forum_threads.py --output results/forum_threads.json
```

`validate` checks that the simulator reproduces the outcome and the action sequence of every recorded session, `ablation` removes or isolates VERA's interventions, and `sensitivity` varies the Reader's question limit A and browsing limit B.

### Recorded campaigns

| Split | Source | Manifest (SHA-256 prefix) | Episodes built at | Runs executed at (number of runs) |
|---|---|---|---|---|
| Development | Goodreads | `dbb3f2c9387c` | `f6f15508b` | `a5e254833` (150) |
| Development | LibraryThing | `4a9e413ce748` | `f6f15508b` | `a5e254833` (150) |
| Development | r/suggestmeabook | `d2258cfffb64` | `f6f15508b` | `1aa937352` (150) |
| Test | Goodreads | `cbfee897adf3` | `a113d0e0e` | `2002497c6` (444), `a5e254833` (6) |
| Test | LibraryThing | `325c62915e9d` | `1aa937352` | `1aa937352` (450) |
| Test | r/suggestmeabook | `c1ae852d9ed2` | `1aa937352` | `1aa937352` (450) |

Notes on these campaigns:
- **Stored limits:** the Goodreads test episodes store the earlier limits A=8 and B=5, and the development episodes store none. The recorded run configuration overrides the stored values, and every run used A=6, B=3, H=45, R=70 and s=1.
- **Six re-executed sessions:** six Goodreads test sessions of VERA were re-executed after calls to its evidence selector failed. The article describes the change and its effect. `docs/paper/stats/original_six.py` recomputes the comparison with the six original sessions.
- **LLM client:** the campaigns were recorded before `src/llm_client.py` created its client through ARARA. The ARARA-built client has the same settings and builds identical requests, and `validate` reproduces every recorded session with it.

## Tests

```bash
uv run python -m unittest discover -s tests
```
