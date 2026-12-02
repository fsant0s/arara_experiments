# Request datasets

The evaluation uses real book requests from three forums where readers ask other readers for recommendations.

| Source | Stored posts | Reading histories | Development | Test |
|---|---|---|---|---|
| Goodreads | `goodreads/posts/`: 65 topics, one HTML file per topic with every page | `goodreads/profiles/`: public profiles of the requesters | 10 (5 history-informed) | 30 (12) |
| LibraryThing | `librarything/posts/`: 85 topics, one HTML file per topic | none | 10 (0) | 30 (0) |
| r/suggestmeabook | `suggestmeabook/posts/0000.parquet` | `suggestmeabook/profiles/`: books named in earlier posts | 10 (5) | 30 (15) |

A request is *history-informed* when its source exposes a reading history of the requester, and *request-only* otherwise.

The repository distributes the splits (`development.jsonl` and `test.jsonl` of each source) but not the stored posts or the reading histories. The forum pages and the profiles contain personal data (see [Personal data](#personal-data)). The Reddit file is a public dataset that the `download` command restores. Every other file can be collected again with the scripts below.

## Collection

### Goodreads

- **Topics:** the 65 topics of the recommendation-request folder of a public group (`https://www.goodreads.com/topic/group_folder/497587`), collected on 13 November 2026.
- **Crawl rules:** collection followed the site's robots.txt, which allows these paths and declares a crawl delay of 5 seconds. The collector waits at least 5 seconds between requests and identifies itself with the user agent `Mozilla/5.0 (compatible; research-dataset-collector)`.
- **Profiles:** when a requester's public profile exposes a reading history, the profile is stored in `profiles/<user_id>.json`. Existing files are never overwritten.

```bash
uv run python scripts/datasets/goodreads_dataset.py acquire   # download or resume topics and profiles
uv run python scripts/datasets/goodreads_dataset.py status    # count posts, profiles and selections
```

### LibraryThing

- **Topics:** the 85 topics of a public group dedicated to recommendation requests (`https://www.librarything.com/ngroups/23175/Book-Recommendations-Requests`), collected on 13 November 2026.
- **Browser collection:** plain HTTP clients receive a bot challenge (HTTP 403), so pages were saved through a visible browser window. The script loads one page at a time, with at least 5 seconds between page loads. The browser uses a fresh temporary profile and reads no cookies or credentials. Challenge, CAPTCHA and block pages are never saved or worked around.
- **No reading histories:** member libraries live under `/catalog/`, which robots.txt disallows, so every LibraryThing request is request-only.

```bash
uv run python scripts/datasets/acquire_librarything_browser.py --browser-per-page   # save missing topics
uv run python scripts/datasets/librarything_dataset.py import <saved HTML files>    # import pages saved by hand
uv run python scripts/datasets/librarything_dataset.py status
```

### r/suggestmeabook

- **Source:** the posts come from the `suggestmeabook` split of the Hugging Face dataset `HuggingFaceGECLM/REDDIT_submissions`. We use the file `default/suggestmeabook/0000.parquet` of its Parquet conversion at commit `6b49af8dd414d1f8bcb3e2c8939dcade0aacf279`: 106,181,954 bytes, SHA-256 `563abb98dbdcc2bd4c7fc9e175712f24df7a82e9d831bdbc8dae29ab2adec1bb`.
- **No comments:** the dataset contains posts but not comments.
- **Reading histories:** the reading history of a request consists of the books that its author names, by title and author, in earlier posts. The derived history of each selected history-informed request is stored in `profiles/<post_id>.json`.

```bash
uv run python scripts/datasets/reddit_dataset.py download   # restore and verify the parquet file
uv run python scripts/datasets/reddit_dataset.py status
```

## Screening and eligibility

Two filters precede sampling.

1. **Deterministic screen.** The screen in `src/dataset/adapters/filters.py`, shared by the three sources, removes moderation posts, known-item searches and requests made on behalf of someone else.
   - On Reddit, it also removes posts removed by the platform, deleted or automated authors, empty or removed bodies, moderator and sticky posts, NSFW posts, link posts, and exact title-and-body duplicates, keeping the earliest.
   - The screen leaves 209,008 candidate requests on Reddit.
2. **Eligibility review.** The review keeps only posts that clearly ask for book recommendations for the requester's own reading and whose central need can be expressed with the features and explicit constraints of the simulation.
   - An AI assistant, Claude Opus 5.5 (Anthropic), proposed a decision for every reviewed post and flagged borderline cases.
   - The authors made the final decision for every post and excluded borderline cases.
   - Eligibility was decided before requests were assigned to splits.
   - **Eligible:** a request for a fast-paced, character-driven fantasy that names novels the requester enjoyed.
   - **Not eligible:** a request for factual information about a historical period, or a request centered on a property outside the supported representation, such as author nationality, character representation or audiobook narration style.

## Splits

Each source contributes 10 development requests and 30 test requests:
- **Goodreads and LibraryThing:** the development requests were chosen by hand, balancing history-informed and request-only cases where both exist. The remaining 30 eligible requests form the test set.
- **r/suggestmeabook:** the review covered a seeded random sample of 120 screened posts (`reddit_dataset.py review --size 120 --seed 42`), half of them with a reading history. A shortlist of 56 eligible posts from that sample, 28 per stratum, was split as follows:
  - the 10 development requests were chosen from the shortlist, half per stratum;
  - a seeded draw (seed 42), stratified by history availability, selected the 30 test requests from the rest of the shortlist;
  - the remaining 16 shortlisted posts form a reserve.

Development requests served to validate the simulation and to adjust VERA's prompt without source-specific rules. Test requests were reserved for the evaluation. The `select` command of each dataset script writes the splits and never overwrites an existing one.

Each line of `development.jsonl` and `test.jsonl` is one request:

| Field | Content |
|---|---|
| `request_id` | Source and identifier: Goodreads topic number, LibraryThing topic number or Reddit post identifier. |
| `title`, `text` | The title and text of the opening post. |
| `post_path` | The stored page or Parquet file that contains the request. |
| `profile_path` | The reading-history file of a history-informed request, or `null`. |
| `profile_availability` | `PROFILE_LINKED` for history-informed requests and `QUERY_ONLY` for request-only cases. |

## Personal data

Collection did not involve contacting forum users.

The forum pages contain usernames. The Goodreads profiles also hold profile information and reading histories. For this reason, the repository does not distribute the pages or the profiles.

The splits keep the identifier, title and text of each request, without usernames. For a history-informed Goodreads request, the `profile_path` field of the split and of the manifest contains the requester's Goodreads user identifier; the profile file itself is not distributed. These identifiers link to the original public posts and profiles, so they are not anonymized.

Reading histories serve only to build the private taste of the simulated Readers, and the advisor never receives them.
