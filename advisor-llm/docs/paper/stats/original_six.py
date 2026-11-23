"""Main confirmatory tests with the six original Goodreads VERA runs in place of their re-executions (offline).

The originals are kept in results/test_goodreads_d_original_six; the appendix quotes these figures in its
paragraph on exceptions in the test runs.

    uv run python docs/paper/stats/original_six.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from clustered_tests import CAMPAIGNS, OTHERS, VERA, boot_ci, differences, holm, load, perm_p  # noqa: E402
from metrics.experiment_metrics import calculate_run_metrics  # noqa: E402

BACKUP = ROOT / "results/test_goodreads_d_original_six/runs"

rows_by_source = {}
for source in ("goodreads", "librarything", "suggestmeabook"):
    episodes_dir, runs_dir = CAMPAIGNS[(source, "test")]
    rows, _ = load(episodes_dir, runs_dir)
    if source == "goodreads":
        names = [p.name for p in sorted((ROOT / episodes_dir).glob("*.json"))]
        for path in BACKUP.glob("*.json"):
            run = json.loads(path.read_text(encoding="utf-8"))
            rows[names.index(path.name)]["robust"][VERA] = int(
                calculate_run_metrics(run)["model1_outcomes"]["correct_completion_robust_only"])
    rows_by_source[source] = rows

for source, rows in rows_by_source.items():
    for arm in OTHERS:
        d = differences(rows, arm)
        print(source, arm, sum(r["robust"][VERA] for r in rows), sum(r["robust"][arm] for r in rows),
              sum(d), boot_ci(d), round(perm_p(d), 4))
pooled = [r for rows in rows_by_source.values() for r in rows]
diffs = {arm: differences(pooled, arm) for arm in OTHERS}
adjusted = holm({arm: perm_p(d) for arm, d in diffs.items()})
for arm, d in diffs.items():
    print("pooled", arm, sum(d), boot_ci(d), round(adjusted[arm], 4))
