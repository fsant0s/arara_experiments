"""M7: production must remain cell-for-cell equal to the frozen reference."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "analysis" / "arch_a_reference" / "reference.py"
SIGNATURES = ROOT / "analysis" / "arch_a_reference" / "signatures.json"
M0_GOLDEN = ROOT / "analysis" / "model1_m0_baseline_golden.json"


def test_reference_is_independent_and_anchored_to_the_m0_commit():
    source = REFERENCE.read_text(encoding="utf-8")
    assert "import src" not in source
    assert "from src" not in source
    assert "5b6666b2580dd748782b8d9d2ac5538f128b5c2d" in source
    assert "arch-a-reference-v1" in source


def test_m0_golden_is_complete_and_self_consistent():
    golden = json.loads(M0_GOLDEN.read_text(encoding="utf-8"))
    digest_input = dict(golden)
    reported_digest = digest_input.pop("golden_sha256")
    canonical = json.dumps(
        digest_input, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    assert golden["format"] == "model1-m0-baseline-golden-v1"
    assert golden["baseline_commit"] == "5b6666b2580dd748782b8d9d2ac5538f128b5c2d"
    assert golden["artifact_count"] == 90
    assert len(golden["signatures"]) == golden["artifact_count"]
    assert reported_digest == hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_versioned_reference_signatures_cover_the_prespecified_grid():
    frozen = json.loads(SIGNATURES.read_text(encoding="utf-8"))
    assert frozen["baseline_commit"] == "5b6666b2580dd748782b8d9d2ac5538f128b5c2d"
    assert frozen["grid"]["attention_budgets"] == [1, 2, 9, 10, 24, 26, 27, 54]
    assert frozen["grid"]["seeds"] == [42, 43, 44]
    assert frozen["grid"]["policies"] == [
        "ALWAYS_SILENT", "FIXED_PRIORITY_POLICY", "HEURISTIC_ACTION_POLICY"
    ]
    assert frozen["cell_count"] == 72
    assert frozen["mismatch_count"] == 0


def test_m8_is_blocked_when_production_diverges_from_reference():
    result = subprocess.run(
        [sys.executable, "scripts/check_arch_a_parity.py", "--check"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "72 cells" in result.stdout
