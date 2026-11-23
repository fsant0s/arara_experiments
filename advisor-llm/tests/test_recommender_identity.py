from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.advisor_context import active_guide_book_ids
from recommender_identity import exposure_order, recommender_id_order


def test_recommender_order_is_numeric_everywhere_r2_precedes_r10():
    assert recommender_id_order("R2") < recommender_id_order("R10")
    r2 = {"rank": 1, "recommender_id": "R2"}
    r10 = {"rank": 1, "recommender_id": "R10"}
    assert sorted([r10, r2], key=exposure_order) == [r2, r10]

    context = {
        "advisor_catalog": [
            {
                "book_id": "B10",
                "hard_constraint_violations": [],
                "exposures": [{**r10, "active": True, "processed": False}],
            },
            {
                "book_id": "B02",
                "hard_constraint_violations": [],
                "exposures": [{**r2, "active": True, "processed": False}],
            },
        ]
    }
    assert active_guide_book_ids(context) == ["B02", "B10"]
