import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from user import User, build_user_feature_statistics


class UserHistoryTests(unittest.TestCase):
    def test_feature_distribution_uses_laplace_smoothing(self):
        history = [
            {"features": {"pace": "fast"}},
            {"features": {"pace": "fast"}},
            {"features": {"pace": "moderate"}},
        ]

        statistics = build_user_feature_statistics(history)["pace"]

        self.assertEqual(statistics["counts"], {
            "slow": 0,
            "moderate": 1,
            "fast": 2,
        })
        self.assertEqual(statistics["probabilities"], {
            "slow": 1 / 6,
            "moderate": 2 / 6,
            "fast": 3 / 6,
        })

    def test_all_missing_preferences_are_sampled_when_session_starts(self):
        history = [
            {
                "book_id": "H01",
                "title": "Fast Book",
                "author": "Writer",
                "features": {"pace": "fast"},
            }
        ]
        user = User(historical_books=history, seed=17)
        user.start_session()

        resolution = user.preference_resolution("pace")

        self.assertEqual(resolution["source"], "USER_HISTORY")
        self.assertEqual(resolution["counts"], {
            "slow": 0,
            "moderate": 0,
            "fast": 1,
        })
        self.assertEqual(len(user.latent_preferences), 12)
        self.assertEqual(user.revealed_preferences, {})
        with self.assertRaisesRegex(RuntimeError, "already initialized"):
            user.start_session()

    def test_absent_history_uses_uniform_full_domain(self):
        user = User(seed=9)
        user.start_session()

        resolution = user.preference_resolution("mood")

        self.assertEqual(resolution["source"], "UNIFORM_FALLBACK")
        self.assertEqual(resolution["probabilities"], {
            "light": 1 / 3,
            "neutral": 1 / 3,
            "dark": 1 / 3,
        })

    def test_query_exclusion_conditions_the_historical_distribution(self):
        history = [
            {"features": {"pace": "fast"}},
            {"features": {"pace": "fast"}},
            {"features": {"pace": "moderate"}},
        ]
        user = User(historical_books=history, seed=17)

        user.start_session({"pace": ["moderate", "fast"]})

        resolution = user.preference_resolution("pace")
        self.assertEqual(user.revealed_preferences["pace"], ("moderate", "fast"))
        self.assertAlmostEqual(
            resolution["probabilities"]["moderate"],
            2 / 5,
        )
        self.assertAlmostEqual(
            resolution["probabilities"]["fast"],
            3 / 5,
        )


if __name__ == "__main__":
    unittest.main()
