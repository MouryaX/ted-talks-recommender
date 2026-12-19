"""Automated end-to-end tests for the TED Talks Recommendation System.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommender import TEDRecommender, _minmax_normalize, _parse_topics


class TestTEDRecommenderEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TEDRecommender(PROJECT_ROOT)

    # ------------------------------------------------------------------
    # 1. Artifacts & Data Integrity
    # ------------------------------------------------------------------
    def test_artifacts_loaded_and_aligned(self):
        self.assertEqual(len(self.engine.catalog), 4005)
        self.assertEqual(self.engine.tfidf_matrix.shape[0], len(self.engine.catalog))
        self.assertEqual(
            self.engine.tfidf_matrix.shape[1],
            len(self.engine.tfidf_vectorizer.get_feature_names_out()),
        )
        self.assertEqual(self.engine.user_item_matrix.shape, (60, 351))
        self.assertEqual(self.engine.user_similarity_df.shape, (60, 60))
        self.assertTrue(self.engine.is_simulated_data)

    def test_final_model_config_exists_and_valid(self):
        cfg_path = PROJECT_ROOT / "models" / "final_model_config.json"
        self.assertTrue(cfg_path.exists())
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.assertTrue(0.0 <= float(cfg["selected_alpha"]) <= 1.0)
        self.assertTrue(cfg["uses_simulated_interactions"])

    def test_interaction_dataset_integrity_and_simulation_labels(self):
        inter = self.engine.interactions
        self.assertEqual(len(inter), 1204)
        self.assertTrue(inter["is_simulated"].all())
        self.assertTrue(inter["rating"].between(1, 5).all())
        self.assertEqual(inter.duplicated(subset=["user_id", "talk_id"]).sum(), 0)
        valid_ids = set(self.engine.catalog["talk_id"].astype(int).tolist())
        self.assertTrue(inter["talk_id"].isin(valid_ids).all())

    # ------------------------------------------------------------------
    # 2. Content-Based Mode
    # ------------------------------------------------------------------
    def test_content_based_valid_title_ranking_and_self_exclusion(self):
        query = "Averting the climate crisis"
        recs, err = self.engine.recommend_by_talk(query, top_n=5)
        self.assertIsNone(err)
        self.assertEqual(len(recs), 5)
        titles_lower = [r["title"].lower() for r in recs]
        self.assertNotIn(query.lower(), titles_lower)
        self.assertEqual(len({r["talk_id"] for r in recs}), 5)
        scores = [r["score"] for r in recs]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for r in recs:
            self.assertTrue(r["url"].startswith("https://"))
            self.assertTrue(bool(r["speaker"]))
            self.assertTrue(bool(r["explanation"]))

    def test_content_based_case_and_whitespace_insensitive(self):
        r_std, _ = self.engine.recommend_by_talk("Do schools kill creativity?", top_n=5)
        r_mix, _ = self.engine.recommend_by_talk("   dO sChOoLs KiLl CrEaTiViTy?   ", top_n=5)
        self.assertEqual([r["talk_id"] for r in r_std], [r["talk_id"] for r in r_mix])
        self.assertEqual([r["score"] for r in r_std], [r["score"] for r in r_mix])

    def test_content_based_invalid_and_empty_titles(self):
        recs, err = self.engine.recommend_by_talk("This TED Talk Does Not Exist 99999")
        self.assertEqual(recs, [])
        self.assertIsNotNone(err)
        self.assertIn("not found", err.lower())

        recs_empty, err_empty = self.engine.recommend_by_talk("   ")
        self.assertEqual(recs_empty, [])
        self.assertIsNotNone(err_empty)

    def test_content_based_typo_suggestions(self):
        recs, err = self.engine.recommend_by_talk("Do schools kill creativty")
        self.assertEqual(recs, [])
        self.assertIsNotNone(err)
        self.assertIn("did you mean", err.lower())

    def test_content_based_topic_filter(self):
        recs, err = self.engine.recommend_by_talk(
            "Averting the climate crisis",
            top_n=5,
            filter_topics=["climate change"],
        )
        self.assertIsNone(err)
        self.assertGreater(len(recs), 0)
        for r in recs:
            self.assertIn("climate change", [t.lower() for t in r["topics"]])

    # ------------------------------------------------------------------
    # 3. Topic-Based Mode
    # ------------------------------------------------------------------
    def test_topic_based_recommendations(self):
        recs, err = self.engine.recommend_by_topics(["climate change", "technology"], top_n=5)
        self.assertIsNone(err)
        self.assertEqual(len(recs), 5)
        self.assertEqual(len({r["talk_id"] for r in recs}), 5)
        scores = [r["score"] for r in recs]
        self.assertEqual(scores, sorted(scores, reverse=True))

        empty_recs, empty_err = self.engine.recommend_by_topics([])
        self.assertEqual(empty_recs, [])
        self.assertIsNotNone(empty_err)

    # ------------------------------------------------------------------
    # 4. Collaborative Filtering Mode
    # ------------------------------------------------------------------
    def test_collaborative_valid_user_excludes_seen_and_ranks(self):
        uid = "U001"
        seen = set(
            self.engine.interactions.loc[
                self.engine.interactions["user_id"] == uid, "talk_id"
            ].astype(int)
        )
        sims = self.engine.get_similar_users(uid, top_k=10)
        self.assertNotIn(uid, sims.index)

        recs, err = self.engine.recommend_collaborative(uid, top_n=5)
        self.assertIsNone(err)
        self.assertEqual(len(recs), 5)
        rec_ids = [r["talk_id"] for r in recs]
        self.assertEqual(len(set(rec_ids)), 5)
        self.assertTrue(set(rec_ids).isdisjoint(seen))
        scores = [r["score"] for r in recs]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_collaborative_invalid_user(self):
        recs, err = self.engine.recommend_collaborative("U999", top_n=5)
        self.assertEqual(recs, [])
        self.assertIsNotNone(err)
        self.assertIn("not found", err.lower())

    # ------------------------------------------------------------------
    # 5. Hybrid Mode & Cold-Start Fallbacks
    # ------------------------------------------------------------------
    def test_hybrid_valid_user_and_alpha_modes(self):
        uid = "U031"
        seen = set(
            self.engine.interactions.loc[
                self.engine.interactions["user_id"] == uid, "talk_id"
            ].astype(int)
        )
        for alpha in (0.0, 0.5, 0.8, 1.0):
            recs, note = self.engine.recommend_hybrid(uid, top_n=5, alpha=alpha)
            self.assertEqual(len(recs), 5)
            self.assertTrue(bool(note))
            rec_ids = [r["talk_id"] for r in recs]
            self.assertEqual(len(set(rec_ids)), 5)
            self.assertTrue(set(rec_ids).isdisjoint(seen))
            scores = [r["score"] for r in recs]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_hybrid_cold_start_fallbacks(self):
        # Popularity fallback
        r_pop, n_pop = self.engine.recommend_hybrid("U_BRAND_NEW", top_n=5)
        self.assertEqual(len(r_pop), 5)
        self.assertIn("popularity", n_pop.lower())

        # Content-seed fallback
        r_seed, n_seed = self.engine.recommend_hybrid(
            "U_BRAND_NEW",
            top_n=5,
            seed_title="Averting the climate crisis",
        )
        self.assertEqual(len(r_seed), 5)
        self.assertIn("seed", n_seed.lower())

        # Topic fallback
        r_top, n_top = self.engine.recommend_hybrid(
            "U_BRAND_NEW",
            top_n=5,
            preferred_topics=["science", "space"],
        )
        self.assertEqual(len(r_top), 5)
        self.assertIn("topic", n_top.lower())

    def test_hybrid_session_ratings_exclude_rated_talk(self):
        extra = {1: {"rating": 5, "liked": 1}}
        recs, _ = self.engine.recommend_hybrid(None, top_n=5, extra_ratings=extra)
        self.assertEqual(len(recs), 5)
        self.assertNotIn(1, [r["talk_id"] for r in recs])

    # ------------------------------------------------------------------
    # 6. Helper Utilities & Edge Cases
    # ------------------------------------------------------------------
    def test_helper_edge_cases(self):
        self.assertEqual(_parse_topics(np.nan), [])
        self.assertEqual(_parse_topics("not a list"), [])
        self.assertEqual(_parse_topics("['Science', 'science', 'AI']"), ["Science", "AI"])
        self.assertEqual(self.engine.format_duration(0), "—")
        self.assertEqual(self.engine.format_duration(125), "2:05")
        np.testing.assert_allclose(_minmax_normalize(np.array([5.0, 5.0, 5.0])), [0.0, 0.0, 0.0])
        np.testing.assert_allclose(_minmax_normalize(np.array([1.0, 3.0, 5.0])), [0.0, 0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
