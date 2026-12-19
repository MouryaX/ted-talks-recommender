"""Modular recommendation engine for the TED Talks Recommendation System.

Reuses the evaluated artifacts created in Tasks 5–10 without modifying any
source data files. Collaborative filtering uses the clearly labeled simulated
interaction dataset created in Task 7.
"""

from __future__ import annotations

import ast
from difflib import get_close_matches
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity


def _parse_topics(raw_value) -> List[str]:
    """Parse a stringified Python list of topics into a clean ordered list."""
    if pd.isna(raw_value):
        return []
    try:
        parsed = ast.literal_eval(str(raw_value))
        if isinstance(parsed, (list, tuple, set)):
            seen = set()
            cleaned = []
            for item in parsed:
                label = str(item).strip()
                key = label.lower()
                if label and key not in seen:
                    seen.add(key)
                    cleaned.append(label)
            return cleaned
    except (ValueError, SyntaxError):
        pass
    return []


def _minmax_normalize(values: np.ndarray) -> np.ndarray:
    """Scale finite entries of a 1D array to [0, 1]; return 0.0 when constant."""
    arr = np.asarray(values, dtype=float)
    out = np.zeros_like(arr, dtype=float)
    finite = np.isfinite(arr)
    if not finite.any():
        return out
    vmin = arr[finite].min()
    vmax = arr[finite].max()
    if vmax > vmin:
        out[finite] = (arr[finite] - vmin) / (vmax - vmin)
    return out


class TEDRecommender:
    """Encapsulates Content-Based, Collaborative, and Hybrid TED Talk recommendation."""

    def __init__(self, project_root: Optional[Path] = None):
        self.root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
        models_dir = self.root / "models"
        data_dir = self.root / "data"

        # Load final evaluated configuration from Task 10
        config_path = models_dir / "final_model_config.json"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                self.config = json.load(f)
        else:
            self.config = {
                "selected_alpha": 0.5,
                "top_k": 5,
                "n_neighbors": 15,
                "uses_simulated_interactions": True,
            }

        self.default_alpha = float(self.config.get("selected_alpha", 0.5))
        self.default_n_neighbors = int(self.config.get("n_neighbors", 15))

        # Load reusable TF-IDF content artifacts (Task 5 / Combo 4 selected in Task 6)
        self.tfidf_matrix = sparse.load_npz(models_dir / "tfidf_matrix.npz")
        self.tfidf_vectorizer = joblib.load(models_dir / "tfidf_vectorizer.joblib")
        meta = pd.read_csv(models_dir / "talk_metadata.csv")
        meta["talk_id"] = meta["talk_id"].astype(int)

        # Prefer slim runtime UI catalog (2.5 MB, no transcripts) for fast cloud deployment
        slim_path = data_dir / "processed" / "ted_talks_ui_catalog.csv"
        cleaned_path = data_dir / "processed" / "ted_talks_cleaned.csv"
        catalog_src = slim_path if slim_path.exists() else cleaned_path
        cleaned = pd.read_csv(
            catalog_src,
            usecols=lambda c: c in {
                "talk_id", "1talk_id", "description", "topics", "views", "duration"
            },
        )
        if "1talk_id" in cleaned.columns and "talk_id" not in cleaned.columns:
            cleaned = cleaned.rename(columns={"1talk_id": "talk_id"})
        cleaned["talk_id"] = cleaned["talk_id"].astype(int)
        cleaned["topics_list"] = cleaned["topics"].apply(_parse_topics)

        # Merge preserving exact row order aligned with tfidf_matrix
        self.catalog = meta.merge(
            cleaned[["talk_id", "description", "topics_list", "views", "duration"]],
            on="talk_id",
            how="left",
        )
        self.catalog["description"] = self.catalog["description"].fillna("").astype(str)
        self.catalog["speaker_1"] = self.catalog["speaker_1"].fillna("Unknown").astype(str)
        self.catalog["url"] = self.catalog["url"].fillna("").astype(str)
        self.catalog["views"] = self.catalog["views"].fillna(0).astype(float)
        self.catalog["duration"] = self.catalog["duration"].fillna(0).astype(int)
        self.catalog["topics_list"] = self.catalog["topics_list"].apply(
            lambda x: x if isinstance(x, list) else []
        )
        self.catalog["topics_lower_set"] = self.catalog["topics_list"].apply(
            lambda lst: {t.lower() for t in lst}
        )

        # Build fast lookup maps
        self.talk_id_to_row: Dict[int, int] = {
            int(tid): i for i, tid in enumerate(self.catalog["talk_id"].tolist())
        }
        self.title_to_indices: Dict[str, List[int]] = {}
        for idx, tclean in enumerate(self.catalog["title_clean"].fillna("").astype(str)):
            key = tclean.strip().lower()
            self.title_to_indices.setdefault(key, []).append(idx)

        # Precompute top topics for UI dropdown
        topic_counts: Dict[str, int] = {}
        for lst in self.catalog["topics_list"]:
            for t in lst:
                topic_counts[t] = topic_counts.get(t, 0) + 1
        self.all_topics: List[str] = [
            t for t, _ in sorted(topic_counts.items(), key=lambda x: (-x[1], x[0].lower()))
        ]

        # Load Task 8 collaborative filtering bundle & Task 7 simulated interactions
        self.cf_bundle = joblib.load(models_dir / "cf_model_bundle.joblib")
        self.user_item_matrix: pd.DataFrame = self.cf_bundle["user_item_matrix"]
        self.user_similarity_df: pd.DataFrame = self.cf_bundle["user_similarity_df"]
        self.is_simulated_data: bool = bool(self.cf_bundle.get("is_simulated", True))

        inter_path = data_dir / "interaction" / "user_interactions.csv"
        self.interactions = pd.read_csv(inter_path)
        self.interactions["talk_id"] = self.interactions["talk_id"].astype(int)
        self.user_ids: List[str] = sorted(self.user_item_matrix.index.astype(str).tolist())

    @staticmethod
    def format_duration(seconds: int) -> str:
        """Format duration in seconds as MM:SS."""
        if not seconds or seconds <= 0:
            return "—"
        mins, secs = divmod(int(seconds), 60)
        return f"{mins}:{secs:02d}"

    def _build_record(
        self,
        row_idx: int,
        score: float,
        score_label: str,
        explanation: str,
        rank: int,
        content_score: Optional[float] = None,
        cf_score: Optional[float] = None,
    ) -> dict:
        row = self.catalog.iloc[row_idx]
        return {
            "rank": rank,
            "talk_id": int(row["talk_id"]),
            "title": row["title"],
            "speaker": row["speaker_1"],
            "description": row["description"],
            "topics": row["topics_list"],
            "views": int(row["views"]),
            "duration": self.format_duration(int(row["duration"])),
            "url": row["url"],
            "score": round(float(score), 4),
            "score_label": score_label,
            "content_score": round(float(content_score), 4) if content_score is not None else None,
            "cf_score": round(float(cf_score), 4) if cf_score is not None else None,
            "explanation": explanation,
        }

    def get_talk_titles(self) -> List[str]:
        """Return sorted unique display titles for search dropdowns."""
        return sorted(self.catalog["title"].tolist())

    def get_similar_users(self, user_id: str, top_k: int = 5) -> pd.Series:
        """Return top-k positively similar users excluding user_id."""
        uid = user_id.strip().upper() if isinstance(user_id, str) else ""
        if uid not in self.user_similarity_df.index:
            return pd.Series(dtype=float)
        sims = self.user_similarity_df.loc[uid].drop(index=uid, errors="ignore")
        return sims[sims > 0].sort_values(ascending=False).head(top_k)

    def get_user_history(self, user_id: str) -> pd.DataFrame:
        """Return a user's simulated interaction history enriched with talk titles."""
        uid = user_id.strip().upper() if isinstance(user_id, str) else ""
        sub = self.interactions[self.interactions["user_id"] == uid].copy()
        if sub.empty:
            return pd.DataFrame(columns=["talk_id", "title", "speaker_1", "rating", "liked"])
        return (
            sub.merge(
                self.catalog[["talk_id", "title", "speaker_1"]],
                on="talk_id",
                how="left",
            )
            .sort_values(["rating", "liked"], ascending=[False, False])
            .reset_index(drop=True)
        )

    def recommend_by_talk(
        self,
        title: str,
        top_n: int = 5,
        filter_topics: Optional[List[str]] = None,
    ) -> Tuple[List[dict], Optional[str]]:
        """Content-based recommendation for a selected TED Talk title."""
        if not isinstance(title, str) or not title.strip():
            return [], "Please enter or select a non-empty TED Talk title."

        key = title.strip().lower()
        matches = self.title_to_indices.get(key)
        if not matches:
            suggestions = get_close_matches(key, self.title_to_indices.keys(), n=3, cutoff=0.55)
            msg = f"Talk '{title.strip()}' was not found."
            if suggestions:
                pretty = [self.catalog.iloc[self.title_to_indices[s][0]]["title"] for s in suggestions]
                msg += f" Did you mean: {', '.join(pretty)}?"
            return [], msg

        selected_idx = matches[0]
        notice = None
        if len(matches) > 1:
            notice = f"Found {len(matches)} talks with that title; showing matches for the first entry."

        scores = cosine_similarity(self.tfidf_matrix[selected_idx], self.tfidf_matrix).ravel()
        scores[selected_idx] = -1.0

        # Optional topic filter
        if filter_topics:
            wanted = {t.lower() for t in filter_topics}
            mask = self.catalog["topics_lower_set"].apply(lambda s: len(s & wanted) > 0).to_numpy()
            scores = np.where(mask, scores, -1.0)

        valid_idx = np.where(scores >= 0)[0]
        if len(valid_idx) == 0:
            return [], "No matching talks found for the selected topic filter. Try removing a topic filter."

        k = min(int(top_n), len(valid_idx))
        ranked = valid_idx[np.argsort(scores[valid_idx])[::-1][:k]]

        query_title = self.catalog.iloc[selected_idx]["title"]
        query_topics = self.catalog.iloc[selected_idx]["topics_lower_set"]
        results = []
        for rank, r_idx in enumerate(ranked, start=1):
            shared = sorted(query_topics & self.catalog.iloc[r_idx]["topics_lower_set"])
            if shared:
                expl = f"Similar content to '{query_title}' · shared topics: {', '.join(shared[:3])}."
            else:
                expl = f"High TF-IDF text similarity to '{query_title}'."
            results.append(
                self._build_record(
                    row_idx=int(r_idx),
                    score=float(scores[r_idx]),
                    score_label="Cosine Similarity",
                    explanation=expl,
                    rank=rank,
                    content_score=float(scores[r_idx]),
                )
            )
        return results, notice

    def recommend_by_topics(self, selected_topics: List[str], top_n: int = 5) -> Tuple[List[dict], Optional[str]]:
        """Recommend talks matching user-selected interest topics via TF-IDF."""
        clean_topics = [t.strip() for t in selected_topics if str(t).strip()]
        if not clean_topics:
            return [], "Select at least one interest topic to get personalized suggestions."

        query_vec = self.tfidf_vectorizer.transform([" ".join(clean_topics)])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).ravel()
        wanted = {t.lower() for t in clean_topics}

        # Light boost when the topic label explicitly appears in the talk's topic tags
        tag_overlap = self.catalog["topics_lower_set"].apply(lambda s: len(s & wanted) / len(wanted)).to_numpy()
        combined = 0.65 * _minmax_normalize(scores) + 0.35 * tag_overlap

        k = min(int(top_n), len(combined))
        ranked = np.argsort(combined)[::-1][:k]

        results = []
        for rank, r_idx in enumerate(ranked, start=1):
            shared = sorted(wanted & self.catalog.iloc[r_idx]["topics_lower_set"])
            if shared:
                expl = f"Matches your selected interests: {', '.join(shared[:4])}."
            else:
                expl = f"Closely aligned with your topic keywords ({', '.join(clean_topics[:3])})."
            results.append(
                self._build_record(
                    row_idx=int(r_idx),
                    score=float(combined[r_idx]),
                    score_label="Interest Match",
                    explanation=expl,
                    rank=rank,
                    content_score=float(combined[r_idx]),
                )
            )
        return results, None

    def recommend_collaborative(
        self,
        user_id: str,
        top_n: int = 5,
        n_neighbors: Optional[int] = None,
        min_neighbors: int = 1,
        min_history: int = 3,
    ) -> Tuple[List[dict], Optional[str]]:
        """User-based CF recommendations over observed ratings (simulated data)."""
        n_neighbors = n_neighbors or self.default_n_neighbors
        uid = user_id.strip().upper() if isinstance(user_id, str) else ""
        if uid not in self.user_item_matrix.index:
            return [], f"User '{user_id}' was not found in the simulated interaction history ({self.user_ids[0]}–{self.user_ids[-1]})."

        u_ratings = self.user_item_matrix.loc[uid]
        n_rated = int(u_ratings.notna().sum())
        if n_rated < min_history:
            return [], f"Insufficient history for '{uid}' ({n_rated} rating(s); need at least {min_history})."

        sims = self.get_similar_users(uid, top_k=n_neighbors)
        if sims.empty:
            return [], f"No positively similar neighbor users found for '{uid}'."

        seen_ids = set(u_ratings[u_ratings.notna()].index.astype(int).tolist())
        cand_ids = [int(tid) for tid in self.user_item_matrix.columns if int(tid) not in seen_ids]
        n_mat = self.user_item_matrix.loc[sims.index, cand_ids]
        weights = sims.values[:, None]
        obs = n_mat.notna().values
        vals = np.where(obs, n_mat.values, 0.0)

        w_sum = (vals * weights).sum(axis=0)
        w_den = (np.abs(weights) * obs).sum(axis=0)
        counts = obs.sum(axis=0)

        preds = []
        for idx, tid in enumerate(cand_ids):
            if counts[idx] >= min_neighbors and w_den[idx] > 0:
                preds.append((tid, float(w_sum[idx] / w_den[idx]), int(counts[idx])))

        if not preds:
            return [], f"No unseen talks had >= {min_neighbors} neighbor rating(s) for '{uid}'."

        preds.sort(key=lambda x: (-x[1], -x[2], x[0]))
        top_preds = preds[: int(top_n)]

        results = []
        for rank, (tid, pred, n_sup) in enumerate(top_preds, start=1):
            r_idx = self.talk_id_to_row.get(tid)
            if r_idx is None:
                continue
            expl = f"Predicted {pred:.2f}/5 from {n_sup} similar simulated user(s) with overlapping taste."
            results.append(
                self._build_record(
                    row_idx=r_idx,
                    score=pred,
                    score_label="Predicted Rating (1–5)",
                    explanation=expl,
                    rank=rank,
                    cf_score=pred,
                )
            )
        return results, None

    def recommend_popularity(
        self,
        top_n: int = 5,
        exclude_ids: Optional[set] = None,
        reason: str = "Popular TED Talk recommended as a cold-start fallback.",
    ) -> List[dict]:
        """Fallback ranking by view count for cold-start users."""
        exclude_ids = exclude_ids or set()
        df_pop = self.catalog[~self.catalog["talk_id"].isin(exclude_ids)].sort_values("views", ascending=False).head(int(top_n))
        norm_views = _minmax_normalize(df_pop["views"].to_numpy())
        results = []
        for rank, (idx, row) in enumerate(df_pop.iterrows(), start=1):
            views_m = row["views"] / 1_000_000
            results.append(
                self._build_record(
                    row_idx=int(idx),
                    score=float(norm_views[rank - 1]),
                    score_label="Popularity Score",
                    explanation=f"{reason} ({views_m:.1f}M views)",
                    rank=rank,
                )
            )
        return results

    def recommend_hybrid(
        self,
        user_id: Optional[str] = None,
        top_n: int = 5,
        alpha: Optional[float] = None,
        extra_ratings: Optional[Dict[int, dict]] = None,
        preferred_topics: Optional[List[str]] = None,
        seed_title: Optional[str] = None,
        n_neighbors: Optional[int] = None,
    ) -> Tuple[List[dict], str]:
        """Hybrid recommendation blending Content-Based and Collaborative scores.

        Supports both existing simulated users and interactive session ratings
        (`extra_ratings`: {talk_id: {"rating": 1-5, "liked": 0/1}}).
        """
        alpha = self.default_alpha if alpha is None else float(alpha)
        n_neighbors = n_neighbors or self.default_n_neighbors

        uid = user_id.strip().upper() if isinstance(user_id, str) and user_id.strip() else ""
        base_hist = self.interactions[self.interactions["user_id"] == uid].copy() if uid else pd.DataFrame()

        # Combine base simulated history with any interactive in-session user ratings
        user_rows = []
        if not base_hist.empty:
            for _, r in base_hist.iterrows():
                user_rows.append({"talk_id": int(r["talk_id"]), "rating": float(r["rating"]), "liked": int(r["liked"])})
        if extra_ratings:
            for tid, info in extra_ratings.items():
                user_rows.append({
                    "talk_id": int(tid),
                    "rating": float(info.get("rating", 4)),
                    "liked": int(info.get("liked", 1)),
                })

        # Cold-start fallback if user has zero history and zero session ratings
        if not user_rows:
            if seed_title and seed_title.strip():
                recs, err = self.recommend_by_talk(seed_title, top_n=top_n, filter_topics=preferred_topics)
                if recs:
                    return recs, f"Cold-start content fallback using seed talk '{seed_title.strip()}'."
            if preferred_topics:
                recs, _ = self.recommend_by_topics(preferred_topics, top_n=top_n)
                if recs:
                    return recs, "Cold-start interest fallback using your selected topics."
            return (
                self.recommend_popularity(top_n=top_n),
                "Cold-start popularity fallback (no interaction history or topics provided).",
            )

        hist_df = pd.DataFrame(user_rows).drop_duplicates(subset=["talk_id"], keep="last")
        seen_ids = set(hist_df["talk_id"].astype(int).tolist())

        # 1. Build content-based user profile from liked or highly rated talks
        pref = hist_df[(hist_df["liked"] == 1) | (hist_df["rating"] >= 4)]
        if pref.empty:
            pref = hist_df
        p_idx = [self.talk_id_to_row[int(t)] for t in pref["talk_id"] if int(t) in self.talk_id_to_row]
        p_weights = np.array([max(float(r), 1.0) for r in pref["rating"]], dtype=float)
        p_weights = p_weights / p_weights.sum()
        profile_vec = sparse.csr_matrix(p_weights) @ self.tfidf_matrix[p_idx]
        cb_raw = cosine_similarity(profile_vec, self.tfidf_matrix).ravel()

        # Optional topic boost for users who also select favorite interests
        if preferred_topics:
            wanted = {t.lower() for t in preferred_topics}
            t_overlap = self.catalog["topics_lower_set"].apply(lambda s: len(s & wanted) / len(wanted)).to_numpy()
            cb_raw = 0.85 * cb_raw + 0.15 * t_overlap

        # 2. Compute CF scores when user exists in the simulated matrix
        cf_map: Dict[int, float] = {}
        cf_sup_map: Dict[int, int] = {}
        if uid in self.user_item_matrix.index:
            sims = self.get_similar_users(uid, top_k=n_neighbors)
            if not sims.empty:
                cand_cols = list(self.user_item_matrix.columns)
                n_mat = self.user_item_matrix.loc[sims.index, cand_cols]
                w = sims.values[:, None]
                obs = n_mat.notna().values
                vals = np.where(obs, n_mat.values, 0.0)
                w_sum = (vals * w).sum(axis=0)
                w_den = (np.abs(w) * obs).sum(axis=0)
                counts = obs.sum(axis=0)
                for j, tid in enumerate(cand_cols):
                    if counts[j] >= 1 and w_den[j] > 0:
                        cf_map[int(tid)] = float(w_sum[j] / w_den[j])
                        cf_sup_map[int(tid)] = int(counts[j])

        # Filter out already-seen talks
        unseen_mask = ~self.catalog["talk_id"].isin(seen_ids).to_numpy()
        cand_indices = np.where(unseen_mask)[0]
        cand_cb_raw = cb_raw[cand_indices]
        cand_cf_raw = np.array(
            [cf_map.get(int(self.catalog.iloc[i]["talk_id"]), np.nan) for i in cand_indices],
            dtype=float,
        )

        cb_norm = _minmax_normalize(cand_cb_raw)
        has_cf = np.isfinite(cand_cf_raw).any()
        if has_cf:
            cf_norm = np.where(np.isfinite(cand_cf_raw), _minmax_normalize(cand_cf_raw), 0.0)
            eff_alpha = alpha
            mode_note = f"Hybrid blend active (alpha={alpha:.2f} content / {1-alpha:.2f} collaborative)."
        else:
            cf_norm = np.zeros_like(cb_norm)
            eff_alpha = 1.0
            mode_note = "Content-based profile used (no collaborative neighbors available for this user)."

        hybrid_scores = eff_alpha * cb_norm + (1.0 - eff_alpha) * cf_norm
        k = min(int(top_n), len(cand_indices))
        top_local = np.argpartition(hybrid_scores, -k)[-k:]
        top_local = top_local[np.argsort(hybrid_scores[top_local])[::-1]]

        results = []
        for rank, local_i in enumerate(top_local, start=1):
            r_idx = int(cand_indices[local_i])
            tid = int(self.catalog.iloc[r_idx]["talk_id"])
            c_sc = float(cb_norm[local_i])
            cf_sc = float(cf_norm[local_i])
            h_sc = float(hybrid_scores[local_i])
            if has_cf and tid in cf_sup_map:
                expl = (
                    f"Strong blend: content {c_sc:.2f} + collaborative {cf_sc:.2f} "
                    f"({cf_sup_map[tid]} similar user rating(s))."
                )
            else:
                expl = f"Ranked primarily by content similarity ({c_sc:.2f}) to your liked/high-rated talks."
            results.append(
                self._build_record(
                    row_idx=r_idx,
                    score=h_sc,
                    score_label="Hybrid Score",
                    explanation=expl,
                    rank=rank,
                    content_score=c_sc,
                    cf_score=cf_sc,
                )
            )
        return results, mode_note
