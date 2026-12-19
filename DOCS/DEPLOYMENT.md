# Deployment & Technical Guide

## Architecture Overview

```mermaid
flowchart LR
    A["Raw TED Talks CSV\n(4,005 talks, 19 cols)"] --> B["Tasks 1–3: EDA &\nCleaning Notebook"]
    B --> C["ted_talks_cleaned.csv\n(4,005 talks, 25 cols)"]
    C --> D["Tasks 4–6: TF-IDF +\nFeature Selection"]
    D --> E["models/tfidf_matrix.npz\ntfidf_vectorizer.joblib\ntalk_metadata.csv"]
    C --> F["Task 7: Simulated\nUser Interactions"]
    F --> G["user_interactions.csv\n(1,204 simulated rows)"]
    G --> H["Task 8: User-Based\nCollaborative Filtering"]
    H --> I["models/cf_model_bundle.joblib"]
    E --> J["Tasks 9–10: Hybrid Blending\n& Alpha Optimization"]
    I --> J
    J --> K["models/final_model_config.json\n(selected alpha = 0.5, Variant B)"]
    E --> L["src/recommender.py"]
    I --> L
    K --> L
    L --> M["app.py (Streamlit UI)\n.streamlit/config.toml"]
```

## Deploying to Streamlit Community Cloud (Do Not Publish Until Approved)

1. Push the repository to GitHub (confirm `.venv/`, `.env`, `.streamlit/secrets.toml`, and restricted raw CSVs are excluded by `.gitignore`).
2. **Dataset & Artifact Strategy for Hosting:**
   - The app (`src/recommender.py`) expects `models/tfidf_matrix.npz` (~14.5 MB), `models/tfidf_vectorizer.joblib` (~1.5 MB), `models/talk_metadata.csv` (~0.7 MB), `models/cf_model_bundle.joblib` (~0.2 MB), `data/interaction/user_interactions.csv` (~52 KB), and `data/processed/ted_talks_cleaned.csv` (~130 MB — note GitHub's 100 MB per-file limit!).
   - **Recommended before cloud deploy:** Create a slim UI catalog file (`data/processed/ted_talks_ui_catalog.csv` containing only `talk_id, description, topics, views, duration`, ~3 MB instead of 130 MB) or host the cleaned CSV on approved cloud storage and fetch it at startup with `@st.cache_data`.
3. Open [share.streamlit.io](https://share.streamlit.io/), connect your GitHub repository, set:
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python version:** `3.10`
4. Streamlit Cloud will automatically install `requirements.txt` (clean UTF-8, cross-platform Linux + Windows packages) and apply `.streamlit/config.toml`.

## Final Demonstration Script (5-Minute Walkthrough)

1. **Home Page:** Highlight the dark charcoal/white/red UI, KPI cards (`4,005` talks, `40,677` Variant B TF-IDF terms, `60` simulated users, `α = 0.5`), and the simulated-data transparency banner.
2. **Content-Based Mode:** Search `"Averting the climate crisis"` → show top-5 climate recommendations with similarity scores, topic tags, explanations, and TED links; test a typo (`"Do schools kill creativty"`) to show graceful suggestions; test **Explore by Interest Topics**.
3. **Collaborative Filtering Mode:** Select `U001` → inspect top-5 neighbor similarities and observed rating history → generate recommendations; switch to `U999` to demonstrate invalid-user cold-start fallback.
4. **Hybrid Personalized Mode:** Compare `α = 0.0`, `α = 0.5` (validation-selected Variant B), and `α = 1.0` for `U031`; test `"New Cold-Start User"` with and without a seed talk.
5. **My Profile & Ratings:** Add favorite topics, rate 2 talks 5★, and show instant live recommendations tailored to the session profile.
