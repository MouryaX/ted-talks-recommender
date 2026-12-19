# Personalized TED Talks Recommendation System Using Machine Learning

**Infosys Springboard Project** — An end-to-end, interactive recommendation system that combines **Content-Based Filtering (TF-IDF)**, **User-Based Collaborative Filtering**, and a **Hybrid Recommendation Engine**, deployed as a responsive **Streamlit** web application.

**Live Application:** https://ted-talks-recommender-4kxmdfqejdt88ytzfk7n2h.streamlit.app/

> **Transparency Notice:** Genuine user-level TED Talk interaction logs are unavailable publicly. Collaborative filtering and interaction-based evaluation metrics use a reproducible **simulated educational dataset** (`1,204` records across `60` synthetic users, `is_simulated=True`). These results demonstrate the ML pipeline and **do not establish real-world user satisfaction**.

---

## Key Features

- **Home Dashboard:** Project overview, catalog KPIs, mode summaries, and trending TED Talks showcase.
- **Content-Based Filtering:** Search by talk title (case-insensitive with typo suggestions), apply topic filters, or explore directly by interest topics using pre-fitted TF-IDF vectors (`4,005 × 40,677`).
- **User-Based Collaborative Filtering:** Predicts unseen talk ratings from positively similar users (`U001–U060`) strictly over **observed ratings** (unrated talks are never treated as 0-star dislikes), with neighbor inspection and cold-start handling.
- **Hybrid Personalized Mode:** Blends min-max normalized content and collaborative scores (`Hybrid = α × Content + (1 − α) × Collaborative`) with a configurable `α` slider defaulting to **`α = 0.5`**.
- **Interactive Profile & Ratings:** Rate TED Talks (`1–5`), select favorite topics, and receive live personalized hybrid recommendations during your session.
- **Explainable Recommendation Cards:** Displays rank, title, speaker, description, duration, views, topic tags, score breakdown, a short explanation of why each talk was recommended, and a direct link to TED.

---

## Technology Stack

- **Language & Runtime:** Python 3.11 (Streamlit Cloud) · Python 3.10 (local development)
- **Data & ML:** Pandas, NumPy, Scikit-learn, SciPy, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Notebooks & Testing:** Jupyter, Python `unittest`, Streamlit `AppTest`

---

## Project Architecture

```mermaid
flowchart TD
    RAW["Raw TED Talks Dataset\n(4,005 talks × 19 cols)"] --> PREP["Notebooks 01–03\nExploration, EDA & Cleaning"]
    PREP --> CLEAN["Cleaned Dataset\n(4,005 talks × 25 cols)"]
    CLEAN --> CB_PIPE["Notebooks 04–06\nTF-IDF, Feature Selection & Weighting"]
    CB_PIPE --> M_CB["models/\ntfidf_matrix.npz (4,005 × 40,677)\ntfidf_vectorizer.joblib · talk_metadata.csv"]
    CLEAN --> SIM["Notebook 07\nSimulated Interactions (SEED=42)"]
    SIM --> INT["data/interaction/user_interactions.csv\n(60 users · 1,204 simulated rows)"]
    INT --> CF_PIPE["Notebook 08\nUser-Based Collaborative Filtering"]
    CF_PIPE --> M_CF["models/cf_model_bundle.joblib"]
    M_CB --> HYB["Notebooks 09–10\nHybrid Blending & Evaluation"]
    M_CF --> HYB
    HYB --> CFG["models/final_model_config.json\n(alpha = 0.5)"]
    M_CB --> ENG["src/recommender.py"]
    M_CF --> ENG
    CFG --> ENG
    ENG --> UI["app.py · .streamlit/config.toml\nStreamlit Community Cloud"]
```

---

## Machine Learning Methodology

1. **Data Exploration & Cleaning (Tasks 1–3):** Inspected `4,005` talks (`0` duplicate rows, `0` empty transcripts), normalized text casing and whitespace, and constructed combined text fields.
2. **Feature Selection & Weighted TF-IDF (Tasks 4–6):**
   - Evaluated four feature combinations across all `4,005` talks using `TfidfVectorizer(stop_words="english", min_df=2, max_features=50000)` and cosine similarity.
   - Selected the full content combination (`Title + Description + Transcript + Topics`) based on `related_talks` proxy metrics.
   - Refined it with **Variant B**: stripped parenthesized transcript stage cues (`(laughter)`, `(applause)`, `(music)`, etc.) and standalone numeric tokens, and applied field weighting (`3×Title + 3×Topics + 2×Description + 1×Transcript`), yielding **`40,677`** vocabulary terms (`1,731,296` non-zero entries).
3. **Simulated Interactions & User-Based CF (Tasks 7–8):** Generated `1,204` reproducible interactions (`60` users across `6` overlapping interest personas, `351` unique talks, `94.28%` subset sparsity / `99.50%` full-catalog sparsity). Predicted ratings average strictly over observed ratings from positively similar neighbors.
4. **Hybrid Blending & Leakage-Free Evaluation (Tasks 9–10):** Normalized content and CF scores to `[0, 1]` using min-max scaling. Split each user's history 60% train / 20% validation / 20% test (`SEED = 42`, zero overlap). Selected **`α = 0.5`** strictly on validation `NDCG@5`, then evaluated once on the held-out test set.

---

## Final Model Evaluation Results

### 1. Feature Selection Comparison (All 4,005 Talks, Top-5 Proxy Metrics)

| Feature Combination | Vocab Size | Hit Rate@5 (`related_talks`) | Precision@5 (`related_talks`) | Topic Jaccard@5 |
|---|---:|---:|---:|---:|
| 1. Title only | 2,046 | 0.2630 | 0.0681 | 0.1033 |
| 2. Title + Topics | 2,178 | 0.5769 | 0.1768 | **0.3199** |
| 3. Title + Description + Topics | 10,502 | 0.6713 | 0.2261 | 0.2416 |
| 4. Title + Description + Transcript + Topics (Baseline) | 41,230 | 0.8606 | 0.3646 | 0.1842 |
| **4. Weighted + Stage Cues Stripped (Variant B)** | **40,677** | **0.8646** | **0.3670** | 0.2040 |

*`related_talks` and `Topic Jaccard@5` are proxy relevance metrics, not exhaustive human judgments.*

### 2. Offline Ranking Evaluation — Variant B (`40,677` Vocab, Simulated Data)

Evaluated with relevance threshold `rating >= 4` on the shared 351-talk candidate pool (`95.82%` train sparsity).

**Validation Split (`59` Eligible Users — `α = 0.5` Selected):**

| Model | `α` | Precision@5 | Recall@5 | NDCG@5 | MAP@5 |
|---|---:|---:|---:|---:|---:|
| Collaborative Filtering | 0.0 | 0.0169 | 0.0268 | 0.0237 | 0.0132 |
| Hybrid | 0.2 | 0.0169 | 0.0260 | 0.0213 | 0.0112 |
| Hybrid | 0.4 | 0.0271 | 0.0444 | 0.0353 | 0.0185 |
| **Hybrid (Selected on Val)** | **0.5** | **0.0305** | **0.0528** | **0.0406** | **0.0215** |
| Hybrid | 0.6 | 0.0237 | 0.0438 | 0.0347 | 0.0193 |
| Hybrid | 0.8 | 0.0237 | 0.0395 | 0.0340 | 0.0190 |
| Content-Based Filtering | 1.0 | 0.0169 | 0.0268 | 0.0279 | 0.0186 |

**Held-Out Test Split (`58` Eligible Users — One-Shot Evaluation):**

| Model | `α` | Precision@5 | Recall@5 | NDCG@5 | MAP@5 |
|---|---:|---:|---:|---:|---:|
| Collaborative Filtering | 0.0 | 0.0172 | 0.0250 | 0.0281 | 0.0172 |
| Hybrid (Val-Selected) | 0.5 | 0.0172 | 0.0259 | 0.0237 | 0.0132 |
| **Content-Based Filtering** | **1.0** | **0.0207** | **0.0336** | **0.0324** | **0.0197** |

> On the held-out test set, **Content-Based Filtering (`α = 1.0`, `NDCG@5 = 0.0324`)** and **Collaborative Filtering (`α = 0.0`, `NDCG@5 = 0.0281`)** outperformed the validation-selected **Hybrid model (`α = 0.5`, `NDCG@5 = 0.0237`)**. `α = 0.5` is intentionally retained without re-tuning on test data.
>
> *Archived Baseline Note:* The earlier unweighted baseline (`41,230` vocab, `α = 0.8`) is preserved separately in `REPORTS/TASK10_BASELINE_EVALUATION_RESULTS.csv` (`Val NDCG@5 = 0.0366`, `Test NDCG@5 = 0.0275`).

---

## Repository Structure

```text
ted-talks-recommender/
├── .streamlit/config.toml                   # Dark charcoal, white & red theme
├── data/
│   ├── interaction/user_interactions.csv    # Simulated interactions (1,204 rows)
│   └── processed/ted_talks_ui_catalog.csv   # Compact runtime catalog (4,005 talks, 2.49 MB)
├── DOCS/DEPLOYMENT.md                       # Deployment & demo guide
├── models/
│   ├── tfidf_matrix.npz                     # Sparse TF-IDF matrix (4,005 × 40,677)
│   ├── tfidf_vectorizer.joblib              # Fitted TfidfVectorizer
│   ├── talk_metadata.csv                    # Row-aligned talk metadata
│   ├── cf_model_bundle.joblib               # CF rating & similarity matrices
│   ├── cf_user_item_matrix.csv
│   ├── cf_user_similarity.csv
│   ├── hybrid_config.json
│   └── final_model_config.json              # Final config (alpha = 0.5, Variant B)
├── notebooks/                               # Executed Tasks 1–10 notebooks
├── REPORTS/                                 # Feature selection, weighting & eval CSVs
├── src/recommender.py                       # Modular recommendation engine
├── tests/
│   ├── test_recommender.py                  # Automated unit test suite
│   └── ui_smoke_test.py                     # Streamlit AppTest UI smoke test
├── app.py                                   # Streamlit web application
└── requirements.txt                         # Cross-platform dependencies
```

---

## Installation & Execution

```bash
# 1. Clone the repository
git clone https://github.com/MouryaX/ted-talks-recommender.git
cd ted-talks-recommender

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit web application
streamlit run app.py
```

---

## Testing Results

```bash
python -m unittest discover -s tests -v
python tests/ui_smoke_test.py
```

- **Unit Tests (`tests/test_recommender.py`):** **15 / 15 passed** — verifies artifact alignment, all three recommendation modes, topic filtering, invalid/empty/typo title handling, duplicate/seen exclusion, ranking order, cold-start fallbacks, and simulation label integrity.
- **UI Smoke Tests (`tests/ui_smoke_test.py`):** **5 / 5 Streamlit pages passed** (`Home`, `Content-Based`, `Collaborative Filtering`, `Hybrid Personalized`, `My Profile & Ratings`) with zero errors and zero deprecation warnings.
- **Deployment Status:** Verified from an isolated runtime bundle (`19.18 MB`, no dependency on full raw/cleaned CSVs) and **successfully deployed using Python 3.11 on Streamlit Community Cloud**.

---

## Dataset Source, License & Simulated Data Disclosure

- **TED Talks Dataset:** Publicly available TED Talks metadata and transcripts dataset (`4,005` talks). Full raw and full-transcript processed CSVs are excluded from Git via `.gitignore` to respect repository limits and dataset redistribution terms. The repository includes only a compact derived UI metadata catalog (`ted_talks_ui_catalog.csv`, `2.49 MB`, no transcripts) for standalone app execution; verify the source dataset's license before commercial or third-party redistribution.
- **Simulated Interaction Data:** `data/interaction/user_interactions.csv` is **100% synthetic** (`is_simulated=True`, `data_source="simulated_educational"`), generated deterministically (`SEED = 42`) in `notebooks/07_user_interaction_data.ipynb`. It does **not** represent real TED users.

---

## Limitations & Future Enhancements

### Limitations
- Offline collaborative and hybrid metrics rely on simulated persona interactions (`60` users, `95.82%` train sparsity) and small held-out sets (`2–6` rated talks per user), causing natural metric variance between validation and test splits.
- Only `351 / 4,005` talks have simulated interactions; the remaining talks rely on content-based recommendations.
- Lexical TF-IDF captures exact word overlap rather than deep semantic meaning.

### Future Enhancements
- Replace simulated ratings with real user feedback logs (clicks, watch completion, explicit ratings) and evaluate matrix factorization models (SVD / ALS).
- Benchmark dense semantic embeddings (`sentence-transformers`) alongside TF-IDF for synonym and concept-level matching.
- Add persistent user accounts and database storage to retain ratings across sessions.
