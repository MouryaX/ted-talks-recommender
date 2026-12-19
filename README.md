# Personalized TED Talks Recommendation System Using Machine Learning

**Infosys Springboard Project** · Interactive **Streamlit** web application combining **Content-Based Filtering (TF-IDF)**, **User-Based Collaborative Filtering**, and a tuned **Hybrid Recommendation Engine**.

> **Transparency Notice:** Because genuine user-level TED Talk interaction logs are unavailable, collaborative filtering (`Tasks 7–8`) and interaction-based evaluation metrics (`Task 10`) use a **reproducible *simulated* educational dataset** (`data/interaction/user_interactions.csv`, `1,204` records, `is_simulated=True`). These results demonstrate the ML pipeline and **do not establish real-world user satisfaction**.

---

## Key Features

- **Home Overview:** Project KPIs, recommendation mode summary, transparency notice, and trending TED Talks showcase.
- **Content-Based Recommendations:** Search by talk title (case-insensitive with typo suggestions), optional topic filtering, and **Explore by Interest Topics** powered by pre-fitted Variant B TF-IDF vectors (`4,005 × 40,677`).
- **User-Based Collaborative Filtering:** Predicts unseen talk ratings from positively similar simulated users (`U001–U060`) over **observed ratings only** (missing entries are never treated as 0-star dislikes), with neighbor inspection and cold-start fallback.
- **Hybrid Personalized Mode:** Blends normalized Content-Based and Collaborative scores (`Hybrid = α × Content + (1 − α) × Collaborative`) with a configurable `α` slider defaulting to the validation-selected weight (`α = 0.5`).
- **My Profile & Ratings:** Rate TED Talks (`1–5`) and pick favorite topics during your session to receive live personalized recommendations immediately.
- **Explainable Cards:** Every card displays rank, title, speaker, description, duration, views, topics, score breakdown, a short *"Why recommended"* explanation, and the original TED Talk URL.

---

## Project Architecture

```mermaid
flowchart TD
    RAW["data/raw/ted_talks.csv\n(4,005 talks × 19 cols)"] --> NB13["Notebooks 01–03\nExploration, EDA & Cleaning"]
    NB13 --> CLEAN["data/processed/ted_talks_cleaned.csv\n(4,005 talks × 25 cols)"]
    CLEAN --> NB46["Notebooks 04–06\nTF-IDF, Content Engine & Feature Selection"]
    NB46 --> M_CB["models/\ntfidf_matrix.npz · tfidf_vectorizer.joblib\ntalk_metadata.csv"]
    CLEAN --> NB7["Notebook 07\nSimulated User Interactions (SEED=42)"]
    NB7 --> INT["data/interaction/user_interactions.csv\n(60 users · 1,204 simulated rows)"]
    INT --> NB8["Notebook 08\nUser-Based Collaborative Filtering"]
    NB8 --> M_CF["models/cf_model_bundle.joblib"]
    M_CB --> NB910["Notebooks 09–10\nHybrid Engine & Offline Evaluation"]
    M_CF --> NB910
    NB910 --> CFG["models/final_model_config.json\n(selected alpha = 0.5, Variant B)"]
    M_CB --> ENG["src/recommender.py\n(Modular Engine)"]
    M_CF --> ENG
    CFG --> ENG
    ENG --> UI["app.py (Streamlit UI)\n.streamlit/config.toml"]
```

---

## Repository Structure

```text
ted-talks-recommender/
├── .streamlit/
│   └── config.toml                          # Dark charcoal, white & red Streamlit theme
├── data/
│   ├── raw/ted_talks.csv                    # Raw dataset (excluded from Git)
│   ├── processed/ted_talks_cleaned.csv      # Full cleaned dataset (excluded from Git, ~124 MB)
│   ├── processed/ted_talks_ui_catalog.csv   # Slim runtime UI catalog (2.49 MB, 9 cols)
│   └── interaction/user_interactions.csv    # Simulated educational interactions (1,204 rows)
├── DOCS/
│   └── DEPLOYMENT.md                        # Hosting guide & 5-min demo script
├── models/
│   ├── tfidf_vectorizer.joblib              # Fitted TfidfVectorizer (41,230 terms)
│   ├── tfidf_matrix.npz                     # Sparse TF-IDF matrix (4,005 × 41,230)
│   ├── talk_metadata.csv                    # Row-aligned talk metadata lookup
│   ├── cf_user_item_matrix.csv              # 60 × 351 user-item rating matrix
│   ├── cf_user_similarity.csv               # 60 × 60 user cosine similarity matrix
│   ├── cf_model_bundle.joblib               # Bundled CF matrices + simulation metadata
│   ├── hybrid_config.json                   # Task 9 hybrid configuration
│   └── final_model_config.json              # Task 10 validation-selected config (alpha=0.8)
├── notebooks/
│   ├── 01_data_exploration.ipynb            # Task 1: Environment & initial exploration
│   ├── 02_eda_data_quality.ipynb            # Task 2: EDA & data quality checks
│   ├── 03_data_cleaning_preprocessing.ipynb # Task 3: Text cleaning & combined_text
│   ├── 04_tfidf_vectorization.ipynb         # Task 4: TF-IDF vectorization
│   ├── 05_content_based_recommendation.ipynb# Task 5: Content-based engine
│   ├── 06_feature_selection_evaluation.ipynb# Task 6: 4-way feature comparison
│   ├── 07_user_interaction_data.ipynb       # Task 7: Simulated interaction generator
│   ├── 08_collaborative_filtering.ipynb     # Task 8: User-based CF model
│   ├── 09_hybrid_recommendation.ipynb       # Task 9: Hybrid recommender
│   └── 10_model_evaluation.ipynb            # Task 10: Train/val/test evaluation & tuning
├── REPORTS/
│   ├── TASK1_REPORT.md
│   ├── TASK6_FEATURE_COMPARISON.csv
│   ├── WEIGHTING_EXPERIMENT_RESULTS.csv       # Variant B vs baseline experiment
│   ├── TASK10_BASELINE_EVALUATION_RESULTS.csv # Archived unweighted baseline (41,230 vocab)
│   ├── TASK10_EVALUATION_RESULTS.csv          # Original Task 10 baseline output (archived)
│   └── TASK10_VARIANT_B_RESULTS.csv           # Current Variant B evaluation (40,677 vocab)
├── src/
│   └── recommender.py                       # Reusable recommendation engine module
├── tests/
│   └── test_recommender.py                  # Automated end-to-end unittest suite
├── app.py                                   # Streamlit web application
├── requirements.txt                         # Cross-platform UTF-8 dependencies
├── .gitignore
└── README.md
```

---

## Installation & Running Locally

```powershell
# 1. Activate the project virtual environment (Python 3.10)
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run automated tests
python -m unittest discover -s tests -v

# 4. Launch the Streamlit application
streamlit run app.py
```

The app runs locally at `http://localhost:8501`.

---

## Model Evaluation Summary (Actual Measured Results)

### 1. Feature Selection Comparison (Task 6 — All 4,005 Talks, Top-5)

| Feature Combination | Vocab Size | Fit Time (s) | Hit Rate@5 (`related_talks`) | Precision@5 (`related_talks`) | Topic Jaccard@5 | Same-Speaker Rate@5 |
|---|---:|---:|---:|---:|---:|---:|
| 1. Title only | 2,046 | 0.11 | 0.2630 | 0.0681 | 0.1033 | 0.0109 |
| 2. Title + Topics | 2,178 | 0.15 | 0.5769 | 0.1768 | **0.3199** | 0.0255 |
| 3. Title + Description + Topics | 10,502 | 0.52 | 0.6713 | 0.2261 | 0.2416 | 0.0650 |
| **4. Title + Desc + Transcript + Topics** | **41,230** | **11.14** | **0.8606** | **0.3646** | 0.1842 | 0.0402 |

> `related_talks` and `Topic Jaccard@5` are clearly labeled **proxy relevance metrics**, not exhaustive human judgments.

### 1b. Stage-Cue Cleaning & Field-Weighting Experiment (Retained)

Stripping parenthesized transcript stage cues (`(laughter)`, `(applause)`, `(music)`, `(cheering)`, etc.) and standalone numeric tokens, then weighting **`3×Title + 3×Topics + 2×Description + 1×Transcript`** beat the baseline across **every** proxy and validation metric (evaluated without touching the test set):

| Variant | Vocab | Fit (s) | Proxy Hit@5 (`related_talks`) | Proxy Prec@5 | Topic Jaccard@5 | Val CB P@5 | Val CB R@5 | Val CB NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Combo 4 raw) | 41,230 | 12.31 | 0.8606 | 0.3646 | 0.1842 | 0.0136 | 0.0226 | 0.0243 |
| A: Strip stage cues + nums | 40,677 | 10.79 | 0.8591 | 0.3646 | 0.1831 | 0.0136 | 0.0226 | 0.0234 |
| **B: Cues stripped + weighted (`3T+3Tag+2D+1Tr`)** | **40,677** | **11.43** | **0.8646** | **0.3670** | **0.2040** | **0.0169** | **0.0268** | **0.0279** |

Variant B was retained and persisted to `models/tfidf_matrix.npz` (`4,005 × 40,677`) and `models/tfidf_vectorizer.joblib`.

### 2. Offline Ranking Evaluation — Current Model (Variant B, `40,677` Vocab, `SEED=42`)

Per-user 60% train / 20% validation / 20% test split (`rating >= 4` relevant, `95.82%` train sparsity, shared 351-talk candidate pool). Simulated educational interactions — does **not** establish real-world user satisfaction.

**Validation Sweep (`59` Eligible Users — `alpha = 0.5` Selected by Validation `NDCG@5`):**

| Model | `alpha` | Precision@5 | Recall@5 | NDCG@5 | MAP@5 |
|---|---:|---:|---:|---:|---:|
| Collaborative Filtering | 0.0 | 0.0169 | 0.0268 | 0.0237 | 0.0132 |
| Hybrid | 0.2 | 0.0169 | 0.0260 | 0.0213 | 0.0112 |
| Hybrid | 0.4 | 0.0271 | 0.0444 | 0.0353 | 0.0185 |
| **Hybrid (Selected on Val)** | **0.5** | **0.0305** | **0.0528** | **0.0406** | **0.0215** |
| Hybrid | 0.6 | 0.0237 | 0.0438 | 0.0347 | 0.0193 |
| Hybrid | 0.8 | 0.0237 | 0.0395 | 0.0340 | 0.0190 |
| Content-Based Filtering | 1.0 | 0.0169 | 0.0268 | 0.0279 | 0.0186 |

**Held-Out Test Set (`58` Eligible Users — One-Shot Evaluation, No Test Tuning):**

| Model | `alpha` | Precision@5 | Recall@5 | NDCG@5 | MAP@5 |
|---|---:|---:|---:|---:|---:|
| Collaborative Filtering | 0.0 | 0.0172 | 0.0250 | 0.0281 | 0.0172 |
| Hybrid (Val-Selected) | 0.5 | 0.0172 | 0.0259 | 0.0237 | 0.0132 |
| **Content-Based Filtering** | **1.0** | **0.0207** | **0.0336** | **0.0324** | **0.0197** |

> **Honest Test-Set Finding:** On the held-out test set, **Content-Based Filtering (`alpha=1.0`, `NDCG@5=0.0324`)** and **Collaborative Filtering (`alpha=0.0`, `NDCG@5=0.0281`)** outperformed the validation-selected **Hybrid model (`alpha=0.5`, `NDCG@5=0.0237`)**. In line with proper ML discipline, `alpha=0.5` is retained in `models/final_model_config.json` without re-tuning against the test set.

### 3. Archived Previous Baseline Model (Unweighted Combo 4, `41,230` Vocab)

Preserved separately in `REPORTS/TASK10_BASELINE_EVALUATION_RESULTS.csv` and `REPORTS/TASK10_EVALUATION_RESULTS.csv` (from the earlier unweighted TF-IDF run before Variant B):
- **Validation peak:** `Hybrid (alpha=0.8)` — `P@5=0.0271`, `R@5=0.0452`, `NDCG@5=0.0366`, `MAP@5=0.0205` (`59` users).
- **Held-out test:** `Hybrid (alpha=0.8)` — `P@5=0.0172`, `R@5=0.0279`, `NDCG@5=0.0275`, `MAP@5=0.0167` (`58` users).

---

## Screenshots

Automated browser screenshot capture could not attach in this environment because Chrome remote debugging (`chrome://inspect/#remote-debugging`) is disabled. You can open the live local app at `http://localhost:8501` while the server is running to capture screenshots of all five views (`Home`, `Content-Based`, `Collaborative Filtering`, `Hybrid Personalized`, and `My Profile & Ratings`).

---

## Dataset Source & License

- **TED Talks Metadata & Transcripts:** Publicly available TED Talks dataset (4,005 talks). Raw and processed CSV files are excluded from Git via `.gitignore` to respect repository size limits and original dataset redistribution terms. Users should obtain the dataset directly from its authorized source and verify its terms of use before redistributing.
- **User Interactions:** Entirely **synthetic / simulated** (`data/interaction/user_interactions.csv`), generated locally in `notebooks/07_user_interaction_data.ipynb` (`SEED=42`).

---

## Limitations & Future Enhancements

### Current Limitations
- **Simulated user interactions:** Collaborative and hybrid offline metrics do not reflect real human behavior.
- **High sparsity (`95.82%` train):** Only `351 / 4,005` talks have simulated interactions.
- **Raw CSV column header typo:** `data/raw/ted_talks.csv` and `data/processed/ted_talks_cleaned.csv` contain `1talk_id` instead of `talk_id`; downstream notebooks (5–10) and `src/recommender.py` normalize it in memory without altering Tasks 1–4 files.
- **Transcript stage-cue noise:** Terms like `(laughter)`, `(applause)`, and `(music)` remain in `transcript_clean` and can slightly pull unrelated humorous talks closer.
- **Automated unit & UI smoke tests:**
  ```powershell
  python -m unittest discover -s tests -v
  python tests/ui_smoke_test.py
  ```
- **Clean-copy deployment bundle:** `19.18 MB` total across 11 runtime files (zero runtime dependency on the 130 MB cleaned CSV or raw CSV).
- **Large cleaned CSV (~124 MB):** Kept out of Git; only `ted_talks_ui_catalog.csv` (`2.49 MB`) is required for hosting.

### Future Enhancements
- Strip transcript stage cues and apply **field weighting** (upweighting title, topics, and description relative to long transcripts).
- Evaluate dense semantic embeddings (`sentence-transformers`) for deeper meaning-based matching beyond lexical TF-IDF.
- Replace simulated interactions with real logged feedback (clicks, watch completion, thumbs up/down) and add matrix factorization (SVD / ALS).
- Export a slim UI catalog file (`~3 MB`) for one-click Streamlit Community Cloud deployment.
