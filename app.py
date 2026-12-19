"""Streamlit Web Application for the Personalized TED Talks Recommendation System.

Modern dark charcoal, crisp white, and accent red interface powered by the
evaluated Content-Based, Collaborative, and Hybrid models from Tasks 5–10.
"""

from __future__ import annotations

import html
from pathlib import Path
import sys
from typing import List

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommender import TEDRecommender

# ---------------------------------------------------------------------------
# Page Config & Custom Styling (Dark Charcoal, White, Accent Red)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IdeaPulse · TED Talks Recommender",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global layout refinement */
    .stApp {
        background: radial-gradient(circle at 12% 0%, #1B1E28 0%, #0F1116 48%, #0B0D11 100%);
        color: #F3F4F6;
    }
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #13161D;
        border-right: 1px solid #262B36;
    }
    .brand-title {
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #FFFFFF;
        margin-bottom: 0.1rem;
    }
    .brand-accent {
        color: #E62B1E;
    }
    .brand-sub {
        font-size: 0.78rem;
        color: #9CA3AF;
        margin-bottom: 1.1rem;
    }
    /* Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #181B24 0%, #13151C 65%, #231416 100%);
        border: 1px solid #2A2F3D;
        border-left: 4px solid #E62B1E;
        border-radius: 16px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(230, 43, 30, 0.16);
        color: #FF6B61;
        border: 1px solid rgba(230, 43, 30, 0.45);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.9rem;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.2;
        margin: 0 0 0.6rem 0;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #C5CBD6;
        max-width: 780px;
        line-height: 1.55;
        margin: 0;
    }
    /* KPI Metric Cards */
    .kpi-card {
        background: #171A22;
        border: 1px solid #272C38;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0;
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #9CA3AF;
        margin-top: 0.2rem;
    }
    /* Mode Overview Cards */
    .mode-card {
        background: #171A22;
        border: 1px solid #272C38;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        height: 100%;
    }
    .mode-card h4 {
        color: #FFFFFF;
        margin: 0 0 0.45rem 0;
        font-size: 1.05rem;
    }
    .mode-card p {
        color: #B4BCC9;
        font-size: 0.88rem;
        line-height: 1.5;
        margin: 0;
    }
    .mode-tag {
        color: #E62B1E;
        font-weight: 700;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.35rem;
    }
    /* Recommendation Cards */
    .rec-card {
        background: #171A22;
        border: 1px solid #282D3B;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 0.95rem;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    .rec-card:hover {
        border-color: #E62B1E;
        transform: translateY(-1px);
    }
    .rec-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
        margin-bottom: 0.4rem;
    }
    .rec-title-wrap {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        flex-wrap: wrap;
    }
    .rank-pill {
        background: #E62B1E;
        color: #FFFFFF;
        font-weight: 800;
        font-size: 0.76rem;
        padding: 0.2rem 0.55rem;
        border-radius: 6px;
        flex-shrink: 0;
    }
    .rec-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0;
    }
    .score-pill {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid #353B4B;
        color: #FFFFFF;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        white-space: nowrap;
        flex-shrink: 0;
    }
    .rec-meta {
        font-size: 0.85rem;
        color: #9CA3AF;
        margin-bottom: 0.55rem;
    }
    .rec-meta strong {
        color: #E5E7EB;
        font-weight: 600;
    }
    .rec-desc {
        font-size: 0.9rem;
        color: #CBD2DE;
        line-height: 1.5;
        margin-bottom: 0.65rem;
    }
    .topic-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin-bottom: 0.65rem;
    }
    .topic-pill {
        background: #222633;
        color: #D1D5DB;
        border: 1px solid #32384A;
        font-size: 0.73rem;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
    }
    .rec-footer {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        flex-wrap: wrap;
        padding-top: 0.55rem;
        border-top: 1px solid #242936;
    }
    .rec-why {
        font-size: 0.8rem;
        color: #9CA3AF;
    }
    .rec-why span {
        color: #FF7B72;
        font-weight: 600;
    }
    .rec-link {
        display: inline-block;
        background: #E62B1E;
        color: #FFFFFF !important;
        text-decoration: none !important;
        font-size: 0.8rem;
        font-weight: 700;
        padding: 0.36rem 0.85rem;
        border-radius: 8px;
    }
    .rec-link:hover {
        background: #C92318;
    }
    .sim-banner {
        background: rgba(230, 43, 30, 0.10);
        border: 1px solid rgba(230, 43, 30, 0.35);
        border-radius: 10px;
        padding: 0.7rem 1rem;
        font-size: 0.83rem;
        color: #F3C4C0;
        margin-bottom: 1rem;
    }
    .section-heading {
        font-size: 1.45rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0.1rem 0 0.25rem 0;
    }
    .section-sub {
        font-size: 0.92rem;
        color: #9CA3AF;
        margin-bottom: 1.1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Model Loader
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading TED Talks catalog and trained models...")
def load_engine() -> TEDRecommender:
    return TEDRecommender(PROJECT_ROOT)


engine = load_engine()

# Initialize interactive session state for user ratings & favorite topics
if "user_ratings" not in st.session_state:
    st.session_state.user_ratings = {}
if "favorite_topics" not in st.session_state:
    st.session_state.favorite_topics = []


# ---------------------------------------------------------------------------
# Reusable Card Renderer
# ---------------------------------------------------------------------------
def truncate_text(text: str, limit: int = 230) -> str:
    clean = " ".join(str(text).split())
    if len(clean) <= limit:
        return clean
    return clean[:limit].rsplit(" ", 1)[0] + "..."


def render_recommendation_card(item: dict) -> None:
    title = html.escape(item["title"])
    speaker = html.escape(item["speaker"])
    desc = html.escape(truncate_text(item["description"], 240))
    why = html.escape(item["explanation"])
    url = html.escape(item["url"])
    score_label = html.escape(item["score_label"])
    score_val = f"{item['score']:.3f}" if item["score_label"] != "Predicted Rating (1–5)" else f"{item['score']:.2f} / 5"
    views_str = f"{item['views']:,}"
    duration = html.escape(item["duration"])

    topic_html = "".join(
        f'<span class="topic-pill">{html.escape(t)}</span>'
        for t in item["topics"][:6]
    )

    score_breakdown = ""
    if item.get("content_score") is not None and item.get("cf_score") is not None:
        score_breakdown = f" · Content {item['content_score']:.2f} / CF {item['cf_score']:.2f}"

    link_html = (
        f'<a class="rec-link" href="{url}" target="_blank" rel="noopener noreferrer">Watch on TED ↗</a>'
        if item["url"]
        else ""
    )

    card_html = f"""
    <div class="rec-card">
        <div class="rec-header">
            <div class="rec-title-wrap">
                <span class="rank-pill">#{item['rank']}</span>
                <h3 class="rec-title">{title}</h3>
            </div>
            <span class="score-pill">{score_label}: {score_val}</span>
        </div>
        <div class="rec-meta">
            By <strong>{speaker}</strong> · {duration} · {views_str} views{score_breakdown}
        </div>
        <div class="rec-desc">{desc}</div>
        <div class="topic-row">{topic_html}</div>
        <div class="rec-footer">
            <div class="rec-why"><span>Why recommended:</span> {why}</div>
            {link_html}
        </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def render_results(items: List[dict]) -> None:
    if not items:
        return
    for item in items:
        render_recommendation_card(item)


# ---------------------------------------------------------------------------
# Sidebar Navigation & Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand-title">Idea<span class="brand-accent">Pulse</span></div>'
        '<div class="brand-sub">Personalized TED Talks Recommender</div>',
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Content-Based",
            "Collaborative Filtering",
            "Hybrid Personalized",
            "My Profile & Ratings",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    top_n = st.slider("Recommendations to display", min_value=3, max_value=15, value=5, step=1)

    st.markdown("---")
    st.caption(
        f"Catalog: **{len(engine.catalog):,}** talks  \n"
        f"TF-IDF features: **{engine.tfidf_matrix.shape[1]:,}**  \n"
        f"Default hybrid α: **{engine.default_alpha:.1f}**  \n"
        f"Your session ratings: **{len(st.session_state.user_ratings)}**"
    )
    st.caption("⚠️ Collaborative data uses *simulated* educational interactions (Task 7).")


# ---------------------------------------------------------------------------
# Page: Home
# ---------------------------------------------------------------------------
if page == "Home":
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-badge">Infosys Springboard · ML Capstone</div>
            <h1 class="hero-title">Discover your next favorite TED Talk with hybrid machine learning.</h1>
            <p class="hero-subtitle">
                Explore over 4,000 TED Talks using TF-IDF content similarity, user-based collaborative
                filtering, and a tuned hybrid engine that adapts to your interests and ratings in real time.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="kpi-card"><p class="kpi-value">{len(engine.catalog):,}</p>'
            f'<p class="kpi-label">Indexed TED Talks</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="kpi-card"><p class="kpi-value">{engine.tfidf_matrix.shape[1]:,}</p>'
            f'<p class="kpi-label">TF-IDF Vocabulary Terms</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="kpi-card"><p class="kpi-value">{len(engine.user_ids)}</p>'
            f'<p class="kpi-label">Simulated Users (CF)</p></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="kpi-card"><p class="kpi-value">α = {engine.default_alpha:.1f}</p>'
            f'<p class="kpi-label">Validation-Selected Weight</p></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("### Recommendation Modes")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            """
            <div class="mode-card">
                <div class="mode-tag">Mode 01 · Tasks 4–6</div>
                <h4>Content-Based Filtering</h4>
                <p>Matches titles, descriptions, topics, and transcripts using TF-IDF and cosine similarity. Filter by topic or search directly by talk title.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            """
            <div class="mode-card">
                <div class="mode-tag">Mode 02 · Tasks 7–8</div>
                <h4>Collaborative Filtering</h4>
                <p>Recommends talks loved by similar users using cosine similarity over observed ratings only, with graceful cold-start handling.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            """
            <div class="mode-card">
                <div class="mode-tag">Mode 03 · Tasks 9–10</div>
                <h4>Hybrid Personalized</h4>
                <p>Blends normalized content and collaborative scores using configurable α, plus live support for your own ratings and favorite topics.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown(
        '<div class="sim-banner"><strong>Transparency Note:</strong> Collaborative filtering and '
        'interaction-based evaluation metrics (Task 10) use <em>simulated</em> educational user '
        'interactions (<code>data/interaction/user_interactions.csv</code>) because genuine '
        'user-level TED Talk logs are unavailable. They do not represent real user behavior.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Most-Viewed TED Talks (Cold-Start Showcase)")
    render_results(
        engine.recommend_popularity(
            top_n=3,
            reason="Trending classic TED Talk featured on the home page",
        )
    )


# ---------------------------------------------------------------------------
# Page: Content-Based Recommendation
# ---------------------------------------------------------------------------
elif page == "Content-Based":
    st.markdown('<div class="section-heading">Content-Based Recommendations</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Find talks with similar themes, descriptions, topics, and transcripts using pre-fitted TF-IDF vectors.</div>',
        unsafe_allow_html=True,
    )

    tab_talk, tab_topic = st.tabs(["Search by TED Talk", "Explore by Interest Topics"])

    with tab_talk:
        titles = engine.get_talk_titles()
        default_idx = titles.index("Averting the climate crisis") if "Averting the climate crisis" in titles else 0

        col_sel, col_flt = st.columns([2.2, 1.3])
        with col_sel:
            selected_title = st.selectbox("Select a TED Talk", titles, index=default_idx)
        with col_flt:
            topic_filter = st.multiselect(
                "Optional topic filter",
                engine.all_topics[:150],
                placeholder="All topics",
            )

        custom_query = st.text_input(
            "Or type a title manually (supports case-insensitive lookup & typo suggestions)",
            value="",
            placeholder="e.g., do schools kill creativity?",
        )

        if st.button("Get Similar Talks", type="primary"):
            query = custom_query.strip() if custom_query.strip() else selected_title
            recs, msg = engine.recommend_by_talk(query, top_n=top_n, filter_topics=topic_filter or None)
            if msg:
                st.warning(msg)
            if recs:
                st.success(f"Showing top {len(recs)} content-based matches for **{query}**.")
                render_results(recs)

    with tab_topic:
        chosen_topics = st.multiselect(
            "Pick one or more interest topics",
            engine.all_topics[:180],
            default=[t for t in ["climate change", "technology", "psychology"] if t in engine.all_topics],
        )
        if st.button("Find Talks Matching Topics", type="primary"):
            recs, err = engine.recommend_by_topics(chosen_topics, top_n=top_n)
            if err:
                st.warning(err)
            else:
                st.success(f"Showing top {len(recs)} talks aligned with your selected topics.")
                render_results(recs)


# ---------------------------------------------------------------------------
# Page: Collaborative Filtering
# ---------------------------------------------------------------------------
elif page == "Collaborative Filtering":
    st.markdown('<div class="section-heading">User-Based Collaborative Filtering</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sim-banner"><strong>Simulated Data Notice:</strong> User IDs '
        '<code>U001–U060</code> and their ratings come from the reproducible synthetic dataset '
        'built in Task 7 for educational demonstration.</div>',
        unsafe_allow_html=True,
    )

    col_u, col_n = st.columns([2, 1])
    with col_u:
        user_options = engine.user_ids + ["U999 (Invalid Test User)"]
        chosen_user_raw = st.selectbox("Select a simulated user", user_options, index=0)
        chosen_user = chosen_user_raw.split()[0]
    with col_n:
        n_neighbors = st.slider("Neighbor pool size (k)", min_value=5, max_value=30, value=engine.default_n_neighbors, step=1)

    if chosen_user in engine.user_ids:
        with st.expander(f"Inspect {chosen_user}'s simulated rating history & closest neighbors"):
            hist = engine.get_user_history(chosen_user)
            sims = engine.get_similar_users(chosen_user, top_k=5)
            st.write("**Top-5 Similar Users (cosine similarity):**", {k: round(float(v), 3) for k, v in sims.items()})
            st.dataframe(hist.head(10), width="stretch", hide_index=True)

    if st.button("Generate Collaborative Recommendations", type="primary"):
        recs, err = engine.recommend_collaborative(chosen_user, top_n=top_n, n_neighbors=n_neighbors)
        if err:
            st.warning(err)
            st.info("Showing popular TED Talks as a cold-start fallback:")
            render_results(engine.recommend_popularity(top_n=top_n))
        else:
            st.success(f"Top {len(recs)} collaborative recommendations for **{chosen_user}**.")
            render_results(recs)


# ---------------------------------------------------------------------------
# Page: Hybrid Personalized Recommendation
# ---------------------------------------------------------------------------
elif page == "Hybrid Personalized":
    st.markdown('<div class="section-heading">Hybrid Personalized Recommendations</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Combines normalized Content-Based and Collaborative scores: '
        '<code>Hybrid = α × Content + (1 − α) × Collaborative</code>.</div>',
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns([1.6, 1.4])
    with col_a:
        profile_options = ["My Session Profile"] + engine.user_ids + ["New Cold-Start User"]
        selected_profile = st.selectbox("Choose user profile", profile_options, index=1)
    with col_b:
        alpha = st.slider(
            "Content weight (α)",
            min_value=0.0,
            max_value=1.0,
            value=engine.default_alpha,
            step=0.1,
            help=f"0.0 = pure Collaborative Filtering · 1.0 = pure Content-Based · validation-selected α = {engine.default_alpha:.1f}",
        )

    col_t, col_s = st.columns(2)
    with col_t:
        hy_topics = st.multiselect(
            "Boost / cold-start interest topics (optional)",
            engine.all_topics[:150],
            default=st.session_state.favorite_topics,
        )
    with col_s:
        seed_options = ["(None)"] + engine.get_talk_titles()
        seed_choice = st.selectbox("Cold-start seed talk (optional)", seed_options, index=0)
        seed_val = None if seed_choice == "(None)" else seed_choice

    if st.button("Generate Hybrid Recommendations", type="primary"):
        if selected_profile == "My Session Profile":
            uid = None
            extra = st.session_state.user_ratings
        elif selected_profile == "New Cold-Start User":
            uid = "COLD_START_DEMO"
            extra = None
        else:
            uid = selected_profile
            extra = None

        recs, note = engine.recommend_hybrid(
            user_id=uid,
            top_n=top_n,
            alpha=alpha,
            extra_ratings=extra,
            preferred_topics=hy_topics or None,
            seed_title=seed_val,
        )
        st.info(note)
        render_results(recs)


# ---------------------------------------------------------------------------
# Page: My Profile & Ratings
# ---------------------------------------------------------------------------
elif page == "My Profile & Ratings":
    st.markdown('<div class="section-heading">My Profile & Interactive Ratings</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Select favorite topics and rate talks you know to build your live, in-session profile for the Hybrid recommender.</div>',
        unsafe_allow_html=True,
    )

    fav_topics = st.multiselect(
        "Your favorite TED Talk topics",
        engine.all_topics[:180],
        default=st.session_state.favorite_topics,
    )
    st.session_state.favorite_topics = fav_topics

    st.markdown("#### Rate a TED Talk")
    titles = engine.get_talk_titles()
    r_col1, r_col2, r_col3 = st.columns([2.4, 1.0, 0.8])
    with r_col1:
        talk_to_rate = st.selectbox("Pick a talk to rate", titles, key="rate_talk_select")
    with r_col2:
        rating_val = st.slider("Rating (1–5)", min_value=1, max_value=5, value=5, key="rate_val_slider")
    with r_col3:
        liked_val = st.checkbox("Liked", value=True, key="rate_liked_chk")

    b1, b2 = st.columns([1, 4])
    with b1:
        if st.button("Save Rating", type="primary"):
            idx = engine.title_to_indices[talk_to_rate.strip().lower()][0]
            tid = int(engine.catalog.iloc[idx]["talk_id"])
            st.session_state.user_ratings[tid] = {
                "title": engine.catalog.iloc[idx]["title"],
                "speaker": engine.catalog.iloc[idx]["speaker_1"],
                "rating": int(rating_val),
                "liked": int(liked_val),
            }
            st.success(f"Saved {rating_val}★ for **{talk_to_rate}**!")
    with b2:
        if st.session_state.user_ratings and st.button("Clear All Session Ratings"):
            st.session_state.user_ratings = {}
            st.rerun()

    if st.session_state.user_ratings:
        st.markdown("#### Your Rated Talks (Current Session)")
        df_sr = pd.DataFrame([
            {
                "talk_id": tid,
                "Title": info["title"],
                "Speaker": info["speaker"],
                "Rating": info["rating"],
                "Liked": "Yes" if info["liked"] else "No",
            }
            for tid, info in st.session_state.user_ratings.items()
        ])
        st.dataframe(df_sr, width="stretch", hide_index=True)

        st.markdown("#### Instant Personalized Suggestions From Your Profile")
        recs, note = engine.recommend_hybrid(
            user_id=None,
            top_n=top_n,
            alpha=engine.default_alpha,
            extra_ratings=st.session_state.user_ratings,
            preferred_topics=st.session_state.favorite_topics or None,
        )
        st.info(note)
        render_results(recs)
    elif st.session_state.favorite_topics:
        st.markdown("#### Topic-Based Starter Suggestions")
        recs, _ = engine.recommend_by_topics(st.session_state.favorite_topics, top_n=top_n)
        render_results(recs)
    else:
        st.info("Pick a few favorite topics or rate a talk above to personalize your recommendations.")
