"""
User Dashboard  —  OTT Review Intelligence System
==================================================
Dark-themed Streamlit user panel with personalized movie recommendations.

Every recommendation card shows:
  • Poster image
  • Title + genres + TMDB rating + match score badge
  • AI Summary (always visible — no expander)
  • Sentiment donut chart (Positive / Neutral / Negative)
  • Aspect score progress bars (Story / Acting / Music / Pacing)
  • Mark as Watched button
"""

import streamlit as st
import requests
import plotly.graph_objects as go
import sys

sys.path.append("..")

API_BASE_URL = "http://localhost:8000"

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Movie Recommendations",
    page_icon="🎬",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# Global CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── Global dark theme ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #0b0e14 !important;
    color: #e0e0e0 !important;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
[data-testid="stSidebar"] {
    background-color: #0d1117 !important;
    border-right: 1px solid #1f2937;
}

/* ── Movie card wrapper ── */
.rec-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 20px;
    padding: 0;
    margin-bottom: 2rem;
    box-shadow: 0 10px 40px rgba(0,0,0,0.4);
    overflow: hidden;
    transition: all 0.3s ease;
}
.rec-card:hover {
    transform: translateY(-5px);
    border-color: #1f6feb;
    box-shadow: 0 15px 50px rgba(31,111,235,0.15);
}

/* ── Match score badge ── */
.match-badge {
    display: inline-block;
    background: linear-gradient(90deg, #1f6feb, #7c3aed);
    color: #ffffff;
    font-size: 0.8rem;
    font-weight: 800;
    padding: 6px 16px;
    border-radius: 30px;
    margin-bottom: 8px;
    letter-spacing: 0.05em;
    box-shadow: 0 4px 12px rgba(31,111,235,0.3);
}

/* ── AI summary box ── */
.summary-box {
    background: rgba(31, 111, 235, 0.05);
    border-left: 4px solid #1f6feb;
    border-radius: 0 12px 12px 0;
    padding: 14px 20px;
    margin: 15px 0;
    font-size: 0.95rem;
    color: #c9d1d9;
    line-height: 1.6;
    border: 1px solid rgba(31,111,235,0.1);
    border-left: 4px solid #1f6feb;
}

/* ── Aspect label ── */
.aspect-label {
    font-size: 0.75rem;
    color: #8b949e;
    margin-bottom: 4px;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-weight: 600;
}

/* ── Section header ── */
.section-hdr {
    font-size: 0.75rem;
    font-weight: 800;
    color: #58a6ff;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    margin: 15px 0 8px;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    background-color: #161b22;
    border-radius: 8px 8px 0 0;
    color: #8b949e;
    padding: 0 18px;
}
.stTabs [aria-selected="true"] {
    background: #1f6feb !important;
    color: #fff !important;
}

/* ── Headings ── */
h1 { color: #1f6feb !important; }
h2, h3 { color: #cdd9e5 !important; }
hr { border-color: #30363d; }
.stProgress > div > div { background: #1f6feb; }
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# API helper
# ─────────────────────────────────────────────────────────────────────────────

def make_request(endpoint, method="GET", data=None):
    url     = f"{API_BASE_URL}{endpoint}"
    headers = {}
    if st.session_state.get("token"):
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    try:
        if method == "GET":
            r = requests.get(url, headers=headers, timeout=30)
        elif method == "POST":
            r = requests.post(url, json=data, headers=headers, timeout=30)
        elif method == "PUT":
            r = requests.put(url, json=data, headers=headers, timeout=30)
        elif method == "DELETE":
            r = requests.delete(url, headers=headers, timeout=30)
        if r.status_code in (200, 201):
            return r.json()
        return None
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Sentiment donut chart
# ─────────────────────────────────────────────────────────────────────────────

def _sentiment_donut(sent: dict, key: str):
    pos = sent.get("positive", 0)
    neu = sent.get("neutral",  0)
    neg = sent.get("negative", 0)

    fig = go.Figure(go.Pie(
        labels=["Positive", "Neutral", "Negative"],
        values=[pos, neu, neg],
        hole=0.55,
        marker_colors=["#2ea043", "#8b949e", "#da3633"],
        textfont_color="white",
        textinfo="percent",
        showlegend=True,
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#cdd9e5",
        margin=dict(t=0, b=0, l=0, r=0),
        height=180,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.35,
            xanchor="center",
            x=0.5,
            font_size=11,
        ),
    )
    st.plotly_chart(fig, use_container_width=True, key=f"donut_{key}")


# ─────────────────────────────────────────────────────────────────────────────
# Aspect score bars
# ─────────────────────────────────────────────────────────────────────────────
def _aspect_bars(aspects: dict, counts: dict = None):
    icons = {"story": "📖", "acting": "🎭", "direction": "🎬", "music": "🎵", "technical_aspects": "⚙️"}
    counts = counts or {}
    for aspect, icon in icons.items():
        score = aspects.get(aspect, 0.5)
        count = counts.get(aspect, 0)
        label_text = f"{icon} {aspect.capitalize().replace('_', ' ')}" + (f" ({count} mentions)" if count > 0 else "")
        color = (
            "#2ea043" if score >= 0.65
            else "#f0883e" if score >= 0.45
            else "#da3633"
        )
        st.markdown(
            f'<div class="aspect-label">{label_text}</div>',
            unsafe_allow_html=True,
        )
        # Streamlit native progress bar (0.0–1.0)
        st.progress(float(score))
        st.markdown(
            f'<div style="text-align:right;font-size:0.78rem;'
            f'color:{color};margin-top:-8px;margin-bottom:6px;">'
            f'{score:.0%}</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main recommendation card
# ─────────────────────────────────────────────────────────────────────────────

def display_movie_card(movie: dict, recommendation_score: float, card_idx: int):
    """
    Render one recommendation card.
    Always shows: poster · title · match score · summary · sentiment · aspects.
    """
    tmdb_id   = movie.get("tmdb_id") or 0
    title     = movie.get("title", "Unknown Title")
    genres    = ", ".join(movie.get("genres", [])) or "—"
    rating    = movie.get("vote_average")
    summary   = (movie.get("summary") or "").strip() or "No summary available."
    sent      = movie.get("sentiment_distribution") or {}
    aspects   = movie.get("aspect_scores") or {}
    counts    = movie.get("aspect_counts") or {}
    poster_url = (
        movie.get("poster_url")
        or (f"https://image.tmdb.org/t/p/w500{movie['poster_path']}"
            if movie.get("poster_path") else None)
    )

    _key = f"{card_idx}_{tmdb_id}"   # unique even when tmdb_id == 0

    st.markdown('<div class="rec-card">', unsafe_allow_html=True)

    # ── Two-column layout: poster | details ──────────────────────────────────
    img_col, info_col = st.columns([1, 3], gap="medium")

    with img_col:
        if poster_url:
            st.image(poster_url, use_container_width=True)
        else:
            st.image(
                "https://placehold.co/300x450/161b22/8b949e?text=No+Poster",
                use_container_width=True,
            )

    with info_col:
        # Title + badge row
        badge_pct = f"{recommendation_score:.0%}"
        st.markdown(
            f"### {title}\n"
            f'<span class="match-badge">⭐ Match {badge_pct}</span>',
            unsafe_allow_html=True,
        )

        meta_parts = [f"🎭 {genres}"]
        if rating:
            meta_parts.append(f"⭐ {rating}/10")
        st.markdown("  ·  ".join(meta_parts))

        # ── AI Summary ────────────────────────────────────────────────────────
        st.markdown(
            '<div class="section-hdr">🧠 AI Review Summary</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="summary-box">{summary}</div>',
            unsafe_allow_html=True,
        )

        # ── Sentiment + Aspects in sub-columns ───────────────────────────────
        sent_col, asp_col = st.columns(2, gap="medium")

        with sent_col:
            st.markdown(
                '<div class="section-hdr">😊 Sentiment</div>',
                unsafe_allow_html=True,
            )
            if sent and any(sent.values()):
                _sentiment_donut(sent, _key)
            else:
                st.caption("No sentiment data yet.")

        with asp_col:
            st.markdown(
                '<div class="section-hdr">🎬 Aspect Scores</div>',
                unsafe_allow_html=True,
            )
            if aspects:
                _aspect_bars(aspects, counts)
            else:
                st.caption("No aspect scores yet.")

        # ── Actions ───────────────────────────────────────────────────────────
        st.markdown("")
        btn_col1, btn_col2 = st.columns([1, 3])
        with btn_col1:
            movie_id_to_use = movie.get("id") or (str(tmdb_id) if tmdb_id else None)
            if st.button("✅ Mark Watched", key=f"watch_{_key}"):
                if movie_id_to_use:
                    result = make_request(
                        f"/api/movies/watched/{movie_id_to_use}", method="POST"
                    )
                    if result:
                        st.success(result.get("message", "Marked as watched!"))
                        st.rerun()
                else:
                    st.info("Watch tracking requires a database ID.")

    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("")   # breathing room between cards


# ─────────────────────────────────────────────────────────────────────────────
# Render a list of recommendation dicts
# ─────────────────────────────────────────────────────────────────────────────

def render_recommendations(recs: list, empty_msg: str = "No results found."):
    if not recs:
        st.info(empty_msg)
        return
    st.markdown(f"**{len(recs)} recommendation(s) found**")
    st.markdown("---")
    for idx, rec in enumerate(recs):
        display_movie_card(
            rec["movie"],
            rec["recommendation_score"],
            card_idx=idx,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    st.title("🎬 Your Movie Recommendations")

    # ── Auth guard ────────────────────────────────────────────────────────────
    if not st.session_state.get("token"):
        st.warning("Please login from the main page to view recommendations.")
        return

    # ── Sidebar ───────────────────────────────────────────────────────────────
    st.sidebar.title("🎛️ Filters")
    limit   = st.sidebar.slider("Number of results", 5, 30, 10)
    view    = st.sidebar.radio(
        "View mode",
        ["🎯 Personalized", "🎭 By Genre"],
    )

    user_info = make_request("/api/auth/me")
    if user_info:
        with st.sidebar.expander("👤 Your Preferences"):
            prefs   = user_info.get("preferences", {})
            genres  = prefs.get("genres", [])
            aspects = prefs.get("preferred_aspects", {})
            st.write(f"**Genres:** {', '.join(genres) or 'All'}")
            for asp, val in aspects.items():
                st.progress(float(val), text=f"{asp.capitalize()}: {val:.0%}")

        with st.sidebar.expander("⚙️ Update Preferences"):
            new_genres = st.multiselect(
                "Favourite Genres",
                ["Action", "Comedy", "Drama", "Thriller", "Horror",
                 "Romance", "Sci-Fi", "Fantasy", "Animation", "Documentary"],
                default=prefs.get("genres", []),
            )
            st.markdown("**Aspect Weights:**")
            new_story  = st.slider("📖 Story",  0, 100,
                                   int(float(aspects.get("story", 0.7)) * 100), format="%d%%") / 100.0
            new_acting = st.slider("🎭 Acting", 0, 100,
                                   int(float(aspects.get("acting", 0.6)) * 100), format="%d%%") / 100.0
            new_direction = st.slider("🎬 Direction", 0, 100,
                                   int(float(aspects.get("direction", 0.5)) * 100), format="%d%%") / 100.0
            new_music  = st.slider("🎵 Music",  0, 100,
                                   int(float(aspects.get("music", 0.5)) * 100), format="%d%%") / 100.0
            new_tech   = st.slider("⚙️ Technical Aspects", 0, 100,
                                   int(float(aspects.get("technical_aspects", 0.5)) * 100), format="%d%%") / 100.0
            
            new_is_18_plus = st.checkbox("I am 18+", value=prefs.get("is_18_plus", False), key="dash_18plus")

            if st.button("💾 Save Preferences", key="save_prefs"):
                payload = {
                    "genres":   new_genres,
                    "language": prefs.get("language", "en"),
                    "preferred_aspects": {
                        "story":             new_story,
                        "acting":            new_acting,
                        "direction":         new_direction,
                        "music":             new_music,
                        "technical_aspects": new_tech,
                    },
                    "is_18_plus": new_is_18_plus
                }
                result = make_request("/api/auth/preferences", method="PUT", data=payload)
                if result:
                    st.success("✅ Preferences saved!")
                    st.rerun()

    # ── Main content ──────────────────────────────────────────────────────────
    if view == "🎯 Personalized":
        st.subheader("Movies tailored just for you")
        with st.spinner("Loading personalized recommendations…"):
            recs = make_request(f"/api/recommendations?limit={limit}")
        
        if recs is None:
            # This happens if there's a hard error (not a 404 empty state)
            st.error("Connection issue. Please verify the backend is running.")
        elif len(recs) == 0:
            st.markdown(f"""
                <div style="background: rgba(31, 111, 235, 0.1); border-radius: 16px; padding: 40px; text-align: center; border: 1px dashed #30363d; margin: 2rem 0;">
                    <div style="font-size: 3rem; margin-bottom: 20px;">🎬</div>
                    <h3 style="color: #e0e0e0;">Your Recommendation Queue is Empty</h3>
                    <p style="color: #8b949e; max-width: 500px; margin: 0 auto 20px auto;">
                        We haven't processed enough movies with NLP intelligence to build your personalized feed yet.
                    </p>
                    {"<a href='/Admin_Dashboard' target='_self'><button style='background: #1f6feb; color: white; border: none; padding: 10px 20px; border-radius: 8px; cursor: pointer; font-weight: 600;'>Go to Admin Panel</button></a>" if st.session_state.is_admin else "Check back soon after our experts have analyzed more titles!"}
                </div>
            """, unsafe_allow_html=True)
        else:
            render_recommendations(recs)

    elif view == "🎭 By Genre":
        genre = st.selectbox(
            "Choose a genre",
            ["Action", "Comedy", "Drama", "Thriller", "Horror",
             "Romance", "Sci-Fi", "Fantasy", "Animation", "Documentary"],
        )
        st.subheader(f"{genre} recommendations")
        with st.spinner(f"Loading {genre} movies…"):
            recs = make_request(
                f"/api/recommendations/by-genre/{genre}?limit={limit}"
            )
        if recs is None:
            st.warning(f"No {genre} movies found yet.")
        else:
            render_recommendations(
                recs, empty_msg=f"No {genre} movies available yet."
            )


if __name__ == "__main__":
    main()
