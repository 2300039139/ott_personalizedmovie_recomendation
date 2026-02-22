"""
Admin Dashboard — Bulk Review Intelligence Tab  (v2)
====================================================
Dark-themed Streamlit admin panel with:
  • Tabs: Analytics | Manage Movies | Process Reviews | Bulk Intelligence | Users
  • Bulk Intelligence Tab:
      - CSV uploader (movie_name, review)
      - Process Reviews button with spinner + progress bar
      - Per-movie expandable result cards:
          LDA Topics | Sentiment Chart | AI Summary
          Key Insights | Named Entities | Sarcasm | Aspect Scores
"""

import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import sys

sys.path.append("..")

API_BASE_URL = "http://localhost:8000"

# ─────────────────────────────────────────────────────────────
# Page config & Global CSS
# ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Admin Dashboard", page_icon="📊", layout="wide")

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

/* ── Metric card ── */
.metric-card {
    background: rgba(31, 111, 235, 0.1);
    border: 1px solid rgba(31, 111, 235, 0.3);
    backdrop-filter: blur(10px);
    padding: 1.5rem 1rem;
    border-radius: 20px;
    color: white;
    text-align: center;
    margin: 0.5rem 0;
    transition: all 0.3s ease;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
}
.metric-card:hover {
    transform: translateY(-5px);
    border-color: #1f6feb;
    background: rgba(31, 111, 235, 0.15);
}
.metric-value { 
    font-size: 2.8rem; 
    font-weight: 850; 
    background: linear-gradient(90deg, #58a6ff, #bc8cff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-label { 
    font-size: 0.9rem; 
    color: #8b949e;
    margin-top: 8px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

/* ── Action card ── */
.action-card {
    background-color: #161b22;
    border: 1px solid #30363d;
    padding: 1.8rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}

/* ── Movie result card ── */
.movie-result-card {
    background: #0d1117;
    border: 1px solid #30363d;
    border-left: 5px solid #1f6feb;
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 10px 30px rgba(0,0,0,0.3);
}

/* ── Entity pill ── */
.entity-pill {
    display: inline-block;
    background: rgba(31, 111, 235, 0.15);
    border: 1px solid rgba(31, 111, 235, 0.4);
    color: #58a6ff;
    border-radius: 30px;
    padding: 4px 14px;
    margin: 4px;
    font-size: 0.85rem;
    font-weight: 600;
}

/* ── Insight bullet ── */
.insight-bullet {
    background: rgba(124, 58, 237, 0.1);
    border-left: 4px solid #7c3aed;
    padding: 12px 18px;
    margin: 10px 0;
    border-radius: 0 12px 12px 0;
    font-size: 0.95rem;
    color: #cdd9e5;
    line-height: 1.5;
}

/* ── Section header ── */
.section-header {
    font-size: 1.1rem;
    font-weight: 800;
    color: #58a6ff;
    margin: 25px 0 10px;
    text-transform: uppercase;
    letter-spacing: 0.12em;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { 
    gap: 12px; 
    margin-bottom: 2rem;
}
.stTabs [data-baseweb="tab"] {
    background-color: #161b22;
    border-radius: 12px;
    padding: 10px 24px;
    color: #8b949e;
    border: 1px solid #30363d;
    transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1f6feb 0%, #7c3aed 100%) !important;
    color: #ffffff !important;
    border: none;
    box-shadow: 0 4px 15px rgba(31,111,235,0.4);
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    margin-bottom: 1rem;
}

/* ── Headings ── */
h1 { 
    color: #ffffff !important;
    font-weight: 800 !important;
    letter-spacing: -0.01em !important;
}
h2, h3 { color: #f0f6fc !important; }

/* ── Custom Divider ── */
.modern-hr {
    height: 1px;
    background: linear-gradient(90deg, transparent, #30363d, transparent);
    margin: 2rem 0;
    border: none;
}

</style>
""",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────
# Helper — API request
# ─────────────────────────────────────────────────────────────

def make_request(endpoint, method="GET", data=None):
    url = f"{API_BASE_URL}{endpoint}"
    headers = {}
    if st.session_state.get("token"):
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    try:
        if method == "GET":
            response = requests.get(url, headers=headers, timeout=300)
        elif method == "POST":
            response = requests.post(url, json=data, headers=headers, timeout=300)
        elif method == "PUT":
            response = requests.put(url, json=data, headers=headers, timeout=300)
        elif method == "DELETE":
            response = requests.delete(url, headers=headers, timeout=300)
        if response.status_code in (200, 201):
            return response.json()
        return None
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        return None


# ─────────────────────────────────────────────────────────────
# Helper — Upload CSV via multipart/form-data
# ─────────────────────────────────────────────────────────────

def upload_csv(file_bytes: bytes, filename: str):
    url = f"{API_BASE_URL}/api/admin/upload-reviews"
    headers = {}
    if st.session_state.get("token"):
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    try:
        response = requests.post(
            url,
            files={"file": (filename, file_bytes, "text/csv")},
            headers=headers,
            timeout=600,   # NLP processing can be slow
        )
        if response.status_code == 200:
            return response.json()
        st.error(f"Backend error {response.status_code}: {response.text}")
        return None
    except Exception as exc:
        st.error(f"Upload failed: {exc}")
        return None


# ─────────────────────────────────────────────────────────────
# Helper — Render one movie result card
# ─────────────────────────────────────────────────────────────

def render_movie_card(movie_name: str, data: dict, movie_idx: int = 0):
    """Render a full analysis card inside a Streamlit expander."""
    overall_sentiment = data.get("overall_sentiment", "Neutral")
    sentiment_icon = {"Positive": "😊", "Negative": "😞", "Neutral": "😐"}.get(
        overall_sentiment, "😐"
    )
    total = data.get("total_reviews", 0)

    # Sanitise movie name to make a safe key prefix (alphanumeric + underscore only)
    _safe = "".join(c if c.isalnum() else "_" for c in movie_name)[:40]
    _key  = f"{_safe}_{movie_idx}"  # guaranteed unique across all cards in the loop

    with st.expander(
        f"🎬 **{movie_name}**  ·  {total} reviews  ·  {sentiment_icon} {overall_sentiment}",
        expanded=False,
    ):
        # ── Top metrics row ────────────────────────────────────────────────
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            st.metric("📝 Reviews", total)
        with m2:
            st.metric(
                "😊 Positive",
                f"{data.get('sentiment_distribution', {}).get('positive', 0)*100:.1f}%",
            )
        with m3:
            st.metric(
                "😐 Neutral",
                f"{data.get('sentiment_distribution', {}).get('neutral', 0)*100:.1f}%",
            )
        with m4:
            st.metric(
                "😞 Negative",
                f"{data.get('sentiment_distribution', {}).get('negative', 0)*100:.1f}%",
            )
        with m5:
            st.metric(
                "😏 Sarcasm",
                f"{data.get('sarcasm_score', 0)*100:.1f}%",
            )

        st.markdown("---")
        left, right = st.columns(2)

        # ── LEFT column ────────────────────────────────────────────────────
        with left:
            # Sentiment Pie Chart
            st.markdown(
                '<div class="section-header">😊 Sentiment Distribution</div>',
                unsafe_allow_html=True,
            )
            sent = data.get("sentiment_distribution", {})
            if sent:
                fig_pie = go.Figure(
                    go.Pie(
                        labels=["Positive", "Neutral", "Negative"],
                        values=[
                            sent.get("positive", 0),
                            sent.get("neutral", 0),
                            sent.get("negative", 0),
                        ],
                        hole=0.42,
                        marker_colors=["#2ea043", "#8b949e", "#da3633"],
                        textfont_color="white",
                    )
                )
                fig_pie.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e0e0e0",
                    showlegend=True,
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=-0.25,
                        xanchor="center",
                        x=0.5,
                        font_color="#cdd9e5",
                    ),
                    margin=dict(t=10, b=10, l=10, r=10),
                    height=240,
                )
                st.plotly_chart(fig_pie, use_container_width=True, key=f"pie_{_key}")

            # Aspect Sentiment Bar Chart
            st.markdown(
                '<div class="section-header">🎬 Aspect Sentiment Scores</div>',
                unsafe_allow_html=True,
            )
            aspect = data.get("aspect_sentiment", {})
            counts = data.get("aspect_counts", {})
            if aspect:
                aspects_keys = list(aspect.keys())
                aspects_labels = [f"{a.capitalize().replace('_', ' ')} ({counts.get(a, 0)})" for a in aspects_keys]
                scores = list(aspect.values())
                colors = [
                    "#2ea043" if s >= 0.6 else "#f0883e" if s >= 0.4 else "#da3633"
                    for s in scores
                ]
                fig_bar = go.Figure(
                    go.Bar(
                        x=aspects_labels,
                        y=scores,
                        marker_color=colors,
                        text=[f"{s*100:.0f}%" for s in scores],
                        textposition="outside",
                        textfont_color="#e0e0e0",
                    )
                )
                fig_bar.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#cdd9e5",
                    yaxis=dict(
                        range=[0, 1.1],
                        gridcolor="#30363d",
                        zeroline=False,
                        tickformat=".0%",
                    ),
                    xaxis=dict(tickfont_color="#cdd9e5"),
                    margin=dict(t=10, b=20, l=10, r=10),
                    height=220,
                )
                st.plotly_chart(fig_bar, use_container_width=True, key=f"bar_{_key}")

        # ── RIGHT column ───────────────────────────────────────────────────
        with right:
            # AI Summary
            st.markdown(
                '<div class="section-header">🧠 AI Executive Summary</div>',
                unsafe_allow_html=True,
            )
            summary = data.get("summary", "No summary available.")
            st.info(summary)

            # Key Insights
            st.markdown(
                '<div class="section-header">🔍 Key Insights</div>',
                unsafe_allow_html=True,
            )
            insights = data.get("key_insights", [])
            if insights:
                for ins in insights:
                    st.markdown(
                        f'<div class="insight-bullet">🔹 {ins}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No insights available.")

        st.markdown("---")
        bottom_l, bottom_r = st.columns(2)

        # ── LDA Topics ────────────────────────────────────────────────────
        with bottom_l:
            st.markdown(
                '<div class="section-header">📊 LDA Topic Keywords</div>',
                unsafe_allow_html=True,
            )
            topics = data.get("lda_topics", [])
            if topics:
                for t in topics:
                    topic_num = t.get("topic_id", "?")
                    keywords = t.get("keywords", [])
                    kw_str = " · ".join(keywords)
                    st.markdown(
                        f"**Topic {topic_num}:** `{kw_str}`"
                    )
            else:
                st.caption("Insufficient data for topic modeling.")

        # ── Named Entities ────────────────────────────────────────────────
        with bottom_r:
            st.markdown(
                '<div class="section-header">🎭 Named Entities</div>',
                unsafe_allow_html=True,
            )
            entities = data.get("named_entities", {})
            for category, items in {
                "🎭 Actors": entities.get("actors", []),
                "🎬 Titles": entities.get("titles", []),
                "👤 Characters": entities.get("characters", []),
                "📺 Episodes": entities.get("episodes", []),
            }.items():
                if items:
                    pills = " ".join(
                        f'<span class="entity-pill">{e}</span>' for e in items
                    )
                    st.markdown(
                        f"**{category}:** {pills}", unsafe_allow_html=True
                    )
                else:
                    st.markdown(f"**{category}:** _none detected_")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    st.title("📊 Admin Dashboard")

    # Auth guard
    if not st.session_state.get("token"):
        st.warning("Please login from the main page.")
        return
    if not st.session_state.get("is_admin", False):
        st.error("⛔ Admin access required.")
        return

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📈 Analytics", "🎬 Manage Movies", "🔄 Process Reviews",
         "📂 Bulk Intelligence", "👥 Users"]
    )

    # ══════════════════════════════════════════════════════════
    # Tab 1 — Analytics
    # ══════════════════════════════════════════════════════════
    with tab1:
        st.markdown('<div class="section-header">System Health & Scale</div>', unsafe_allow_html=True)
        overview = make_request("/api/admin/analytics/overview")
        if overview:
            c1, c2, c3, c4 = st.columns(4)
            metrics = [
                ("total_movies", "Library Size"),
                ("processed_movies", "Analyzed"),
                ("unprocessed_movies", "Pending"),
                ("total_reviews", "Total Reviews"),
            ]
            for col, (key, label) in zip([c1, c2, c3, c4], metrics):
                with col:
                    st.markdown(
                        f"""<div class="metric-card">
                            <div class="metric-value">{overview.get(key, 0)}</div>
                            <div class="metric-label">{label}</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )

            st.markdown('<div class="modern-hr"></div>', unsafe_allow_html=True)
            
            # --- Visualizations ---
            v1, v2 = st.columns([2, 3])
            
            with v1:
                st.markdown('<div class="section-header">Content Mix</div>', unsafe_allow_html=True)
                labels = ['TMDB Sourced', 'Bulk Upload']
                values = [overview.get("tmdb_sourced", 0), overview.get("bulk_sourced", 0)]
                
                fig_pie = go.Figure(data=[go.Pie(
                    labels=labels, 
                    values=values, 
                    hole=.6,
                    marker=dict(colors=['#1f6feb', '#7c3aed']),
                    textinfo='percent',
                    hoverinfo='label+value'
                )])
                fig_pie.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    showlegend=True,
                    legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
                    font=dict(color='#8b949e'),
                    margin=dict(t=0, b=0, l=0, r=0),
                    height=320
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with v2:
                st.markdown('<div class="section-header">Top Intelligence by Aspect</div>', unsafe_allow_html=True)
                aspect = st.selectbox("Explore Aspect Ranking", ["story", "acting", "direction", "music", "technical_aspects"], index=0)
                
                top_movies_list = make_request(f"/api/admin/analytics/top-aspects?aspect={aspect}&limit=5")
                if top_movies_list:
                    for i, m in enumerate(top_movies_list):
                        score_pct = int(m['score'] * 100)
                        st.markdown(f"""
                            <div style="display: flex; align-items: center; margin-bottom: 12px; background: rgba(255,255,255,0.02); padding: 12px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.05);">
                                <div style="font-size: 1.4rem; font-weight: 850; color: rgba(255,255,255,0.05); margin-right: 15px; min-width: 35px;">0{i+1}</div>
                                <div style="flex-grow: 1;">
                                    <div style="display: flex; justify-content: space-between;">
                                        <span style="font-weight: 700; color: #e0e0e0; font-size: 0.95rem;">{m['title']}</span>
                                        <span style="font-weight: 800; color: #58a6ff;">{score_pct}%</span>
                                    </div>
                                    <div style="height: 6px; background: #30363d; border-radius: 3px; margin-top: 10px; width: 100%; border: 1px solid rgba(255,255,255,0.05);">
                                        <div style="height: 100%; width: {score_pct}%; background: linear-gradient(90deg, #1f6feb, #7c3aed); border-radius: 3px; box-shadow: 0 0 10px rgba(31,111,235,0.2);"></div>
                                    </div>
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No movie data available for this aspect yet.")

        st.markdown('<div class="modern-hr"></div>', unsafe_allow_html=True)
        
        # --- Pulse Monitoring ---
        st.markdown('<div class="section-header">Recent Processing Pulse</div>', unsafe_allow_html=True)
        file_logs = make_request("/api/admin/file-logs?limit=5")
        if file_logs:
            for log in file_logs:
                status_color = "#2ea043" if log['status'] == 'success' else "#f85149"
                bg_color = "rgba(46, 160, 67, 0.03)" if log['status'] == 'success' else "rgba(248, 81, 73, 0.03)"
                st.markdown(f"""
                    <div style="border-left: 4px solid {status_color}; background: {bg_color}; padding: 16px; margin-bottom: 12px; border-radius: 0 12px 12px 0; border: 1px solid rgba(255,255,255,0.02);">
                        <div style="display: flex; justify-content: space-between;">
                            <span style="font-weight: 700; color: #f0f6fc;">{log['file_name']}</span>
                            <span style="font-size: 0.75rem; color: #8b949e; background: #0d1117; padding: 2px 8px; border-radius: 10px;">{log['timestamp'][:19].replace('T', ' ')}</span>
                        </div>
                        <div style="font-size: 0.85rem; color: #8b949e; margin-top: 8px;">
                            Status: <span style="color: {status_color}; font-weight: 700; letter-spacing: 0.05em;">{log['status'].upper()}</span> 
                            <span style="margin: 0 10px; color: #30363d;">|</span> 
                            Attempt: <span style="color: #e0e0e0;">{log['attempt']}</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No recent processing pulse data.")

    # ══════════════════════════════════════════════════════════
    # Tab 2 — Manage Movies
    # ══════════════════════════════════════════════════════════
    with tab2:
        st.subheader("🎬 Movie Management")
        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown('<div class="action-card">', unsafe_allow_html=True)
            st.markdown("#### 🔍 Search & Fetch from TMDB")
            search_query = st.text_input("Find movie by name", placeholder="e.g. Inception", key="tmdb_search_input")
            
            if search_query:
                with st.spinner("Searching TMDB..."):
                    search_results = make_request(f"/api/admin/movies/search?q={search_query}")
                    if search_results and search_results.get("results"):
                        for m in search_results["results"]:
                            c1, c2, c3 = st.columns([1, 4, 1])
                            with c1:
                                if m.get("poster_url"):
                                    st.image(m["poster_url"], width=60)
                            with c2:
                                st.markdown(f"**{m['title']}** ({m.get('release_date', 'N/A')[:4]})")
                                st.caption(f"TMDB ID: {m['tmdb_id']} | Rating: {m.get('vote_average')}")
                            with c3:
                                if m.get("in_database"):
                                    st.button("In DB", key=f"in_db_{m['tmdb_id']}", disabled=True)
                                else:
                                    if st.button("Fetch", key=f"fetch_{m['tmdb_id']}"):
                                        with st.spinner(f"Fetching {m['title']}..."):
                                            res = make_request(f"/api/admin/movies/fetch/{m['tmdb_id']}", method="POST")
                                            if res:
                                                st.success(f"✅ {m['title']} added!")
                                                st.rerun()
                    else:
                        st.info("No matching movies found on TMDB.")
            else:
                st.caption("Enter a movie title to search TMDB live.")
            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="action-card">', unsafe_allow_html=True)
            st.markdown("#### Bulk Popular Fetch")
            page_num = st.number_input("Page Number", min_value=1, value=1, step=1)
            if st.button("Fetch Popular Movies", key="fetch_popular"):
                with st.spinner("Fetching popular movies from TMDB…"):
                    result = make_request(
                        f"/api/admin/movies/fetch-popular?page={page_num}", method="POST"
                    )
                    if result:
                        st.success(
                            f"✅ Fetched: {result.get('fetched')} | Skipped: {result.get('skipped')}"
                        )
                    else:
                        st.error("Failed to fetch popular movies.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### 📋 Existing Movies in Database")
        movies_list = make_request("/api/movies?limit=100")
        if movies_list:
            movies_table_data = [
                {
                    "TMDB ID": str(m["tmdb_id"]),
                    "Title":   m["title"],
                    "Genres":  ", ".join(m.get("genres", [])),
                    "Popularity": m.get("popularity", 0),
                }
                for m in movies_list
            ]
            if movies_table_data:
                st.dataframe(pd.DataFrame(movies_table_data), use_container_width=True)
            else:
                st.info("No movies in database yet.")
        else:
            st.info("No movies available.")

    # ══════════════════════════════════════════════════════════
    # Tab 3 — Process Reviews
    # ══════════════════════════════════════════════════════════
    with tab3:
        st.subheader("🔄 NLP Processing")
        
        # 1. Batch Processing
        st.markdown('<div class="action-card">', unsafe_allow_html=True)
        st.markdown("#### Process All Pending Movies")
        st.write("Analyzes all movies that have reviews but no analysis yet.")
        if st.button("Batch Process All", key="process_all"):
            with st.spinner("Starting batch processing…"):
                result = make_request("/api/admin/movies/process-all", method="POST")
                if result:
                    st.success(f"✅ {result.get('message')}")
                    st.info("Check back in a few minutes.")
                else:
                    st.error("Failed to start processing.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("---")
        
        # 2. Single Movie Processing (Search by Name)
        st.markdown('<div class="action-card">', unsafe_allow_html=True)
        st.markdown("#### Analyze Single Movie")
        st.write("Re-fetch reviews from TMDB and run NLP analysis pipeline.")
        
        # Get list of movies for the dropdown
        movies_db = make_request("/api/movies?limit=200")
        if movies_db:
            movie_options = {f"{m['title']} ({str(m['tmdb_id'])})": m['tmdb_id'] for m in movies_db}
            selected_label = st.selectbox("Select movie to process", options=list(movie_options.keys()))
            selected_tid = movie_options[selected_label]
            
            if st.button("Process & Refresh Reviews", key="process_single"):
                with st.spinner(f"Syncing & analyzing {selected_label}..."):
                    # We pass refresh_reviews=True to the backend
                    result = make_request(
                        f"/api/admin/movies/process/{selected_tid}?refresh_reviews=true", 
                        method="POST"
                    )
                    if result:
                        st.success(f"✅ {result.get('message')}")
                        st.info("Fresh reviews fetched from TMDB and NLP queued.")
                    else:
                        st.error("Processing failed. Ensure movie has reviews on TMDB.")
        else:
            st.warning("No movies found in database. Fetch some first!")
        st.markdown("</div>", unsafe_allow_html=True)

        st.info(
            "**Processing includes:** Sentiment Analysis, Aspect Scores, "
            "Summarization, Named Entity Recognition. "
            "GPU acceleration is used if available."
        )

    # ============================================================
    # Tab 4 - Bulk Review Intelligence
    # ============================================================
    with tab4:
        st.subheader('Bulk Review Intelligence')
        st.markdown(
            'Upload a CSV with **movie_name** and **review** columns. '
            'Processing runs in the **background** -- use the Refresh button '
            'below to load results once the pipeline finishes.'
        )

        # File uploader
        uploaded_file = st.file_uploader(
            'Upload CSV File',
            type=['csv'],
            help='CSV must have columns: movie_name, review',
            key='bulk_csv_uploader',
        )

        # CSV preview
        preview_ok = False
        file_bytes = None
        if uploaded_file is not None:
            file_bytes = uploaded_file.read()
            try:
                import io
                df_preview = pd.read_csv(io.BytesIO(file_bytes))
                cols_lower = [c.lower() for c in df_preview.columns]

                if 'movie_name' not in cols_lower or 'review' not in cols_lower:
                    st.error(f'Need movie_name and review columns. Found: {list(df_preview.columns)}')
                elif df_preview.empty:
                    st.error('The uploaded file contains no rows.')
                else:
                    mc = next((c for c in df_preview.columns if c.lower() == 'movie_name'),
                              df_preview.columns[0])
                    n_movies  = df_preview[mc].nunique()
                    n_reviews = len(df_preview)
                    st.success(f'Valid CSV - {n_movies} movie(s), {n_reviews} reviews.')
                    preview_ok = True
                    ca, cb = st.columns(2)
                    ca.metric('Unique Movies', n_movies)
                    cb.metric('Total Reviews', n_reviews)
                    with st.expander('Preview (first 10 rows)'):
                        st.dataframe(df_preview.head(10), use_container_width=True)
            except Exception as parse_err:
                st.error(f'Failed to parse CSV: {parse_err}')

        # Upload & queue
        if st.button('Upload and Queue Processing', disabled=not preview_ok,
                     key='process_bulk_btn'):
            if preview_ok and file_bytes:
                with st.spinner('Uploading file to backend...'):
                    response = upload_csv(file_bytes, uploaded_file.name)

                if response is None:
                    st.error('Upload failed. Check that the backend is running and you are logged in.')
                elif response.get('status') in ('processing', 'accepted'):
                    fname = response.get('file_name', '')
                    st.success(f'File {fname} uploaded! NLP pipeline queued in the background.')
                    st.info(
                        'Processing may take 2-10 minutes depending on file size.  \n'
                        'Watch the **backend terminal** for live progress logs.  \n'
                        'When done, click **Refresh Results from MongoDB** below.'
                    )
                    st.session_state['last_uploaded_file'] = fname
                else:
                    st.warning(f'Unexpected response: {response}')

        st.markdown('---')

        # Processing logs
        with st.expander('File Processing Logs', expanded=False):
            if st.button('Fetch Logs', key='fetch_logs_btn'):
                logs = make_request('/api/admin/file-logs?limit=20')
                if logs:
                    for entry in logs:
                        status = entry.get('status', '?')
                        icon   = 'OK' if status == 'success' else 'RETRY' if status == 'retry' else 'FAIL'
                        ts     = entry.get('timestamp', '')[:19].replace('T', ' ')
                        fname  = entry.get('file_name', '')
                        att    = entry.get('attempt', 1)
                        st.markdown(f'{ts} **{icon}** | {fname} | attempt {att}')
                        if status == 'failed':
                            err = entry.get('details', {}).get('error', '')
                            if err:
                                st.code(err[:400], language='text')
                else:
                    st.info('No log entries yet. Upload a file first.')

        # Results from MongoDB
        st.subheader('Results from MongoDB')
        st.caption(
            'After the background task finishes, click Refresh to load '
            'processed analyses from the database.'
        )

        rf_col, lmt_col = st.columns([2, 1])
        with rf_col:
            sentiment_filter = st.selectbox(
                'Filter by Sentiment',
                ['All', 'Positive', 'Neutral', 'Negative'],
                key='sentiment_filter',
            )
        with lmt_col:
            result_limit = st.number_input(
                'Max Results', min_value=1, max_value=200, value=50,
                key='result_limit',
            )

        if st.button('Refresh Results from MongoDB', key='refresh_results_btn'):
            qs = f'?limit={result_limit}'
            if sentiment_filter != 'All':
                qs += f'&overall_sentiment={sentiment_filter}'
            db_data = make_request(f'/api/admin/bulk-analyses{qs}')
            if db_data is None:
                st.error('Could not reach backend.')
            elif len(db_data) == 0:
                st.info(
                    'No results yet. Background task may still be running. '
                    'Check backend terminal and try again in a minute.'
                )
            else:
                st.success(f'Loaded {len(db_data)} record(s) from MongoDB.')
                st.session_state['bulk_results'] = {r['movie_name']: r for r in db_data}

        # Display results
        if st.session_state.get('bulk_results'):
            results = st.session_state['bulk_results']
            st.markdown('---')
            st.subheader(f'Analysis Results - {len(results)} Movie(s)')

            all_sentiments = [v.get('overall_sentiment', 'Neutral') for v in results.values()]
            sent_counts = {
                'Positive': all_sentiments.count('Positive'),
                'Neutral':  all_sentiments.count('Neutral'),
                'Negative': all_sentiments.count('Negative'),
            }
            c1, c2, c3 = st.columns(3)
            c1.metric('Positive Movies', sent_counts['Positive'])
            c2.metric('Neutral Movies',  sent_counts['Neutral'])
            c3.metric('Negative Movies', sent_counts['Negative'])
            st.markdown('---')

            sorted_movies = sorted(
                results.items(),
                key=lambda x: x[1].get('sentiment_distribution', {}).get('positive', 0),
                reverse=True,
            )
            for card_idx, (movie_name, movie_data) in enumerate(sorted_movies):
                render_movie_card(movie_name, movie_data, movie_idx=card_idx)

        elif uploaded_file is None:
            st.markdown('---')
            st.info('Upload a CSV with movie_name and review columns to get started.')

    # ══════════════════════════════════════════════════════════
    # Tab 5 — Users
    # ══════════════════════════════════════════════════════════
    with tab5:
        st.subheader("👥 User Management")
        st.markdown('<div class="action-card">', unsafe_allow_html=True)
        st.markdown("#### Grant Admin Access")
        username_to_promote = st.text_input("Username")
        if st.button("Make Admin", key="make_admin_btn"):
            if username_to_promote:
                result = make_request(
                    f"/api/admin/users/make-admin/{username_to_promote}", method="POST"
                )
                if result:
                    st.success(f"✅ {result.get('message')}")
                else:
                    st.error("Failed. Check if user exists.")
            else:
                st.warning("Please enter a username.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.info(
            "**Admin Privileges:** Fetch movies from TMDB · Process reviews with NLP · "
            "View analytics · Bulk-upload CSV reviews · Manage other users"
        )


if __name__ == "__main__":
    main()
