"""
Watched Movies List — OTT Review Intelligence System
===================================================
A page summarizing the user's watched movies and watch count.
"""

import streamlit as st
import requests
import sys

sys.path.append("..")

API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="My Watched Movies",
    page_icon="🎬",
    layout="wide",
)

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
.watched-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-left: 5px solid #2ea043;
    border-radius: 20px;
    padding: 1.8rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    transition: all 0.3s ease;
}
.watched-card:hover {
    transform: translateX(5px);
    border-color: #2ea043;
}

.count-badge {
    display: inline-block;
    background: rgba(46, 160, 67, 0.15);
    color: #3fb950;
    font-size: 0.85rem;
    font-weight: 700;
    padding: 6px 14px;
    border-radius: 30px;
    margin-top: 12px;
    border: 1px solid rgba(46, 160, 67, 0.2);
}

h1 { 
    color: #ffffff !important;
    font-weight: 800 !important;
    letter-spacing: -0.01em !important;
}
h3 { color: #f0f6fc !important; margin-bottom: 0.2rem; }
hr { border-color: #30363d; }
</style>
""",
    unsafe_allow_html=True,
)

def make_request(endpoint, method="GET", data=None):
    url = f"{API_BASE_URL}{endpoint}"
    headers = {}
    if st.session_state.get("token"):
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    try:
        r = requests.request(method, url, headers=headers, json=data, timeout=30)
        if r.status_code in (200, 201):
            return r.json()
        return None
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        return None


def display_watched_card(movie: dict):
    title = movie.get("title", "Unknown Title")
    genres = ", ".join(movie.get("genres", [])) or "—"
    rating = movie.get("vote_average", "N/A")
    count = movie.get("watch_count", 0)
    poster_url = movie.get("poster_url")

    st.markdown('<div class="watched-card">', unsafe_allow_html=True)
    img_col, info_col, action_col = st.columns([1, 4, 1], gap="medium")

    with img_col:
        if poster_url:
            st.image(poster_url, use_container_width=True)
        else:
            st.image(
                "https://placehold.co/300x450/161b22/8b949e?text=No+Poster",
                use_container_width=True,
            )

    with info_col:
        st.markdown(f"### {title}")
        st.write(f"🎭 **Genres:** {genres}")
        if rating:
            st.write(f"⭐ **TMDB Rating:** {rating}")
        st.markdown(f'<div class="count-badge">✅ Watched {count} time(s)</div>', unsafe_allow_html=True)
        
    with action_col:
        st.markdown("<br><br>", unsafe_allow_html=True)
        # Use string MongoDB id if available, fallback to tmdb_id
        movie_id_to_use = movie.get("id") or movie.get("tmdb_id")
        if st.button("❌ Remove", key=f"remove_{movie_id_to_use}"):
            if movie_id_to_use:
                res = make_request(f"/api/movies/watched/{movie_id_to_use}", method="DELETE")
                if res:
                    st.success("Removed from watched list!")
                    st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

def main():
    st.title("🍿 My Watched List")

    if not st.session_state.get("token"):
        st.warning("Please login from the main page to view your watched list.")
        return

    with st.spinner("Loading your watched movies..."):
        watched_movies = make_request("/api/movies/watched")

    if watched_movies is None:
        st.error("Failed to load watched movies. Check backend connection.")
        return

    if not watched_movies:
        st.info("You haven't marked any movies as watched yet!")
    else:
        st.write(f"You have watched **{len(watched_movies)}** unique movies.")
        st.markdown("---")
        for m in watched_movies:
            display_watched_card(m)

if __name__ == "__main__":
    main()
