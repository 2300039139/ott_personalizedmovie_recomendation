import streamlit as st
import requests
from datetime import timedelta

# API Configuration
API_BASE_URL = "http://localhost:8000"

# Page config
st.set_page_config(
    page_title="OTT Review Intelligence",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    /* ── Global Dark Theme ── */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0d1117 !important;
        color: #e0e0e0 !important;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    [data-testid="stSidebar"] {
        background-color: #161b22 !important;
        border-right: 1px solid #30363d;
    }

    /* ── Main Container ── */
    .main {
        padding: 3rem;
        max-width: 1200px;
        margin: 0 auto;
    }

    /* ── Buttons ── */
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #1f6feb 0%, #7c3aed 100%);
        color: white;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        border: none;
        font-weight: 700;
        letter-spacing: 0.05em;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(31,111,235,0.2);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(31,111,235,0.4);
        border: none;
        color: white;
        background: linear-gradient(90deg, #2ea043 0%, #1f6feb 100%);
    }

    /* ── Landing Page Cards ── */
    .feature-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
        height: 100%;
    }
    .feature-card:hover {
        border-color: #1f6feb;
        transform: translateY(-5px);
    }
    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 1rem;
        display: block;
    }

    /* ── Branding ── */
    .brand-container {
        padding: 1.5rem 0;
        text-align: center;
    }
    .brand-title {
        color: #1f6feb;
        font-size: 1.8rem;
        font-weight: 800;
        margin-bottom: 0;
        letter-spacing: -0.02em;
    }
    .brand-subtitle {
        color: #8b949e;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.2em;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 45px;
        background-color: #161b22;
        border-radius: 8px 8px 0 0;
        padding: 0 24px;
        color: #8b949e;
        border: 1px solid #30363d;
        border-bottom: none;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f6feb !important;
        color: white !important;
        font-weight: 700;
    }

    /* ── Inputs ── */
    .stTextInput>div>div>input {
        background-color: #0d1117 !important;
        color: white !important;
        border: 1px solid #30363d !important;
        border-radius: 8px !important;
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if 'token' not in st.session_state:
    st.session_state.token = None
if 'username' not in st.session_state:
    st.session_state.username = None
if 'is_admin' not in st.session_state:
    st.session_state.is_admin = False

def make_request(endpoint, method="GET", data=None, auth_required=True):
    """Make API request with graceful error handling"""
    url = f"{API_BASE_URL}{endpoint}"
    headers = {}
    
    if auth_required and st.session_state.token:
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    
    try:
        if method == "GET":
            response = requests.get(url, headers=headers)
        elif method == "POST":
            response = requests.post(url, json=data, headers=headers)
        elif method == "PUT":
            response = requests.put(url, json=data, headers=headers)
        elif method == "DELETE":
            response = requests.delete(url, headers=headers)
        
        # Success codes
        if response.status_code in (200, 201):
            return response.json()
            
        # Specific handling for "No Data" states (404 on list endpoints)
        if response.status_code == 404:
            # If it's a list endpoint, we often want an empty list instead of None
            if any(x in endpoint for x in ["recommendations", "movies", "logs", "analyses"]):
                return []
            return None
            
        # Actual errors
        st.error(f"📡 API Error {response.status_code}: {response.text}")
        return None
        
    except Exception as e:
        st.error(f"❌ Connection Failed: {str(e)}")
        return None

def login(username, password):
    """Login user"""
    response = requests.post(
        f"{API_BASE_URL}/api/auth/login",
        data={"username": username, "password": password}
    )
    
    if response.status_code == 200:
        data = response.json()
        st.session_state.token = data["access_token"]
        st.session_state.username = username
        
        # Get user info to check if admin
        user_info = make_request("/api/auth/me")
        if user_info:
            st.session_state.is_admin = user_info.get("is_admin", False)
        
        return True
    else:
        st.error("Invalid username or password")
        return False

def signup(username, password, preferences):
    """Signup new user"""
    data = {
        "username": username,
        "password": password,
        "preferences": preferences
    }
    
    response = requests.post(f"{API_BASE_URL}/api/auth/signup", json=data)
    
    if response.status_code == 200:
        data = response.json()
        st.session_state.token = data["access_token"]
        st.session_state.username = username
        st.session_state.is_admin = False
        return True
    else:
        st.error(f"Signup failed: {response.text}")
        return False

def logout():
    """Logout user"""
    st.session_state.token = None
    st.session_state.username = None
    st.session_state.is_admin = False

# Main app
def main():
    # ── Sidebar Branding & Auth ──
    with st.sidebar:
        if st.session_state.token:
            st.markdown(f"""
                <div style="text-align: center; padding: 10px; background: #1f6feb11; border-radius: 8px; margin-bottom: 20px;">
                    <span style="color: #8b949e; font-size: 0.8rem;">Logged in as</span><br>
                    <span style="color: #e0e0e0; font-weight: 700;">{st.session_state.username}</span>
                </div>
            """, unsafe_allow_html=True)
            
            if st.button("🚪 Logout"):
                logout()
                st.rerun()

    # ── Main Content Area ──
    if not st.session_state.token:
        st.markdown("""
            <div style="text-align: center; padding: 4rem 0 2rem 0;">
                <h1 style="font-size: 3.5rem; background: linear-gradient(90deg, #1f6feb, #7c3aed); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                    Next-Gen Movie Discovery
                </h1>
                <p style="font-size: 1.2rem; color: #8b949e; max-width: 700px; margin: 0 auto;">
                    We analyze thousands of reviews to give you personalized recommendations, 
                    deep insights, and sentiment analysis for your next binge-watch.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        # Login/Signup tabs
        tab1, tab2 = st.tabs(["[ 🔐 Member Login ]", "[ ✨ Create Account ]"])
        
        with tab1:
            col_l, col_r = st.columns([1, 1])
            with col_l:
                st.subheader("Login to your account")
                login_username = st.text_input("Username", key="login_username", placeholder="e.g. cinephile88")
                login_password = st.text_input("Password", type="password", key="login_password", placeholder="••••••••")
                
                if st.button("Login"):
                    if login(login_username, login_password):
                        st.success("Welcome back!")
                        st.rerun()
            with col_r:
                st.markdown("""
                    <div style="padding: 20px; background: rgba(31, 111, 235, 0.05); border-radius: 12px; height: 100%;">
                        <h4>Why join?</h4>
                        <ul style="color: #8b949e;">
                            <li>Personalized AI recommendations</li>
                            <li>Detailed sentiment analysis</li>
                            <li>Aspect-based movie scores</li>
                            <li>Track your watch history</li>
                        </ul>
                    </div>
                """, unsafe_allow_html=True)
        
        with tab2:
            st.subheader("Start your cinematic journey")
            signup_username = st.text_input("Pick a Username", key="signup_username")
            signup_password = st.text_input("Create a Password", type="password", key="signup_password")
            
            st.markdown("#### Meta Preferences")
            col1, col2, col2a = st.columns([2, 1, 1])
            with col1:
                genres = st.multiselect(
                    "Favorite Genres",
                    ["Action", "Comedy", "Drama", "Thriller", "Horror", "Romance", 
                     "Sci-Fi", "Fantasy", "Animation", "Documentary"],
                    key="signup_genres"
                )
            with col2:
                language = st.selectbox("Preferred Language", ["English", "Hindi", "Dubbed"], key="signup_lang")
            with col2a:
                st.markdown("<br>", unsafe_allow_html=True) # alignment
                is_18_plus = st.checkbox("I am 18+", key="signup_18plus")
            
            st.markdown("#### What matters most in a movie?")
            col3, col4, col5, col6, col7 = st.columns(5)
            with col3: story_pref = st.slider("Story", 0, 100, 70, format="%d%%", key="story_pref") / 100.0
            with col4: acting_pref = st.slider("Acting", 0, 100, 60, format="%d%%", key="acting_pref") / 100.0
            with col5: direction_pref = st.slider("Direction", 0, 100, 50, format="%d%%", key="direction_pref") / 100.0
            with col6: music_pref = st.slider("Music", 0, 100, 50, format="%d%%", key="music_pref") / 100.0
            with col7: tech_pref = st.slider("Tech", 0, 100, 50, format="%d%%", key="tech_pref") / 100.0
            
            if st.button("Sign Up Now", key="signup_btn"):
                preferences = {
                    "genres": genres,
                    "language": language,
                    "is_18_plus": is_18_plus,
                    "preferred_aspects": {
                        "story": story_pref,
                        "acting": acting_pref,
                        "direction": direction_pref,
                        "music": music_pref,
                        "technical_aspects": tech_pref
                    }
                }
                if signup(signup_username, signup_password, preferences):
                    st.success("Account created successfully!")
                    st.rerun()

        # Feature Grid
        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown("""
                <div class="feature-card">
                    <span class="feature-icon">🧠</span>
                    <h4>AI Intelligence</h4>
                    <p style="color: #8b949e; font-size: 0.9rem;">Advanced NLP models summarize thousands of reviews into bite-sized insights.</p>
                </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown("""
                <div class="feature-card">
                    <span class="feature-icon">🎯</span>
                    <h4>Personalized</h4>
                    <p style="color: #8b949e; font-size: 0.9rem;">Tailored scores based on your preference for acting, story, or music.</p>
                </div>
            """, unsafe_allow_html=True)
        with m3:
            st.markdown("""
                <div class="feature-card">
                    <span class="feature-icon">🌐</span>
                    <h4>Multi-Lingual</h4>
                    <p style="color: #8b949e; font-size: 0.9rem;">Supporting English, Hindi, and Hinglish reviews for a global perspective.</p>
                </div>
            """, unsafe_allow_html=True)
    
    else:
        # ── Welcome Hub for Logged-in Users ──
        st.markdown(f"""
            <div style="text-align: center; padding: 3rem 0;">
                <h1 style="font-size: 3rem; background: linear-gradient(90deg, #1f6feb, #7c3aed); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                    Welcome back, {st.session_state.username}!
                </h1>
                <p style="font-size: 1.2rem; color: #8b949e; margin-bottom: 2.5rem;">
                    Your intelligent movie companion is ready. Use the sidebar to explore.
                </p>
            </div>
            
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 2rem; max-width: 800px; margin: 0 auto;">
                <div class="feature-card">
                    <span class="feature-icon">🎬</span>
                    <h4>Discover</h4>
                    <p style="color: #8b949e; font-size: 0.9rem;">View your personalized AI recommendations and sentiment analysis.</p>
                </div>
                <div class="feature-card">
                    <span class="feature-icon">🍿</span>
                    <h4>My Library</h4>
                    <p style="color: #8b949e; font-size: 0.9rem;">Track your watched movies and manage your preferences.</p>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        if st.session_state.is_admin:
            st.markdown("""
                <div style="margin-top: 2rem; padding: 1.5rem; background: rgba(31, 111, 235, 0.1); border: 1px solid #1f6feb; border-radius: 12px; text-align: center;">
                    <h4 style="color: #58a6ff; margin-bottom: 0.5rem;">🛡️ Admin Access</h4>
                    <p style="color: #8b949e; font-size: 0.9rem; margin: 0;">You have access to the Admin Panel for movie management and bulk processing.</p>
                </div>
            """, unsafe_allow_html=True)
        
        st.info("👈 Use the navigation menu in the sidebar to switch between pages.")

if __name__ == "__main__":
    main()
