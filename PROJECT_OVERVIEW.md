# 🎬 OTT Review Intelligence — Project Overview

> **Learnathon V2.0 | KLU Project**
> A full-stack AI-powered OTT movie recommendation system that uses multilingual NLP to analyze user reviews and deliver personalized recommendations.

---

## 📌 Table of Contents

1. [Project Purpose](#1-project-purpose)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Technology Stack](#3-technology-stack)
4. [Directory Structure](#4-directory-structure)
5. [Backend — Deep Dive](#5-backend--deep-dive)
   - [Entry Point & Configuration](#51-entry-point--configuration)
   - [Database Layer](#52-database-layer)
   - [Data Models](#53-data-models)
   - [API Routes](#54-api-routes)
   - [Services (Business Logic)](#55-services-business-logic)
   - [Utilities](#56-utilities)
6. [Frontend — Deep Dive](#6-frontend--deep-dive)
7. [Data & Request Flow](#7-data--request-flow)
8. [Authentication Flow](#8-authentication-flow)
9. [NLP Processing Pipeline](#9-nlp-processing-pipeline)
10. [Recommendation Engine](#10-recommendation-engine)
11. [Admin Workflow](#11-admin-workflow)
12. [Environment Configuration](#12-environment-configuration)
13. [How to Run](#13-how-to-run)
14. [File-by-File Reference](#14-file-by-file-reference)

---

## 1. Project Purpose

**OTT Review Intelligence** is a platform that:

- **Fetches** movie data (details + user reviews) from [The Movie Database (TMDB)](https://www.themoviedb.org/) API.
- **Analyzes** those reviews using transformer-based NLP models (multilingual sentiment analysis, text summarization, named entity recognition).
- **Stores** movies, reviews, and NLP analysis results in a **local MongoDB** database.
- **Recommends** movies to users based on a hybrid scoring formula that considers their genre preferences, aspect preferences (story, acting, music, pacing), sentiment, and movie popularity.
- Provides two separate dashboards: one for **regular users** (see recommendations, mark watched) and one for **admins** (fetch movies, run NLP, view analytics).

---

## 2. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        USER BROWSER                         │
│                                                             │
│   ┌────────────────────────────────────────────────────┐   │
│   │             FRONTEND  (Streamlit — Port 8501)       │   │
│   │                                                     │   │
│   │  app.py          ← Login / Signup / Navigation      │   │
│   │  pages/                                             │   │
│   │    1_user_dashboard.py  ← View Recommendations      │   │
│   │    2_admin_dashboard.py ← Admin Controls            │   │
│   └──────────────────────┬─────────────────────────────┘   │
└─────────────────────────-│──────────────────────────────────┘
                           │ HTTP REST  (Bearer Token)
                           ▼
┌──────────────────────────────────────────────────────────────┐
│              BACKEND  (FastAPI — Port 8000)                   │
│                                                              │
│   main.py  →  4 Routers                                      │
│                                                              │
│   /api/auth/*          /api/movies/*                         │
│   /api/admin/*         /api/recommendations/*                │
│                                                              │
│   ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│   │ TMDBService  │  │ NLPProcessor │  │ Recommend-   │      │
│   │ (External    │  │ (Transformer │  │ ationEngine  │      │
│   │  API calls)  │  │  Models)     │  │ (Scoring)    │      │
│   └──────┬───────┘  └──────┬───────┘  └──────┬───────┘      │
└──────────│─────────────────│─────────────────│───────────────┘
           │                 │                 │
           ▼                 ▼                 ▼
┌──────────────────────────────────────────────────────────────┐
│       DATABASE  (MongoDB — Local — Port 27017)               │
│                                                              │
│   Database: ott_review_intelligence                          │
│   ├── Collection: users                                      │
│   └── Collection: movies                                     │
└──────────────────────────────────────────────────────────────┘
           ▲
           │ (on admin trigger)
┌──────────────────────────────────────────────────────────────┐
│           EXTERNAL API: TMDB  (themoviedb.org)               │
│   - Movie details (title, genres, overview, poster, etc.)   │
│   - Movie reviews (author, content, rating)                  │
│   - Popular movie listings                                    │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. Technology Stack

| Layer | Technology | Version | Purpose |
|---|---|---|---|
| Backend Framework | **FastAPI** | 0.115.6 | REST API server |
| ASGI Server | **Uvicorn** | 0.34.0 | Running FastAPI |
| Database | **MongoDB** (pymongo) | 4.10.1 | Data persistence |
| Config Management | **Pydantic Settings** | 2.7.1 | Typed env config |
| Authentication | **JWT** (python-jose) + **bcrypt** | - | Secure auth |
| NLP — Sentiment | **cardiffnlp/twitter-xlm-roberta-base-sentiment** | HuggingFace | Multilingual sentiment |
| NLP — Summarization | **facebook/bart-large-cnn** | HuggingFace | Review summarization |
| NLP — NER | Regex + (spaCy in requirements) | - | Entity extraction |
| ML Framework | **PyTorch** | 2.5.1 | Model backend |
| Transformers | **HuggingFace Transformers** | 4.47.1 | Model pipeline |
| External Data | **TMDB API** | REST | Movie data & reviews |
| Frontend | **Streamlit** | latest | Interactive web UI |
| Visualization | **Plotly / Plotly Express** | latest | Admin charts |
| Data Processing | **Pandas + NumPy** | - | Data manipulation |

---

## 4. Directory Structure

```
ott-review-intelligence/
│
├── .env                        ← Environment variables (secrets, API keys)
├── .env.example                ← Template for .env setup
├── .gitignore                  ← Git ignore rules
├── start.bat                   ← Windows launcher script (menu-driven)
├── create_admin.py             ← CLI script to create first admin user
├── make_admin.py               ← CLI script to promote existing user to admin
├── quick_check.py              ← Quick connectivity check script
├── verify_setup.py             ← Full setup verification script
│
├── README.md                   ← Project readme
├── DOCUMENTATION.md            ← Detailed docs
├── API_REFERENCE.md            ← API endpoint reference
├── SETUP_GUIDE.md              ← Step-by-step setup
├── PROJECT_SUMMARY.md          ← Project summary
├── PROJECT_OVERVIEW.md         ← ← THIS FILE
│
├── backend/                    ← FastAPI backend
│   ├── requirements.txt        ← Backend Python dependencies
│   └── app/
│       ├── __init__.py         ← Package init
│       ├── main.py             ← FastAPI app entry point
│       ├── config.py           ← Settings from .env
│       ├── database.py         ← MongoDB connection & collections
│       │
│       ├── models/             ← Pydantic data models
│       │   ├── __init__.py
│       │   ├── user.py         ← User, UserPreferences, Token models
│       │   └── movie.py        ← Movie, Review, MovieAnalysis models
│       │
│       ├── routes/             ← API route handlers
│       │   ├── __init__.py
│       │   ├── auth.py         ← /api/auth/* (signup, login, me, preferences)
│       │   ├── movies.py       ← /api/movies/* (list, get, search, watched)
│       │   ├── admin.py        ← /api/admin/* (fetch, process, analytics)
│       │   └── recommendations.py ← /api/recommendations/* (personalized, trending, genre)
│       │
│       ├── services/           ← Business logic / external integrations
│       │   ├── __init__.py
│       │   ├── tmdb_service.py       ← TMDB API client
│       │   ├── nlp_processor.py      ← NLP analysis (sentiment, summarization, NER)
│       │   └── recommendation_engine.py ← Hybrid recommendation scoring
│       │
│       └── utils/              ← Shared utility functions
│           ├── __init__.py
│           └── security.py     ← Password hashing, JWT creation/verification
│
└── frontend/                   ← Streamlit frontend
    ├── requirements.txt        ← Frontend Python dependencies
    ├── app.py                  ← Main app — Login/Signup/Navigation
    └── pages/
        ├── 1_user_dashboard.py ← User recommendation dashboard
        └── 2_admin_dashboard.py ← Admin management dashboard
```

---

## 5. Backend — Deep Dive

### 5.1 Entry Point & Configuration

#### `backend/app/main.py`
The FastAPI app entry point. Responsibilities:
- Creates the `FastAPI` app instance with title, description, version.
- Adds **CORS middleware** (allows all origins — `*` — useful for development).
- **Registers all 4 routers**: `auth`, `movies`, `admin`, `recommendations`.
- Defines a **startup event** that calls `initialize_database()` to create MongoDB indexes on server boot.
- Exposes two utility endpoints:
  - `GET /` → Returns API info (name, version, docs link, status).
  - `GET /health` → Returns `{"status": "healthy"}`.

```
Key imports: FastAPI, CORSMiddleware, all routers, initialize_database
Start command: uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
Interactive API Docs: http://localhost:8000/docs
```

---

#### `backend/app/config.py`
Reads environment variables using **Pydantic Settings** (`BaseSettings`). All values come from `.env` file (loaded via `python-dotenv`).

| Setting | Default | Purpose |
|---|---|---|
| `mongodb_url` | `mongodb://localhost:27017` | MongoDB connection string |
| `database_name` | `ott_review_intelligence` | MongoDB database name |
| `tmdb_api_key` | *(empty)* | TMDB API authentication key |
| `tmdb_base_url` | `https://api.themoviedb.org/3` | TMDB base URL |
| `secret_key` | `your-secret-key-...` | JWT signing secret |
| `algorithm` | `HS256` | JWT signing algorithm |
| `access_token_expire_minutes` | `30` | JWT token lifetime |
| `debug` | `True` | Enables FastAPI debug mode |

A global `settings` singleton is exported and imported by all modules.

---

### 5.2 Database Layer

#### `backend/app/database.py`
Initializes MongoDB connection using `pymongo.MongoClient`.

- **Connection**: `MongoClient(settings.mongodb_url)` → points to `ott_review_intelligence` database.
- **Collections**:
  - `users_collection` → stores user documents.
  - `movies_collection` → stores movie + review + analysis documents.
- **`initialize_database()`**: Creates indexes at startup:
  - `users.username` → **unique** (prevents duplicate usernames).
  - `movies.tmdb_id` → **unique** (prevents duplicate movies).
  - `movies.genres` → for genre-based querying.
  - `movies.popularity` → for sorting by popularity.
- **`get_database()`**: FastAPI dependency that returns the `db` object.

---

### 5.3 Data Models

All models use **Pydantic v2** for validation and serialization.

#### `backend/app/models/user.py`

| Model | Fields | Purpose |
|---|---|---|
| `UserPreferences` | `genres`, `preferred_aspects`, `language`, `min_sentiment_score` | Stores what user likes |
| `UserSignup` | `username`, `password`, `preferences` | Request body for signup |
| `UserLogin` | `username`, `password` | Request body for login |
| `User` | `username`, `password_hash`, `preferences`, `watched_movies`, `created_at`, `is_admin` | Full user DB document |
| `Token` | `access_token`, `token_type` | JWT response |
| `TokenData` | `username` | Decoded token payload |

#### `backend/app/models/movie.py`

| Model | Fields | Purpose |
|---|---|---|
| `Review` | `author`, `content`, `rating`, `created_at` | Single movie review |
| `AspectScores` | `story`, `acting`, `music`, `pacing` | NLP aspect-level scores (0–1) |
| `SentimentDistribution` | `positive`, `neutral`, `negative` | Overall sentiment split |
| `NamedEntities` | `actors`, `titles` | NER results |
| `MovieAnalysis` | `aspect_scores`, `summary`, `sentiment_distribution`, `ner_entities`, `processed_at` | Complete NLP output |
| `Movie` | `tmdb_id`, `title`, `genres`, `popularity`, `reviews`, `analysis`, ... | Full movie DB document |
| `MovieCreate` | `tmdb_id` | Minimal request to add a movie |
| `MovieResponse` | Subset of Movie fields | API response shape |
| `RecommendationResponse` | `movie` (MovieResponse) + `recommendation_score` | Recommendation API response |

---

### 5.4 API Routes

#### `backend/app/routes/auth.py` → Prefix: `/api/auth`

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/signup` | ❌ Public | Register new user. Hashes password with bcrypt. Returns JWT. |
| `POST` | `/login` | ❌ Public | Login via username/password (OAuth2 form). Verifies bcrypt hash. Returns JWT. |
| `GET` | `/me` | ✅ JWT | Returns current user info (excludes password hash). |
| `PUT` | `/preferences` | ✅ JWT | Update user preferences (genres, aspect weights, language). |

**Flow**: Signup → hash password → insert into MongoDB → create JWT → return token.

---

#### `backend/app/routes/movies.py` → Prefix: `/api/movies`

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/` | ✅ JWT | List all movies (paginated via `skip` + `limit`). |
| `GET` | `/{tmdb_id}` | ✅ JWT | Get single movie details by TMDB ID. |
| `POST` | `/watched/{tmdb_id}` | ✅ JWT | Mark a movie as watched (added to user's `watched_movies` list, uses `$addToSet`). |
| `DELETE` | `/watched/{tmdb_id}` | ✅ JWT | Remove a movie from watched list. |
| `GET` | `/search/query?q=` | ✅ JWT | Search movies by title (case-insensitive regex). |

---

#### `backend/app/routes/admin.py` → Prefix: `/api/admin`

All endpoints require **admin role** (verified by `verify_admin` dependency).

| Method | Path | Description |
|---|---|---|
| `POST` | `/movies/fetch/{tmdb_id}` | Fetch single movie details + reviews from TMDB and store in MongoDB. |
| `POST` | `/movies/fetch-popular?page=` | Fetch up to 10 popular movies per page from TMDB. |
| `POST` | `/movies/process/{tmdb_id}` | Trigger NLP processing for a single movie's reviews (background task). |
| `POST` | `/movies/process-all` | Trigger NLP processing for all movies missing analysis (background tasks). |
| `GET` | `/analytics/overview` | Returns total movies, processed count, unprocessed count, total reviews. |
| `GET` | `/analytics/top-aspects?aspect=&limit=` | Returns top N movies sorted by a specific aspect score. |
| `POST` | `/users/make-admin/{username}` | Promotes a user to admin role. |

**Background tasks**: NLP processing is long-running, so FastAPI `BackgroundTasks` are used — the API returns immediately while processing continues in the background.

---

#### `backend/app/routes/recommendations.py` → Prefix: `/api/recommendations`

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/?limit=` | ✅ JWT | Personalized recommendations based on user preferences. |
| `GET` | `/by-genre/{genre}?limit=` | ✅ JWT | Recommendations filtered to a specific genre. |
| `GET` | `/trending?limit=` | ✅ JWT | Top 50 most popular movies, personalized-scored. |

All endpoints:
1. Load current user's preferences and watched list from MongoDB.
2. Fetch relevant movies from MongoDB (only those with `analysis != null`).
3. Pass to `RecommendationEngine.get_recommendations()`.
4. Return sorted `RecommendationResponse` list.

---

### 5.5 Services (Business Logic)

#### `backend/app/services/tmdb_service.py` — `TMDBService` class

A client for the TMDB REST API. Singleton exported as `tmdb_service`.

| Method | TMDB Endpoint | Returns |
|---|---|---|
| `get_movie_details(tmdb_id)` | `GET /movie/{id}` | Full movie metadata dict |
| `get_movie_reviews(tmdb_id)` | `GET /movie/{id}/reviews` | List of `Review` objects (max 10) |
| `search_movies(query, page)` | `GET /search/movie` | List of movie dicts |
| `get_popular_movies(page)` | `GET /movie/popular` | List of movie dicts |
| `get_genre_list()` | `GET /genre/movie/list` | `{id: genre_name}` dict |

All requests use `_make_request()` which appends `api_key` param and calls `requests.get()`.

---

#### `backend/app/services/nlp_processor.py` — `NLPProcessor` class

The core AI brain of the system. Uses HuggingFace Transformers. Singleton via `get_nlp_processor()` (lazy-loaded).

**Models loaded on first use:**

| Model | HuggingFace ID | Purpose |
|---|---|---|
| Sentiment | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | Multilingual (English + Hindi) sentiment analysis |
| Summarizer | `facebook/bart-large-cnn` | Abstractive text summarization |

**Key Methods:**

| Method | Input | Output | Description |
|---|---|---|---|
| `_clean_text(text)` | Raw review string | Cleaned string | Strips URLs, HTML tags |
| `_analyze_sentiment(text)` | Text string | `{positive, neutral, negative}` floats | Runs XLM-RoBERTa model, maps label to 3-way dict |
| `_extract_aspect_scores(reviews)` | `List[Review]` | `AspectScores` | Keyword-based aspect extraction, runs sentiment on matched sentences, normalizes to [0,1] |
| `_calculate_overall_sentiment(reviews)` | `List[Review]` | `SentimentDistribution` | Averages sentiment across all reviews |
| `_generate_summary(reviews)` | `List[Review]` | Summary string | Combines up to 5 review texts, runs BART summarizer |
| `_extract_named_entities(reviews)` | `List[Review]` | `NamedEntities` | Regex for capitalized proper nouns; top 10 by frequency |
| `process_reviews(reviews)` | `List[Review]` | `MovieAnalysis` | **Master method**: runs all 4 above in sequence |

**Aspect keywords (multilingual):**
```python
{
  "story":  ["story", "plot", "narrative", "storyline", "कहानी", "कथा"],
  "acting": ["acting", "performance", "actor", "actress", "अभिनय", "एक्टिंग"],
  "music":  ["music", "song", "soundtrack", "bgm", "background score", "संगीत", "गाना"],
  "pacing": ["pacing", "pace", "slow", "fast", "boring", "engaging", "गति"]
}
```

**GPU support**: Uses `torch.cuda.is_available()` — automatically uses GPU if available, otherwise CPU.

---

#### `backend/app/services/recommendation_engine.py` — `RecommendationEngine` class

A **hybrid content-based + sentiment-aware** recommendation engine. Singleton exported as `recommendation_engine`.

**Scoring Formula:**

```
Final Score = (0.4 × Genre Match) + (0.3 × Aspect Match) + (0.2 × Sentiment Score) + (0.1 × Popularity)
```

| Component | Method | Calculation |
|---|---|---|
| **Genre Match** (40%) | `_calculate_genre_match()` | Jaccard similarity between movie genres and user preferred genres |
| **Aspect Match** (30%) | `_calculate_aspect_match()` | Weighted dot product of movie aspect scores vs. user aspect preferences |
| **Sentiment Score** (20%) | `_calculate_sentiment_score()` | `positive - (negative × 0.5)`, normalized to [0,1] |
| **Popularity** (10%) | `_normalize_popularity()` | `min(1.0, popularity / 1000)` |

**`get_recommendations()` flow:**
1. Filter out already-watched movies.
2. Score each remaining movie.
3. Filter out movies below `min_sentiment_score`.
4. Sort descending by score.
5. Return top N as `RecommendationResponse` list.

---

### 5.6 Utilities

#### `backend/app/utils/security.py`

All authentication and security logic.

| Function | Description |
|---|---|
| `get_password_hash(password)` | Generates bcrypt salt + hash. Truncates to 72 bytes (bcrypt limit). Returns string. |
| `verify_password(plain, hashed)` | Compares plain text vs stored bcrypt hash with `bcrypt.checkpw()`. |
| `create_access_token(data, expires_delta)` | Encodes `{sub: username, exp: ...}` as JWT using `HS256` + secret key. |
| `verify_token(token, exception)` | Decodes JWT, extracts `sub` (username), returns `TokenData`. |
| `get_current_user(token)` | FastAPI dependency — extracts Bearer token from `Authorization` header, calls `verify_token`, returns `username`. |

The `oauth2_scheme` is `OAuth2PasswordBearer(tokenUrl="/api/auth/login")` — used for Swagger UI "Authorize" button.

---

## 6. Frontend — Deep Dive

The frontend is a **Streamlit multi-page app**. All pages share session state (`st.session_state`) for the JWT token, username, and admin flag.

### `frontend/app.py` — Main Landing Page (Port 8501)

**Purpose**: Authentication gateway and main navigation hub.

**Functions:**

| Function | Description |
|---|---|
| `make_request(endpoint, method, data, auth_required)` | Generic HTTP utility using `requests`. Attaches Bearer token header if logged in. |
| `login(username, password)` | POSTs to `/api/auth/login` (form-encoded). Stores token + username. Fetches user info to check `is_admin`. |
| `signup(username, password, preferences)` | POSTs JSON to `/api/auth/signup`. Sets session token. |
| `logout()` | Clears all session state. |
| `main()` | Entry point: shows Login/Signup tabs if not authenticated; shows navigation if authenticated. |

**UI when not logged in:**
- Tab 1 — "Login": username + password fields, Login button.
- Tab 2 — "Sign Up": username, password, genre multiselect, language selector, 4 sliders for aspect preferences (Story, Acting, Music, Pacing weights 0–1).

**UI when logged in:**
- Sidebar with username, Logout button, navigation radio.
- Quick start guide / admin instructions.

---

### `frontend/pages/1_user_dashboard.py` — User Dashboard

**Purpose**: Shows personalized movie recommendations with filtering.

**Functions:**

| Function | Description |
|---|---|
| `make_request(endpoint, method, data)` | Same HTTP utility as main app (reads from same session state token). |
| `display_movie_card(movie, recommendation_score)` | Renders a styled movie card with poster image, genres, TMDB rating, overview snippet, aspect scores metrics, sentiment distribution metrics, review summary expander, and "Mark as Watched" button. |
| `main()` | Entry point: checks auth, loads sidebar filters, fetches and displays recommendations. |

**Three view modes** (sidebar radio):
- `🎯 Personalized` → calls `GET /api/recommendations?limit=N`
- `🔥 Trending` → calls `GET /api/recommendations/trending?limit=N`
- `🎭 By Genre` → calls `GET /api/recommendations/by-genre/{genre}?limit=N`

**Sidebar extras**: Displays current preferences (genres, language, aspect weights with progress bars). Has "Update Preferences" expander with multiselect + sliders that POST to `/api/auth/preferences`.

---

### `frontend/pages/2_admin_dashboard.py` — Admin Dashboard

**Purpose**: Full admin control panel. Requires `is_admin = True` in session.

**Four tabs:**

| Tab | Functionality |
|---|---|
| 📈 Analytics | Overview metrics (total/processed/unprocessed movies, reviews). Top-N movies by aspect bar chart (Plotly) + table. |
| 🎬 Manage Movies | Fetch single movie by TMDB ID. Fetch popular movies (by page). Lists all existing movies in a dataframe with processed status. |
| 🔄 Process Reviews | Process all unprocessed movies (batch background job). Process single movie by TMDB ID. Explains what NLP does. |
| 👥 Users | Grant admin access to a username. |

---

## 7. Data & Request Flow

### New Movie Lifecycle (Admin-triggered)

```
Admin Dashboard
     │
     │ POST /api/admin/movies/fetch/{tmdb_id}
     ▼
  admin.py route
     │
     ├── TMDBService.get_movie_details(tmdb_id)  ──► TMDB API
     │       Returns: title, genres, overview, poster, etc.
     │
     ├── TMDBService.get_movie_reviews(tmdb_id)  ──► TMDB API
     │       Returns: up to 10 Review objects
     │
     └── Movie(...) → movies_collection.insert_one()
             Stored in MongoDB with analysis=None
     │
     │ POST /api/admin/movies/process/{tmdb_id}
     ▼
  FastAPI BackgroundTask → process_movie_reviews_task()
     │
     ├── get_nlp_processor() → NLPProcessor (lazy singleton)
     │
     ├── nlp.process_reviews(reviews)
     │       ├── _extract_aspect_scores()   → AspectScores
     │       ├── _calculate_overall_sentiment() → SentimentDistribution
     │       ├── _generate_summary()         → str
     │       └── _extract_named_entities()   → NamedEntities
     │
     └── movies_collection.update_one({analysis: MovieAnalysis})
             Movie is now "analyzed"
```

### User Recommendation Flow

```
User Dashboard
     │
     │ GET /api/recommendations?limit=10
     ▼
  recommendations.py route
     │
     ├── users_collection.find_one({username}) → preferences, watched_movies
     │
     ├── movies_collection.find({analysis: {$ne: None}}) → Movie list
     │
     ├── RecommendationEngine.get_recommendations(movies, preferences, watched)
     │       ├── Filter out watched movies
     │       ├── For each movie:
     │       │      calculate_recommendation_score()
     │       │        = 0.4*genre + 0.3*aspect + 0.2*sentiment + 0.1*popularity
     │       ├── Filter by min_sentiment_score
     │       └── Sort desc, return top N
     │
     └── Return List[RecommendationResponse]
```

---

## 8. Authentication Flow

```
User                    Frontend (Streamlit)           Backend (FastAPI)
 │                             │                              │
 │── enters username/pwd ──►   │                              │
 │                             │── POST /api/auth/login ────► │
 │                             │   (form-encoded)             │ find user in MongoDB
 │                             │                              │ bcrypt.checkpw(pwd, hash)
 │                             │◄── {access_token, type} ─── │ create JWT (HS256, 30min)
 │                             │                              │
 │                             │ store token in session_state │
 │                             │── GET /api/auth/me ────────► │
 │                             │   (Authorization: Bearer ...) │ verify JWT → get username
 │                             │◄── {username, is_admin, ...} │ query MongoDB
 │                             │                              │
 │ All subsequent requests ─►  │── Any request ────────────► │
 │                             │   (Authorization: Bearer)    │ get_current_user() dependency
 │                             │                              │   verify JWT
 │                             │                              │   return username
```

**Token storage**: Browser session memory only (`st.session_state`). Lost on page refresh → user must re-login.

---

## 9. NLP Processing Pipeline

```
List[Review]  (raw text, multilingual)
      │
      ▼
  _clean_text()
      │  Remove URLs, HTML tags
      ▼
  ┌─────────────────────────────────────────────────────────┐
  │                                                          │
  ▼                    ▼                    ▼               ▼
_extract_           _calculate_         _generate_      _extract_
aspect_scores()     overall_sent()      summary()       ner_entities()
      │                  │                  │               │
      │ For each review  │ For each review  │ Combine       │ Regex on
      │ + each aspect:   │ run sentiment    │ up to 5       │ combined
      │   find keyword   │ model on full    │ reviews →     │ text for
      │   sentences →    │ review text      │ run BART      │ capitalized
      │   run sentiment  │                  │ summarizer    │ multi-word
      │   → score [0,1]  │                  │               │ phrases
      ▼                  ▼                  ▼               ▼
  AspectScores    SentimentDist.      str (summary)   NamedEntities
  {story,         {positive,
   acting,         neutral,
   music,          negative}
   pacing}
      │                  │                  │               │
      └──────────────────┴──────────────────┴───────────────┘
                                   │
                                   ▼
                            MovieAnalysis
                    {aspect_scores, summary,
                     sentiment_distribution,
                     ner_entities, processed_at}
                                   │
                                   ▼
                     Stored back in MongoDB
```

---

## 10. Recommendation Engine

### Scoring Weights Breakdown

```
movie_score = (
    0.4 × Jaccard(movie.genres ∩ user.genres)  ← Genre match
  + 0.3 × Σ(movie_aspect[a] × user_weight[a]) / Σ(user_weight[a])  ← Aspect match
  + 0.2 × max(0, min(1, pos - neg*0.5 + 0.5))  ← Sentiment
  + 0.1 × min(1, movie.popularity / 1000)       ← Popularity
)
```

- **If user has no genre preferences** → genre component = 0.5 (neutral).
- **If user has no aspect preferences** → aspect component = 0.5 (neutral).
- **Movies already watched** → filtered out entirely.
- **Movies below `min_sentiment_score`** → filtered out.
- Final list: sorted descending by score, top N returned.

---

## 11. Admin Workflow

### First-time Setup Sequence

```
1.  Set up .env with TMDB_API_KEY and SECRET_KEY
2.  Install dependencies (start.bat → option 1)
3.  Start MongoDB locally (port 27017)
4.  Create admin user (start.bat → option 2)
         runs create_admin.py → inserts user with is_admin=True
5.  Start Backend  (start.bat → option 3)
         uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
6.  Start Frontend (start.bat → option 4)
         streamlit run app.py (from frontend/)
7.  Login as admin in browser → http://localhost:8501
8.  Admin Dashboard → Manage Movies → Fetch Popular Movies
9.  Admin Dashboard → Process Reviews → Process All Movies
         (Wait for background NLP — can take minutes per movie)
10. Regular users can now get recommendations!
```

---

## 12. Environment Configuration

File: `.env` (copy from `.env.example`)

```
# MongoDB
MONGODB_URL=mongodb://localhost:27017
DATABASE_NAME=ott_review_intelligence

# TMDB API
TMDB_API_KEY=your_tmdb_api_key_here
TMDB_BASE_URL=https://api.themoviedb.org/3

# JWT
SECRET_KEY=your-very-secret-key-here
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30

# App
DEBUG=True
```

Get TMDB API key free at: https://www.themoviedb.org/settings/api

---

## 13. How to Run

### Using `start.bat` (Recommended for Windows)

```bat
cd "Learnathon V2.0\ott-review-intelligence"
start.bat
```

Choose:
- `1` → Install all dependencies
- `2` → Create admin user
- `3` → Start backend only
- `4` → Start frontend only
- `5` → Start both (backend in new window + frontend in current)

### Manual Commands

```powershell
# Terminal 1 — Backend
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2 — Frontend
cd frontend
streamlit run app.py
```

### Access Points

| Service | URL |
|---|---|
| Frontend UI | http://localhost:8501 |
| Backend API | http://localhost:8000 |
| Swagger Docs | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |
| Health Check | http://localhost:8000/health |

---

## 14. File-by-File Reference

| File | Role | Key Contents |
|---|---|---|
| `start.bat` | Windows launcher | Menu: install, create-admin, start-backend, start-frontend, start-both |
| `create_admin.py` | CLI admin creator | Prompts for username/password, inserts user with `is_admin=True` and hashed password |
| `make_admin.py` | CLI role promoter | Promotes an existing user to admin |
| `quick_check.py` | Connectivity checker | Pings MongoDB and FastAPI, prints status |
| `verify_setup.py` | Full setup verifier | Checks MongoDB, backend API, auth flow, frontend dependencies |
| `.env` | Secrets | API keys, DB connection, JWT secret |
| `.env.example` | Template | Same as .env but with placeholder values |
| `backend/requirements.txt` | Backend deps | fastapi, uvicorn, pymongo, transformers, torch, bcrypt, jose, etc. |
| `frontend/requirements.txt` | Frontend deps | streamlit, requests, plotly, pandas |
| `app/main.py` | FastAPI entry | App init, CORS, router registration, startup event |
| `app/config.py` | Settings | Pydantic Settings reading from .env |
| `app/database.py` | DB layer | MongoDB connection, collections, indexes |
| `app/models/user.py` | User models | UserPreferences, UserSignup, User, Token, TokenData |
| `app/models/movie.py` | Movie models | Review, AspectScores, MovieAnalysis, Movie, MovieResponse, RecommendationResponse |
| `app/routes/auth.py` | Auth API | `/api/auth/signup`, `/login`, `/me`, `/preferences` |
| `app/routes/movies.py` | Movies API | `/api/movies/` list, get, search, watched management |
| `app/routes/admin.py` | Admin API | Fetch from TMDB, trigger NLP, analytics, user management |
| `app/routes/recommendations.py` | Recs API | Personalized, trending, by-genre recommendations |
| `app/services/tmdb_service.py` | TMDB Client | Wraps TMDB REST API — movie details, reviews, popular, search |
| `app/services/nlp_processor.py` | NLP Engine | Sentiment (XLM-RoBERTa), summarization (BART), aspect extraction, NER |
| `app/services/recommendation_engine.py` | Recommendation | Hybrid scoring: genre + aspect + sentiment + popularity |
| `app/utils/security.py` | Auth utilities | bcrypt hashing, JWT create/verify, `get_current_user` dependency |
| `frontend/app.py` | Main page | Login/Signup UI, session management, navigation |
| `frontend/pages/1_user_dashboard.py` | User page | Movie cards, recommendation views (personalized/trending/genre), preference updates |
| `frontend/pages/2_admin_dashboard.py` | Admin page | Analytics, movie management, NLP processing, user management |

---

*Generated: February 2026 | OTT Review Intelligence — Learnathon V2.0*
