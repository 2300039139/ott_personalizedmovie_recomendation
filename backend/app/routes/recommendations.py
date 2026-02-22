"""
Recommendations Routes  —  OTT Review Intelligence System
==========================================================
Returns personalized movie recommendations with exactly ONE canonical
summary per movie, regardless of whether the movie came from TMDB
(analysis stored in movies.analysis) or a bulk CSV upload (analysis
stored in bulk_movie_analysis).

Summary resolution order (first non-empty wins):
  1. movies.analysis.summary          ← TMDB / admin-processed movies
  2. bulk_movie_analysis.summary      ← CSV-uploaded movies
  3. movies.overview (TMDB synopsis)  ← fallback description
  4. "No summary available."          ← hard fallback
"""

from fastapi import APIRouter, HTTPException, status, Depends
from typing import List, Optional
from app.models.movie import RecommendationResponse, Movie, MovieResponse, AspectScores
from app.models.user import UserPreferences
from app.database import movies_collection, users_collection, bulk_analysis_collection
from app.utils.security import get_current_user
from app.services.recommendation_engine import recommendation_engine

router = APIRouter(prefix="/api/recommendations", tags=["Recommendations"])


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_summary(movie_doc: dict) -> str:
    """
    Return exactly ONE summary string for a movie.

    Priority:
      1. movies.analysis.summary            (TMDB / admin-NLP path)
      2. bulk_movie_analysis.summary        (CSV-upload NLP path)
      3. movies.overview                    (TMDB synopsis — plain description)
      4. Hard fallback
    """
    # 1 — TMDB / admin NLP path
    analysis = movie_doc.get("analysis") or {}
    summary = (analysis.get("summary") or "").strip()
    if summary:
        return summary

    # 2 — Bulk CSV path: look up by title (case-insensitive)
    title = movie_doc.get("title", "")
    if title:
        bulk_doc = bulk_analysis_collection.find_one(
            {"movie_name": {"$regex": f"^{title}$", "$options": "i"}},
            {"summary": 1, "_id": 0},
        )
        if bulk_doc:
            bulk_summary = (bulk_doc.get("summary") or "").strip()
            if bulk_summary:
                return bulk_summary

    # 3 — TMDB overview (synopsis, not a review summary — but better than nothing)
    overview = (movie_doc.get("overview") or "").strip()
    if overview:
        return overview[:500]

    # 4 — Hard fallback
    return "No summary available."


def _resolve_poster_url(movie_doc: dict) -> Optional[str]:
    """Return the best available poster URL."""
    if movie_doc.get("poster_url"):
        return movie_doc["poster_url"]
    if movie_doc.get("poster_path"):
        return f"https://image.tmdb.org/t/p/w500{movie_doc['poster_path']}"
    return None


def _build_movie_response(movie_doc: dict, movie_obj: Movie) -> MovieResponse:
    """Build a MovieResponse with exactly one resolved summary."""
    return MovieResponse(
        id                    = str(movie_doc.get("_id", "")),
        tmdb_id               = movie_doc.get("tmdb_id") or 0,
        title                 = movie_doc.get("title", ""),
        overview              = movie_doc.get("overview"),
        genres                = movie_doc.get("genres", []),
        popularity            = movie_doc.get("popularity", 0.0),
        vote_average          = movie_doc.get("vote_average"),
        certification         = movie_doc.get("certification", ""),
        poster_path           = movie_doc.get("poster_path"),
        poster_url            = _resolve_poster_url(movie_doc),
        aspect_scores         = movie_obj.analysis.aspect_scores if movie_obj.analysis else None,
        aspect_counts         = movie_obj.analysis.aspect_counts if movie_obj.analysis else None,
        summary               = _resolve_summary(movie_doc),   # ← single canonical summary
        sentiment_distribution= movie_obj.analysis.sentiment_distribution if movie_obj.analysis else None,
    )


def _load_movies_with_summary() -> List[tuple[dict, Movie]]:
    """
    Load all movies that have EITHER:
      • an NLP analysis in the movies collection (TMDB path), OR
      • a completed bulk analysis in bulk_movie_analysis (CSV path)

    Returns list of (raw_doc, Movie) tuples.
    """
    results: List[tuple[dict, Movie]] = []

    # TMDB / admin-processed movies (have analysis embedded)
    tmdb_docs = list(movies_collection.find({"analysis": {"$ne": None}}))
    tmdb_titles = set()

    for doc in tmdb_docs:
        try:
            movie = Movie(**doc)
            results.append((doc, movie))
            tmdb_titles.add((doc.get("title") or "").lower())
        except Exception:
            continue

    # Bulk-uploaded movies: fetch from bulk_analysis_collection, cross-ref movies
    bulk_docs = list(
        bulk_analysis_collection.find(
            {"summary": {"$exists": True, "$ne": ""}},
            {"_id": 0}
        )
    )
    for bulk in bulk_docs:
        bulk_title = (bulk.get("movie_name") or "").lower()
        if bulk_title in tmdb_titles:
            continue  # already included via TMDB path (with richer data)

        # Look up the stub in movies collection
        movie_doc = movies_collection.find_one(
            {"title": {"$regex": f"^{bulk.get('movie_name', '')}$", "$options": "i"}}
        )
        if not movie_doc:
            continue

        # Inject analysis from bulk_doc so that recommendation_engine gets the aspect scores
        if isinstance(bulk, dict):
            if "aspect_sentiment" in bulk and "aspect_scores" not in bulk:
                bulk["aspect_scores"] = bulk["aspect_sentiment"]
        
        movie_doc["analysis"] = bulk
        if "tmdb_id" not in movie_doc or movie_doc["tmdb_id"] is None:
            movie_doc["tmdb_id"] = 0  # Required for Movie Pydantic validation

        try:
            movie = Movie(**movie_doc)
            results.append((movie_doc, movie))
        except Exception:
            continue

    return results


def _get_user(username: str):
    user_data = users_collection.find_one({"username": username})
    if not user_data:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return user_data


# Adult-only certifications that must be blocked for non-18+ users
# India: "A" (Adults Only), "S" (Restricted / Specialized)
# USA  : "R" (Restricted 17+), "NC-17" (Adults Only)
_ADULT_CERTS = {"A", "S", "NC-17", "R"}


def _is_adult_movie(doc: dict) -> bool:
    """
    Return True if the movie carries an adult-only certification
    that should be hidden from users who have not confirmed 18+.
    """
    cert = (doc.get("certification") or "").strip().upper()
    return cert in _ADULT_CERTS

# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/", response_model=List[RecommendationResponse])
async def get_personalized_recommendations(
    limit: int = 10,
    current_user: str = Depends(get_current_user),
):
    """Get personalized movie recommendations with a single summary per movie."""
    user_data      = _get_user(current_user)
    preferences    = UserPreferences(**user_data.get("preferences", {}))
    watched_movies = user_data.get("watched_movies", [])

    pairs = _load_movies_with_summary()
    if not pairs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No analyzed movies available. Please ask admin to process movies.",
        )

    recommendations = []
    is_18_plus = preferences.is_18_plus

    for doc, movie in pairs:
        mid_str = str(doc.get("_id", ""))
        tid     = doc.get("tmdb_id")
        if mid_str in watched_movies or (tid and tid in watched_movies) or (tid and str(tid) in watched_movies):
            continue

        score = recommendation_engine.calculate_recommendation_score(movie, preferences)

        # -1.0 is the age-restriction sentinel returned by the engine
        if score < 0:
            continue

        if hasattr(preferences, "min_sentiment_score"):
            sentiment_score = recommendation_engine._calculate_sentiment_score(movie)
            if sentiment_score < preferences.min_sentiment_score:
                continue

        recommendations.append(
            RecommendationResponse(
                movie=_build_movie_response(doc, movie),
                recommendation_score=score,
            )
        )

    recommendations.sort(key=lambda x: x.recommendation_score, reverse=True)
    return recommendations[:limit]


@router.get("/by-genre/{genre}", response_model=List[RecommendationResponse])
async def get_recommendations_by_genre(
    genre: str,
    limit: int = 10,
    current_user: str = Depends(get_current_user),
):
    """Get recommendations filtered by specific genre with a single summary per movie."""
    user_data      = _get_user(current_user)
    preferences    = UserPreferences(**user_data.get("preferences", {}))
    watched_movies = user_data.get("watched_movies", [])

    pairs = _load_movies_with_summary()
    # Filter by genre
    pairs = [
        (doc, movie) for doc, movie in pairs
        if genre.lower() in [g.lower() for g in (doc.get("genres") or [])]
    ]

    if not pairs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No analyzed movies found for genre: {genre}",
        )

    recommendations = []
    is_18_plus = preferences.is_18_plus

    for doc, movie in pairs:
        mid_str = str(doc.get("_id", ""))
        tid     = doc.get("tmdb_id")
        if mid_str in watched_movies or (tid and tid in watched_movies) or (tid and str(tid) in watched_movies):
            continue

        score = recommendation_engine.calculate_recommendation_score(movie, preferences)

        # -1.0 is the age-restriction sentinel returned by the engine
        if score < 0:
            continue

        recommendations.append(
            RecommendationResponse(
                movie=_build_movie_response(doc, movie),
                recommendation_score=score,
            )
        )

    recommendations.sort(key=lambda x: x.recommendation_score, reverse=True)
    return recommendations[:limit]


@router.get("/trending", response_model=List[RecommendationResponse])
async def get_trending_recommendations(
    limit: int = 10,
    current_user: str = Depends(get_current_user),
):
    """Get trending movies (by popularity) with a single summary per movie."""
    user_data      = _get_user(current_user)
    preferences    = UserPreferences(**user_data.get("preferences", {}))
    watched_movies = user_data.get("watched_movies", [])

    pairs = _load_movies_with_summary()
    # Sort by popularity descending for trending
    pairs.sort(key=lambda x: x[0].get("popularity", 0.0), reverse=True)
    pairs = pairs[:50]  # score top-50 most popular

    if not pairs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No analyzed movies available.",
        )

    recommendations = []
    for doc, movie in pairs:
        mid_str = str(doc.get("_id", ""))
        tid     = doc.get("tmdb_id")
        if mid_str in watched_movies or (tid and tid in watched_movies) or (tid and str(tid) in watched_movies):
            continue
        score = recommendation_engine.calculate_recommendation_score(movie, preferences)
        if score < 0:
            continue
        recommendations.append(
            RecommendationResponse(
                movie=_build_movie_response(doc, movie),
                recommendation_score=score,
            )
        )

    recommendations.sort(key=lambda x: x.recommendation_score, reverse=True)
    return recommendations[:limit]
