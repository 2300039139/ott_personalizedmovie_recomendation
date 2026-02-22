"""
Movies Routes  —  OTT Review Intelligence System
=================================================
Public (authenticated) movie routes for the frontend / recommendation engine.

Endpoints:
  GET  /api/movies/                  — paginated list of all movies in DB
  GET  /api/movies/{tmdb_id}         — full movie detail (+ enriched TMDB data)
  GET  /api/movies/search/query      — search local DB by title
  GET  /api/movies/tmdb/search       — live TMDB search (no DB import)
  POST /api/movies/watched/{tmdb_id} — mark as watched
  DELETE /api/movies/watched/{tmdb_id} — unmark as watched
"""

from fastapi import APIRouter, HTTPException, status, Depends, Query
from typing import List, Optional
from app.models.movie import MovieResponse, Movie
from app.models.user import UserPreferences
from app.database import movies_collection, users_collection
from app.utils.security import get_current_user
from app.services.tmdb_service import tmdb_service
from app.services.recommendation_engine import recommendation_engine

router = APIRouter(prefix="/api/movies", tags=["Movies"])


# ─────────────────────────────────────────────────────────────────────────────
# Helper: DB doc → MovieResponse
# ─────────────────────────────────────────────────────────────────────────────

def _doc_to_response(movie_data: dict) -> MovieResponse:
    analysis = movie_data.get("analysis") or {}
    return MovieResponse(
        id                   = str(movie_data.get("_id", "")),
        tmdb_id              = movie_data.get("tmdb_id") or 0,
        title                = movie_data.get("title", ""),
        overview             = movie_data.get("overview"),
        genres               = movie_data.get("genres", []),
        popularity           = movie_data.get("popularity", 0.0),
        vote_average         = movie_data.get("vote_average"),
        certification        = movie_data.get("certification", ""),
        poster_path          = movie_data.get("poster_path"),
        poster_url           = movie_data.get("poster_url"),
        aspect_scores        = analysis.get("aspect_scores"),
        aspect_counts        = analysis.get("aspect_counts"),
        summary              = analysis.get("summary"),
        sentiment_distribution = analysis.get("sentiment_distribution"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# List all movies (paginated)
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/", response_model=List[MovieResponse])
async def get_all_movies(
    skip:  int = Query(0,  ge=0),
    limit: int = Query(20, ge=1, le=100),
    current_user: str = Depends(get_current_user),
):
    """Return all movies stored in the database with pagination."""
    user_data = users_collection.find_one({"username": current_user})
    if not user_data:
        raise HTTPException(status_code=404, detail="User not found")
    
    prefs = UserPreferences(**user_data.get("preferences", {}))
    
    # ── DB Filter ─────────────────────────────────────────────────────────────
    # If user is under 18 or preference is missing, filter adult content
    query = {}
    user_is_18 = getattr(prefs, "is_18_plus", False)
    
    if not user_is_18:
        from app.services.recommendation_engine import _ADULT_CERTS
        # Case-insensitive filter to catch "a", "A", etc.
        query["certification"] = {"$nin": list(_ADULT_CERTS)}
    
    movies = list(movies_collection.find(query).skip(skip).limit(limit))
    return [_doc_to_response(m) for m in movies]


@router.get("/watched", response_model=List[dict])
async def get_watched_movies(current_user: str = Depends(get_current_user)):
    """Return all watched movies and their counts for the current user."""
    user = users_collection.find_one({"username": current_user})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    
    watched_ids = user.get("watched_movies", [])
    watched_counts = user.get("watched_counts", {})
    
    object_ids = []
    tmdb_ids = []
    from bson.objectid import ObjectId
    from bson.errors import InvalidId
    for wid in watched_ids:
        if isinstance(wid, int):
            tmdb_ids.append(wid)
        else:
            try:
                object_ids.append(ObjectId(wid))
            except InvalidId:
                if wid.isdigit():
                    tmdb_ids.append(int(wid))
                    
    query_parts = []
    if object_ids: query_parts.append({"_id": {"$in": object_ids}})
    if tmdb_ids: query_parts.append({"tmdb_id": {"$in": tmdb_ids}})

    if not query_parts:
        return []

    query = {"$or": query_parts} if len(query_parts) > 1 else query_parts[0]
    movies = list(movies_collection.find(query))
    
    output = []
    for m in movies:
        mid_str = str(m["_id"])
        old_tid = str(m.get("tmdb_id", ""))
        
        count = watched_counts.get(mid_str) or watched_counts.get(old_tid) or 1
        
        out = _doc_to_response(m).model_dump()
        out["watch_count"] = count
        output.append(out)
        
    # Sort by watch count descending
    output.sort(key=lambda x: x["watch_count"], reverse=True)
    return output

# ─────────────────────────────────────────────────────────────────────────────
# Full movie detail (includes enriched TMDB data if available)
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/{tmdb_id}")
async def get_movie_by_id(
    tmdb_id: int,
    current_user: str = Depends(get_current_user),
):
    """
    Return full movie detail including:
      - NLP analysis (aspect scores, summary, sentiment distribution)
      - Credits (cast & crew)
      - Keywords
      - Videos / trailers
      - Similar movies
    """
    user_data = users_collection.find_one({"username": current_user})
    prefs = UserPreferences(**user_data.get("preferences", {})) if user_data else UserPreferences()

    movie_data = movies_collection.find_one({"tmdb_id": tmdb_id})
    if not movie_data:
        raise HTTPException(status_code=404, detail="Movie not found")

    movie_obj = Movie(**movie_data)
    if recommendation_engine.is_age_restricted(movie_obj, prefs):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This movie is age-restricted (Adults Only). You must be 18+ to view it."
        )

    analysis = movie_data.get("analysis") or {}

    return {
        # ── Core fields ───────────────────────────────────────────────────────
        "tmdb_id":        movie_data["tmdb_id"],
        "title":          movie_data["title"],
        "original_title": movie_data.get("original_title"),
        "overview":       movie_data.get("overview"),
        "tagline":        movie_data.get("tagline"),
        "status":         movie_data.get("status"),
        "runtime":        movie_data.get("runtime"),
        "genres":         movie_data.get("genres", []),
        "popularity":     movie_data.get("popularity", 0.0),
        "vote_average":   movie_data.get("vote_average"),
        "vote_count":     movie_data.get("vote_count"),
        "certification":  movie_data.get("certification", ""),
        "release_date":   movie_data.get("release_date"),
        "poster_path":    movie_data.get("poster_path"),
        "poster_url":     movie_data.get("poster_url")
                          or tmdb_service.poster_url(movie_data.get("poster_path")),
        "backdrop_url":   movie_data.get("backdrop_url")
                          or tmdb_service.backdrop_url(movie_data.get("backdrop_path")),
        "homepage":       movie_data.get("homepage"),
        # ── Enriched TMDB data ────────────────────────────────────────────────
        "credits":        movie_data.get("credits"),           # {cast, crew}
        "keywords":       movie_data.get("keywords", []),
        "videos":         movie_data.get("videos", []),        # trailers
        "similar_movies": movie_data.get("similar_movies", []),
        # ── Review count ──────────────────────────────────────────────────────
        "review_count":   movie_data.get("review_count")
                          or len(movie_data.get("reviews", [])),
        # ── NLP analysis ──────────────────────────────────────────────────────
        "analysis": {
            "aspect_scores":          analysis.get("aspect_scores"),
            "aspect_counts":          analysis.get("aspect_counts"),
            "summary":                analysis.get("summary"),
            "sentiment_distribution": analysis.get("sentiment_distribution"),
            "ner_entities":           analysis.get("ner_entities"),
            "processed_at":           analysis.get("processed_at"),
        } if analysis else None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Local DB search
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/search/query", response_model=List[MovieResponse])
async def search_movies(
    q:     str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=50),
    current_user: str = Depends(get_current_user),
):
    user_data = users_collection.find_one({"username": current_user})
    prefs = UserPreferences(**user_data.get("preferences", {})) if user_data else UserPreferences()

    # ── DB Filter ─────────────────────────────────────────────────────────────
    # Build query: title match AND (if not 18+) exclude adult certifications
    query = {"title": {"$regex": q, "$options": "i"}}
    
    user_is_18 = getattr(prefs, "is_18_plus", False)
    if not user_is_18:
        from app.services.recommendation_engine import _ADULT_CERTS
        query["certification"] = {"$nin": list(_ADULT_CERTS)}

    movies = list(movies_collection.find(query, limit=limit))
    return [_doc_to_response(m) for m in movies]


# ─────────────────────────────────────────────────────────────────────────────
# Live TMDB search (no DB import — read-only for users)
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/tmdb/search")
async def search_tmdb_live(
    q:    str = Query(..., min_length=1, description="Movie title to search on TMDB"),
    page: int = Query(1, ge=1),
    current_user: str = Depends(get_current_user),
):
    """
    Search TMDB live and return results with poster URLs.
    Movies already in the local DB are flagged with in_database=true.
    """
    try:
        results = tmdb_service.search_movies(q, page=page)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"TMDB search error: {exc}")

    output = []
    for m in results:
        tid   = m.get("id")
        in_db = bool(movies_collection.find_one({"tmdb_id": tid}, {"_id": 1}))
        output.append({
            "tmdb_id":      tid,
            "title":        m.get("title", ""),
            "release_date": m.get("release_date"),
            "vote_average": m.get("vote_average"),
            "poster_url":   tmdb_service.poster_url(m.get("poster_path")),
            "overview":     (m.get("overview") or "")[:300],
            "in_database":  in_db,
        })

    return {"query": q, "page": page, "results": output}


# ─────────────────────────────────────────────────────────────────────────────
# Watched list management
# ─────────────────────────────────────────────────────────────────────────────

from bson.objectid import ObjectId
from bson.errors import InvalidId

@router.post("/watched/{movie_id}")
async def mark_as_watched(
    movie_id: str,
    current_user: str = Depends(get_current_user),
):
    """Mark a movie as watched for the current user and increment its count."""
    try:
        query = {"_id": ObjectId(movie_id)}
    except InvalidId:
        query = {"tmdb_id": int(movie_id)} if movie_id.isdigit() else {"title": movie_id}

    movie = movies_collection.find_one(query)
    if not movie:
        raise HTTPException(status_code=404, detail="Movie not found")

    actual_id = str(movie["_id"])

    result = users_collection.update_one(
        {"username": current_user},
        {
            "$addToSet": {"watched_movies": actual_id},
            "$inc": {f"watched_counts.{actual_id}": 1}
        },
    )
    return {"message": "Movie marked as watched / count incremented"}


@router.delete("/watched/{movie_id}")
async def unmark_as_watched(
    movie_id: str,
    current_user: str = Depends(get_current_user),
):
    """Remove a movie from the current user's watched list."""
    try:
        query = {"_id": ObjectId(movie_id)}
    except InvalidId:
        query = {"tmdb_id": int(movie_id)} if movie_id.isdigit() else {"title": movie_id}

    movie = movies_collection.find_one(query)
    actual_id = str(movie["_id"]) if movie else movie_id

    result = users_collection.update_one(
        {"username": current_user},
        {
            "$pull": {"watched_movies": actual_id},
            "$unset": {f"watched_counts.{actual_id}": ""}
        },
    )
    if result.modified_count == 0:
        raise HTTPException(status_code=404, detail="Movie not in watched list")
    return {"message": "Movie removed from watched list"}
