"""
Admin Routes  —  OTT Review Intelligence System
================================================
All endpoints require admin authentication (verify_admin dependency).

TMDB → NLP Pipeline (integrated):
  POST /api/admin/movies/fetch/{tmdb_id}
        Fetch full TMDB data (details + credits + keywords + videos +
        similar + up to 100 reviews) → store in MongoDB → auto-trigger
        NLP analysis as a BackgroundTask.

  POST /api/admin/movies/fetch-popular?page=1&auto_process=true
        Fetch up to 10 popular movies, enrich each with full TMDB data,
        auto-trigger NLP for movies that have at least 1 review.

  POST /api/admin/movies/fetch-top-rated
  POST /api/admin/movies/fetch-now-playing
  POST /api/admin/movies/fetch-upcoming
        Same pattern for other TMDB discovery lists.

  GET  /api/admin/movies/search?q=<query>&enrich=false
        Search TMDB live and optionally auto-import the results.

  POST /api/admin/movies/process/{tmdb_id}
        (Re)run NLP for an already-imported movie's reviews.

  POST /api/admin/movies/process-all
        Queue NLP for every movie in DB that has no analysis yet.

Bulk CSV pipeline:
  POST /api/admin/upload-reviews
        Upload CSV → save → NLP pipeline (with TMDB enrichment) → MongoDB.

Analytics:
  GET  /api/admin/analytics/overview
  GET  /api/admin/analytics/top-aspects

Training:
  GET  /api/admin/training-logs
  GET  /api/admin/training-logs/latest
  POST /api/admin/trigger-training

Utility:
  POST /api/admin/users/make-admin/{username}
  GET  /api/admin/bulk-analyses
  GET  /api/admin/file-logs
"""

from fastapi import APIRouter, HTTPException, status, Depends, BackgroundTasks, UploadFile, File, Query
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path
import io
import logging

import pandas as pd

from app.models.movie import MovieCreate, Movie, Review
from app.database import (
    movies_collection, users_collection, bulk_analysis_collection,
    model_training_logs, file_processing_logs,
)
from app.utils.security import get_current_user
from app.services.tmdb_service import tmdb_service
from app.services.nlp_processor import get_nlp_processor
from app.services.bulk_nlp_processor import get_bulk_nlp_processor
from app.services.file_processor import (
    background_process_file, INCOMPLETE_DIR, COMPLETED_DIR,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/admin", tags=["Admin"])


# ─────────────────────────────────────────────────────────────────────────────
# Auth dependency
# ─────────────────────────────────────────────────────────────────────────────

async def verify_admin(current_user: str = Depends(get_current_user)):
    """Verify user is admin."""
    user_data = users_collection.find_one({"username": current_user})
    if not user_data or not user_data.get("is_admin", False):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return current_user


# ─────────────────────────────────────────────────────────────────────────────
# Internal: build a Movie document from TMDB full-data bundle
# ─────────────────────────────────────────────────────────────────────────────

def _build_movie_doc(tmdb_id: int, full_data: Dict) -> Dict:
    """
    Convert the dict returned by tmdb_service.get_full_movie_data() into
    the MongoDB document shape used by the movies_collection.

    Returns a plain dict (not a Pydantic model) so extra TMDB fields
    (credits, keywords, videos, similar) are persisted too.
    """
    details  = full_data["details"]
    reviews  = full_data["reviews"]

    genre_names = [g["name"] for g in details.get("genres", [])]

    # ── Certification (India first, US fallback) ─────────────────────────
    certification = ""
    try:
        certification = tmdb_service.get_movie_certification(tmdb_id, preferred_country="IN")
        logger.info(
            "_build_movie_doc: certification for tmdb_id=%d title='%s' -> '%s'",
            tmdb_id, details.get("title", ""), certification or "N/A",
        )
    except Exception as exc:
        logger.warning(
            "_build_movie_doc: certification fetch failed for tmdb_id=%d: %s",
            tmdb_id, exc,
        )

    now = datetime.utcnow()
    doc = {
        # ── Core TMDB fields ──────────────────────────────────────────────────
        "tmdb_id":        tmdb_id,
        "title":          details.get("title", ""),
        "original_title": details.get("original_title"),
        "overview":       details.get("overview"),
        "tagline":        details.get("tagline"),
        "status":         details.get("status"),
        "runtime":        details.get("runtime"),
        "homepage":       details.get("homepage"),
        "genres":         genre_names,
        "genre_ids":      [g["id"] for g in details.get("genres", [])],
        "popularity":     details.get("popularity", 0.0),
        "vote_average":   details.get("vote_average"),
        "vote_count":     details.get("vote_count"),
        "release_date":   details.get("release_date"),
        "poster_path":    details.get("poster_path"),
        "backdrop_path":  details.get("backdrop_path"),
        # Full image URLs for convenience
        "poster_url":     tmdb_service.poster_url(details.get("poster_path")),
        "backdrop_url":   tmdb_service.backdrop_url(details.get("backdrop_path")),
        # ── Certification (age rating) ────────────────────────────────────────
        "certification":  certification,          # e.g. "U", "UA", "A" (India)
        # ── Reviews ──────────────────────────────────────────────────────────
        "reviews":        [r.model_dump() for r in reviews],
        "review_count":   len(reviews),
        # ── Enriched TMDB data ────────────────────────────────────────────────
        "credits":        full_data.get("credits"),      # {cast, crew}
        "keywords":       full_data.get("keywords", []),
        "videos":         full_data.get("videos", []),
        "similar_movies": full_data.get("similar", []),
        # ── Pipeline state ────────────────────────────────────────────────────
        "analysis":       None,
        "source":         "tmdb",
        "created_at":     now,
        "updated_at":     now,
    }
    return doc


# ─────────────────────────────────────────────────────────────────────────────
# Internal: NLP background task (TMDB-sourced movies)
# ─────────────────────────────────────────────────────────────────────────────

def _nlp_task(tmdb_id: int) -> None:
    """
    Background task: run full NLP pipeline on a TMDB movie's stored reviews
    and write the analysis back to MongoDB.
    """
    try:
        movie_data = movies_collection.find_one({"tmdb_id": tmdb_id})
        if not movie_data:
            logger.warning("_nlp_task: tmdb_id=%d not found in DB", tmdb_id)
            return

        raw_reviews = movie_data.get("reviews", [])
        if not raw_reviews:
            logger.info("_nlp_task: no reviews for tmdb_id=%d — skipping", tmdb_id)
            return

        reviews = [Review(**r) for r in raw_reviews]
        logger.info(
            "_nlp_task: processing %d reviews for tmdb_id=%d  title='%s'",
            len(reviews), tmdb_id, movie_data.get("title", "?"),
        )

        nlp      = get_nlp_processor()
        
        # Step 1: Fast Scores (save immediately)
        analysis = nlp.process_scores_only(reviews)
        movies_collection.update_one(
            {"tmdb_id": tmdb_id},
            {"$set": {
                "analysis":   analysis.model_dump(),
                "updated_at": datetime.utcnow(),
            }},
        )
        logger.info("_nlp_task: Stage 1 (scores) saved for tmdb_id=%d", tmdb_id)

        # Step 2: Slow Summary
        summary = nlp._generate_summary(reviews)
        movies_collection.update_one(
            {"tmdb_id": tmdb_id},
            {"$set": {
                "analysis.summary": summary,
                "updated_at":       datetime.utcnow(),
            }},
        )
        logger.info("_nlp_task: Stage 2 (summary) complete for tmdb_id=%d", tmdb_id)

    except Exception as exc:
        logger.error("_nlp_task FAILED for tmdb_id=%d: %s", tmdb_id, exc, exc_info=True)


def _nlp_task_by_id(movie_object_id: str) -> None:
    """
    Background task: run NLP on any movie identified by its MongoDB _id.
    Works for both TMDB-sourced movies and bulk-uploaded stubs.

    Used by:
      • POST /movies/process/{movie_id}  when a MongoDB ObjectId is supplied
      • POST /movies/process-all          for bulk-upload movies (no tmdb_id)
    """
    from bson import ObjectId
    try:
        oid = ObjectId(movie_object_id)
    except Exception:
        logger.error("_nlp_task_by_id: invalid ObjectId '%s'", movie_object_id)
        return

    try:
        movie_data = movies_collection.find_one({"_id": oid})
        if not movie_data:
            logger.warning("_nlp_task_by_id: _id=%s not found in DB", movie_object_id)
            return

        raw_reviews = movie_data.get("reviews", [])
        if not raw_reviews:
            logger.info(
                "_nlp_task_by_id: no reviews for _id=%s title='%s' — skipping",
                movie_object_id, movie_data.get("title", "?"),
            )
            return

        reviews = [Review(**r) for r in raw_reviews]
        logger.info(
            "_nlp_task_by_id: processing %d reviews for _id=%s  title='%s'",
            len(reviews), movie_object_id, movie_data.get("title", "?"),
        )

        nlp      = get_nlp_processor()
        
        # Step 1: Fast Scores
        analysis = nlp.process_scores_only(reviews)
        movies_collection.update_one(
            {"_id": oid},
            {"$set": {
                "analysis":   analysis.model_dump(),
                "updated_at": datetime.utcnow(),
            }},
        )
        logger.info("_nlp_task_by_id: Stage 1 (scores) saved for _id=%s", movie_object_id)

        # Step 2: Slow Summary
        summary = nlp._generate_summary(reviews)
        movies_collection.update_one(
            {"_id": oid},
            {"$set": {
                "analysis.summary": summary,
                "updated_at":       datetime.utcnow(),
            }},
        )
        logger.info("_nlp_task_by_id: Stage 2 (summary) complete for _id=%s", movie_object_id)

    except Exception as exc:
        logger.error(
            "_nlp_task_by_id FAILED for _id=%s: %s", movie_object_id, exc, exc_info=True
        )


# ─────────────────────────────────────────────────────────────────────────────
# PATCH /movies/{movie_id}/certification  — manually set / correct certification
# ─────────────────────────────────────────────────────────────────────────────

@router.patch("/movies/{movie_id}/certification")
async def set_movie_certification(
    movie_id: str,
    certification: str,
    _admin: str = Depends(verify_admin),
):
    """
    Manually set the certification (age rating) for a movie.

    Use this when TMDB is unreachable and you need to tag movies as adult-only.

    Example certifications:
      India: U / UA / A / S
      USA  : G / PG / PG-13 / R / NC-17

    movie_id can be the MongoDB _id string or the tmdb_id integer string.
    """
    from bson.objectid import ObjectId
    from bson.errors import InvalidId

    try:
        query = {"_id": ObjectId(movie_id)}
    except InvalidId:
        query = {"tmdb_id": int(movie_id)} if movie_id.isdigit() else {"title": movie_id}

    cert_clean = certification.strip().upper()
    result = movies_collection.update_one(
        query,
        {"$set": {"certification": cert_clean, "updated_at": datetime.utcnow()}},
    )

    if result.matched_count == 0:
        raise HTTPException(status_code=404, detail=f"Movie '{movie_id}' not found")

    movie_doc = movies_collection.find_one(query, {"title": 1})
    title = movie_doc.get("title", movie_id) if movie_doc else movie_id

    logger.info(
        "set_movie_certification: '%s' → certification='%s'",
        title, cert_clean,
    )
    return {
        "status":        "updated",
        "title":         title,
        "certification": cert_clean,
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST /movies/fetch/{tmdb_id}   — full fetch + auto NLP
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/movies/fetch/{tmdb_id}")
async def fetch_movie_from_tmdb(
    tmdb_id: int,
    background_tasks: BackgroundTasks,
    auto_process: bool = Query(True, description="Auto-trigger NLP after fetching"),
    force: bool = Query(False, description="Re-fetch even if movie already exists"),
    current_user: str = Depends(verify_admin),
):
    """
    Fetch full TMDB data for one movie and store it in MongoDB.

    What is fetched:
      • Movie details (title, genres, runtime, tagline, …)
      • Cast & crew (top-20 cast + Director/Writer/Producer)
      • Keywords
      • Trailers / videos (YouTube, up to 5)
      • Similar movies (up to 10)
      • Reviews — ALL pages, up to 100 reviews

    After storing, NLP analysis is automatically queued as a BackgroundTask
    (disable with ?auto_process=false).
    """
    existing = movies_collection.find_one({"tmdb_id": tmdb_id})
    if existing and not force:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Movie tmdb_id={tmdb_id} already exists. "
                "Pass ?force=true to re-fetch and overwrite."
            ),
        )

    try:
        full_data = tmdb_service.get_full_movie_data(tmdb_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"TMDB API error: {exc}",
        )

    doc = _build_movie_doc(tmdb_id, full_data)

    if existing and force:
        movies_collection.replace_one({"tmdb_id": tmdb_id}, doc)
        action = "re-fetched (force)"
    else:
        movies_collection.insert_one(doc)
        action = "inserted"

    review_count = doc["review_count"]
    logger.info(
        "fetch_movie_from_tmdb: %s tmdb_id=%d  title='%s'  reviews=%d",
        action, tmdb_id, doc["title"], review_count,
    )

    if auto_process and review_count > 0:
        background_tasks.add_task(_nlp_task, tmdb_id)

    return {
        "status":        action,
        "tmdb_id":       tmdb_id,
        "title":         doc["title"],
        "review_count":  review_count,
        "keywords":      doc["keywords"][:10],
        "cast_count":    len((doc.get("credits") or {}).get("cast", [])),
        "videos":        [v["url"] for v in doc["videos"] if v["url"]][:3],
        "nlp_queued":    auto_process and review_count > 0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST /movies/fetch-popular | fetch-top-rated | fetch-now-playing | fetch-upcoming
# ─────────────────────────────────────────────────────────────────────────────

async def _fetch_list(
    list_name: str,
    movies_data: List[Dict],
    background_tasks: BackgroundTasks,
    auto_process: bool,
    limit: int,
) -> Dict:
    """Shared logic for all discovery-list fetch endpoints."""
    fetched, skipped, errors = 0, 0, 0
    nlp_queued = 0

    for entry in movies_data[:limit]:
        tid = entry.get("id")
        if not tid:
            continue

        if movies_collection.find_one({"tmdb_id": tid}):
            skipped += 1
            continue

        try:
            full_data = tmdb_service.get_full_movie_data(tid)
            doc       = _build_movie_doc(tid, full_data)
            movies_collection.insert_one(doc)
            fetched += 1

            if auto_process and doc["review_count"] > 0:
                background_tasks.add_task(_nlp_task, tid)
                nlp_queued += 1

        except Exception as exc:
            logger.warning("%s: error for tmdb_id=%d: %s", list_name, tid, exc)
            errors += 1

    return {
        "list":       list_name,
        "fetched":    fetched,
        "skipped":    skipped,
        "errors":     errors,
        "nlp_queued": nlp_queued,
    }


@router.post("/movies/fetch-popular")
async def fetch_popular_movies(
    background_tasks: BackgroundTasks,
    page: int = Query(1, ge=1),
    limit: int = Query(10, ge=1, le=20),
    auto_process: bool = Query(True),
    current_user: str = Depends(verify_admin),
):
    """Fetch popular movies from TMDB and store with full enrichment."""
    try:
        movies_data = tmdb_service.get_popular_movies(page)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"TMDB error: {exc}")

    return await _fetch_list("popular", movies_data, background_tasks, auto_process, limit)


@router.post("/movies/fetch-top-rated")
async def fetch_top_rated_movies(
    background_tasks: BackgroundTasks,
    page: int = Query(1, ge=1),
    limit: int = Query(10, ge=1, le=20),
    auto_process: bool = Query(True),
    current_user: str = Depends(verify_admin),
):
    """Fetch top-rated movies from TMDB and store with full enrichment."""
    try:
        movies_data = tmdb_service.get_top_rated_movies(page)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"TMDB error: {exc}")

    return await _fetch_list("top_rated", movies_data, background_tasks, auto_process, limit)


@router.post("/movies/fetch-now-playing")
async def fetch_now_playing(
    background_tasks: BackgroundTasks,
    limit: int = Query(10, ge=1, le=20),
    auto_process: bool = Query(True),
    current_user: str = Depends(verify_admin),
):
    """Fetch now-playing movies from TMDB."""
    try:
        movies_data = tmdb_service.get_now_playing()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"TMDB error: {exc}")

    return await _fetch_list("now_playing", movies_data, background_tasks, auto_process, limit)


@router.post("/movies/fetch-upcoming")
async def fetch_upcoming_movies(
    background_tasks: BackgroundTasks,
    limit: int = Query(10, ge=1, le=20),
    auto_process: bool = Query(True),
    current_user: str = Depends(verify_admin),
):
    """Fetch upcoming movies from TMDB."""
    try:
        movies_data = tmdb_service.get_upcoming()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"TMDB error: {exc}")

    return await _fetch_list("upcoming", movies_data, background_tasks, auto_process, limit)


# ─────────────────────────────────────────────────────────────────────────────
# GET /movies/search  — live TMDB search
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/movies/search")
async def search_tmdb_movies(
    background_tasks: BackgroundTasks,
    q: str = Query(..., min_length=1, description="Search query"),
    page: int = Query(1, ge=1),
    auto_import: bool = Query(False, description="Import found movies into DB"),
    auto_process: bool = Query(False, description="Run NLP after import (requires auto_import)"),
    current_user: str = Depends(verify_admin),
):
    """
    Search TMDB live by title.

    With ?auto_import=true  : any movie not already in DB is imported.
    With ?auto_process=true : NLP is also queued for each imported movie.
    """
    try:
        results = tmdb_service.search_movies(q, page=page)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"TMDB search error: {exc}")

    output = []
    imported = 0

    for m in results:
        tid      = m.get("id")
        in_db    = bool(movies_collection.find_one({"tmdb_id": tid}, {"_id": 1}))
        entry    = {
            "tmdb_id":       tid,
            "title":         m.get("title", ""),
            "release_date":  m.get("release_date"),
            "vote_average":  m.get("vote_average"),
            "poster_url":    tmdb_service.poster_url(m.get("poster_path")),
            "overview":      (m.get("overview") or "")[:200],
            "in_database":   in_db,
        }

        if auto_import and not in_db and tid:
            try:
                full_data = tmdb_service.get_full_movie_data(tid)
                doc       = _build_movie_doc(tid, full_data)
                movies_collection.insert_one(doc)
                entry["in_database"] = True
                entry["imported"]    = True
                imported += 1

                if auto_process and doc["review_count"] > 0:
                    background_tasks.add_task(_nlp_task, tid)
            except Exception as exc:
                logger.warning("search import failed for tmdb_id=%d: %s", tid, exc)
                entry["import_error"] = str(exc)

        output.append(entry)

    return {
        "query":    q,
        "page":     page,
        "results":  output,
        "imported": imported,
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST /movies/process/{tmdb_id}  — manual NLP trigger
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/movies/process/{movie_id}")
async def process_movie_reviews(
    movie_id: str,
    background_tasks: BackgroundTasks,
    refresh_reviews: bool = Query(
        False,
        description="Re-fetch latest reviews from TMDB before NLP",
    ),
    current_user: str = Depends(verify_admin),
):
    """
    Trigger NLP processing for a movie's reviews.

    movie_id  can be either:
      • An integer TMDB ID  (e.g. 550)    — looks up via tmdb_id field
      • A MongoDB ObjectId string          — looks up via _id field
        (needed for bulk-uploaded movies that have no TMDB ID)

    With ?refresh_reviews=true the latest reviews are pulled from TMDB
    first (only works when the movie has a valid tmdb_id).
    """
    from bson import ObjectId

    # Try to resolve the movie from DB
    movie_data = None
    is_tmdb_id = False

    # 1. Try as integer tmdb_id
    try:
        tid = int(movie_id)
        movie_data = movies_collection.find_one({"tmdb_id": tid})
        if movie_data:
            is_tmdb_id = True
    except (ValueError, TypeError):
        pass

    # 2. Fall back to MongoDB _id (ObjectId) — works for bulk-upload stubs
    if movie_data is None:
        try:
            movie_data = movies_collection.find_one({"_id": ObjectId(movie_id)})
        except Exception:
            pass

    if not movie_data:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Movie '{movie_id}' not found. "
                "Supply either a TMDB integer ID or a MongoDB ObjectId string."
            ),
        )

    # Optionally refresh reviews from TMDB (only possible with a real tmdb_id)
    tmdb_id = movie_data.get("tmdb_id")
    if refresh_reviews:
        if not isinstance(tmdb_id, int):
            logger.warning(
                "refresh_reviews requested but movie '%s' has no tmdb_id — skipping refresh",
                movie_data.get("title"),
            )
        else:
            try:
                fresh_reviews = tmdb_service.get_movie_reviews(tmdb_id)
                movies_collection.update_one(
                    {"_id": movie_data["_id"]},
                    {"$set": {
                        "reviews":      [r.model_dump() for r in fresh_reviews],
                        "review_count": len(fresh_reviews),
                        "updated_at":   datetime.utcnow(),
                    }},
                )
                logger.info(
                    "refresh_reviews: updated %d reviews for tmdb_id=%d",
                    len(fresh_reviews), tmdb_id,
                )
                # Re-fetch to get updated reviews
                movie_data = movies_collection.find_one({"_id": movie_data["_id"]})
            except Exception as exc:
                logger.warning(
                    "review refresh failed for tmdb_id=%d: %s", tmdb_id, exc
                )

    if not movie_data.get("reviews"):
        raise HTTPException(
            status_code=400,
            detail="No reviews available for NLP processing.",
        )

    # Queue NLP — always use _id so it works for both TMDB and bulk movies
    object_id_str = str(movie_data["_id"])
    background_tasks.add_task(_nlp_task_by_id, object_id_str)

    return {
        "message":         "NLP processing queued",
        "movie_id":        movie_id,
        "resolved_as":     "tmdb_id" if is_tmdb_id else "mongo_id",
        "title":           movie_data.get("title"),
        "source":          movie_data.get("source"),
        "reviews_queued":  len(movie_data.get("reviews", [])),
        "refresh_reviews": refresh_reviews,
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST /movies/process-all
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/movies/process-all")
async def process_all_movies(
    background_tasks: BackgroundTasks,
    current_user: str = Depends(verify_admin),
):
    """
    Queue NLP for every movie in the DB that has reviews but no analysis yet.
    Works for both TMDB-sourced movies AND bulk-uploaded stubs (which have
    no tmdb_id field).
    """
    movies = list(movies_collection.find(
        {"analysis": None, "reviews": {"$exists": True, "$ne": []}},
        {"_id": 1, "title": 1},
    ))
    count = 0
    for movie in movies:
        # Always use _id — works for both TMDB and bulk movies
        background_tasks.add_task(_nlp_task_by_id, str(movie["_id"]))
        count += 1

    return {
        "message": f"NLP queued for {count} movies",
        "queued":  count,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Analytics
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/analytics/overview")
async def get_analytics_overview(current_user: str = Depends(verify_admin)):
    """Get overview stats: total movies, review counts, processing status."""
    total_movies     = movies_collection.count_documents({})
    processed_movies = movies_collection.count_documents({"analysis": {"$ne": None}})
    total_reviews    = 0
    tmdb_sourced     = movies_collection.count_documents({"source": "tmdb"})
    bulk_sourced     = movies_collection.count_documents({"source": "bulk_upload"})

    for movie in movies_collection.find({}, {"review_count": 1, "reviews": 1}):
        # Use pre-computed review_count when available (newer docs)
        total_reviews += movie.get("review_count") or len(movie.get("reviews", []))

    return {
        "total_movies":      total_movies,
        "processed_movies":  processed_movies,
        "unprocessed_movies": total_movies - processed_movies,
        "total_reviews":     total_reviews,
        "tmdb_sourced":      tmdb_sourced,
        "bulk_sourced":      bulk_sourced,
        "bulk_analyses":     bulk_analysis_collection.count_documents({}),
    }


@router.get("/analytics/top-aspects")
async def get_top_aspect_movies(
    aspect: str = Query("story", description="story | acting | music | pacing"),
    limit: int = Query(10, ge=1, le=50),
    current_user: str = Depends(verify_admin),
):
    """Return top movies ranked by a given aspect sentiment score."""
    valid = ["story", "acting", "music", "pacing"]
    if aspect not in valid:
        raise HTTPException(400, detail=f"aspect must be one of {valid}")

    movies = list(
        movies_collection.find(
            {"analysis": {"$ne": None}},
            {"tmdb_id": 1, "title": 1, "poster_url": 1, "analysis.aspect_scores": 1},
        ).limit(200)
    )

    scored = sorted(
        movies,
        key=lambda m: (m.get("analysis") or {}).get("aspect_scores", {}).get(aspect, 0),
        reverse=True,
    )[:limit]

    return [
        {
            "tmdb_id":    m["tmdb_id"],
            "title":      m["title"],
            "poster_url": m.get("poster_url"),
            "score":      (m.get("analysis") or {}).get("aspect_scores", {}).get(aspect, 0),
        }
        for m in scored
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Bulk CSV upload
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/upload-reviews")
async def upload_reviews(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: str = Depends(verify_admin),
):
    """
    Accept a CSV with columns [movie_name, review].

    Workflow:
      1. Validate file type and readability.
      2. Save the raw file to Input_reviews/Incomplete/.
      3. Queue background NLP processing (with optional TMDB enrichment).
      4. Return immediately — results land in MongoDB bulk_movie_analysis.

    Track progress : GET /api/admin/file-logs
    View results   : GET /api/admin/bulk-analyses
    """
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, detail="Only CSV files are accepted.")

    raw_bytes = await file.read()
    if not raw_bytes.strip():
        raise HTTPException(400, detail="Uploaded file is empty.")

    try:
        pd.read_csv(io.BytesIO(raw_bytes), nrows=5)
    except Exception as exc:
        raise HTTPException(400, detail=f"Cannot parse CSV: {exc}")

    safe_name = Path(file.filename).name
    dest_path = INCOMPLETE_DIR / safe_name

    if dest_path.exists():
        ts        = datetime.utcnow().strftime("%Y%m%d%H%M%S")
        dest_path = INCOMPLETE_DIR / f"{dest_path.stem}_{ts}{dest_path.suffix}"

    dest_path.write_bytes(raw_bytes)
    logger.info("Saved uploaded file → %s", dest_path)

    background_tasks.add_task(background_process_file, dest_path, current_user)
    logger.info("Queued background_process_file for %s", dest_path.name)

    return {
        "status":      "processing",
        "file_name":   dest_path.name,
        "queued_path": str(dest_path),
        "message": (
            f"File '{dest_path.name}' saved and queued for NLP processing. "
            "Track progress at GET /api/admin/file-logs . "
            "View results at GET /api/admin/bulk-analyses ."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# File processing logs
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/file-logs")
async def get_file_logs(
    limit: int = Query(50, ge=1, le=200),
    status_filter: Optional[str] = None,
    current_user: str = Depends(verify_admin),
):
    """Retrieve file-processing event logs (success | retry | failed)."""
    query: Dict[str, Any] = {}
    if status_filter:
        if status_filter not in ("success", "retry", "failed"):
            raise HTTPException(
                400,
                detail="status_filter must be 'success', 'retry', or 'failed'",
            )
        query["status"] = status_filter

    cursor = (
        file_processing_logs
        .find(query, {"_id": 0})
        .sort("timestamp", -1)
        .limit(limit)
    )
    return list(cursor)


# ─────────────────────────────────────────────────────────────────────────────
# Bulk analyses
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/bulk-analyses")
async def get_bulk_analyses(
    limit: int = Query(50, ge=1, le=200),
    overall_sentiment: Optional[str] = None,
    current_user: str = Depends(verify_admin),
):
    """Retrieve stored bulk-CSV analyses from MongoDB."""
    query: Dict[str, Any] = {}
    if overall_sentiment:
        if overall_sentiment not in ("Positive", "Neutral", "Negative"):
            raise HTTPException(
                400,
                detail="overall_sentiment must be Positive, Neutral, or Negative",
            )
        query["overall_sentiment"] = overall_sentiment

    cursor = (
        bulk_analysis_collection
        .find(query, {"_id": 0})
        .sort("model_metadata.processed_at", -1)
        .limit(limit)
    )
    return list(cursor)


# ─────────────────────────────────────────────────────────────────────────────
# Training logs
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/training-logs")
async def get_training_logs(
    limit: int = Query(20, ge=1, le=100),
    current_user: str = Depends(verify_admin),
):
    """
    Retrieve ML training run records logged by train_pipeline.py.
    Sorted by most recent first.
    """
    cursor = (
        model_training_logs
        .find({}, {"_id": 0})
        .sort("trained_on", -1)
        .limit(limit)
    )
    return list(cursor)


@router.get("/training-logs/latest")
async def get_latest_training_run(current_user: str = Depends(verify_admin)):
    """Return metrics from the most recent training run."""
    doc = model_training_logs.find_one({}, {"_id": 0}, sort=[("trained_on", -1)])
    if not doc:
        raise HTTPException(
            404,
            detail="No training runs found. Run ml/train_pipeline.py first.",
        )
    return doc


# ─────────────────────────────────────────────────────────────────────────────
# Training trigger
# ─────────────────────────────────────────────────────────────────────────────

def _run_training_pipeline(epochs: int, max_train: Optional[int]) -> None:
    """Background task: launch XLM-RoBERTa fine-tuning."""
    try:
        from ml.train_pipeline import run_training
        logger.info("Training pipeline started (epochs=%d) …", epochs)
        metrics = run_training(epochs=epochs, max_train_samples=max_train)
        logger.info(
            "Training complete — val_acc=%.4f  f1=%.4f",
            metrics["validation_accuracy"],
            metrics["f1_score"],
        )
    except Exception as exc:
        logger.error("Training pipeline FAILED: %s", exc, exc_info=True)


@router.post("/trigger-training")
async def trigger_training(
    background_tasks: BackgroundTasks,
    epochs: int = Query(3, ge=1, le=20),
    max_train_samples: Optional[int] = Query(None, ge=10),
    current_user: str = Depends(verify_admin),
):
    """
    Kick off the XLM-RoBERTa fine-tuning pipeline in the background.

    Args:
        epochs:            Training epochs (default 3).
        max_train_samples: Cap training rows (handy for quick sanity checks).
    """
    background_tasks.add_task(_run_training_pipeline, epochs, max_train_samples)
    return {
        "status":  "accepted",
        "message": (
            f"Training pipeline queued (epochs={epochs}). "
            "Monitor progress at GET /api/admin/training-logs."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# User management
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/users/make-admin/{username}")
async def make_user_admin(
    username: str,
    current_user: str = Depends(verify_admin),
):
    """Grant admin privileges to a user."""
    result = users_collection.update_one(
        {"username": username},
        {"$set": {"is_admin": True}},
    )
    if result.modified_count == 0:
        raise HTTPException(404, detail="User not found or already admin")
    return {"message": f"User {username} is now an admin"}
