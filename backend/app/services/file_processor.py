"""
File Processor Service  —  OTT Review Intelligence System
==========================================================
Watches backend/app/Input_reviews/Incomplete/ for new CSV files,
processes them through the full NLP pipeline (synchronously, called
from a FastAPI BackgroundTask thread), stores results in MongoDB,
and moves the file to Input_reviews/completed/.

Usage (standalone directory watcher, optional):
    python -m app.services.file_processor

In FastAPI the entry-point is background_process_file(), which is
scheduled via BackgroundTasks in /api/admin/upload-reviews.
"""

import asyncio
import logging
import re
import shutil
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Directory layout ──────────────────────────────────────────────────────────
_BASE          = Path(__file__).resolve().parent.parent   # .../backend/app/
INCOMPLETE_DIR = _BASE / "Input_reviews" / "Incomplete"
COMPLETED_DIR  = _BASE / "Input_reviews" / "completed"

# Ensure dirs exist on import
INCOMPLETE_DIR.mkdir(parents=True, exist_ok=True)
COMPLETED_DIR.mkdir(parents=True, exist_ok=True)

# ── Retry configuration ───────────────────────────────────────────────────────
MAX_RETRIES     = 3
RETRY_DELAY_S   = 5          # seconds between retries
POLL_INTERVAL_S = 10         # seconds between directory polls (standalone mode)

# ── In-process lock: prevents two threads claiming the same file ──────────────
# Key: canonical file stem (before rename); Value: True while processing.
_PROCESSING_LOCK: Dict[str, bool] = {}
_LOCK_MUTEX = threading.Lock()


# ═════════════════════════════════════════════════════════════════════════════
# CSV parsing helpers
# ═════════════════════════════════════════════════════════════════════════════

def _detect_review_column(df: pd.DataFrame) -> Optional[str]:
    """
    Detect which column holds the review text.
    Accepts: review, code_mixed_review, text, Review, Text.
    Falls back to the first string column with avg length > 20.
    """
    candidates = ["review", "code_mixed_review", "text", "Review", "Text"]
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        if df[c].dtype == object and df[c].dropna().str.len().mean() > 20:
            return c
    return None


def _detect_movie_column(df: pd.DataFrame) -> Optional[str]:
    """
    Detect which column holds the movie name.
    Accepts: movie_name, movie, Movie, title.
    """
    candidates = ["movie_name", "movie", "Movie", "title"]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def parse_review_csv(file_path: Path) -> Dict[str, List[str]]:
    """
    Read a CSV and return { movie_name: [review1, review2, ...] }.

    Raises:
        ValueError if required columns cannot be found or file is empty.

    NOTE: file_path may point to a .processing_<name>.csv file that was
    renamed by _claim_file_for_processing() — this is intentional.
    """
    try:
        df = pd.read_csv(file_path)
    except Exception as exc:
        raise ValueError(f"Cannot read CSV '{file_path.name}': {exc}") from exc

    if df.empty:
        raise ValueError(f"CSV file is empty: {file_path.name}")

    review_col = _detect_review_column(df)
    if review_col is None:
        raise ValueError(
            f"No recognizable review column in '{file_path.name}'. "
            f"Found columns: {list(df.columns)}"
        )

    movie_col = _detect_movie_column(df)
    if movie_col:
        df = df.rename(columns={movie_col: "movie_name", review_col: "review"})
    else:
        # No movie column: strip .processing_ prefix to recover original stem
        stem = file_path.stem
        if stem.startswith("processing_"):
            stem = stem[len("processing_"):]
        df["movie_name"] = stem.replace("_", " ").title()
        df = df.rename(columns={review_col: "review"})

    df = df.dropna(subset=["review"])
    df["review"] = df["review"].astype(str).str.strip()
    df = df[df["review"].str.len() > 5]

    if df.empty:
        raise ValueError(
            f"No valid reviews found in '{file_path.name}' after filtering."
        )

    grouped: Dict[str, List[str]] = {}
    for movie, group in df.groupby("movie_name"):
        grouped[str(movie)] = group["review"].tolist()

    return grouped


# ═════════════════════════════════════════════════════════════════════════════
# Claim-file helper (Fix 1: prevent duplicate processing)
# ═════════════════════════════════════════════════════════════════════════════

def _claim_file_for_processing(file_path: Path) -> Optional[Path]:
    """
    Atomically claim *file_path* for exclusive processing by:
      1. Checking an in-process dict so two BackgroundTask threads
         never both start on the same file.
      2. Renaming the file to `.processing_<name>.csv` so the
         standalone directory watcher never picks it up.

    Returns:
        The new path (.processing_*.csv) on success.
        None if the file was already claimed / doesn't exist.
    """
    stem = file_path.stem          # e.g.  "train_pos_6000"
    suffix = file_path.suffix      # ".csv"

    with _LOCK_MUTEX:
        if _PROCESSING_LOCK.get(stem):
            logger.warning("_claim_file: '%s' already claimed by another thread — skip.", stem)
            return None
        if not file_path.exists():
            logger.warning("_claim_file: '%s' no longer exists — skip.", file_path)
            return None
        _PROCESSING_LOCK[stem] = True

    # Rename outside the short mutex to avoid blocking other threads
    new_path = file_path.parent / f"processing_{stem}{suffix}"
    try:
        file_path.rename(new_path)
        logger.info("_claim_file: renamed '%s' -> '%s'", file_path.name, new_path.name)
        return new_path
    except Exception as exc:
        # Rename failed (e.g. race with another process) — release lock
        with _LOCK_MUTEX:
            _PROCESSING_LOCK.pop(stem, None)
        logger.warning("_claim_file: rename failed for '%s': %s", file_path.name, exc)
        return None


def _release_file_lock(stem: str) -> None:
    """Release in-process lock for *stem* after processing completes or fails."""
    with _LOCK_MUTEX:
        _PROCESSING_LOCK.pop(stem, None)


# ═════════════════════════════════════════════════════════════════════════════
# Database helpers (lazy imports to avoid circular dependency at load time)
# ═════════════════════════════════════════════════════════════════════════════

def _get_bulk_collection():
    """Return the bulk_movie_analysis collection."""
    from app.database import bulk_analysis_collection
    return bulk_analysis_collection


def _get_log_collection():
    """Return the file_processing_logs collection."""
    from app.database import file_processing_logs
    return file_processing_logs


def _get_collections():
    """Return (bulk_analysis_collection, file_processing_logs)."""
    return _get_bulk_collection(), _get_log_collection()


def _enrich_from_tmdb(movie_name: str) -> dict:
    """
    Search TMDB for `movie_name` and return a rich document ready to store
    in the movies collection.

    Falls back to a minimal stub if TMDB cannot be reached or the movie
    is not found.

    Fetches:
        • Poster URL + poster_path
        • Backdrop URL
        • Genres (list of strings)
        • Keywords / hashtags
        • Overview, tagline, runtime
        • Vote average + vote count
        • Release date
        • Credits (cast + crew)
        • Trailers (YouTube)
    """
    from app.services.tmdb_service import tmdb_service

    now_iso = datetime.utcnow().isoformat()
    base_stub = {
        "title":       movie_name,
        "source":      "bulk_upload",
        "created_at":  now_iso,
        "updated_at":  now_iso,
        "genres":      [],
        "keywords":    [],
        "overview":    "",
        "popularity":  0.0,
    }

    try:
        # ── Step 1: Search TMDB for this movie title ──────────────────────────
        results = tmdb_service.search_movies(movie_name, page=1)
        if not results:
            logger.info("  TMDB search: no results for '%s' — using bare stub.", movie_name)
            return base_stub

        # Pick the best match: prefer exact title (case-insensitive), else top result
        best = None
        movie_name_lower = movie_name.lower()
        for r in results:
            if (r.get("title") or "").lower() == movie_name_lower:
                best = r
                break
        if best is None:
            best = results[0]  # top TMDB hit

        tmdb_id = best.get("id")
        logger.info(
            "  TMDB search matched '%s' → tmdb_id=%s  title='%s'",
            movie_name, tmdb_id, best.get("title"),
        )

        # ── Step 2: Fetch full details ─────────────────────────────────────────
        details = tmdb_service.get_movie_details(tmdb_id)

        # ── Step 3: Genres (convert [{"id":18,"name":"Drama"}] → ["Drama"]) ───
        genre_names = [g["name"] for g in details.get("genres", [])]

        # ── Step 4: Keywords (hashtags) ────────────────────────────────────────
        try:
            keywords = tmdb_service.get_movie_keywords(tmdb_id)
        except Exception as exc:
            logger.warning("  Keywords fetch failed for '%s': %s", movie_name, exc)
            keywords = []

        # ── Step 5: Credits (cast + crew) ──────────────────────────────────────
        credits = None
        try:
            credits = tmdb_service.get_movie_credits(tmdb_id)
        except Exception as exc:
            logger.warning("  Credits fetch failed for '%s': %s", movie_name, exc)

        # ── Step 6: Trailers ───────────────────────────────────────────────────
        videos = []
        try:
            videos = tmdb_service.get_movie_videos(tmdb_id)
        except Exception as exc:
            logger.warning("  Videos fetch failed for '%s': %s", movie_name, exc)

        # ── Step 7: Certification (India IN → US → any) ────────────────────────
        certification = ""
        try:
            certification = tmdb_service.get_movie_certification(tmdb_id, preferred_country="IN")
            logger.info("  Certification for '%s': '%s'", movie_name, certification or "N/A")
        except Exception as exc:
            logger.warning("  Certification fetch failed for '%s': %s", movie_name, exc)

        # ── Step 8: Poster + backdrop URLs ─────────────────────────────────────
        poster_path   = details.get("poster_path")
        backdrop_path = details.get("backdrop_path")
        poster_url    = tmdb_service.poster_url(poster_path)
        backdrop_url  = tmdb_service.backdrop_url(backdrop_path)

        # ── Assemble final enriched document ──────────────────────────────────
        enriched = {
            "tmdb_id":        tmdb_id,
            "title":          details.get("title", movie_name),
            "original_title": details.get("original_title"),
            "overview":       details.get("overview", ""),
            "tagline":        details.get("tagline"),
            "status":         details.get("status"),
            "runtime":        details.get("runtime"),
            "homepage":       details.get("homepage"),
            "release_date":   details.get("release_date"),
            "popularity":     details.get("popularity", 0.0),
            "vote_average":   details.get("vote_average"),
            "vote_count":     details.get("vote_count"),
            "poster_path":    poster_path,
            "backdrop_path":  backdrop_path,
            "poster_url":     poster_url,
            "backdrop_url":   backdrop_url,
            "genres":         genre_names,
            "keywords":       keywords,          # ← hashtags / thematic tags
            "certification":  certification,     # ← e.g. "U", "UA", "A" (India)
            "credits":        credits,           # ← {cast, crew}
            "videos":         videos,            # ← trailers
            "similar_movies": [],
            "source":         "bulk_upload",
            "created_at":     now_iso,
            "updated_at":     now_iso,
        }

        logger.info(
            "  TMDB enrichment complete for '%s': genres=%s, keywords=%d, cert='%s', poster=%s",
            movie_name, genre_names, len(keywords), certification or "N/A", "✓" if poster_url else "✗",
        )
        return enriched

    except Exception as exc:
        logger.warning(
            "  TMDB enrichment failed for '%s': %s — falling back to bare stub.",
            movie_name, exc,
        )
        return base_stub


def _get_or_create_movie_ref(
    movie_name: str,
    uploaded_by: str = "auto",
) -> str:
    """
    Look up *movie_name* in the ``movies`` collection (case-insensitive).

    * If the movie already exists → return its ``_id`` as a string.
    * If not → fetch enriched data from TMDB (poster, genres, keywords,
      overview, credits, trailers …), insert a rich document, and return
      the new ``_id``.

    Thread-safe: if two threads insert at the same time, the loser of
    the DuplicateKeyError race catches the error and reads back the
    winner's document instead of crashing.
    """
    from app.database import movies_collection
    from pymongo.errors import DuplicateKeyError

    def _find_existing() -> Optional[str]:
        doc = movies_collection.find_one(
            {"title": {"$regex": f"^{re.escape(movie_name)}$", "$options": "i"}},
            {"_id": 1},
        )
        return str(doc["_id"]) if doc else None

    # 1. Fast path — movie already exists
    movie_id = _find_existing()
    if movie_id:
        logger.info("  Movie '%s' found in movies (id=%s)", movie_name, movie_id)
        return movie_id

    # 2. Not found → enrich from TMDB before inserting
    logger.info("  Movie '%s' not in DB — fetching from TMDB …", movie_name)
    enriched_doc = _enrich_from_tmdb(movie_name)
    enriched_doc["uploaded_by"] = uploaded_by

    try:
        result   = movies_collection.insert_one(enriched_doc)
        movie_id = str(result.inserted_id)
        logger.info(
            "  Inserted enriched movies entry for '%s' (id=%s, tmdb_id=%s)",
            movie_name, movie_id, enriched_doc.get("tmdb_id", "N/A"),
        )
        return movie_id

    except DuplicateKeyError:
        # Another thread inserted first — read back the winner
        logger.info(
            "  _get_or_create race: '%s' inserted by another thread, reading it back.",
            movie_name,
        )
        movie_id = _find_existing()
        if movie_id:
            return movie_id
        raise RuntimeError(
            f"_get_or_create_movie_ref: cannot resolve movie '{movie_name}' after DuplicateKeyError"
        )


# ═════════════════════════════════════════════════════════════════════════════
# Logging helper
# ═════════════════════════════════════════════════════════════════════════════

def _log_file_event(
    file_name: str,
    status: str,
    attempt: int,
    details: Dict[str, Any],
) -> None:
    """Insert a processing event into file_processing_logs (best-effort)."""
    try:
        _get_log_collection().insert_one({
            "file_name":  file_name,
            "status":     status,
            "attempt":    attempt,
            "timestamp":  datetime.utcnow().isoformat(),
            "details":    details,
        })
    except Exception as exc:
        logger.debug("Could not write to file_processing_logs: %s", exc)


# ═════════════════════════════════════════════════════════════════════════════
# Processing core
# ═════════════════════════════════════════════════════════════════════════════

def process_csv_file(
    file_path: Path,
    uploaded_by: str = "auto",
) -> Dict[str, Any]:
    """
    Synchronous worker that:
      1. Validates and parses the CSV.
      2. Groups reviews by movie_name.
      3. Runs the full NLP pipeline for each movie.
      4. Upserts results into MongoDB bulk_movie_analysis.
      5. Stores LDA topics separately in movie_topic_analysis.
      6. Stores summary in movie_summaries.
      7. Moves the file to completed/ on success.

    Returns:
        {
          "file_name": str,
          "movies_processed": int,
          "results": [...],
          "processing_time_s": float,
        }

    Raises on unrecoverable error (caller decides on retry).
    """
    t0        = time.time()
    file_name = file_path.name
    logger.info("=" * 60)
    logger.info("▶ Processing CSV: %s", file_name)

    # ── Step 1: Parse ─────────────────────────────────────────────────────────
    grouped_reviews = parse_review_csv(file_path)
    logger.info("  Found %d movie(s) in %s", len(grouped_reviews), file_name)

    # ── Step 2: Load NLP processor (models, may take a while first time) ──────
    logger.info("  Loading NLP processor (model warm-up may take a few minutes)…")
    try:
        from app.services.bulk_nlp_processor import get_bulk_nlp_processor
        processor = get_bulk_nlp_processor()
        logger.info("  NLP processor ready.")
    except Exception as exc:
        logger.error("  FAILED to load NLP processor: %s", exc)
        logger.error(traceback.format_exc())
        raise RuntimeError(f"NLP processor init failed: {exc}") from exc

    # ── Step 3: NLP pipeline + upsert per movie ────────────────────────────────
    results: List[Dict[str, Any]] = []

    for movie_name, reviews in grouped_reviews.items():
        logger.info("  Processing '%s' (%d reviews)…", movie_name, len(reviews))
        try:
            # ── Stage 1: Fast Metrics (LDA, Sentiment, Aspects, NER) ──────────
            analysis = processor.process_movie_metrics(movie_name, reviews)
            cleaned_reviews = analysis.pop("_cleaned_reviews", [])
            
            analysis["source_file"] = file_name
            analysis["uploaded_by"] = uploaded_by
            analysis["status"]      = "processing"  # Temporary status

            now_iso = datetime.utcnow().isoformat()
            movie_id = _get_or_create_movie_ref(movie_name, uploaded_by)

            # Upsert into bulk_movie_analysis (Stage 1)
            bulk_col = _get_bulk_collection()
            bulk_col.update_one(
                {"movie_name": movie_name, "source_file": file_name},
                {"$set": {
                    **analysis,
                    "movie_ref_id": movie_id,
                    "updated_at":   now_iso,
                }},
                upsert=True,
            )

            # ── Stage 2: Heavy AI Summarization ───────────────────────────────
            logger.info("  Metrics saved for '%s'. Starting AI summarization...", movie_name)
            summary_data = processor._generate_summary(
                cleaned_reviews, movie_name, lda_topics=analysis.get("lda_topics", [])
            )
            
            final_update = {
                "summary":           summary_data["summary"],
                "key_insights":      summary_data["key_insights"],
                "overall_sentiment": summary_data["overall_sentiment"],
                "status":            "success",
                "updated_at":        datetime.utcnow().isoformat()
            }

            # Finalize bulk_movie_analysis
            bulk_col.update_one(
                {"movie_name": movie_name, "source_file": file_name},
                {"$set": final_update}
            )

            # -- 3b. Upsert LDA topics into movie_topic_analysis ---------------
            lda_topics = analysis.get("lda_topics", [])
            if lda_topics:
                try:
                    from app.database import movie_topic_analysis
                    movie_topic_analysis.update_one(
                        {"movie_name": movie_name},
                        {"$set": {
                            "movie_name":     movie_name,
                            "movie_ref_id":   movie_id,
                            "lda_topics":     lda_topics,
                            "source_file":    file_name,
                            "uploaded_by":    uploaded_by,
                            "model_metadata": analysis.get("model_metadata", {}),
                            "updated_at":     now_iso,
                        }},
                        upsert=True,
                    )
                except Exception as exc:
                    logger.warning("  Could not write movie_topic_analysis: %s", exc)

            # -- 3c. Upsert summary into movie_summaries -----------------------
            try:
                from app.database import movie_summaries
                movie_summaries.update_one(
                    {"movie_name": movie_name},
                    {"$set": {
                        "movie_name":        movie_name,
                        "movie_ref_id":      movie_id,
                        "summary":           final_update["summary"],
                        "key_insights":      final_update["key_insights"],
                        "overall_sentiment": final_update["overall_sentiment"],
                        "aspect_sentiment":  analysis.get("aspect_sentiment", {}),
                        "aspect_counts":     analysis.get("aspect_counts", {}),
                        "source_file":       file_name,
                        "uploaded_by":       uploaded_by,
                        "model_metadata":    analysis.get("model_metadata", {}),
                        "updated_at":        final_update["updated_at"],
                    }},
                    upsert=True,
                )
            except Exception as exc:
                logger.warning("  Could not write movie_summaries: %s", exc)

            # -- 3d. Write latest analysis ref back to movies ------------------
            try:
                from app.database import movies_collection
                from bson import ObjectId
                movies_collection.update_one(
                    {"_id": ObjectId(movie_id)},
                    {"$set": {
                        "last_bulk_analysis_at": final_update["updated_at"],
                        "overall_sentiment":     final_update["overall_sentiment"],
                        "updated_at":            final_update["updated_at"],
                    }},
                )
            except Exception as exc:
                logger.warning("  Could not update movies doc for '%s': %s", movie_name, exc)

            results.append({
                "movie_name":        movie_name,
                "movie_ref_id":      movie_id,
                "status":            "success",
            })

        except Exception as exc:
            logger.error("  NLP failed for '%s': %s", movie_name, exc)
            logger.error(traceback.format_exc())
            results.append({
                "movie_name": movie_name,
                "status":     "error",
                "error":      str(exc),
            })

    # ── Step 4: Move file to completed/ ───────────────────────────────────────
    dest = COMPLETED_DIR / file_name
    try:
        shutil.move(str(file_path), str(dest))
        logger.info("  Moved → completed/%s", file_name)
    except Exception as exc:
        logger.warning("  Could not move file to completed/: %s", exc)

    elapsed = round(time.time() - t0, 2)
    logger.info("▶ DONE: %s  (%.1fs)", file_name, elapsed)
    logger.info("=" * 60)

    return {
        "file_name":         file_name,
        "movies_processed":  len(results),
        "results":           results,
        "processing_time_s": elapsed,
    }


# ═════════════════════════════════════════════════════════════════════════════
# Retry wrapper
# ═════════════════════════════════════════════════════════════════════════════

def process_csv_with_retry(
    file_path: Path,
    uploaded_by: str = "auto",
    max_retries: int = MAX_RETRIES,
) -> Dict[str, Any]:
    """
    Wraps process_csv_file with up to `max_retries` attempts on failure.
    Logs each attempt to MongoDB file_processing_logs.
    """
    attempt   = 0
    last_exc: Optional[Exception] = None

    while attempt < max_retries:
        attempt += 1
        logger.info("Attempt %d/%d for %s", attempt, max_retries, file_path.name)
        try:
            result = process_csv_file(file_path, uploaded_by=uploaded_by)
            _log_file_event(
                file_name = file_path.name,
                status    = "success",
                attempt   = attempt,
                details   = result,
            )
            return result
        except Exception as exc:
            last_exc = exc
            logger.error("  Attempt %d failed: %s", attempt, exc)
            _log_file_event(
                file_name = file_path.name,
                status    = "retry" if attempt < max_retries else "failed",
                attempt   = attempt,
                details   = {"error": str(exc), "traceback": traceback.format_exc()},
            )
            if attempt < max_retries:
                logger.info("  Retrying in %ds…", RETRY_DELAY_S)
                time.sleep(RETRY_DELAY_S)

    raise RuntimeError(
        f"All {max_retries} attempts failed for {file_path.name}: {last_exc}"
    )


# ═════════════════════════════════════════════════════════════════════════════
# FastAPI BackgroundTask entry-point
# ═════════════════════════════════════════════════════════════════════════════

def background_process_file(
    file_path: Path,
    uploaded_by: str = "api",
) -> None:
    """
    Entry-point called by FastAPI BackgroundTasks AND the standalone watcher.

    Fix 1 — Duplicate processing prevention:
      Before doing any work, the file is atomically renamed to
      `.processing_<name>.csv`.  The watcher only picks up `.csv` files,
      so it will never see the renamed file.  A thread-level dict ensures
      a second BackgroundTask for the same file is rejected immediately.
    """
    # Strip .processing_ prefix to get the canonical stem for logging
    stem = file_path.stem
    if stem.startswith("processing_"):
        stem = stem[len("processing_"):]

    # Claim the file (rename + lock)
    claimed_path = _claim_file_for_processing(file_path)
    if claimed_path is None:
        logger.info("background_process_file: '%s' already claimed — nothing to do.", file_path.name)
        return

    logger.info("\nBackgroundTask START  file: %s  uploaded_by: %s\n",
                claimed_path.name, uploaded_by)
    print(f"\nBackground processing STARTED for: {claimed_path.name}")

    try:
        result = process_csv_with_retry(claimed_path, uploaded_by=uploaded_by)
        msg = (
            f"Background processing COMPLETE  {result['file_name']}  "
            f"movies={result['movies_processed']}  "
            f"time={result['processing_time_s']}s"
        )
        logger.info(msg)
        print(f"\n{msg}\n")
    except Exception as exc:
        msg = f"Background processing FAILED  {claimed_path.name}  error={exc}"
        logger.error(msg)
        logger.error(traceback.format_exc())
        print(f"\n{msg}\n")
    finally:
        _release_file_lock(stem)


# ═════════════════════════════════════════════════════════════════════════════
# Standalone directory watcher (optional, runs as __main__)
# ═════════════════════════════════════════════════════════════════════════════

async def _watch_incomplete_dir() -> None:
    """
    Async loop that polls INCOMPLETE_DIR every POLL_INTERVAL_S seconds.
    Only picks up plain `.csv` files — `.processing_*.csv` files are
    already claimed by a BackgroundTask and are intentionally ignored.
    """
    logger.info(
        "File watcher started — polling %s every %ds",
        INCOMPLETE_DIR, POLL_INTERVAL_S,
    )
    seen: set = set()

    while True:
        # Only plain .csv files — NOT .processing_*.csv
        csv_files = {
            fp for fp in INCOMPLETE_DIR.glob("*.csv")
            if not fp.stem.startswith("processing_")
        }
        new_files = csv_files - seen
        for fp in sorted(new_files):
            seen.add(fp)
            logger.info("Detected new CSV: %s", fp.name)
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                background_process_file,
                fp,
                "watcher",
            )
        await asyncio.sleep(POLL_INTERVAL_S)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_watch_incomplete_dir())
