"""
TMDB Service  —  OTT Review Intelligence System
================================================
Full client for The Movie Database (TMDB) REST API v3.

Capabilities:
  • Movie details, credits, keywords, videos, similar movies
  • Paginated review fetching (all pages, caped at max_pages)
  • Popular / top-rated / now-playing movie lists
  • Genre list & ID→name mapping
  • Robust retry logic with exponential back-off (429 / 5xx)
  • Timeout protection on every request

Config (from .env / Settings):
    TMDB_API_KEY   — your TMDB v3 API key
    TMDB_BASE_URL  — defaults to https://api.themoviedb.org/3
"""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.config import settings
from app.models.movie import Review

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

_POSTER_BASE    = "https://image.tmdb.org/t/p/w500"
_BACKDROP_BASE  = "https://image.tmdb.org/t/p/original"
_TIMEOUT        = (5, 30)        # (connect_timeout, read_timeout) seconds
_MAX_RETRIES    = 3
_RETRY_BACKOFF  = 1.5            # seconds  (doubles each attempt)
_DEFAULT_MAX_REVIEW_PAGES = 5    # fetch at most 5 pages × 20 reviews = 100


# ─────────────────────────────────────────────────────────────────────────────
# HTTP session with retry
# ─────────────────────────────────────────────────────────────────────────────

def _build_session() -> requests.Session:
    """Return a requests Session with automatic retry on network errors."""
    session = requests.Session()
    retry = Retry(
        total=_MAX_RETRIES,
        backoff_factor=_RETRY_BACKOFF,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://",  adapter)
    return session


# ─────────────────────────────────────────────────────────────────────────────
# TMDBService
# ─────────────────────────────────────────────────────────────────────────────

class TMDBService:
    """
    Full-featured TMDB API v3 client.

    All methods raise requests.HTTPError on non-2xx responses
    (after exhausting retries).
    """

    def __init__(self) -> None:
        self.api_key  = settings.tmdb_api_key
        self.base_url = settings.tmdb_base_url.rstrip("/")
        self._session = _build_session()

        if not self.api_key:
            logger.warning(
                "TMDB_API_KEY is not set — all TMDB calls will fail with 401."
            )

    # =========================================================================
    # Core HTTP helper
    # =========================================================================

    def _get(self, endpoint: str, params: Optional[Dict] = None) -> Dict:
        """
        Perform a GET request to {base_url}/{endpoint}.

        Automatically injects api_key and handles 429 rate-limit with an
        extra sleep before letting the retry adapter handle it.
        """
        url    = f"{self.base_url}/{endpoint.lstrip('/')}"
        params = dict(params or {})
        params["api_key"] = self.api_key

        try:
            resp = self._session.get(url, params=params, timeout=_TIMEOUT)
        except requests.exceptions.Timeout:
            raise RuntimeError(f"TMDB request timed out: {endpoint}")
        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(f"TMDB connection error: {exc}")

        if resp.status_code == 429:
            wait = int(resp.headers.get("Retry-After", 10))
            logger.warning("TMDB rate-limited — sleeping %ds …", wait)
            time.sleep(wait)
            resp = self._session.get(url, params=params, timeout=_TIMEOUT)

        resp.raise_for_status()
        return resp.json()

    # =========================================================================
    # Image URL helpers
    # =========================================================================

    @staticmethod
    def poster_url(path: Optional[str]) -> Optional[str]:
        """Return full poster URL or None."""
        return f"{_POSTER_BASE}{path}" if path else None

    @staticmethod
    def backdrop_url(path: Optional[str]) -> Optional[str]:
        """Return full backdrop URL or None."""
        return f"{_BACKDROP_BASE}{path}" if path else None

    # =========================================================================
    # Movie metadata
    # =========================================================================

    def get_movie_details(self, tmdb_id: int) -> Dict:
        """
        Fetch full movie details.

        Returns the raw TMDB JSON including:
          id, title, original_title, overview, genres, popularity,
          vote_average, vote_count, release_date, runtime,
          poster_path, backdrop_path, status, tagline, homepage,
          production_companies, spoken_languages, origin_country
        """
        return self._get(f"movie/{tmdb_id}")

    def get_movie_credits(self, tmdb_id: int) -> Dict:
        """
        Fetch cast and crew for a film.

        Returns:
            {
              "cast": [ {"name": str, "character": str, "order": int, ...}, ... ],
              "crew": [ {"name": str, "job": str, "department": str, ...}, ... ],
            }
        """
        data = self._get(f"movie/{tmdb_id}/credits")
        return {
            "cast": [
                {
                    "name":       m.get("name", ""),
                    "character":  m.get("character", ""),
                    "order":      m.get("order", 99),
                    "profile_path": m.get("profile_path"),
                }
                for m in data.get("cast", [])[:20]          # top-20 cast members
            ],
            "crew": [
                {
                    "name":       m.get("name", ""),
                    "job":        m.get("job", ""),
                    "department": m.get("department", ""),
                }
                for m in data.get("crew", [])
                if m.get("job") in ("Director", "Producer", "Screenplay", "Writer")
            ],
        }

    def get_movie_keywords(self, tmdb_id: int) -> List[str]:
        """
        Return list of keyword strings attached to a movie.

        Example: ["superhero", "based on comic book", "new york city"]
        """
        data = self._get(f"movie/{tmdb_id}/keywords")
        return [kw["name"] for kw in data.get("keywords", [])]

    def get_movie_videos(self, tmdb_id: int) -> List[Dict]:
        """
        Return trailers and teasers for a movie.

        Each item: {"name": str, "key": str (YouTube ID), "type": str, "site": str}
        Filtered to YouTube only, sorted Trailers first.
        """
        data   = self._get(f"movie/{tmdb_id}/videos")
        videos = [
            {
                "name": v.get("name", ""),
                "key":  v.get("key", ""),
                "type": v.get("type", ""),
                "site": v.get("site", ""),
                "url":  f"https://www.youtube.com/watch?v={v['key']}"
                        if v.get("site") == "YouTube" else None,
            }
            for v in data.get("results", [])
            if v.get("site") == "YouTube"
        ]
        # Sort: Trailer → Teaser → Clip → everything else
        order = {"Trailer": 0, "Teaser": 1, "Clip": 2}
        videos.sort(key=lambda v: order.get(v["type"], 99))
        return videos[:5]

    def get_movie_certification(
        self,
        tmdb_id: int,
        preferred_country: str = "IN",
    ) -> str:
        """
        Return the content certification (age rating) for *tmdb_id*.

        Lookup priority:
          1. ``preferred_country`` (default: India / "IN")
          2. United States ("US") as a universal fallback
          3. First country with a non-empty certification

        Examples of Indian certifications: "U", "UA", "A", "S"
        Examples of US certifications: "G", "PG", "PG-13", "R", "NC-17"

        Returns an empty string if no certification is found.
        """
        data    = self._get(f"movie/{tmdb_id}/release_dates")
        results = data.get("results", [])

        # Build a quick map: iso_3166_1 → first non-empty certification
        cert_map: Dict[str, str] = {}
        for country in results:
            iso = country.get("iso_3166_1", "")
            for release in country.get("release_dates", []):
                cert = (release.get("certification") or "").strip()
                if cert and iso not in cert_map:
                    cert_map[iso] = cert

        # Priority: preferred country → US → any
        cert = (
            cert_map.get(preferred_country)
            or cert_map.get("US")
            or (next(iter(cert_map.values())) if cert_map else "")
        )

        logger.debug(
            "Certification for tmdb_id=%d  country=%s  cert='%s'",
            tmdb_id, preferred_country, cert,
        )
        return cert

    def get_similar_movies(self, tmdb_id: int, page: int = 1) -> List[Dict]:
        """Return list of similar movies (basic metadata only)."""
        data = self._get(f"movie/{tmdb_id}/similar", {"page": page})
        return [
            {
                "tmdb_id":      m.get("id"),
                "title":        m.get("title", ""),
                "poster_path":  m.get("poster_path"),
                "vote_average": m.get("vote_average"),
                "release_date": m.get("release_date"),
            }
            for m in data.get("results", [])[:10]
        ]

    # =========================================================================
    # Reviews
    # =========================================================================

    def get_movie_reviews(
        self,
        tmdb_id: int,
        max_pages: int = _DEFAULT_MAX_REVIEW_PAGES,
    ) -> List[Review]:
        """
        Fetch all available TMDB reviews for a movie across multiple pages.

        Args:
            tmdb_id:   TMDB movie ID.
            max_pages: Maximum pages to fetch (20 reviews/page).
                       Default 5 → up to 100 reviews.

        Returns:
            List[Review] sorted by created_at descending.
        """
        reviews: List[Review] = []
        page       = 1
        total_pages = 1

        while page <= min(total_pages, max_pages):
            try:
                data        = self._get(f"movie/{tmdb_id}/reviews", {"page": page})
                total_pages = data.get("total_pages", 1)

                for result in data.get("results", []):
                    content = (result.get("content") or "").strip()
                    if not content:
                        continue
                    reviews.append(
                        Review(
                            author     = result.get("author", "Anonymous"),
                            content    = content,
                            rating     = result.get("author_details", {}).get("rating"),
                            created_at = result.get("created_at"),
                        )
                    )
                page += 1

            except Exception as exc:
                logger.warning(
                    "Could not fetch reviews page %d for tmdb_id=%d: %s",
                    page, tmdb_id, exc,
                )
                break

        # Sort most-recent first
        def _ts(r: Review) -> str:
            return r.created_at or ""

        reviews.sort(key=_ts, reverse=True)
        logger.info(
            "Fetched %d reviews for tmdb_id=%d (pages 1–%d)",
            len(reviews), tmdb_id, page - 1,
        )
        return reviews

    # =========================================================================
    # Discovery / search
    # =========================================================================

    def search_movies(self, query: str, page: int = 1) -> List[Dict]:
        """
        Search TMDB for movies matching *query*.

        Returns a list of basic movie dicts (use get_movie_details for full info).
        """
        data = self._get("search/movie", {"query": query, "page": page})
        return data.get("results", [])

    def get_popular_movies(self, page: int = 1) -> List[Dict]:
        """Return the current popular movies list from TMDB."""
        data = self._get("movie/popular", {"page": page})
        return data.get("results", [])

    def get_top_rated_movies(self, page: int = 1) -> List[Dict]:
        """Return the all-time top-rated movies from TMDB."""
        data = self._get("movie/top_rated", {"page": page})
        return data.get("results", [])

    def get_now_playing(self, page: int = 1) -> List[Dict]:
        """Return movies currently in theatres."""
        data = self._get("movie/now_playing", {"page": page})
        return data.get("results", [])

    def get_upcoming(self, page: int = 1) -> List[Dict]:
        """Return upcoming movies."""
        data = self._get("movie/upcoming", {"page": page})
        return data.get("results", [])

    # =========================================================================
    # Genre mapping
    # =========================================================================

    def get_genre_list(self) -> Dict[int, str]:
        """Return {genre_id: genre_name} mapping for all movie genres."""
        data = self._get("genre/movie/list")
        return {g["id"]: g["name"] for g in data.get("genres", [])}

    # =========================================================================
    # Convenience: full movie enrichment
    # =========================================================================

    def get_full_movie_data(
        self,
        tmdb_id: int,
        fetch_credits: bool = True,
        fetch_keywords: bool = True,
        fetch_videos: bool = True,
        fetch_similar: bool = True,
        max_review_pages: int = _DEFAULT_MAX_REVIEW_PAGES,
    ) -> Dict[str, Any]:
        """
        One-shot helper used by the admin pipeline to gather everything
        needed before NLP processing.

        Returns a dict with keys:
            details, credits, keywords, videos, similar, reviews
        Each sub-key may be None / [] if the call failed.

        Always fetches 'details' and 'reviews'.
        Other sections are fetched only when their flag is True.
        """
        result: Dict[str, Any] = {
            "details": None,
            "credits": None,
            "keywords": [],
            "videos":   [],
            "similar":  [],
            "reviews":  [],
        }

        # ── details (critical — raises on failure) ────────────────────────────
        result["details"] = self.get_movie_details(tmdb_id)
        logger.info("TMDB details fetched for tmdb_id=%d  title='%s'",
                    tmdb_id, result["details"].get("title", "?"))

        # ── reviews (critical — raises on failure) ────────────────────────────
        result["reviews"] = self.get_movie_reviews(
            tmdb_id, max_pages=max_review_pages
        )

        # ── optional enrichments (best-effort) ────────────────────────────────
        if fetch_credits:
            try:
                result["credits"] = self.get_movie_credits(tmdb_id)
            except Exception as exc:
                logger.warning("Credits fetch failed for %d: %s", tmdb_id, exc)

        if fetch_keywords:
            try:
                result["keywords"] = self.get_movie_keywords(tmdb_id)
            except Exception as exc:
                logger.warning("Keywords fetch failed for %d: %s", tmdb_id, exc)

        if fetch_videos:
            try:
                result["videos"] = self.get_movie_videos(tmdb_id)
            except Exception as exc:
                logger.warning("Videos fetch failed for %d: %s", tmdb_id, exc)

        if fetch_similar:
            try:
                result["similar"] = self.get_similar_movies(tmdb_id)
            except Exception as exc:
                logger.warning("Similar movies fetch failed for %d: %s", tmdb_id, exc)

        return result


# ─────────────────────────────────────────────────────────────────────────────
# Singleton
# ─────────────────────────────────────────────────────────────────────────────

tmdb_service = TMDBService()
