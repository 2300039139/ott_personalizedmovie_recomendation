"""
backfill_certification.py
=========================
One-time script to fetch and store TMDB certification for all movies in the
database that are missing the `certification` field.

Run this when TMDB is accessible (e.g., on a mobile hotspot):
    cd backend
    python ../backfill_certification.py

Exits cleanly if TMDB is unreachable — safe to re-run multiple times.
"""
import sys
import os
import time

# Allow importing app modules from backend/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

from app.database import movies_collection          # noqa: E402
from app.services.tmdb_service import tmdb_service  # noqa: E402

ADULT_CERTS = {"A", "S", "NC-17", "R"}


def main():
    # Find movies that either have no certification field, or have an empty one
    query = {
        "$or": [
            {"certification": {"$exists": False}},
            {"certification": None},
            {"certification": ""},
        ]
    }

    movies = list(movies_collection.find(query, {"_id": 1, "tmdb_id": 1, "title": 1}))
    total = len(movies)

    if total == 0:
        print("All movies already have a certification value. Nothing to do.")
        return

    print(f"Found {total} movie(s) missing certification. Starting backfill ...\n")

    updated = 0
    skipped = 0
    failed  = 0

    for i, m in enumerate(movies, start=1):
        tmdb_id = m.get("tmdb_id")
        title   = m.get("title", "Unknown")
        _id     = m["_id"]

        prefix = f"[{i:03d}/{total}] '{title}'"

        if not tmdb_id or not isinstance(tmdb_id, int):
            print(f"  {prefix}  --  no valid tmdb_id, skipping.")
            skipped += 1
            continue

        try:
            cert = tmdb_service.get_movie_certification(tmdb_id, preferred_country="IN")
            movies_collection.update_one(
                {"_id": _id},
                {"$set": {"certification": cert}},
            )
            flag = " [ADULT]" if cert.upper() in ADULT_CERTS else ""
            print(f"  {prefix}  ->  cert='{cert or 'N/A'}'{flag}")
            updated += 1

            # Polite rate-limit: 4 requests / second (TMDB limit = 40/10s)
            time.sleep(0.25)

        except Exception as exc:
            print(f"  {prefix}  !!  FAILED: {exc}")
            failed += 1
            # If SSL/network error on first failure, abort to save time
            if i == 1:
                print("\nNetwork error on first attempt — is TMDB accessible?")
                print("Try running on a mobile hotspot and retry.")
                break

    print(f"\nDone.  Updated={updated}  Skipped={skipped}  Failed={failed}")


if __name__ == "__main__":
    main()
