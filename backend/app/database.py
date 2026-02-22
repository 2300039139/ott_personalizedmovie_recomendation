"""
Database module — OTT Review Intelligence System
=================================================
MongoDB collections and index initialization.

Collections:
    users                 — app user accounts
    movies                — TMDB movie metadata + reviews
    bulk_movie_analysis   — NLP pipeline results per movie (from CSV uploads)
    model_training_logs   — ML training run metrics (from train_pipeline.py)
    movie_topic_analysis  — LDA topic results per movie
    movie_summaries       — T5/BART abstractive summaries per movie
    file_processing_logs  — per-file workflow events (success / retry / failed)
"""

from pymongo import MongoClient, ASCENDING, DESCENDING
from app.config import settings

# ── Client & DB ───────────────────────────────────────────────────────────────
client = MongoClient(settings.mongodb_url)
db     = client[settings.database_name]

# ── Collections ───────────────────────────────────────────────────────────────
users_collection          = db["users"]
movies_collection         = db["movies"]
bulk_analysis_collection  = db["bulk_movie_analysis"]
model_training_logs       = db["model_training_logs"]
movie_topic_analysis      = db["movie_topic_analysis"]
movie_summaries           = db["movie_summaries"]
file_processing_logs      = db["file_processing_logs"]


# ═════════════════════════════════════════════════════════════════════════════
# Initialization
# ═════════════════════════════════════════════════════════════════════════════

def initialize_database() -> None:
    """
    Create all required indexes on first run (idempotent — safe to call
    on every startup).
    """

    # ── users ─────────────────────────────────────────────────────────────────
    users_collection.create_index("username", unique=True)

    # ── movies ────────────────────────────────────────────────────────────────
    # Partial unique index: uniqueness only enforced when tmdb_id is present
    # and is an integer.  Bulk-uploaded stubs that omit tmdb_id are ignored.
    movies_collection.create_index(
        "tmdb_id",
        unique=True,
        partialFilterExpression={"tmdb_id": {"$exists": True, "$type": "int"}},
        name="tmdb_id_unique_when_set",
    )
    # Case-insensitive unique index on title — prevents duplicate movie stubs
    # when two threads race in _get_or_create_movie_ref(). The loser of the
    # DuplicateKeyError is caught there and reads back the winner's _id.
    movies_collection.create_index(
        "title",
        unique=True,
        collation={"locale": "en", "strength": 2},  # strength=2 = case+accent insensitive
        name="title_unique_ci",
    )
    movies_collection.create_index("genres")
    movies_collection.create_index([("popularity", DESCENDING)])

    # ── bulk_movie_analysis ───────────────────────────────────────────────────
    bulk_analysis_collection.create_index("movie_name")
    bulk_analysis_collection.create_index("source_file")
    bulk_analysis_collection.create_index([("model_metadata.processed_at", DESCENDING)])
    bulk_analysis_collection.create_index([("sentiment_distribution.positive", DESCENDING)])
    bulk_analysis_collection.create_index("overall_sentiment")
    # Compound for filtering by sentiment + sorting by recency
    bulk_analysis_collection.create_index(
        [("overall_sentiment", ASCENDING),
         ("model_metadata.processed_at", DESCENDING)]
    )

    # ── model_training_logs ───────────────────────────────────────────────────
    model_training_logs.create_index([("trained_on", DESCENDING)])
    model_training_logs.create_index("model_name")
    model_training_logs.create_index("model_version")
    model_training_logs.create_index([("validation_accuracy", DESCENDING)])

    # ── movie_topic_analysis ──────────────────────────────────────────────────
    movie_topic_analysis.create_index("movie_name")
    movie_topic_analysis.create_index(
        [("model_metadata.processed_at", DESCENDING)]
    )

    # ── movie_summaries ───────────────────────────────────────────────────────
    movie_summaries.create_index("movie_name")
    movie_summaries.create_index(
        [("model_metadata.processed_at", DESCENDING)]
    )

    # ── file_processing_logs ──────────────────────────────────────────────────
    file_processing_logs.create_index("file_name")
    file_processing_logs.create_index("status")
    file_processing_logs.create_index([("timestamp", DESCENDING)])

    print("Database initialized - all indexes ready.")


def get_database():
    """Dependency for getting database instance (injection-friendly)."""
    return db
