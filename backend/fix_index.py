"""
Fix MongoDB tmdb_id index so bulk-uploaded movies (no tmdb_id field) don't
clash with TMDB-sourced movies (integer tmdb_id).

Strategy: partial unique index — uniqueness only enforced when tmdb_id field
exists AND is an integer.  Bulk stubs that omit tmdb_id entirely bypass it.
"""
import sys
sys.path.insert(0, ".")

from app.config import settings
from pymongo import MongoClient, DESCENDING

client = MongoClient(settings.mongodb_url)
db     = client[settings.database_name]
col    = db["movies"]

existing = col.index_information()
print("Existing indexes:", list(existing.keys()))

# Drop every tmdb_id related index
for name, info in list(existing.items()):
    keys = [k[0] for k in info.get("key", [])]
    if "tmdb_id" in keys:
        print(f"  Dropping: {name}")
        col.drop_index(name)

# ── Partial unique index ──────────────────────────────────────────────────────
# Uniqueness is only enforced for documents where tmdb_id IS an integer.
# Bulk-uploaded documents that don't have the tmdb_id field at all are ignored.
col.create_index(
    "tmdb_id",
    unique=True,
    partialFilterExpression={"tmdb_id": {"$exists": True, "$type": "int"}},
    name="tmdb_id_unique_when_set",
)

print("After fix:", list(col.index_information().keys()))
print("Done.")
