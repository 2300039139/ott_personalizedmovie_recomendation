"""
Deep check: distinguish between tmdb_id=None (explicit null) vs field absent.
Fix: $unset on any remaining explicit nulls (field exists: True, type: null).
"""
import sys
sys.path.insert(0, ".")

from app.config import settings
from pymongo import MongoClient

client = MongoClient(settings.mongodb_url)
col    = client[settings.database_name]["movies"]

# Docs where tmdb_id field EXISTS and its value is null
explicit_null = col.count_documents({
    "tmdb_id": {"$exists": True, "$type": "null"}
})
# Docs where tmdb_id field is completely absent
field_absent = col.count_documents({
    "tmdb_id": {"$exists": False}
})
# Total matching {tmdb_id: None}  (MongoDB equality treats missing == null)
total_none_query = col.count_documents({"tmdb_id": None})

print(f"tmdb_id field EXISTS with value null : {explicit_null}  <-- these cause DuplicateKeyError")
print(f"tmdb_id field ABSENT entirely        : {field_absent}   <-- these are fine")
print(f"Total matched by {{tmdb_id: None}} query: {total_none_query}")
print()

if explicit_null > 0:
    print(f"Fixing {explicit_null} docs with explicit null...")
    result = col.update_many(
        {"tmdb_id": {"$exists": True, "$type": "null"}},
        {"$unset": {"tmdb_id": ""}},
    )
    print(f"Fixed: {result.modified_count} docs had tmdb_id field removed.")
else:
    print("No explicit-null tmdb_id docs found -- all clear.")

# Re-verify
remaining = col.count_documents({"tmdb_id": {"$exists": True, "$type": "null"}})
absents   = col.count_documents({"tmdb_id": {"$exists": False}})
print(f"\nAfter fix:")
print(f"  Explicit null remaining : {remaining}")
print(f"  Field absent (safe)     : {absents}")
print("Done.")
