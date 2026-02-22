"""
check_movie_refs.py  -  ASCII-only diagnostic
Verifies movie reference integrity across TMDB + bulk CSV paths.
Run from backend/:  python check_movie_refs.py
"""
import sys
import re

sys.path.insert(0, ".")

from app.config import settings
from pymongo import MongoClient
from bson import ObjectId

client = MongoClient(settings.mongodb_url)
db = client[settings.database_name]

movies_col  = db["movies"]
bulk_col    = db["bulk_movie_analysis"]
topics_col  = db["movie_topic_analysis"]
summary_col = db["movie_summaries"]

SEP = "=" * 60
issues = []


def chk(label, ok, detail=""):
    tag = "OK  " if ok else "FAIL"
    if not ok:
        issues.append(f"{label}: {detail}")
    print(f"  [{tag}] {label}")
    if not ok and detail:
        print(f"         >> {detail}")


# ─── 1. MOVIES COLLECTION ─────────────────────────────────────────────────────
print(SEP)
print("1. MOVIES COLLECTION")
print(SEP)

total         = movies_col.count_documents({})
tmdb          = movies_col.count_documents({"tmdb_id": {"$exists": True, "$type": "int"}})
bulk_upload   = movies_col.count_documents({"source": "bulk_upload"})
with_nlp      = movies_col.count_documents({"analysis": {"$ne": None}})
no_title      = movies_col.count_documents({"title": {"$in": [None, ""]}})
# Only EXPLICIT null is dangerous (absent field is fine for partial index)
explicit_null = movies_col.count_documents(
    {"source": "bulk_upload", "tmdb_id": {"$exists": True, "$type": "null"}}
)

print(f"  Total movies         : {total}")
print(f"  TMDB-sourced (int)   : {tmdb}")
print(f"  Bulk-upload stubs    : {bulk_upload}")
print(f"  With NLP analysis    : {with_nlp}")

chk("No movies missing title", no_title == 0, f"{no_title} missing title")
chk(
    "No explicit tmdb_id=null in bulk stubs",
    explicit_null == 0,
    f"{explicit_null} explicit nulls found -- run fix_stale_tmdb_null.py",
)

# TMDB movies must all have integer tmdb_id
tmdb_no_int = movies_col.count_documents(
    {"source": "tmdb", "tmdb_id": {"$not": {"$type": "int"}}}
)
chk("All TMDB movies have integer tmdb_id", tmdb_no_int == 0,
    f"{tmdb_no_int} TMDB movies with bad tmdb_id type")


# ─── 2. BULK_MOVIE_ANALYSIS ───────────────────────────────────────────────────
print()
print(SEP)
print("2. BULK_MOVIE_ANALYSIS integrity")
print(SEP)

total_bulk  = bulk_col.count_documents({})
with_ref    = bulk_col.count_documents({"movie_ref_id": {"$exists": True, "$ne": None}})
missing_ref = total_bulk - with_ref

print(f"  Total bulk analyses  : {total_bulk}")
print(f"  With movie_ref_id    : {with_ref}")
print(f"  Missing movie_ref_id : {missing_ref}")

chk("All bulk analyses have movie_ref_id", missing_ref == 0,
    f"{missing_ref} analyses missing ref")

# Cross-check every movie_ref_id exists in movies collection
orphan_count   = 0
sample_orphans = []
for doc in bulk_col.find(
    {"movie_ref_id": {"$exists": True}},
    {"movie_name": 1, "movie_ref_id": 1},
    limit=300,
):
    ref_id = doc.get("movie_ref_id")
    if not ref_id:
        continue
    try:
        if not movies_col.find_one({"_id": ObjectId(ref_id)}, {"_id": 1}):
            orphan_count += 1
            if len(sample_orphans) < 3:
                sample_orphans.append(doc.get("movie_name", "?"))
    except Exception:
        orphan_count += 1

chk(
    "No orphaned bulk analyses (movie_ref_id -> movies._id)",
    orphan_count == 0,
    f"{orphan_count} orphaned, e.g. {sample_orphans}",
)


# ─── 3. MOVIE_TOPIC_ANALYSIS ──────────────────────────────────────────────────
print()
print(SEP)
print("3. MOVIE_TOPIC_ANALYSIS integrity")
print(SEP)

total_topics = topics_col.count_documents({})
topics_ref   = topics_col.count_documents({"movie_ref_id": {"$exists": True, "$ne": None}})
print(f"  Total topic docs     : {total_topics}")
chk("All topic docs have movie_ref_id",
    total_topics == 0 or topics_ref == total_topics,
    f"{total_topics - topics_ref} missing ref")


# ─── 4. MOVIE_SUMMARIES ───────────────────────────────────────────────────────
print()
print(SEP)
print("4. MOVIE_SUMMARIES integrity")
print(SEP)

total_sums = summary_col.count_documents({})
sums_ref   = summary_col.count_documents({"movie_ref_id": {"$exists": True, "$ne": None}})
sums_empty = summary_col.count_documents({"$or": [{"summary": ""}, {"summary": None}]})
print(f"  Total summary docs   : {total_sums}")
print(f"  With movie_ref_id    : {sums_ref}")
print(f"  Empty summary text   : {sums_empty}")
chk("All summary docs have movie_ref_id",
    total_sums == 0 or sums_ref == total_sums,
    f"{total_sums - sums_ref} missing ref")


# ─── 5. SIMULATE _get_or_create_movie_ref ────────────────────────────────────
print()
print(SEP)
print("5. _get_or_create_movie_ref simulation (dry-run)")
print(SEP)


def sim_ref(name):
    doc = movies_col.find_one(
        {"title": {"$regex": f"^{re.escape(name)}$", "$options": "i"}},
        {"_id": 1, "source": 1, "tmdb_id": 1},
    )
    if doc:
        return {
            "action":  "found",
            "id":      str(doc["_id"]),
            "source":  doc.get("source"),
            "tmdb_id": doc.get("tmdb_id"),
        }
    return {"action": "would_insert", "id": None}


for lbl, query in [("TMDB movie", {"source": "tmdb"}),
                   ("Bulk-upload movie", {"source": "bulk_upload"})]:
    sample = movies_col.find_one(query, {"title": 1})
    if sample:
        r = sim_ref(sample["title"])
        chk(f"{lbl} lookup: {sample['title'][:38]}", r["action"] == "found",
            f"unexpected action={r['action']}")
        print(f"         _id={r['id']}  source={r['source']}  tmdb_id={r.get('tmdb_id')}")
    else:
        print(f"  (no {lbl} in DB yet -- skipping)")

r = sim_ref("__nonexistent_xyz_test__")
chk("Unknown title triggers insert path", r["action"] == "would_insert",
    f"got action={r['action']}")


# ─── 6. INDEX CHECK ───────────────────────────────────────────────────────────
print()
print(SEP)
print("6. INDEXES on movies collection")
print(SEP)

idx_info      = movies_col.index_information()
found_partial = False
for name, info in idx_info.items():
    keys  = [k[0] for k in info.get("key", [])]
    pfe   = info.get("partialFilterExpression")
    uniq  = info.get("unique", False)
    if "tmdb_id" in keys:
        print(f"  Index '{name}': unique={uniq}  partialFilter={pfe}")
        if pfe and uniq:
            found_partial = True

chk("Partial unique index on tmdb_id exists",
    found_partial, "Run fix_index.py to recreate correct index")


# ─── SUMMARY ──────────────────────────────────────────────────────────────────
print()
print(SEP)
print("SUMMARY")
print(SEP)
if issues:
    print(f"  {len(issues)} issue(s) found:")
    for i, iss in enumerate(issues, 1):
        print(f"  {i}. {iss}")
else:
    print("  All checks passed. Reference integrity is intact.")
print(SEP)
