"""
Standalone CSV → NLP → MongoDB pipeline runner
================================================
Processes every *.csv in Input_reviews/Incomplete/ through the full
NLP pipeline and stores results in MongoDB.

Run from the backend/ directory:
    python run_file_processor.py

Optional — process a specific file:
    python run_file_processor.py --file app/Input_reviews/Incomplete/train_pos_6000.csv
"""

import argparse
import logging
import sys
from pathlib import Path

# ── logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("runner")

# ── ensure backend/ is on sys.path ────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CSV file processor pipeline")
    parser.add_argument(
        "--file", "-f",
        type=str,
        default=None,
        help="Path to a specific CSV file.  Default: all CSVs in Incomplete/",
    )
    parser.add_argument(
        "--uploaded-by",
        type=str,
        default="cli_runner",
        help="Value stored as 'uploaded_by' in MongoDB (default: cli_runner)",
    )
    args = parser.parse_args()

    # ── import after path setup ────────────────────────────────────────────────
    from app.database import initialize_database
    from app.services.file_processor import (
        INCOMPLETE_DIR,
        process_csv_with_retry,
    )

    # ── ensure indexes exist ───────────────────────────────────────────────────
    logger.info("Initialising database indexes …")
    try:
        initialize_database()
    except Exception as exc:
        logger.warning("initialize_database() warning (non-fatal): %s", exc)

    # ── collect files to process ───────────────────────────────────────────────
    if args.file:
        files = [Path(args.file).resolve()]
        if not files[0].exists():
            logger.error("File not found: %s", files[0])
            sys.exit(1)
    else:
        files = sorted(INCOMPLETE_DIR.glob("*.csv"))
        if not files:
            logger.warning("No CSV files found in %s", INCOMPLETE_DIR)
            logger.info(
                "Place your CSV (columns: movie_name, review) in:\n  %s", INCOMPLETE_DIR
            )
            sys.exit(0)

    logger.info("Found %d file(s) to process:", len(files))
    for f in files:
        logger.info("  • %s  (%.1f KB)", f.name, f.stat().st_size / 1024)

    # ── process each file ─────────────────────────────────────────────────────
    all_ok = True
    for fp in files:
        logger.info("\n" + "=" * 64)
        logger.info("Processing: %s", fp.name)
        logger.info("=" * 64)
        try:
            result = process_csv_with_retry(fp, uploaded_by=args.uploaded_by)
            logger.info(
                "\n✅  DONE  —  movies=%d  time=%.1fs",
                result["movies_processed"],
                result["processing_time_s"],
            )
            for r in result["results"]:
                status_icon = "✅" if r["status"] == "success" else "❌"
                logger.info(
                    "  %s  %-40s  reviews=%-5s  sentiment=%s",
                    status_icon,
                    r["movie_name"][:40],
                    r.get("total_reviews", "?"),
                    r.get("overall_sentiment", "?"),
                )
        except Exception as exc:
            logger.error("❌  FAILED for %s: %s", fp.name, exc)
            all_ok = False

    logger.info("\n" + "=" * 64)
    logger.info("Runner finished.  Results stored in MongoDB bulk_movie_analysis.")
    logger.info("=" * 64)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
