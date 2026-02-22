"""
Integration Tests — OTT Review Intelligence System
====================================================
Tests CSV upload flow, database storage, and file movement.

Requirements:
  • MongoDB running locally (or env MONGODB_URL set)
  • Tests are idempotent — they clean up after themselves

Run from backend/ directory:
    pytest tests/integration/ -v
"""

import sys
import os
import shutil
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from datetime import datetime


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture()
def tmp_csv(tmp_path: Path) -> Path:
    """Create a minimal valid review CSV in a temp directory."""
    data = pd.DataFrame({
        "movie_name": ["Test Dil Dhadakne Do", "Test Dil Dhadakne Do",
                       "Test Zindagi Na Milegi", "Test Zindagi Na Milegi"],
        "review": [
            "Bahut acha movie tha, story amazing thi.",
            "Acting was brilliant, loved every moment.",
            "Zindagi Na Milegi Dobara is a masterpiece.",
            "Beautiful cinematography and wonderful music.",
        ],
    })
    csv_path = tmp_path / "reviews_test.csv"
    data.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture()
def tmp_incomplete_dir(tmp_path: Path) -> Path:
    """Provide a temp incomplete/ directory."""
    d = tmp_path / "Incomplete"
    d.mkdir()
    return d


@pytest.fixture()
def tmp_completed_dir(tmp_path: Path) -> Path:
    """Provide a temp completed/ directory."""
    d = tmp_path / "completed"
    d.mkdir()
    return d


# ═════════════════════════════════════════════════════════════════════════════
# CSV Parsing Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestCsvParsing:
    """Tests parse_review_csv handles various column layouts."""

    def test_standard_columns_parse_correctly(self, tmp_csv: Path):
        from app.services.file_processor import parse_review_csv
        grouped = parse_review_csv(tmp_csv)
        assert isinstance(grouped, dict)
        assert len(grouped) >= 1

    def test_each_group_is_list_of_strings(self, tmp_csv: Path):
        from app.services.file_processor import parse_review_csv
        grouped = parse_review_csv(tmp_csv)
        for movie, reviews in grouped.items():
            assert isinstance(movie, str)
            assert isinstance(reviews, list)
            for r in reviews:
                assert isinstance(r, str)

    def test_no_movie_column_uses_filename(self, tmp_path: Path):
        from app.services.file_processor import parse_review_csv
        data = pd.DataFrame({"review": ["Great movie", "Loved it"]})
        csv_path = tmp_path / "deadpool_reviews.csv"
        data.to_csv(csv_path, index=False)
        grouped = parse_review_csv(csv_path)
        # Should create a single group named after the file stem
        assert len(grouped) == 1
        key = list(grouped.keys())[0]
        assert "Deadpool" in key  # title-cased from filename

    def test_alternative_column_name_code_mixed_review(self, tmp_path: Path):
        from app.services.file_processor import parse_review_csv
        data = pd.DataFrame({
            "movie": ["MovieA", "MovieA"],
            "code_mixed_review": ["Bahut acha tha", "Story amazing thi"],
        })
        csv_path = tmp_path / "code_mixed.csv"
        data.to_csv(csv_path, index=False)
        grouped = parse_review_csv(csv_path)
        assert "MovieA" in grouped
        assert len(grouped["MovieA"]) == 2

    def test_empty_csv_raises_value_error(self, tmp_path: Path):
        from app.services.file_processor import parse_review_csv
        csv_path = tmp_path / "empty.csv"
        pd.DataFrame().to_csv(csv_path, index=False)
        with pytest.raises(ValueError):
            parse_review_csv(csv_path)

    def test_short_reviews_filtered_out(self, tmp_path: Path):
        from app.services.file_processor import parse_review_csv
        data = pd.DataFrame({
            "movie_name": ["M1", "M1", "M1"],
            "review":     ["ok", "x", "Decent movie with good story and acting"],
        })
        csv_path = tmp_path / "short.csv"
        data.to_csv(csv_path, index=False)
        grouped = parse_review_csv(csv_path)
        # Only long review survives the 5-char filter
        assert len(grouped["M1"]) == 1


# ═════════════════════════════════════════════════════════════════════════════
# File Movement Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestFileMovement:
    """Verify files are moved to completed/ after successful processing."""

    @patch("app.services.file_processor.COMPLETED_DIR")
    @patch("app.services.bulk_nlp_processor.get_bulk_nlp_processor")
    @patch("app.services.file_processor._get_collections")
    def test_file_moved_to_completed_on_success(
        self,
        mock_get_coll,
        mock_get_proc,
        mock_completed_dir,
        tmp_csv: Path,
        tmp_completed_dir: Path,
    ):
        from app.services.file_processor import process_csv_file
        import app.services.file_processor as fp_module

        # Setup mocks
        mock_completed_dir.__str__ = lambda self: str(tmp_completed_dir)
        fp_module.COMPLETED_DIR = tmp_completed_dir

        mock_bulk_col = MagicMock()
        mock_log_col  = MagicMock()
        mock_get_coll.return_value = (mock_bulk_col, mock_log_col)

        mock_processor = MagicMock()
        mock_processor.process_movie_reviews.return_value = {
            "movie_name":            "Test Movie",
            "total_reviews":         2,
            "lda_topics":            [],
            "sentiment_distribution": {"positive": 0.7, "neutral": 0.2, "negative": 0.1},
            "sarcasm_score":         0.1,
            "aspect_sentiment":      {"story": 0.7, "acting": 0.7, "music": 0.6, "pacing": 0.5},
            "summary":               "Good movie",
            "key_insights":          [],
            "overall_sentiment":     "Positive",
            "named_entities":        {"actors": [], "titles": [], "characters": [], "episodes": []},
            "model_metadata":        {
                "sentiment_model": "test-model",
                "processed_at":    datetime.utcnow().isoformat(),
                "system_version":  "2.0.0",
            },
        }
        mock_get_proc.return_value = mock_processor

        # Make a copy of the CSV so we can move it
        test_csv = tmp_completed_dir.parent / "test_input.csv"
        shutil.copy(str(tmp_csv), str(test_csv))

        result = process_csv_file(test_csv, uploaded_by="test")

        # File should now be in completed dir
        moved = tmp_completed_dir / "test_input.csv"
        assert moved.exists(), "File should be moved to completed/"

    def test_result_contains_processing_time(
        self,
        tmp_csv,
        tmp_completed_dir,
    ):
        """process_csv_file result must include processing_time_s."""
        with (
            patch("app.services.file_processor.COMPLETED_DIR", tmp_completed_dir),
            patch("app.services.bulk_nlp_processor.get_bulk_nlp_processor") as mock_proc,
            patch("app.services.file_processor._get_collections") as mock_coll,
        ):
            mock_coll.return_value = (MagicMock(), MagicMock())
            proc = MagicMock()
            proc.process_movie_reviews.return_value = {
                "movie_name": "X", "total_reviews": 1,
                "lda_topics": [], "sentiment_distribution": {},
                "sarcasm_score": 0, "aspect_sentiment": {},
                "summary": "", "key_insights": [],
                "overall_sentiment": "Positive",
                "named_entities": {"actors": [], "titles": [], "characters": [], "episodes": []},
                "model_metadata": {"processed_at": datetime.utcnow().isoformat(),
                                   "system_version": "2.0.0"},
            }
            mock_proc.return_value = proc

            import shutil
            dest = tmp_completed_dir.parent / "input_clone.csv"
            shutil.copy(str(tmp_csv), str(dest))

            from app.services.file_processor import process_csv_file
            result = process_csv_file(dest)
            assert "processing_time_s" in result
            assert isinstance(result["processing_time_s"], float)


# ═════════════════════════════════════════════════════════════════════════════
# Database Storage Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestDatabaseStorage:
    """Tests that processed data is correctly upserted into MongoDB."""

    @patch("app.services.file_processor._get_bulk_collection")
    @patch("app.services.file_processor._get_log_collection")
    @patch("app.services.file_processor._get_collections")
    @patch("app.services.bulk_nlp_processor.get_bulk_nlp_processor")
    def test_upsert_called_per_movie(
        self, mock_get_proc, mock_get_coll, mock_get_log_col, mock_get_bulk_col,
        tmp_csv: Path, tmp_completed_dir: Path
    ):
        from app.services.file_processor import process_csv_file

        mock_bulk_col = MagicMock()
        mock_log_col  = MagicMock()
        mock_get_coll.return_value     = (mock_bulk_col, mock_log_col)
        mock_get_bulk_col.return_value = mock_bulk_col
        mock_get_log_col.return_value  = mock_log_col

        proc = MagicMock()
        proc.process_movie_reviews.return_value = {
            "movie_name": "Any Movie", "total_reviews": 2,
            "lda_topics": [], "sentiment_distribution": {},
            "sarcasm_score": 0, "aspect_sentiment": {},
            "summary": "", "key_insights": [], "overall_sentiment": "Positive",
            "named_entities": {"actors": [], "titles": [], "characters": [], "episodes": []},
            "model_metadata": {"processed_at": datetime.utcnow().isoformat(),
                               "system_version": "2.0.0"},
        }
        mock_get_proc.return_value = proc

        import shutil
        test_file = tmp_completed_dir.parent / "db_test.csv"
        shutil.copy(str(tmp_csv), str(test_file))

        with patch("app.services.file_processor.COMPLETED_DIR", tmp_completed_dir):
            result = process_csv_file(test_file)

        # update_one should have been called at least once per distinct movie
        assert mock_bulk_col.update_one.call_count >= 1

    @patch("app.services.file_processor._get_bulk_collection")
    @patch("app.services.file_processor._get_log_collection")
    @patch("app.services.file_processor._get_collections")
    @patch("app.services.bulk_nlp_processor.get_bulk_nlp_processor")
    def test_analysis_result_has_model_metadata(
        self, mock_get_proc, mock_get_coll, mock_get_log_col, mock_get_bulk_col,
        tmp_csv: Path, tmp_completed_dir: Path
    ):
        """Ensures model_metadata is included in every stored document."""
        from app.services.file_processor import process_csv_file

        stored_docs = []

        def capture_upsert(filter_doc, update_doc, upsert=False):
            stored_docs.append(update_doc.get("$set", {}))

        mock_bulk_col = MagicMock()
        mock_bulk_col.update_one.side_effect = capture_upsert
        mock_log_col  = MagicMock()

        mock_get_coll.return_value     = (mock_bulk_col, mock_log_col)
        mock_get_bulk_col.return_value = mock_bulk_col
        mock_get_log_col.return_value  = mock_log_col

        proc = MagicMock()
        proc.process_movie_reviews.return_value = {
            "movie_name": "Test", "total_reviews": 2,
            "lda_topics": [], "sentiment_distribution": {},
            "sarcasm_score": 0, "aspect_sentiment": {},
            "summary": "", "key_insights": [], "overall_sentiment": "Positive",
            "named_entities": {},
            "model_metadata": {
                "sentiment_model":    "test",
                "summarization_model": "test",
                "lda_version":        "v1",
                "processed_at":       datetime.utcnow().isoformat(),
                "system_version":     "2.0.0",
            },
        }
        mock_get_proc.return_value = proc

        import shutil
        test_file = tmp_completed_dir.parent / "meta_test.csv"
        shutil.copy(str(tmp_csv), str(test_file))

        with patch("app.services.file_processor.COMPLETED_DIR", tmp_completed_dir):
            process_csv_file(test_file)

        for doc in stored_docs:
            assert "model_metadata" in doc, \
                "Every stored document must include model_metadata"
            assert "processed_at" in doc["model_metadata"]


# ═════════════════════════════════════════════════════════════════════════════
# Retry logic tests
# ═════════════════════════════════════════════════════════════════════════════

class TestRetryLogic:
    """Tests the retry wrapper around file processing."""

    @patch("app.services.file_processor._log_file_event")
    @patch("app.services.file_processor.process_csv_file")
    def test_retries_on_failure_then_succeeds(
        self, mock_process, mock_log, tmp_csv: Path
    ):
        from app.services.file_processor import process_csv_with_retry

        # Fail twice, then succeed
        mock_process.side_effect = [
            RuntimeError("Timeout"),
            RuntimeError("Timeout"),
            {"file_name": "ok.csv", "movies_processed": 1,
             "results": [], "processing_time_s": 0.5},
        ]

        with patch("app.services.file_processor.RETRY_DELAY_S", 0):
            result = process_csv_with_retry(tmp_csv, max_retries=3)

        assert result["movies_processed"] == 1
        assert mock_process.call_count == 3

    @patch("app.services.file_processor._log_file_event")
    @patch("app.services.file_processor.process_csv_file")
    def test_raises_after_max_retries_exceeded(
        self, mock_process, mock_log, tmp_csv: Path
    ):
        from app.services.file_processor import process_csv_with_retry

        mock_process.side_effect = RuntimeError("Permanent failure")

        with patch("app.services.file_processor.RETRY_DELAY_S", 0):
            with pytest.raises(RuntimeError, match="All 2 attempts failed"):
                process_csv_with_retry(tmp_csv, max_retries=2)
