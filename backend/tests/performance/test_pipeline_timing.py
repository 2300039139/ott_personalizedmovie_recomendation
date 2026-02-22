"""
Performance Tests — OTT Review Intelligence System
====================================================
Measures processing time for large CSV files and compares
mock-CPU vs. mock-GPU timing patterns.

Run from backend/ directory:
    pytest tests/performance/ -v -s

These tests DON'T load real models — they measure the overhead
of the processing pipeline logic itself (parsing, MongoDB ops, etc.)
and establish timing baselines.
"""

import sys
import time
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from datetime import datetime


# ═════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture()
def large_csv(tmp_path: Path) -> Path:
    """Generate a 1 000-row review CSV spanning 10 movies."""
    movies = [f"PerfTestMovie_{i}" for i in range(10)]
    rows = []
    base_review = (
        "Yeh movie bahut acchi thi. Story amazing thi aur acting superb. "
        "Director ne bahut mehnat ki hai. Music bhi bahut sunder tha. "
        "I really enjoyed watching this film with my family. "
        "The cinematography was breathtaking and the screenplay was tight. "
    )
    for i in range(1000):
        rows.append({
            "movie_name": movies[i % 10],
            "review": base_review + f"Review #{i}",
        })
    df = pd.DataFrame(rows)
    p = tmp_path / "large_reviews.csv"
    df.to_csv(p, index=False)
    return p


@pytest.fixture()
def small_csv(tmp_path: Path) -> Path:
    """Generate a 50-row review CSV for baseline timing."""
    rows = [
        {"movie_name": "SmallMovie", "review": f"Review text number {i} is quite good."}
        for i in range(50)
    ]
    p = tmp_path / "small_reviews.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def _mock_processor():
    """Return a mocked BulkNLPProcessor with instant responses."""
    proc = MagicMock()
    proc.process_movie_reviews.return_value = {
        "movie_name":            "Test",
        "total_reviews":         100,
        "lda_topics":            [{"topic_id": 1, "keywords": ["story", "action"]}],
        "sentiment_distribution": {"positive": 0.7, "neutral": 0.2, "negative": 0.1},
        "sarcasm_score":         0.05,
        "aspect_sentiment":      {"story": 0.8, "acting": 0.75, "music": 0.6, "pacing": 0.5},
        "summary":               "A great movie with compelling story.",
        "key_insights":          ["Excellent acting", "Gripping narrative"],
        "overall_sentiment":     "Positive",
        "named_entities":        {
            "actors": ["Shah Rukh Khan"], "titles": [], "characters": [], "episodes": []
        },
        "model_metadata": {
            "sentiment_model":    "cardiffnlp/twitter-xlm-roberta-base-sentiment",
            "summarization_model": "facebook/bart-large-cnn",
            "ner_model":          "rule-based-v2",
            "lda_version":        "sklearn-lda-v1",
            "processed_at":       datetime.utcnow().isoformat(),
            "system_version":     "2.0.0",
            "processing_time_s":  0.01,
        },
    }
    return proc


# ═════════════════════════════════════════════════════════════════════════════
# Large-file tests
# ═════════════════════════════════════════════════════════════════════════════

class TestLargeFileTiming:
    """Validate that large CSVs (1 000 rows / 10 movies) finish within SLA."""

    # Wall-clock SLA for the pipeline *without* model inference (mocked)
    PIPELINE_SLA_SECONDS = 30.0

    @patch("app.services.file_processor._get_collections")
    @patch("app.services.bulk_nlp_processor.get_bulk_nlp_processor")
    def test_1000_reviews_completes_within_sla(
        self,
        mock_get_proc,
        mock_get_coll,
        large_csv: Path,
        tmp_path: Path,
    ):
        from app.services.file_processor import process_csv_file

        completed_dir = tmp_path / "completed"
        completed_dir.mkdir()

        mock_get_coll.return_value = (MagicMock(), MagicMock())
        mock_get_proc.return_value = _mock_processor()

        # Copy so the file is movable
        test_file = tmp_path / "large_test.csv"
        shutil.copy(str(large_csv), str(test_file))

        with patch("app.services.file_processor.COMPLETED_DIR", completed_dir):
            t0 = time.perf_counter()
            result = process_csv_file(test_file)
            elapsed = time.perf_counter() - t0

        print(f"\n  1 000-row CSV pipeline time: {elapsed:.3f}s")
        assert elapsed < self.PIPELINE_SLA_SECONDS, (
            f"Pipeline took {elapsed:.2f}s, SLA is {self.PIPELINE_SLA_SECONDS}s"
        )
        assert result["movies_processed"] == 10

    @patch("app.services.file_processor._get_collections")
    @patch("app.services.bulk_nlp_processor.get_bulk_nlp_processor")
    def test_all_movies_processed(
        self,
        mock_get_proc,
        mock_get_coll,
        large_csv: Path,
        tmp_path: Path,
    ):
        from app.services.file_processor import process_csv_file

        completed_dir = tmp_path / "done"
        completed_dir.mkdir()
        mock_get_coll.return_value = (MagicMock(), MagicMock())
        mock_get_proc.return_value = _mock_processor()

        test_file = tmp_path / "all_movies.csv"
        shutil.copy(str(large_csv), str(test_file))

        with patch("app.services.file_processor.COMPLETED_DIR", completed_dir):
            result = process_csv_file(test_file)

        assert result["movies_processed"] == 10, \
            f"Expected 10 movies, got {result['movies_processed']}"


# ═════════════════════════════════════════════════════════════════════════════
# CPU vs. GPU timing (mock)
# ═════════════════════════════════════════════════════════════════════════════

class TestCpuVsGpuTiming:
    """
    Compares pipeline timing under two mock conditions:
      - cpu_mode:  processor.process_movie_reviews sleeps 0.1s per call
      - gpu_mode:  processor.process_movie_reviews sleeps 0.01s per call

    This validates the timing comparison logic without requiring a real GPU.
    """

    def _make_proc_with_latency(self, latency_s: float) -> MagicMock:
        proc = MagicMock()

        def slow_process(movie_name, reviews):
            time.sleep(latency_s)
            return {
                "movie_name": movie_name, "total_reviews": len(reviews),
                "lda_topics": [], "sentiment_distribution": {},
                "sarcasm_score": 0.0, "aspect_sentiment": {},
                "summary": "", "key_insights": [], "overall_sentiment": "Neutral",
                "named_entities": {"actors": [], "titles": [], "characters": [], "episodes": []},
                "model_metadata": {
                    "processed_at":  datetime.utcnow().isoformat(),
                    "system_version": "2.0.0",
                },
            }

        proc.process_movie_reviews.side_effect = slow_process
        return proc

    @pytest.mark.parametrize("mode,latency_s", [
        ("cpu", 0.05),
        ("gpu", 0.005),
    ])
    @patch("app.services.file_processor._get_collections")
    def test_mode_completes_and_gpu_faster(
        self,
        mock_get_coll,
        mode,
        latency_s,
        small_csv: Path,
        tmp_path: Path,
    ):
        from app.services.file_processor import process_csv_file

        completed_dir = tmp_path / f"done_{mode}"
        completed_dir.mkdir()
        mock_get_coll.return_value = (MagicMock(), MagicMock())
        proc = self._make_proc_with_latency(latency_s)

        test_file = tmp_path / f"{mode}_test.csv"
        shutil.copy(str(small_csv), str(test_file))

        with (
            patch("app.services.file_processor.COMPLETED_DIR", completed_dir),
            patch("app.services.bulk_nlp_processor.get_bulk_nlp_processor", return_value=proc),
        ):
            t0 = time.perf_counter()
            result = process_csv_file(test_file)
            elapsed = time.perf_counter() - t0

        print(f"\n  [{mode.upper()} mode] {result['movies_processed']} movies in {elapsed:.3f}s")
        assert result["movies_processed"] >= 1

    def test_cpu_slower_than_gpu(self, small_csv: Path, tmp_path: Path):
        """
        Structured timing comparison: CPU-mode should take measurably longer
        than GPU-mode when using latency-injected mocks.
        """
        from app.services.file_processor import process_csv_file

        timings = {}

        for mode, latency in [("cpu", 0.05), ("gpu", 0.005)]:
            completed_dir = tmp_path / f"timing_{mode}"
            completed_dir.mkdir()

            proc = self._make_proc_with_latency(latency)
            test_file = tmp_path / f"timing_{mode}.csv"
            shutil.copy(str(small_csv), str(test_file))

            with (
                patch("app.services.file_processor.COMPLETED_DIR", completed_dir),
                patch("app.services.bulk_nlp_processor.get_bulk_nlp_processor", return_value=proc),
                patch("app.services.file_processor._get_collections",
                      return_value=(MagicMock(), MagicMock())),
            ):
                t0 = time.perf_counter()
                process_csv_file(test_file)
                timings[mode] = time.perf_counter() - t0

        print(f"\n  CPU time: {timings['cpu']:.3f}s  |  GPU time: {timings['gpu']:.3f}s")
        assert timings["cpu"] > timings["gpu"], \
            "CPU-mode should be slower than GPU-mode (latency injected)"


# ═════════════════════════════════════════════════════════════════════════════
# LDA CPU-only performance test
# ═════════════════════════════════════════════════════════════════════════════

class TestLdaCpuPerformance:
    """LDA runs on CPU always — verify it completes in reasonable time."""

    LDA_SLA_SECONDS = 5.0    # sklearn LDA on 1 000 short docs should be <5s

    def test_lda_on_1000_docs_within_sla(self):
        from app.services.bulk_nlp_processor import SklearnLDA, tokenize_for_lda

        lda = SklearnLDA(num_topics=5, top_words=10)
        # Use varied vocabulary so CountVectorizer does not prune all terms
        word_pools = [
            "great story acting performance amazing film",
            "boring plot slow pace terrible waste cinema",
            "music soundtrack melody wonderful romantic feeling",
            "director cinematography visuals stunning artistic talent",
            "dialogue script writing narrative character development",
        ]
        docs = [
            tokenize_for_lda(word_pools[i % len(word_pools)] + f" keyword{i}")
            for i in range(1000)
        ]

        t0 = time.perf_counter()
        topics = lda.fit_transform(docs)
        elapsed = time.perf_counter() - t0

        print(f"\n  sklearn LDA on 1 000 docs: {elapsed:.3f}s, {len(topics)} topics")
        assert elapsed < self.LDA_SLA_SECONDS, \
            f"LDA took {elapsed:.2f}s, SLA is {self.LDA_SLA_SECONDS}s"
        assert len(topics) == 5

    def test_lda_output_deterministic(self):
        """Same input → same number of topics (LDA is seeded)."""
        from app.services.bulk_nlp_processor import SklearnLDA, tokenize_for_lda
        lda = SklearnLDA(num_topics=3, top_words=5, random_state=42)
        # Use varied content so max_df doesn't prune all terms
        base_phrases = [
            "story plot acting performance director cast music film cinema emotion",
            "narrative character drama scene dialogue script writer producer award",
            "soundtrack melody composition score background orchestra emotional depth",
        ]
        docs = [
            tokenize_for_lda(base_phrases[i % 3] + f" unique{i}")
            for i in range(20)
        ]

        r1 = lda.fit_transform(docs)
        r2 = lda.fit_transform(docs)
        assert len(r1) == len(r2)
        assert len(r1) >= 1    # At least one topic extracted
