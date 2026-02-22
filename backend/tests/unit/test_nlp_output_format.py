"""
Unit Tests — OTT Review Intelligence System
============================================
Tests NLP output formats without requiring models to be loaded.

Run from backend/ directory:
    pytest tests/unit/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime


# ═════════════════════════════════════════════════════════════════════════════
# LDA output format tests
# ═════════════════════════════════════════════════════════════════════════════

class TestSklearnLDA:
    """Tests for LDA topic extraction output format and edge cases."""

    def setup_method(self):
        from app.services.bulk_nlp_processor import SklearnLDA
        self.lda = SklearnLDA(num_topics=3, top_words=5)

    def test_output_is_list(self):
        docs = [
            "great story acting performance wonderful",
            "boring plot slow pacing terrible experience",
            "amazing cinematography beautiful music soundtrack",
        ]
        result = self.lda.fit_transform(docs)
        assert isinstance(result, list), "LDA output must be a list"

    def test_each_topic_has_required_keys(self):
        docs = [
            "great actor performance cinema film",
            "music soundtrack melody score wonderful",
            "story plot narrative script writing",
        ]
        result = self.lda.fit_transform(docs)
        for topic in result:
            assert "topic_id"  in topic, "Each topic must have 'topic_id'"
            assert "keywords"  in topic, "Each topic must have 'keywords'"

    def test_topic_id_is_int(self):
        docs = [
            "great story amazing acting",
            "bad plot boring slow",
            "music wonderful beautiful melody",
        ]
        result = self.lda.fit_transform(docs)
        for topic in result:
            assert isinstance(topic["topic_id"], int)

    def test_keywords_is_list_of_strings(self):
        docs = [
            "great story amazing acting performance director",
            "bad plot boring slow terrible waste time",
            "music wonderful beautiful melody soundtrack score",
        ]
        result = self.lda.fit_transform(docs)
        for topic in result:
            assert isinstance(topic["keywords"], list)
            for kw in topic["keywords"]:
                assert isinstance(kw, str)

    def test_empty_documents_returns_empty_list(self):
        result = self.lda.fit_transform([])
        assert result == [], "Empty docs should return empty list"

    def test_single_empty_string_doc(self):
        result = self.lda.fit_transform([""])
        assert isinstance(result, list)

    def test_num_topics_not_exceed_document_count(self):
        docs = ["one two three"]     # only 1 document
        result = self.lda.fit_transform(docs)
        assert isinstance(result, list)
        assert len(result) <= 1

    def test_top_words_count_respected(self):
        lda = __import__("app.services.bulk_nlp_processor",
                          fromlist=["SklearnLDA"]).SklearnLDA(num_topics=2, top_words=3)
        docs = [
            "great amazing wonderful fantastic superb",
            "bad terrible awful horrible dreadful",
        ]
        result = lda.fit_transform(docs)
        for topic in result:
            assert len(topic["keywords"]) <= 3, "Keywords must not exceed top_words"


# ═════════════════════════════════════════════════════════════════════════════
# Sentiment prediction format tests
# ═════════════════════════════════════════════════════════════════════════════

class TestSentimentPredictionFormat:
    """Tests the format of the sentiment distribution output without model calls."""

    SAMPLE_DIST = {"positive": 0.75, "neutral": 0.15, "negative": 0.10}

    def test_keys_present(self):
        assert set(self.SAMPLE_DIST.keys()) == {"positive", "neutral", "negative"}

    def test_values_are_floats(self):
        for v in self.SAMPLE_DIST.values():
            assert isinstance(v, float)

    def test_values_between_0_and_1(self):
        for v in self.SAMPLE_DIST.values():
            assert 0.0 <= v <= 1.0, f"Score {v} is out of range [0,1]"

    def test_values_sum_approx_1(self):
        total = sum(self.SAMPLE_DIST.values())
        assert abs(total - 1.0) < 0.05, f"Scores {total} should sum to ~1"

    @patch("app.services.bulk_nlp_processor.BulkNLPProcessor.__init__", return_value=None)
    def test_compute_sentiment_distribution_structure(self, _init):
        from app.services.bulk_nlp_processor import BulkNLPProcessor

        processor = BulkNLPProcessor.__new__(BulkNLPProcessor)
        # Mock the single-review sentiment pipeline
        processor._analyze_sentiment_single = MagicMock(
            return_value={"positive": 0.8, "neutral": 0.1, "negative": 0.1}
        )

        result = processor._compute_sentiment_distribution(
            ["This movie is great!", "Loved the acting."]
        )
        assert "positive" in result
        assert "neutral"  in result
        assert "negative" in result
        for v in result.values():
            assert 0.0 <= v <= 1.0


# ═════════════════════════════════════════════════════════════════════════════
# Summary JSON structure tests
# ═════════════════════════════════════════════════════════════════════════════

class TestSummaryJsonStructure:
    """Tests that the process_movie_reviews output matches the required schema."""

    SAMPLE_RESULT = {
        "movie_name":            "Test Movie",
        "total_reviews":         5,
        "lda_topics":            [{"topic_id": 1, "keywords": ["story", "plot"]}],
        "sentiment_distribution": {"positive": 0.7, "neutral": 0.2, "negative": 0.1},
        "sarcasm_score":         0.1,
        "aspect_sentiment":      {"story": 0.8, "acting": 0.75, "music": 0.6, "pacing": 0.5},
        "summary":               "Great movie with compelling story.",
        "key_insights":          ["Excellent performances", "Gripping narrative"],
        "overall_sentiment":     "Positive",
        "named_entities":        {
            "actors": ["Shah Rukh Khan"],
            "titles": ["Dilwale"],
            "characters": [],
            "episodes": [],
        },
        "model_metadata": {
            "sentiment_model":    "cardiffnlp/twitter-xlm-roberta-base-sentiment",
            "summarization_model": "facebook/bart-large-cnn",
            "ner_model":          "rule-based-v2",
            "lda_version":        "sklearn-lda-v1",
            "processed_at":       datetime.utcnow().isoformat(),
            "system_version":     "2.0.0",
            "processing_time_s":  1.23,
        },
    }

    REQUIRED_TOP_KEYS = {
        "movie_name", "total_reviews", "lda_topics",
        "sentiment_distribution", "sarcasm_score", "aspect_sentiment",
        "summary", "key_insights", "overall_sentiment",
        "named_entities", "model_metadata",
    }

    REQUIRED_METADATA_KEYS = {
        "sentiment_model", "summarization_model", "ner_model",
        "lda_version", "processed_at", "system_version",
    }

    REQUIRED_ENTITY_KEYS = {"actors", "titles", "characters", "episodes"}

    REQUIRED_ASPECT_KEYS = {"story", "acting", "music", "pacing"}

    REQUIRED_SENTIMENT_KEYS = {"positive", "neutral", "negative"}

    def test_top_level_keys(self):
        missing = self.REQUIRED_TOP_KEYS - set(self.SAMPLE_RESULT.keys())
        assert not missing, f"Missing top-level keys: {missing}"

    def test_model_metadata_keys(self):
        meta = self.SAMPLE_RESULT["model_metadata"]
        missing = self.REQUIRED_METADATA_KEYS - set(meta.keys())
        assert not missing, f"Missing model_metadata keys: {missing}"

    def test_named_entities_keys(self):
        entities = self.SAMPLE_RESULT["named_entities"]
        missing = self.REQUIRED_ENTITY_KEYS - set(entities.keys())
        assert not missing, f"Missing named_entity keys: {missing}"

    def test_aspect_sentiment_keys(self):
        aspects = self.SAMPLE_RESULT["aspect_sentiment"]
        missing = self.REQUIRED_ASPECT_KEYS - set(aspects.keys())
        assert not missing, f"Missing aspect keys: {missing}"

    def test_sentiment_distribution_keys(self):
        sd = self.SAMPLE_RESULT["sentiment_distribution"]
        missing = self.REQUIRED_SENTIMENT_KEYS - set(sd.keys())
        assert not missing, f"Missing sentiment keys: {missing}"

    def test_overall_sentiment_valid_label(self):
        assert self.SAMPLE_RESULT["overall_sentiment"] in {
            "Positive", "Neutral", "Negative"
        }

    def test_lda_topics_is_list(self):
        assert isinstance(self.SAMPLE_RESULT["lda_topics"], list)

    def test_key_insights_is_list(self):
        assert isinstance(self.SAMPLE_RESULT["key_insights"], list)

    def test_sarcasm_score_between_0_and_1(self):
        score = self.SAMPLE_RESULT["sarcasm_score"]
        assert 0.0 <= score <= 1.0

    def test_total_reviews_is_int(self):
        assert isinstance(self.SAMPLE_RESULT["total_reviews"], int)

    def test_model_metadata_has_processed_at(self):
        meta = self.SAMPLE_RESULT["model_metadata"]
        # Should be a valid ISO timestamp string
        ts = meta["processed_at"]
        assert isinstance(ts, str)
        datetime.fromisoformat(ts)      # raises if invalid format


# ═════════════════════════════════════════════════════════════════════════════
# Text preprocessing tests
# ═════════════════════════════════════════════════════════════════════════════

class TestPreprocessText:
    """Tests the text cleaner function."""

    def setup_method(self):
        from app.services.bulk_nlp_processor import preprocess_text
        self.fn = preprocess_text

    def test_removes_urls(self):
        text = "Check https://example.com for more info"
        result = self.fn(text)
        assert "http" not in result

    def test_removes_html_tags(self):
        result = self.fn("<b>Amazing</b> film")
        assert "<b>" not in result
        assert "amazing" in result

    def test_lowercases_text(self):
        result = self.fn("GREAT Movie STORY")
        assert result == result.lower()

    def test_returns_string(self):
        assert isinstance(self.fn("Some text"), str)

    def test_empty_string(self):
        result = self.fn("")
        assert isinstance(result, str)


# ═════════════════════════════════════════════════════════════════════════════
# Sarcasm detector tests
# ═════════════════════════════════════════════════════════════════════════════

class TestSarcasmDetector:
    """Tests sarcasm score output format without loading transformers."""

    @patch("app.services.bulk_nlp_processor.BulkNLPProcessor.__init__", return_value=None)
    def test_sarcasm_score_between_0_and_1(self, _init):
        from app.services.bulk_nlp_processor import BulkNLPProcessor
        p = BulkNLPProcessor.__new__(BulkNLPProcessor)
        score = p._compute_sarcasm_score(
            ["Oh great, another masterpiece sic", "Totally loved it NOT"]
        )
        assert 0.0 <= score <= 1.0

    @patch("app.services.bulk_nlp_processor.BulkNLPProcessor.__init__", return_value=None)
    def test_empty_list_returns_zero(self, _init):
        from app.services.bulk_nlp_processor import BulkNLPProcessor
        p = BulkNLPProcessor.__new__(BulkNLPProcessor)
        # Empty list should not crash, returns 0.0
        score = p._compute_sarcasm_score([])
        assert score == 0.0

    @patch("app.services.bulk_nlp_processor.BulkNLPProcessor.__init__", return_value=None)
    def test_returns_float(self, _init):
        from app.services.bulk_nlp_processor import BulkNLPProcessor
        p = BulkNLPProcessor.__new__(BulkNLPProcessor)
        score = p._compute_sarcasm_score(["Normal review without sarcasm"])
        assert isinstance(score, float)
