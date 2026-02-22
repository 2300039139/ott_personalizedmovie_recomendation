"""
NLP Processor Service  —  OTT Review Intelligence System
=========================================================
Single-movie review analysis pipeline used by the per-movie
/admin/movies/process/{tmdb_id} endpoint.

GPU Strategy (optimised for 4 GB VRAM):
  • Auto-detects CUDA device on __init__
  • Uses fp16 (half-precision) when VRAM ≥ 3.5 GB  → ~2× throughput
  • GPU cache flushed between sentiment + summariser calls
  • Gracefully falls back to CPU when no GPU is present
"""

import gc
import re
import torch
from typing import List, Dict, Tuple
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
)
from app.models.movie import (
    Review, AspectScores, AspectCounts, SentimentDistribution,
    NamedEntities, MovieAnalysis,
)
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# GPU / device helper
# ─────────────────────────────────────────────────────────────────────────────

def _setup_device() -> Tuple[int, bool, float, str]:
    """
    Probe available hardware.

    Returns:
        hf_device  : int  — 0…N for GPU index, or -1 for CPU (HF pipeline arg)
        use_fp16   : bool — True if GPU VRAM ≥ 3.5 GB
        vram_gb    : float — total GPU VRAM in GB  (0.0 on CPU)
        label      : str  — human-readable summary for logging
    """
    if torch.cuda.is_available():
        idx   = 0
        props = torch.cuda.get_device_properties(idx)
        vram  = props.total_memory / (1024 ** 3)
        fp16  = vram >= 3.5

        # Enable TF32 on Ampere+ GPUs (free ~10 % speed-up)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32       = True

        label = (
            f"GPU:{idx}  {props.name}  "
            f"VRAM={vram:.1f}GB  fp16={'ON' if fp16 else 'OFF'}"
        )
        logger.info("=" * 60)
        logger.info("🖥️  NLPProcessor device : %s", props.name)
        logger.info("💾  VRAM                : %.2f GB", vram)
        logger.info("⚡  FP16                : %s", "Enabled" if fp16 else "Disabled (< 3.5 GB)")
        logger.info("=" * 60)
        return idx, fp16, vram, label

    else:
        logger.info("🖥️  NLPProcessor device : CPU (no CUDA GPU found)")
        return -1, False, 0.0, "CPU"


def _free_gpu_cache() -> None:
    """Release unused GPU memory. No-op on CPU."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


# ─────────────────────────────────────────────────────────────────────────────
# NLPProcessor
# ─────────────────────────────────────────────────────────────────────────────

class NLPProcessor:
    """NLP processor for multilingual (Hindi + English) review analysis."""

    def __init__(self):
        """
        Initialize NLP models with GPU acceleration when available.

        Model loading order ensures the heavier summariser is loaded
        after the GPU cache is freed from the sentiment model load.
        """
        hf_device, use_fp16, vram_gb, dev_label = _setup_device()
        self._hf_device  = hf_device
        self._use_fp16   = use_fp16
        self._vram_gb    = vram_gb
        self._dev_label  = dev_label
        self._dtype      = torch.float16 if use_fp16 else torch.float32

        logger.info("Loading NLP models … [%s]", dev_label)

        # ── Sentiment Analysis Model (multilingual XLM-R) ─────────────────────
        self.sentiment_model = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
            device=hf_device,
            torch_dtype=self._dtype,
            truncation=True,
            max_length=512,
        )
        _free_gpu_cache()
        logger.info("  Sentiment model loaded ✓")

        # ── Summarization Model (BART-large-CNN) ──────────────────────────────
        # NOTE: max_length / min_length belong at *call* time, not init.
        #       Passing them here causes a deprecation warning in newer
        #       Transformers and may override per-call settings.
        self.summarizer = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            device=hf_device,
            torch_dtype=self._dtype,
            truncation=True,
        )
        _free_gpu_cache()
        logger.info("  Summarizer model loaded ✓")

        # ── Aspect keywords for identification ────────────────────────────────
        self.aspect_keywords = {
            "story":             ["story", "plot", "narrative", "storyline", "कहानी", "कथा"],
            "acting":            ["acting", "performance", "actor", "actress", "अभिनय", "एक्टिंग"],
            "direction":         ["direction", "director", "directed", "vision", "निर्देशन", "निर्देशक"],
            "music":             ["music", "song", "soundtrack", "bgm", "background score", "संगीत", "गाना"],
            "technical_aspects": ["cinematography", "vfx", "cgs", "visuals", "editing", "production", "camera", "technical", "तकनीकी", "दृश्य"],
        }

        logger.info("NLP models loaded successfully [%s]", dev_label)
        print(f"Using device: {dev_label}")

    # ──────────────────────────────────────────────────────────────────────────
    # Text helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _clean_text(self, text: str) -> str:
        """Clean and preprocess text."""
        text = re.sub(r'http\S+|www\S+', '', text)   # Remove URLs
        text = re.sub(r'<.*?>', '', text)              # Remove HTML tags
        return text.strip()

    def _analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Analyze sentiment of text. Returns {positive, neutral, negative}."""
        try:
            if len(text) < 10:
                return {"positive": 0.33, "neutral": 0.34, "negative": 0.33}

            text   = text[:512]
            result = self.sentiment_model(text)[0]

            label = result["label"].lower()
            score = result["score"]

            sentiment = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
            if "positive" in label:
                sentiment["positive"] = score
                sentiment["negative"] = (1 - score) / 2
                sentiment["neutral"]  = (1 - score) / 2
            elif "negative" in label:
                sentiment["negative"] = score
                sentiment["positive"] = (1 - score) / 2
                sentiment["neutral"]  = (1 - score) / 2
            else:
                sentiment["neutral"]  = score
                sentiment["positive"] = (1 - score) / 2
                sentiment["negative"] = (1 - score) / 2

            return sentiment

        except Exception as e:
            logger.warning("Sentiment analysis error: %s", e)
            _free_gpu_cache()
            return {"positive": 0.33, "neutral": 0.34, "negative": 0.33}

    # ──────────────────────────────────────────────────────────────────────────
    # Aspect scores
    # ──────────────────────────────────────────────────────────────────────────

    def _extract_aspect_scores(self, reviews: List[Review]) -> Tuple[AspectScores, AspectCounts]:
        """Extract aspect-level sentiment scores and mention counts."""
        aspect_sentiments: Dict[str, List[float]] = {
            "story": [], "acting": [], "direction": [], "music": [], "technical_aspects": []
        }
        counts = AspectCounts()

        for review in reviews:
            text = self._clean_text(review.content.lower())

            for aspect, keywords in self.aspect_keywords.items():
                for keyword in keywords:
                    if keyword in text:
                        sentences        = text.split(".")
                        aspect_sentences = [s for s in sentences if keyword in s]

                        if aspect_sentences:
                            combined  = ". ".join(aspect_sentences[:3])
                            sentiment = self._analyze_sentiment(combined)
                            score     = sentiment["positive"] - sentiment["negative"]
                            aspect_sentiments[aspect].append(score)
                            setattr(counts, aspect, getattr(counts, aspect) + 1)
                        break

        scores = AspectScores()
        for aspect, sentiments in aspect_sentiments.items():
            if sentiments:
                avg_score        = sum(sentiments) / len(sentiments)
                normalized_score = (avg_score + 1) / 2          # [-1,1] → [0,1]
                setattr(scores, aspect, round(normalized_score, 2))
            else:
                setattr(scores, aspect, 0.5)

        return scores, counts

    # ──────────────────────────────────────────────────────────────────────────
    # Sentiment distribution
    # ──────────────────────────────────────────────────────────────────────────

    def _calculate_overall_sentiment(
        self, reviews: List[Review]
    ) -> SentimentDistribution:
        """Calculate overall sentiment distribution across all reviews."""
        sentiments = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}

        for review in reviews:
            text = self._clean_text(review.content)
            s    = self._analyze_sentiment(text)
            for key in sentiments:
                sentiments[key] += s[key]

        total = len(reviews) if reviews else 1
        return SentimentDistribution(
            positive=round(sentiments["positive"] / total, 2),
            neutral =round(sentiments["neutral"]  / total, 2),
            negative=round(sentiments["negative"] / total, 2),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Summarization
    # ──────────────────────────────────────────────────────────────────────────

    def _generate_summary(self, reviews: List[Review]) -> str:
        """Generate abstractive summary from reviews using BART."""
        if not reviews:
            return "No reviews available."

        combined_text = " ".join(
            [self._clean_text(r.content) for r in reviews[:5]]
        )

        # BART safe input limit (~1024 tokens ≈ 3000 chars)
        if len(combined_text) > 3000:
            combined_text = combined_text[:3000]

        if len(combined_text) < 50:
            return "Insufficient review content for summary."

        # Dynamic length limits (avoid max_length > input length)
        estimated_tokens = max(1, len(combined_text) // 4)
        dynamic_max      = max(40, min(130, int(estimated_tokens * 0.30)))
        dynamic_min      = min(dynamic_max - 5, max(10, int(dynamic_max * 0.40)))

        # Free GPU cache before the heavy BART call
        _free_gpu_cache()

        try:
            summary = self.summarizer(
                combined_text,
                max_length=dynamic_max,
                min_length=dynamic_min,
                do_sample=False,
            )[0]["summary_text"]
            _free_gpu_cache()
            return summary
        except Exception as e:
            logger.warning("Summarization error: %s", e)
            _free_gpu_cache()
            return reviews[0].content[:200] + "..."

    # ──────────────────────────────────────────────────────────────────────────
    # Named entity extraction
    # ──────────────────────────────────────────────────────────────────────────

    def _extract_named_entities(self, reviews: List[Review]) -> NamedEntities:
        """Extract named entities (actors, titles) from reviews via regex."""
        entities = NamedEntities(actors=[], titles=[])

        combined_text = " ".join([r.content for r in reviews])
        words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', combined_text)

        common_words = {
            "The", "This", "That", "Movie", "Film", "Watch",
            "Great", "Good", "Bad",
        }
        potential_entities = [w for w in words if w not in common_words]

        from collections import Counter
        entity_counts  = Counter(potential_entities)
        entities.actors = [e for e, _ in entity_counts.most_common(10)]

        return entities

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def process_scores_only(self, reviews: List[Review]) -> MovieAnalysis:
        """
        Step 1: Fast NLP (Sentiments, Aspects, Entities).
        Does NOT run the heavy summariser.
        """
        if not reviews:
            return MovieAnalysis(
                processed_at = datetime.utcnow()
            )

        aspect_scores, aspect_counts = self._extract_aspect_scores(reviews)
        sentiment_distribution = self._calculate_overall_sentiment(reviews)
        ner_entities           = self._extract_named_entities(reviews)

        return MovieAnalysis(
            aspect_scores          = aspect_scores,
            aspect_counts          = aspect_counts,
            sentiment_distribution = sentiment_distribution,
            ner_entities           = ner_entities,
            summary                = "Processing summary...",
            processed_at           = datetime.utcnow(),
        )

    def process_reviews(self, reviews: List[Review]) -> MovieAnalysis:
        """Process all reviews and generate complete analysis (Blocking)."""
        analysis = self.process_scores_only(reviews)
        if reviews:
            analysis.summary = self._generate_summary(reviews)
        return analysis


# ─────────────────────────────────────────────────────────────────────────────
# Singleton instance (lazy loading)
# ─────────────────────────────────────────────────────────────────────────────

_nlp_processor: "NLPProcessor | None" = None


def get_nlp_processor() -> NLPProcessor:
    """Get NLP processor instance (singleton)."""
    global _nlp_processor
    if _nlp_processor is None:
        _nlp_processor = NLPProcessor()
    return _nlp_processor
