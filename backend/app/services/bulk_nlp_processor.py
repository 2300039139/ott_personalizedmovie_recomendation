"""
Bulk NLP Processor Service  —  v2.1.0
--------------------------------------
Handles:
  • LDA Topic Modeling        → sklearn LatentDirichletAllocation + TF-IDF
  • Sentiment Analysis        → cardiffnlp/twitter-xlm-roberta-base-sentiment (3-class)
  • Sarcasm Detection         → heuristic + regex classifier
  • Named Entity Recognition  → rule-based extractor
  • Aspect-Based Sentiment    → keyword-scoped sentiment
  • Abstractive Summarization → facebook/bart-large-cnn

Architecture:
  • Singleton pattern — models loaded once, cached for lifetime
  • GPU auto-detect with fp16 acceleration (optimised for 4 GB VRAM)
  • CPU fallback when no CUDA device is present
  • VRAM-aware batch sizing to avoid OOM errors
  • Modular internal methods for easy extension
"""

import gc
import re
import logging
import time
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

import torch
from transformers import pipeline

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# GPU / Device utilities
# ─────────────────────────────────────────────────────────────────────────────

def _detect_device() -> Dict[str, Any]:
    """
    Probe available hardware and return a device info dict:

        {
          "device"      : torch.device("cuda:0") or torch.device("cpu"),
          "hf_device"   : 0  (GPU index) or -1 (CPU),  ← for HF pipeline()
          "use_fp16"    : True if GPU VRAM >= 3.5 GB,
          "vram_gb"     : float  (0.0 on CPU),
          "batch_size"  : int    (VRAM-scaled),
          "label"       : str    (human-readable description),
        }
    """
    if torch.cuda.is_available():
        gpu_idx     = 0                              # use first GPU
        props       = torch.cuda.get_device_properties(gpu_idx)
        vram_bytes  = props.total_memory
        vram_gb     = vram_bytes / (1024 ** 3)

        # fp16 needs ≥ ~3.5 GB free; anything smaller → fp32 to avoid NaN
        use_fp16    = vram_gb >= 3.5

        # Conservative batch sizes for 4 GB VRAM:
        #   ≥ 6 GB  → batch 16   (plenty of headroom)
        #   ≥ 4 GB  → batch 8    (target: 4 GB GPU)
        #   ≥ 3 GB  → batch 4    (tight)
        #   < 3 GB  → batch 2    (very tight, but we try)
        if vram_gb >= 6.0:
            batch_size = 16
        elif vram_gb >= 4.0:
            batch_size = 8
        elif vram_gb >= 3.0:
            batch_size = 4
        else:
            batch_size = 2

        label = (
            f"GPU:{gpu_idx}  {props.name}  "
            f"VRAM={vram_gb:.1f}GB  fp16={'ON' if use_fp16 else 'OFF'}  "
            f"batch_size={batch_size}"
        )

        logger.info("=" * 60)
        logger.info("🖥️  Device detected   : %s", props.name)
        logger.info("💾  Total VRAM        : %.2f GB", vram_gb)
        logger.info("⚡  FP16 (half)       : %s", "Enabled" if use_fp16 else "Disabled (< 3.5 GB)")
        logger.info("📦  Pipeline batch sz : %d", batch_size)
        logger.info("=" * 60)

        return {
            "device"    : torch.device(f"cuda:{gpu_idx}"),
            "hf_device" : gpu_idx,
            "use_fp16"  : use_fp16,
            "vram_gb"   : vram_gb,
            "batch_size": batch_size,
            "label"     : label,
        }

    else:
        logger.info("=" * 60)
        logger.info("🖥️  Device detected   : CPU (no CUDA GPU found)")
        logger.info("=" * 60)
        return {
            "device"    : torch.device("cpu"),
            "hf_device" : -1,
            "use_fp16"  : False,
            "vram_gb"   : 0.0,
            "batch_size": 4,
            "label"     : "CPU",
        }


def _free_gpu_cache() -> None:
    """Release unused GPU memory back to the pool. No-op on CPU."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


# ─────────────────────────────────────────────────────────────────────────────
# Text Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_text(text: str) -> str:
    """
    Normalize review text:
      - Remove URLs, HTML tags
      - Lowercase
      - Keep Hindi (Devanagari: U+0900–U+097F) + English + basic punctuation
      - Collapse whitespace
    """
    text = str(text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)          # URLs
    text = re.sub(r'<[^>]+>', '', text)                         # HTML tags
    text = re.sub(r'[^\u0900-\u097Fa-zA-Z\s.,!?\'""-]', ' ', text)  # Keep Hindi+EN
    text = re.sub(r'\s+', ' ', text)                            # Normalize spaces
    return text.strip().lower()


def tokenize_for_lda(text: str) -> str:
    """Return cleaned text string suitable for TF-IDF / CountVectorizer."""
    STOPWORDS = {
        "the", "a", "an", "is", "it", "in", "on", "at", "to", "of",
        "and", "or", "but", "was", "are", "were", "be", "been", "has",
        "have", "had", "this", "that", "with", "for", "as", "its",
        "from", "by", "not", "so", "he", "she", "they", "we", "you",
        "i", "me", "my", "his", "her", "their", "our", "film", "movie",
        "watch", "watched", "watching", "just", "very", "really", "also",
        "one", "two", "can", "will", "more", "much", "some", "than",
        "then", "there", "when", "what", "which", "who", "how",
    }
    tokens = re.findall(r'\b[a-zA-Z\u0900-\u097F]{3,}\b', text)
    filtered = [t for t in tokens if t.lower() not in STOPWORDS]
    return " ".join(filtered)


# ─────────────────────────────────────────────────────────────────────────────
# sklearn LDA Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class SklearnLDA:
    """
    Dominant Topic Extractor using sklearn's LatentDirichletAllocation.
    Uses CountVectorizer (similar to Bag-of-Words used by real LDA).
    """

    def __init__(self, num_topics: int = 5, top_words: int = 10,
                 random_state: int = 42):
        self.num_topics = num_topics
        self.top_words = top_words
        self.random_state = random_state

    def fit_transform(self, documents: List[str]) -> List[Dict]:
        """
        Fit LDA on provided documents (pre-processed strings).

        Returns:
            List of {"topic_id": int, "keywords": [str]} dicts.
        """
        # Filter empty docs
        valid_docs = [d for d in documents if d.strip()]
        if not valid_docs:
            return []

        # Require at least 2 documents for LDA to make sense
        num_topics = min(self.num_topics, max(1, len(valid_docs)))

        try:
            vectorizer = CountVectorizer(
                max_df=0.95,
                min_df=1,
                max_features=500,
                stop_words="english",
            )
            dtm = vectorizer.fit_transform(valid_docs)

            if dtm.shape[1] == 0:
                raise ValueError("Empty vocabulary after vectorization.")

            lda_model = LatentDirichletAllocation(
                n_components=num_topics,
                max_iter=10,
                learning_method="online",
                random_state=self.random_state,
            )
            lda_model.fit(dtm)

            feature_names = vectorizer.get_feature_names_out()
            topics = []
            for idx, topic_vec in enumerate(lda_model.components_):
                top_indices = topic_vec.argsort()[: -self.top_words - 1 : -1]
                keywords = [feature_names[i] for i in top_indices]
                topics.append({"topic_id": idx + 1, "keywords": keywords})

            return topics

        except Exception as exc:
            logger.warning(f"LDA failed: {exc}. Returning empty topics.")
            return []


# ─────────────────────────────────────────────────────────────────────────────
# Aspect Keywords  (English + Hindi)
# ─────────────────────────────────────────────────────────────────────────────

ASPECT_KEYWORDS: Dict[str, List[str]] = {
    "story":             ["story", "plot", "narrative", "storyline", "script", "writing", "कहानी", "कथा", "स्क्रिप्ट"],
    "acting":            ["acting", "performance", "actor", "actress", "cast", "role", "portray", "अभिनय", "एक्टिंग", "कलाकार"],
    "direction":         ["direction", "director", "directed", "direction", "vision", "filmmaker", "निर्देशन", "निर्देशक"],
    "music":             ["music", "song", "soundtrack", "bgm", "score", "melody", "background", "संगीत", "गाना", "धुन"],
    "technical_aspects": ["cinematography", "vfx", "cgs", "visuals", "editing", "production", "camera", "technical", "तकनीकी", "दृश्य"],
}


# ─────────────────────────────────────────────────────────────────────────────
# Rule-Based NER
# ─────────────────────────────────────────────────────────────────────────────

class SimpleNER:
    """
    Lightweight rule-based NER for OTT review text.
    Extracts: actors (full names), movie titles (quoted), characters
    (prominent single-cap tokens), and episode references.
    """

    EPISODE_PATTERN = re.compile(
        r'\b(?:episode|ep\.?|season|s\d+e\d+)\s*\d*\b', re.IGNORECASE
    )
    TITLE_PATTERN = re.compile(r'"([^"]+)"|\'([^\']+)\'')

    FILTER_WORDS = {
        "The", "This", "That", "Movie", "Film", "Watch", "Great", "Good",
        "Bad", "Very", "Best", "Worst", "From", "With", "Just", "Even",
        "They", "Their", "Have", "Been", "Said", "When", "What", "How",
        "Would", "Could", "Should", "Will", "Also", "More", "Such",
    }

    def extract(self, reviews: List[str]) -> Dict[str, List[str]]:
        combined = " ".join(reviews)

        # Episodes
        episodes = list(set(self.EPISODE_PATTERN.findall(combined)))[:5]

        # Quoted titles
        raw_titles = self.TITLE_PATTERN.findall(combined)
        titles = list({t for pair in raw_titles for t in pair if t})[:8]

        # Multi-word capitalized names → actors
        names = re.findall(r'\b([A-Z][a-z]+ [A-Z][a-z]+)\b', combined)
        name_counter = Counter(
            n for n in names if n not in self.FILTER_WORDS
        )
        actors = [n for n, _ in name_counter.most_common(10)]

        # Single capitalized words → characters
        single_caps = re.findall(r'\b([A-Z][a-z]{2,})\b', combined)
        actor_tokens = set(" ".join(actors).split())
        char_counter = Counter(
            w for w in single_caps
            if w not in self.FILTER_WORDS and w not in actor_tokens
        )
        characters = [c for c, _ in char_counter.most_common(8)]

        return {
            "actors":     actors,
            "titles":     titles,
            "characters": characters,
            "episodes":   episodes,
        }


# ─────────────────────────────────────────────────────────────────────────────
# BulkNLPProcessor  —  Singleton
# ─────────────────────────────────────────────────────────────────────────────

class BulkNLPProcessor:
    """
    Full NLP pipeline for bulk CSV movie review processing.

    Models (loaded once, cached):
      Sentiment  : cardiffnlp/twitter-xlm-roberta-base-sentiment
      Summarizer : facebook/bart-large-cnn
      LDA        : sklearn LatentDirichletAllocation
      NER        : SimpleNER (rule-based)

    GPU Strategy (4 GB target):
      • Auto-detects CUDA GPU on init via _detect_device()
      • Uses fp16 (half-precision) when VRAM ≥ 3.5 GB → ~2× throughput
      • Batch size is scaled to available VRAM to avoid OOM
      • GPU cache flushed between sentiment and summarizer calls
    """

    VERSION = "2.1.0"
    SENTIMENT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    SUMMARIZER_MODEL = "facebook/bart-large-cnn"
    NER_MODEL = "rule-based-v2"
    LDA_VERSION = "sklearn-lda-v1"

    def __init__(self):
        t0 = time.time()
        logger.info("Initializing BulkNLPProcessor v%s …", self.VERSION)

        # ── 1. Detect device (GPU/CPU) ────────────────────────────────────────
        dev_info        = _detect_device()
        self._device    = dev_info["device"]       # torch.device
        self._hf_device = dev_info["hf_device"]    # int for HF pipeline
        self._use_fp16  = dev_info["use_fp16"]
        self._vram_gb   = dev_info["vram_gb"]
        self._batch_size= dev_info["batch_size"]
        self._dev_label = dev_info["label"]

        # ── 2. Enable TF32 on Ampere+ GPUs (free ~10 % speed-up, no accuracy loss)
        if self._hf_device >= 0:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32       = True

        # ── 3. Sentiment pipeline ─────────────────────────────────────────────
        logger.info("Loading sentiment model …")
        self.sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model=self.SENTIMENT_MODEL,
            device=self._hf_device,
            torch_dtype=torch.float16 if self._use_fp16 else torch.float32,
            top_k=None,           # return all class probs
            truncation=True,
            max_length=512,
        )
        _free_gpu_cache()
        logger.info("Sentiment model loaded ✓")

        # ── 4. Summarizer pipeline ────────────────────────────────────────────
        logger.info("Loading summarizer model …")
        self.summarizer_pipeline = pipeline(
            "summarization",
            model=self.SUMMARIZER_MODEL,
            device=self._hf_device,
            torch_dtype=torch.float16 if self._use_fp16 else torch.float32,
            truncation=True,
        )
        _free_gpu_cache()
        logger.info("Summarizer model loaded ✓")

        # ── 5. Sub-modules (CPU-only, no GPU needed) ──────────────────────────
        self.lda = SklearnLDA(num_topics=5, top_words=10)
        self.ner = SimpleNER()

        logger.info(
            "BulkNLPProcessor v%s ready in %.1fs  [%s]",
            self.VERSION, time.time() - t0, self._dev_label,
        )

    # =========================================================================
    # Sentiment helpers
    # =========================================================================

    def _analyze_sentiment_single(self, text: str) -> Dict[str, float]:
        """Run XLM-R sentiment on one text slice. Returns {positive, neutral, negative}."""
        fallback = {"positive": 0.33, "neutral": 0.34, "negative": 0.33}
        text = text[:512].strip()
        if len(text) < 10:
            return fallback
        try:
            results = self.sentiment_pipeline(text)[0]
            score_map = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
            for r in results:
                label = r["label"].lower()
                if "pos" in label:
                    score_map["positive"] = r["score"]
                elif "neg" in label:
                    score_map["negative"] = r["score"]
                else:
                    score_map["neutral"] = r["score"]
            return score_map
        except Exception as exc:
            logger.warning("Sentiment error: %s", exc)
            _free_gpu_cache()
            return fallback

    def _compute_sentiment_distribution(
        self, reviews: List[str]
    ) -> Dict[str, float]:
        """Average 3-class sentiment across all reviews using batched inference."""
        agg = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
        n = max(len(reviews), 1)

        # Batch size: already VRAM-scaled by _detect_device(), hard-cap at 16
        batch = min(self._batch_size, 16)
        texts  = [t[:512].strip() for t in reviews if t.strip()]
        if not texts:
            return {k: round(v / n, 4) for k, v in agg.items()}

        try:
            with torch.no_grad():
                for i in range(0, len(texts), batch):
                    chunk   = texts[i : i + batch]
                    results = self.sentiment_pipeline(chunk)
                    for result_list in results:
                        for r in result_list:
                            lbl = r["label"].lower()
                            if "pos" in lbl:
                                agg["positive"] += r["score"]
                            elif "neg" in lbl:
                                agg["negative"] += r["score"]
                            else:
                                agg["neutral"] += r["score"]
            _free_gpu_cache()
        except Exception as exc:
            logger.warning("Batched sentiment failed (%s); falling back to single.", exc)
            _free_gpu_cache()
            # Fallback: single-item loop
            for text in texts:
                s = self._analyze_sentiment_single(text)
                for k in agg:
                    agg[k] += s[k]

        return {k: round(v / n, 4) for k, v in agg.items()}

    # =========================================================================
    # Aspect sentiment
    # =========================================================================

    def _compute_aspect_sentiment(
        self, reviews: List[str]
    ) -> Tuple[Dict[str, float], Dict[str, int]]:
        """
        Score each aspect [0,1] by analysing only sentences that mention
        aspect keywords. Falls back to 0.5 if no relevant sentences found.
        All inference runs inside torch.no_grad() to save VRAM.
        Returns (scores_dict, counts_dict)
        """
        aspect_scores: Dict[str, List[float]] = defaultdict(list)
        aspect_counts: Dict[str, int] = {k: 0 for k in ASPECT_KEYWORDS}

        with torch.no_grad():
            for text in reviews:
                lower = text.lower()
                sentences = re.split(r'[.!?]', lower)
                for aspect, keywords in ASPECT_KEYWORDS.items():
                    relevant = [
                        s for s in sentences
                        if any(kw in s for kw in keywords)
                    ]
                    if relevant:
                        aspect_counts[aspect] += 1
                        snippet = " ".join(relevant[:3])[:512]
                        s = self._analyze_sentiment_single(snippet)
                        raw = s["positive"] - s["negative"]   # [-1, 1]
                        normalized = round((raw + 1) / 2, 4)  # [ 0, 1]
                        aspect_scores[aspect].append(normalized)

        result: Dict[str, float] = {}
        for aspect in ASPECT_KEYWORDS:
            scores = aspect_scores.get(aspect, [])
            result[aspect] = round(sum(scores) / len(scores), 4) if scores else 0.5
        return result, aspect_counts

    # =========================================================================
    # Sarcasm detection
    # =========================================================================

    def _compute_sarcasm_score(self, reviews: List[str]) -> float:
        """
        Heuristic sarcasm scorer:
          • Regex cue phrases (e.g. "oh great", "yeah right")
          • Contradiction: positive words + higher count negative words
        Returns probability [0, 1].
        """
        SARCASM_CUES = [
            re.compile(p, re.IGNORECASE) for p in [
                r'oh\s+great', r'wow\s+so\s+amazing', r'yeah\s+right',
                r'of\s+course', r'how\s+wonderful', r'what\s+a\s+surprise',
                r'totally\s+(loved|enjoyed|great)',
                r'best\s+(ever|movie|film)',
                r'10\s*\/\s*10',
                r'must\s*watch.*if.*you.*hate',
                r'masterpiece\s*(sic|indeed|not)',
                r'riveting.*yawn',
                r'literally\s+perfect',
                r'couldn\'t\s+be\s+better',
            ]
        ]
        POS_WORDS = re.compile(
            r'\b(great|amazing|fantastic|brilliant|perfect|excellent)\b', re.I
        )
        NEG_WORDS = re.compile(
            r'\b(boring|terrible|awful|waste|horrible|pathetic|dreadful)\b', re.I
        )

        hits = 0
        total = max(len(reviews), 1)

        for review in reviews:
            match_cues = sum(1 for p in SARCASM_CUES if p.search(review))
            pos_count = len(POS_WORDS.findall(review))
            neg_count = len(NEG_WORDS.findall(review))
            contradiction = int(pos_count > 0 and neg_count > pos_count)
            if match_cues + contradiction > 0:
                hits += 1

        return round(hits / total, 4)

    # =========================================================================
    # Summarization + insights
    # =========================================================================

    def _generate_summary(
        self, reviews: List[str], movie_name: str,
        lda_topics: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        """
        Produce:
          * exec_summary  : abstractive summary (BART)
          * key_insights  : 3-5 extractive bullet points
          * overall_label : Positive / Neutral / Negative

        max_length and min_length are derived dynamically from the
        actual combined-text length so BART never receives a
        max_length larger than the input.

        Called AFTER LDA is complete (step 7 in process_movie_reviews).
        GPU cache is flushed before calling BART to maximise free VRAM.
        """
        # -- Build combined text -----------------------------------------------
        combined = " ".join(reviews[:5])
        if len(combined) < 30:
            combined = " ".join(reviews)
        # Truncate to BART safe input (~1024 tokens ~= 3000 chars)
        if len(combined) > 2500:
            combined = combined[:2500]

        # -- Dynamic length limits ---------------------------------------------
        # Rough token estimate: 1 token ~= 4 chars
        estimated_tokens = max(1, len(combined) // 4)
        # max_length: 30% of input tokens, capped between 40 and 180
        dynamic_max = max(40, min(180, int(estimated_tokens * 0.30)))
        # min_length: 40% of max_length, but never exceed max_length - 5
        dynamic_min = min(dynamic_max - 5, max(10, int(dynamic_max * 0.40)))

        logger.debug(
            "Summarizer lengths for '%s': estimated_tokens=%d max=%d min=%d",
            movie_name, estimated_tokens, dynamic_max, dynamic_min,
        )

        # -- Flush GPU cache before heavy BART call ----------------------------
        _free_gpu_cache()

        # -- Abstractive summary (torch.no_grad to save VRAM) -----------------
        # Guard: BART needs enough tokens to satisfy min_length.
        # Short texts (< 120 chars) tokenize to fewer tokens than min_length → OOM.
        # For those we skip BART and use the raw text directly.
        exec_summary = ""
        MIN_CHARS_FOR_BART = 120
        try:
            if len(combined) >= MIN_CHARS_FOR_BART:
                with torch.no_grad():
                    out = self.summarizer_pipeline(
                        combined,
                        max_length=dynamic_max,
                        min_length=dynamic_min,
                        do_sample=False,
                    )
                exec_summary = out[0]["summary_text"]
                _free_gpu_cache()   # release BART tensors immediately after call
            else:
                # Text too short for BART — use it verbatim as the summary
                exec_summary = combined.strip()
                logger.debug(
                    "Summarization skipped for '%s': text too short (%d chars < %d).",
                    movie_name, len(combined), MIN_CHARS_FOR_BART,
                )
        except Exception as exc:
            logger.warning("Summarization failed for '%s': %s", movie_name, exc)
            _free_gpu_cache()
            exec_summary = combined[:300] + "..."

        # -- Extractive key insights ------------------------------------------
        sentences = [
            s.strip()
            for s in re.split(r'[.!?]', combined)
            if len(s.strip()) > 20
        ]
        scored = sorted(
            sentences,
            key=lambda s: len(set(s.lower().split())),
            reverse=True,
        )
        key_insights = scored[:5]
        if not key_insights:
            key_insights = [exec_summary[:200]]

        # -- Overall sentiment label ------------------------------------------
        sentiment = self._analyze_sentiment_single(combined[:512])
        dominant  = max(sentiment, key=sentiment.get)
        label_map = {"positive": "Positive", "neutral": "Neutral", "negative": "Negative"}
        overall_label = label_map.get(dominant, "Neutral")

        return {
            "summary":           exec_summary,
            "key_insights":      key_insights,
            "overall_sentiment": overall_label,
        }


    # =========================================================================
    # Public entry-point
    # =========================================================================

    def process_movie_metrics(
        self,
        movie_name: str,
        reviews: List[str],
    ) -> Dict[str, Any]:
        """
        Step 1: Fast NLP (LDA, Sentiments, Sarcasm, NER).
        Does NOT run the heavy BART summariser.
        """
        if not reviews:
            return self._empty_result(movie_name)

        t0 = time.time()
        logger.info("Processing '%s' (%d reviews) on %s …",
                    movie_name, len(reviews), self._dev_label)

        cleaned = [preprocess_text(r) for r in reviews if str(r).strip()]

        # -- LDA topics (CPU)
        MIN_REVIEWS_FOR_LDA = 5
        lda_topics = []
        if len(cleaned) >= MIN_REVIEWS_FOR_LDA:
            lda_input  = [tokenize_for_lda(t) for t in cleaned]
            lda_topics = self.lda.fit_transform(lda_input)
            logger.debug("LDA complete: %d topic(s) for '%s'", len(lda_topics), movie_name)
        else:
            logger.info(
                "LDA skipped for '%s': only %d review(s) (need >= %d).",
                movie_name, len(cleaned), MIN_REVIEWS_FOR_LDA,
            )

        # -- Sentiment distribution (GPU batched)
        sentiment_dist = self._compute_sentiment_distribution(cleaned)

        # -- Sarcasm (CPU heuristic)
        sarcasm_score = self._compute_sarcasm_score(reviews)

        # -- NER (CPU rule-based)
        entities = self.ner.extract(reviews)

        # -- Aspect sentiment (GPU)
        aspect_sentiment, aspect_counts = self._compute_aspect_sentiment(cleaned)

        elapsed = round(time.time() - t0, 2)
        return {
            "movie_name":             movie_name,
            "total_reviews":          len(reviews),
            "lda_topics":             lda_topics,
            "sentiment_distribution": sentiment_dist,
            "sarcasm_score":          sarcasm_score,
            "aspect_sentiment":       aspect_sentiment,
            "aspect_counts":          aspect_counts,
            "summary":                "Processing summary...",
            "key_insights":           [],
            "overall_sentiment":      "Neutral",
            "named_entities":         entities,
            "model_metadata": {
                "sentiment_model":     self.SENTIMENT_MODEL,
                "summarization_model": self.SUMMARIZER_MODEL,
                "ner_model":           self.NER_MODEL,
                "lda_version":         self.LDA_VERSION,
                "processed_at":        datetime.utcnow().isoformat(),
                "system_version":      self.VERSION,
                "processing_time_s":   elapsed,
                "device":              self._dev_label,
                "fp16":                self._use_fp16,
                "vram_gb":             round(self._vram_gb, 2),
            },
            "_cleaned_reviews":       cleaned, # Helper for step 2
        }

    def process_movie_reviews(
        self,
        movie_name: str,
        reviews: List[str],
    ) -> Dict[str, Any]:
        """Full NLP pipeline (Blocking)."""
        data = self.process_movie_metrics(movie_name, reviews)
        if reviews and "_cleaned_reviews" in data:
            cleaned = data.pop("_cleaned_reviews")
            logger.info(
                "LDA done for '%s', now running BART summarisation …", movie_name
            )
            summary_data = self._generate_summary(
                cleaned, movie_name, lda_topics=data["lda_topics"]
            )
            data["summary"]           = summary_data["summary"]
            data["key_insights"]      = summary_data["key_insights"]
            data["overall_sentiment"] = summary_data["overall_sentiment"]
            _free_gpu_cache()
        return data

    # =========================================================================
    # Empty / error result
    # =========================================================================

    def _empty_result(self, movie_name: str) -> Dict[str, Any]:
        """Safe empty structure when no reviews are supplied."""
        return {
            "movie_name":            movie_name,
            "total_reviews":         0,
            "lda_topics":            [],
            "sentiment_distribution": {
                "positive": 0.0, "neutral": 1.0, "negative": 0.0
            },
            "sarcasm_score":         0.0,
            "aspect_sentiment": {
                "story": 0.5, "acting": 0.5, "direction": 0.5, "music": 0.5, "technical_aspects": 0.5
            },
            "aspect_counts": {
                "story": 0, "acting": 0, "direction": 0, "music": 0, "technical_aspects": 0
            },
            "summary":           "No reviews available for analysis.",
            "key_insights":      [],
            "overall_sentiment": "Neutral",
            "named_entities": {
                "actors": [], "titles": [], "characters": [], "episodes": []
            },
            "model_metadata": {
                "sentiment_model":    self.SENTIMENT_MODEL,
                "summarization_model": self.SUMMARIZER_MODEL,
                "ner_model":          self.NER_MODEL,
                "lda_version":        self.LDA_VERSION,
                "processed_at":       datetime.utcnow().isoformat(),
                "system_version":     self.VERSION,
                "device":             self._dev_label,
                "fp16":               self._use_fp16,
                "vram_gb":            round(self._vram_gb, 2),
            },
        }


# ─────────────────────────────────────────────────────────────────────────────
# Singleton factory
# ─────────────────────────────────────────────────────────────────────────────

_bulk_processor_instance: Optional[BulkNLPProcessor] = None


def get_bulk_nlp_processor() -> BulkNLPProcessor:
    """Return the cached BulkNLPProcessor singleton (loads models on first call)."""
    global _bulk_processor_instance
    if _bulk_processor_instance is None:
        _bulk_processor_instance = BulkNLPProcessor()
    return _bulk_processor_instance
