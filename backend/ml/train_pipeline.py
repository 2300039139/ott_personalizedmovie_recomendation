"""
ML Training Pipeline  —  OTT Review Intelligence System
=========================================================
Fine-tunes xlm-roberta-base for 3-class sentiment classification
on the code-mixed Hindi-English IMDB dataset.

Usage (from backend/ directory):
    python -m ml.train_pipeline [--epochs 3] [--batch 8] [--dry-run]

Outputs:
    • Saved model  → backend/models/sentiment_model/
    • MongoDB log  → model_training_logs collection
    • Console      → metrics report + confusion matrix

Dataset structure expected:
    backend/app/code_mixed_imdb/
        train/neg/train_neg_8000.csv   (columns: movie_index, review)
        train/pos/train_pos_6000.csv   (columns: movie, code_mixed_review)
        test/neg/test_neg_8000.csv     (columns: movie_index, review)
        test/pos/test_pos_8000.csv     (columns: movie_index, review)
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.cuda.amp import GradScaler, autocast   # fp16 mixed-precision
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# ── Path setup so we can import app.config when run as a module ───────────────
BACKEND_DIR = Path(__file__).resolve().parent.parent          # .../backend
sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings  # noqa: E402 (after sys.path patch)

# ── MongoDB (optional — skip gracefully if unavailable) ───────────────────────
try:
    from pymongo import MongoClient
    _mongo_client = MongoClient(settings.mongodb_url, serverSelectionTimeoutMS=5_000)
    _mongo_db = _mongo_client[settings.database_name]
    _train_logs_collection = _mongo_db["model_training_logs"]
    MONGO_AVAILABLE = True
except Exception:
    MONGO_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_pipeline")


# ═════════════════════════════════════════════════════════════════════════════
# Constants
# ═════════════════════════════════════════════════════════════════════════════

BASE_MODEL     = "xlm-roberta-base"          # ≤ 278M params → fits in 4 GB GPU
MODEL_SAVE_DIR = BACKEND_DIR / "models" / "sentiment_model"
DATA_DIR       = BACKEND_DIR / "app" / "code_mixed_imdb"

# Label mapping:  0 = Negative, 1 = Neutral, 2 = Positive
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = 3

MAX_LEN      = 256       # tokens per review (safe for 4 GB GPU)
TRAIN_EPOCHS = 3
BATCH_SIZE   = 8        # per-device physical batch (auto-capped by VRAM)
LR           = 2e-5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
SEED         = 42

# Gradient accumulation steps when physical batch < target effective batch.
# Effective batch = BATCH_SIZE × GRAD_ACCUM_STEPS
# For 4 GB VRAM we use batch 8 × accum 4 = effective 32.
GRAD_ACCUM_STEPS = 4


# ═════════════════════════════════════════════════════════════════════════════
# Dataset helpers
# ═════════════════════════════════════════════════════════════════════════════

def _set_seed(seed: int = SEED) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(split: str) -> pd.DataFrame:
    """
    Load train or test data from the code_mixed_imdb folder.

    Returns DataFrame with columns: [review, label]
    Labels: 0=negative, 2=positive  (no neutral in raw data)
    """
    assert split in ("train", "test"), "split must be 'train' or 'test'"

    frames: List[pd.DataFrame] = []

    # ── Negative reviews ─────────────────────────────────────────────────────
    neg_glob = list((DATA_DIR / split / "neg").glob("*.csv"))
    if not neg_glob:
        raise FileNotFoundError(
            f"No CSV found in {DATA_DIR / split / 'neg'}. "
            "Ensure the code_mixed_imdb dataset is present."
        )
    for p in neg_glob:
        df = pd.read_csv(p, usecols=lambda c: c in {"movie_index", "review"})
        df = df.rename(columns={"movie_index": "_id"})
        df["label"] = LABEL2ID["negative"]
        df = df[["review", "label"]].dropna(subset=["review"])
        frames.append(df)
        logger.info("  Loaded %d negative reviews from %s", len(df), p.name)

    # ── Positive reviews ─────────────────────────────────────────────────────
    pos_glob = list((DATA_DIR / split / "pos").glob("*.csv"))
    if not pos_glob:
        raise FileNotFoundError(
            f"No CSV found in {DATA_DIR / split / 'pos'}."
        )
    for p in pos_glob:
        # pos file has different column names (movie, code_mixed_review) in train
        # but (movie_index, review) in test — handle both
        df = pd.read_csv(p)
        col_map: Dict[str, str] = {}
        for c in df.columns:
            lc = c.lower()
            if "review" in lc or "code_mixed" in lc:
                col_map[c] = "review"
        df = df.rename(columns=col_map)
        if "review" not in df.columns:
            logger.warning("Cannot find 'review' column in %s; skipping.", p.name)
            continue
        df["label"] = LABEL2ID["positive"]
        df = df[["review", "label"]].dropna(subset=["review"])
        frames.append(df)
        logger.info("  Loaded %d positive reviews from %s", len(df), p.name)

    combined = pd.concat(frames, ignore_index=True)
    combined["review"] = combined["review"].astype(str)
    combined = combined.sample(frac=1, random_state=SEED).reset_index(drop=True)
    logger.info("  Total %s reviews: %d  (neg=%d, pos=%d)",
                split,
                len(combined),
                (combined["label"] == LABEL2ID["negative"]).sum(),
                (combined["label"] == LABEL2ID["positive"]).sum())
    return combined


# ═════════════════════════════════════════════════════════════════════════════
# PyTorch Dataset
# ═════════════════════════════════════════════════════════════════════════════

class ReviewDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_len: int):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ═════════════════════════════════════════════════════════════════════════════
# Training loop
# ═════════════════════════════════════════════════════════════════════════════

def train_epoch(
    model,
    loader: DataLoader,
    optimizer,
    scheduler,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    grad_accum_steps: int = 1,
) -> Tuple[float, float]:
    """
    Run one training epoch with optional fp16 AMP and gradient accumulation.

    Args:
        scaler           : GradScaler for fp16 training (None → fp32).
        grad_accum_steps : Accumulate gradients over N micro-batches before
                           stepping the optimizer.  Effective batch size =
                           DataLoader batch_size × grad_accum_steps.

    Returns:
        (avg_loss, accuracy)
    """
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    use_amp = scaler is not None and device.type == "cuda"

    optimizer.zero_grad()

    for step, batch in enumerate(loader, 1):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)

        # ── Forward pass (fp16 autocast when GPU + scaler present) ────────────
        if use_amp:
            with autocast():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss / grad_accum_steps
            scaler.scale(loss).backward()
        else:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / grad_accum_steps
            loss.backward()

        total_loss += loss.item() * grad_accum_steps   # un-scale for logging
        preds   = outputs.logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

        # ── Optimizer step every grad_accum_steps micro-batches ───────────────
        if step % grad_accum_steps == 0:
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad()

        if step % 100 == 0:
            logger.info("    step %4d/%d  loss=%.4f",
                        step, len(loader), total_loss / step)

    # Handle any remaining accumulated gradients at epoch boundary
    if total % grad_accum_steps != 0:
        if use_amp:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    return total_loss / len(loader), correct / max(total, 1)


def evaluate(
    model,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate model. Returns (accuracy, true_labels, pred_labels)."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds   = outputs.logits.argmax(dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds  = np.array(all_preds)
    acc = accuracy_score(all_labels, all_preds)
    return acc, all_labels, all_preds


# ═════════════════════════════════════════════════════════════════════════════
# Metrics logging to MongoDB
# ═════════════════════════════════════════════════════════════════════════════

def log_metrics_to_mongodb(
    model_name: str,
    training_accuracy: float,
    validation_accuracy: float,
    f1: float,
    precision: float,
    recall: float,
    confusion: List[List[int]],
    dataset_version: str,
    model_version: str,
    training_time_s: float,
) -> Optional[str]:
    """
    Insert training run metrics into MongoDB collection `model_training_logs`.

    Schema:
        model_name, training_accuracy, validation_accuracy, f1_score,
        precision, recall, confusion_matrix, trained_on, dataset_version,
        model_version, training_time_s
    """
    if not MONGO_AVAILABLE:
        logger.warning("MongoDB unavailable — skipping metrics logging.")
        return None

    doc = {
        "model_name":           model_name,
        "base_model":           BASE_MODEL,
        "training_accuracy":    round(float(training_accuracy), 4),
        "validation_accuracy":  round(float(validation_accuracy), 4),
        "f1_score":             round(float(f1), 4),
        "precision":            round(float(precision), 4),
        "recall":               round(float(recall), 4),
        "confusion_matrix":     confusion,
        "trained_on":           datetime.utcnow().isoformat(),
        "dataset_version":      dataset_version,
        "model_version":        model_version,
        "training_time_s":      round(training_time_s, 2),
        "num_labels":           NUM_LABELS,
        "label_mapping":        LABEL2ID,
    }
    try:
        result = _train_logs_collection.insert_one(doc)
        inserted_id = str(result.inserted_id)
        logger.info("Metrics logged to MongoDB  (_id=%s)", inserted_id)
        return inserted_id
    except Exception as exc:
        logger.error("Failed to log metrics to MongoDB: %s", exc)
        return None


# ═════════════════════════════════════════════════════════════════════════════
# Main entry-point
# ═════════════════════════════════════════════════════════════════════════════

def run_training(
    epochs: int = TRAIN_EPOCHS,
    batch_size: int = BATCH_SIZE,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
    dry_run: bool = False,
) -> Dict:
    """
    End-to-end training with evaluation and model saving.

    Args:
        epochs:            Number of fine-tuning epochs.
        batch_size:        Per-device batch size.
        max_train_samples: Cap training samples (for quick testing).
        max_eval_samples:  Cap eval samples.
        dry_run:           If True, skip model save and MongoDB logging.

    Returns:
        Dictionary with all computed metrics.
    """
    _set_seed()

    # ── Device & GPU configuration ────────────────────────────────────────────
    use_gpu = torch.cuda.is_available()
    device  = torch.device("cuda" if use_gpu else "cpu")

    # Probe GPU and adjust hyperparameters
    use_fp16     = False
    vram_gb      = 0.0
    grad_accum   = GRAD_ACCUM_STEPS

    if use_gpu:
        props    = torch.cuda.get_device_properties(0)
        vram_gb  = props.total_memory / (1024 ** 3)
        use_fp16 = vram_gb >= 3.5          # fp16 needs stable tensor cores

        # Auto-cap physical batch size to avoid OOM on small GPUs:
        #   ≥ 8 GB  → keep requested batch_size
        #   4–8 GB  → cap at 8
        #   3–4 GB  → cap at 4
        #   < 3 GB  → cap at 2 (GPU barely usable; fp32 only)
        if vram_gb < 3.0:
            batch_size = min(batch_size, 2)
            use_fp16   = False
        elif vram_gb < 4.0:
            batch_size = min(batch_size, 4)
        elif vram_gb < 8.0:
            batch_size = min(batch_size, 8)

        # Enable TF32 on Ampere+ GPUs (free speed-up, no accuracy loss)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32       = True

        logger.info("=" * 60)
        logger.info("OTT Review Intelligence — Sentiment Training Pipeline")
        logger.info("=" * 60)
        logger.info("Device       : %s  (GPU %s)", device, props.name)
        logger.info("VRAM         : %.2f GB", vram_gb)
        logger.info("FP16 / AMP   : %s", "Enabled" if use_fp16 else "Disabled")
        logger.info("TF32         : Enabled")
    else:
        logger.info("=" * 60)
        logger.info("OTT Review Intelligence — Sentiment Training Pipeline")
        logger.info("=" * 60)
        logger.info("Device       : CPU  (no CUDA GPU found)")

    logger.info("Base model   : %s", BASE_MODEL)
    logger.info("Epochs       : %d", epochs)
    logger.info("Batch size   : %d  (physical)", batch_size)
    logger.info("Grad accum   : %d  (effective batch = %d)",
                grad_accum, batch_size * grad_accum)
    logger.info("-" * 60)

    # AMP scaler — None on CPU or when fp16 is disabled
    scaler: Optional[GradScaler] = GradScaler() if use_fp16 else None

    # ── Load datasets ─────────────────────────────────────────────────────────
    logger.info("Loading datasets …")
    train_df = load_split("train")
    test_df  = load_split("test")

    if max_train_samples:
        train_df = train_df.head(max_train_samples)
        logger.info("  Capped training to %d samples (--max-train)", max_train_samples)
    if max_eval_samples:
        test_df  = test_df.head(max_eval_samples)
        logger.info("  Capped eval to %d samples (--max-eval)", max_eval_samples)

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    logger.info("Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    train_dataset = ReviewDataset(
        train_df["review"].tolist(), train_df["label"].tolist(),
        tokenizer, MAX_LEN
    )
    test_dataset = ReviewDataset(
        test_df["review"].tolist(), test_df["label"].tolist(),
        tokenizer, MAX_LEN
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader  = DataLoader(test_dataset, batch_size=batch_size * 2, shuffle=False,
                              num_workers=0, pin_memory=(device.type == "cuda"))

    # ── Model ─────────────────────────────────────────────────────────────────
    logger.info("Loading model %s …", BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.to(device)

    # ── Optimizer & scheduler ─────────────────────────────────────────────────
    total_steps   = len(train_loader) * epochs
    warmup_steps  = int(total_steps * WARMUP_RATIO)

    optimizer = AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        eps=1e-8,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── Training ──────────────────────────────────────────────────────────────
    logger.info("Starting training  (%d steps, %d warmup) …",
                total_steps, warmup_steps)
    t_start = time.time()
    training_accs = []

    for epoch in range(1, epochs + 1):
        logger.info("── Epoch %d/%d ──────────────────────────────", epoch, epochs)
        ep_loss, ep_acc = train_epoch(
            model, train_loader, optimizer, scheduler, device,
            scaler=scaler,
            grad_accum_steps=grad_accum,
        )
        training_accs.append(ep_acc)
        logger.info("  loss=%.4f  train_acc=%.4f", ep_loss, ep_acc)

    training_time = time.time() - t_start
    avg_training_acc = float(np.mean(training_accs))
    logger.info("Training complete in %.1fs  avg_train_acc=%.4f",
                training_time, avg_training_acc)

    # ── Evaluation ────────────────────────────────────────────────────────────
    logger.info("-" * 60)
    logger.info("Evaluating on test set …")
    val_acc, y_true, y_pred = evaluate(model, test_loader, device)

    labels_used  = sorted(set(y_true))
    target_names = [ID2LABEL[l] for l in labels_used]

    precision = precision_score(y_true, y_pred, average="weighted",
                                labels=labels_used, zero_division=0)
    recall    = recall_score(y_true, y_pred, average="weighted",
                             labels=labels_used, zero_division=0)
    f1        = f1_score(y_true, y_pred, average="weighted",
                         labels=labels_used, zero_division=0)
    cm        = confusion_matrix(y_true, y_pred, labels=labels_used).tolist()

    logger.info("  Validation Accuracy : %.4f", val_acc)
    logger.info("  Weighted Precision  : %.4f", precision)
    logger.info("  Weighted Recall     : %.4f", recall)
    logger.info("  Weighted F1         : %.4f", f1)
    logger.info("\n%s",
        classification_report(y_true, y_pred,
                              labels=labels_used,
                              target_names=target_names,
                              zero_division=0))
    logger.info("Confusion Matrix:\n%s", np.array(cm))

    # ── Model save ────────────────────────────────────────────────────────────
    model_version = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    save_path     = MODEL_SAVE_DIR / model_version

    if not dry_run:
        save_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_path))
        tokenizer.save_pretrained(str(save_path))
        logger.info("Model saved → %s", save_path)

        # Also write a "latest" symlink / text pointer for easy loading
        pointer_file = MODEL_SAVE_DIR / "latest.txt"
        pointer_file.write_text(model_version)
        logger.info("Latest pointer written → %s", pointer_file)
    else:
        logger.info("[DRY-RUN] Model NOT saved.")

    # ── Log to MongoDB ────────────────────────────────────────────────────────
    mongo_id = None
    if not dry_run:
        mongo_id = log_metrics_to_mongodb(
            model_name          = "xlm-roberta-sentiment-3class",
            training_accuracy   = avg_training_acc,
            validation_accuracy = val_acc,
            f1                  = f1,
            precision           = precision,
            recall              = recall,
            confusion           = cm,
            dataset_version     = "code_mixed_imdb_v1",
            model_version       = model_version,
            training_time_s     = training_time,
        )
    else:
        logger.info("[DRY-RUN] Metrics NOT logged to MongoDB.")

    metrics = {
        "model_version":        model_version,
        "base_model":           BASE_MODEL,
        "training_accuracy":    round(avg_training_acc, 4),
        "validation_accuracy":  round(val_acc, 4),
        "precision":            round(precision, 4),
        "recall":               round(recall, 4),
        "f1_score":             round(f1, 4),
        "confusion_matrix":     cm,
        "training_time_s":      round(training_time, 2),
        "saved_path":           str(save_path) if not dry_run else None,
        "mongo_log_id":         mongo_id,
    }

    logger.info("=" * 60)
    logger.info("Pipeline complete.")
    logger.info("=" * 60)

    return metrics


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune XLM-RoBERTa for code-mixed sentiment classification."
    )
    parser.add_argument("--epochs",      type=int, default=TRAIN_EPOCHS,
                        help=f"Training epochs (default: {TRAIN_EPOCHS})")
    parser.add_argument("--batch",       type=int, default=BATCH_SIZE,
                        help=f"Batch size per device (default: {BATCH_SIZE})")
    parser.add_argument("--max-train",   type=int, default=None,
                        help="Cap training samples (for quick testing)")
    parser.add_argument("--max-eval",    type=int, default=None,
                        help="Cap evaluation samples")
    parser.add_argument("--dry-run",     action="store_true",
                        help="Skip model saving and MongoDB logging")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    results = run_training(
        epochs            = args.epochs,
        batch_size        = args.batch,
        max_train_samples = args.max_train,
        max_eval_samples  = args.max_eval,
        dry_run           = args.dry_run,
    )
    print("\n── Final Metrics ──────────────────────────────────────────")
    for k, v in results.items():
        if k != "confusion_matrix":
            print(f"  {k:<28}: {v}")
    print("  confusion_matrix          :")
    for row in results["confusion_matrix"]:
        print(f"    {row}")
