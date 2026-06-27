"""Fine-tune the FinBERT-family sentiment classifier (the trainable core) - Colab/GPU.

Fine-tunes ``ProsusAI/finbert`` (or a fallback backbone) on the labelled financial-sentiment corpus
(Financial PhraseBank on Colab; the synthetic generator offline) with a FIXED head
``{0:negative, 1:neutral, 2:positive}`` (so the deployed id2label is canonical, regardless of the
base model's own order) + optional class weighting for the neutral-heavy imbalance. bf16/tf32 on
Ampere+/H100. Skipped offline (no torch); the TF-IDF / lexicon classifiers stand in.
"""

from __future__ import annotations

from typing import Dict, Optional

from ..config import AppConfig, ID2LABEL, LABEL2ID, LABELS
from ..data.dataset import load_sentiment_data
from ..logging_utils import get_logger
from ..models import model_registry as reg

logger = get_logger(__name__)


def train_classifier(cfg: AppConfig, limit: Optional[int] = None) -> Dict:
    import numpy as np
    import torch
    from datasets import Dataset as HFDataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)
    from transformers.trainer_utils import get_last_checkpoint  # not exported at top level

    mc = cfg.model
    torch.backends.cuda.matmul.allow_tf32 = bool(mc.tf32)
    data = load_sentiment_data(cfg, limit=limit)

    tok = AutoTokenizer.from_pretrained(mc.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        mc.base_model, num_labels=mc.num_labels, id2label=ID2LABEL, label2id=LABEL2ID,
        ignore_mismatched_sizes=True)

    def to_ds(split):
        texts, labels = split
        return HFDataset.from_dict({"text": texts, "label": [LABEL2ID[l] for l in labels]})

    def prep(batch):
        return tok(batch["text"], truncation=True, max_length=mc.max_length)

    train_ds = to_ds(data.train).map(prep, batched=True)
    val_ds = to_ds(data.val).map(prep, batched=True)

    class_weights = None
    if mc.class_weighted:
        counts = np.bincount([LABEL2ID[l] for l in data.train[1]], minlength=mc.num_labels)
        w = counts.sum() / (mc.num_labels * np.maximum(counts, 1))
        class_weights = torch.tensor(w, dtype=torch.float32)

    class WTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop("labels")
            out = model(**inputs)
            cw = class_weights.to(out.logits.device) if class_weights is not None else None
            loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=cw,
                                                     label_smoothing=mc.label_smoothing)
            return (loss, out) if return_outputs else loss

    out_root = mc.output_dir / "_hf"
    args = TrainingArguments(
        output_dir=str(out_root), num_train_epochs=mc.num_train_epochs,
        per_device_train_batch_size=mc.per_device_train_batch_size,
        per_device_eval_batch_size=mc.per_device_eval_batch_size, learning_rate=mc.learning_rate,
        warmup_ratio=mc.warmup_ratio, weight_decay=mc.weight_decay, logging_steps=20,
        save_strategy="no", report_to=[], bf16=bool(mc.bf16 and torch.cuda.is_available()),
        fp16=bool(mc.fp16 and torch.cuda.is_available()))
    trainer = WTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                       data_collator=DataCollatorWithPadding(tok))
    trainer.train()

    version = reg.make_version(mc.base_model)
    final_dir = mc.output_dir / version
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))
    reg.write_metadata(final_dir, version=version, base_model=mc.base_model,
                       dataset_signature={"source": data.source, "n_train": len(data.train[0])},
                       metrics={}, extra={"type": "finbert-sentiment", "labels": LABELS})
    reg.update_latest_pointer(mc.output_dir, final_dir)
    logger.info("classifier fine-tune done -> %s", final_dir)
    return {"version": version, "model_dir": str(final_dir), "base_model": mc.base_model,
            "source": data.source, "n_train": len(data.train[0])}


__all__ = ["train_classifier"]
