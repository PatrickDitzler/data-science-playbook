"""Fine-tune a ready-made text model, such as DistilBERT, to sort texts into labels.

``train_classifier(config, train_df, eval_df)`` turns both tables into tokens and trains
with the ``transformers`` ``Trainer``. It scores the model after every epoch and keeps
the version with the best F1. It saves that model and its tokenizer to ``OUTPUT_DIR``
and returns a :class:`ClassifierRun`. The model never leaves your machine.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd

from dskit import settings
from dskit.finetune.data import tokenize_frame
from dskit.finetune.device import detect_device, resolve_output_dir, show_path
from dskit.finetune.evaluate import classification_metrics

#: Settings used when the config leaves them out
DEFAULTS = {
    "TEXT_COLUMN": "text",
    "LABEL_COLUMN": "label",
    "LABEL_NAMES": ("negative", "positive"),
    "MAX_LENGTH": 256,
    "EPOCHS": 2,
    "BATCH_SIZE": 16,
    "LEARNING_RATE": 5e-5,
    "WEIGHT_DECAY": 0.01,
    "MAX_STEPS": None,
    "DEVICE": "auto",
    "OUTPUT_DIR": "text-classifier",
    "SAVE": True,
}


@dataclass
class ClassifierRun:
    """The trained model and tokenizer, the trainer, the scores per epoch, and the run time."""

    model: object
    tokenizer: object
    trainer: object
    history: pd.DataFrame
    train_seconds: float
    output_dir: str


def _config(config: dict) -> dict:
    return {**DEFAULTS, **{key: value for key, value in config.items() if value is not None}}


def load_classifier(base_model: str, label_names=DEFAULTS["LABEL_NAMES"], *, seed=settings.SEED):
    """Load a ready-made model with a new, untrained label layer, and its tokenizer."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=len(label_names),
        id2label=dict(enumerate(label_names)),
        label2id={name: i for i, name in enumerate(label_names)},
        dtype=torch.float32,
    )
    return model, tokenizer


def _compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    return classification_metrics(labels, np.argmax(logits, axis=-1), n_labels=logits.shape[-1])


def history_frame(log_history: list[dict]) -> pd.DataFrame:
    """Return training loss and validation scores per epoch, from the trainer's log history."""
    rows: dict[float, dict] = {}
    for entry in log_history:
        epoch = round(float(entry.get("epoch", 0)), 2)
        row = rows.setdefault(epoch, {"epoch": epoch})
        if "loss" in entry:
            row["train_loss"] = entry["loss"]
        for key in ("eval_loss", "eval_accuracy", "eval_f1"):
            if key in entry:
                row[key.replace("eval_", "val_")] = entry[key]
    frame = pd.DataFrame(list(rows.values()))
    keep = [column for column in frame.columns if column != "epoch"]
    return frame.dropna(how="all", subset=keep).set_index("epoch") if keep else frame


def train_classifier(
    config: dict, train_df: pd.DataFrame, eval_df: pd.DataFrame, *, model=None, tokenizer=None
) -> ClassifierRun:
    """Fine-tune ``config["BASE_MODEL"]``, or the ``model`` you pass, and return the run.

    Config keys (defaults in :data:`DEFAULTS`): ``BASE_MODEL``, ``TEXT_COLUMN``,
    ``LABEL_COLUMN``, ``LABEL_NAMES``, ``MAX_LENGTH``, ``EPOCHS``, ``BATCH_SIZE``,
    ``LEARNING_RATE``, ``WEIGHT_DECAY``, ``MAX_STEPS`` (most training steps to run),
    ``DEVICE`` (auto, cpu, or gpu; ``DSKIT_DEVICE`` overrides it), ``OUTPUT_DIR`` (relative
    paths go under the output folder, ``DSKIT_OUTPUT_DIR``), and ``SAVE``.
    """
    from transformers import (
        DataCollatorWithPadding,
        PrinterCallback,
        Trainer,
        TrainingArguments,
    )

    config = _config(config)
    if model is None or tokenizer is None:
        model, tokenizer = load_classifier(config["BASE_MODEL"], config["LABEL_NAMES"])
    text, label, max_length = config["TEXT_COLUMN"], config["LABEL_COLUMN"], config["MAX_LENGTH"]
    train_data = tokenize_frame(train_df, tokenizer, text, label, max_length=max_length)
    eval_data = tokenize_frame(eval_df, tokenizer, text, label, max_length=max_length)

    output_dir = resolve_output_dir(config["OUTPUT_DIR"])
    checkpoints = output_dir / "checkpoints"
    steps = ceil(len(train_df) / config["BATCH_SIZE"]) * config["EPOCHS"]
    max_steps = config["MAX_STEPS"] if config["MAX_STEPS"] and config["MAX_STEPS"] < steps else -1
    # The trainer moves the model to a GPU when it finds one, unless it is told not to.
    use_cpu = detect_device(config["DEVICE"]) == "cpu"
    args = TrainingArguments(
        output_dir=str(checkpoints),
        num_train_epochs=config["EPOCHS"],
        max_steps=max_steps,
        per_device_train_batch_size=config["BATCH_SIZE"],
        per_device_eval_batch_size=config["BATCH_SIZE"] * 2,
        learning_rate=config["LEARNING_RATE"],
        weight_decay=config["WEIGHT_DECAY"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=2,
        save_only_model=True,
        report_to="none",
        disable_tqdm=True,
        use_cpu=use_cpu,
        dataloader_pin_memory=not use_cpu,
        seed=settings.SEED,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=_compute_metrics,
    )
    trainer.remove_callback(PrinterCallback)
    start = time.perf_counter()
    try:
        trainer.train()
        seconds = time.perf_counter() - start
        if config["SAVE"]:
            trainer.save_model(str(output_dir))
    finally:
        # A run that stops early must not leave its checkpoints on disk.
        shutil.rmtree(checkpoints, ignore_errors=True)
    return ClassifierRun(
        trainer.model, tokenizer, trainer, history_frame(trainer.state.log_history), seconds,
        show_path(output_dir),
    )  # fmt: skip


def predict_classifier(
    model, tokenizer, texts, *, max_length: int = 256, batch_size: int = 32
) -> dict:
    """Return predicted labels, P(label 1), and the seconds it took, for ``texts``."""
    import torch

    device = next(model.parameters()).device
    model.eval()
    texts = [str(text) for text in texts]
    labels, probs = [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            encoded = tokenizer(
                texts[i : i + batch_size],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(device)
            batch_probs = torch.softmax(model(**encoded).logits.float(), dim=-1).cpu().numpy()
            labels.append(batch_probs.argmax(axis=1))
            probs.append(batch_probs[:, 1] if batch_probs.shape[1] > 1 else batch_probs[:, 0])
    seconds = time.perf_counter() - start
    return {
        "label": np.concatenate(labels) if labels else np.array([], dtype=int),
        "score": np.concatenate(probs) if probs else np.array([]),
        "seconds": seconds,
    }


def load_trained_classifier(output_dir: str):
    """Load and return a model and tokenizer saved by :func:`train_classifier`.

    ``output_dir`` is a folder; relative paths go under the output folder. If the folder
    does not exist, it is read as the Hugging Face name of an already fine-tuned model.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = resolve_output_dir(output_dir)
    source = str(path) if path.is_dir() else str(output_dir)
    return (
        AutoModelForSequenceClassification.from_pretrained(source),
        AutoTokenizer.from_pretrained(source),
    )
