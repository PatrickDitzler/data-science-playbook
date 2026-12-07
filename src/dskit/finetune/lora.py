"""Teach a small text-generating model to follow an instruction, using LoRA (``peft``).

LoRA leaves the original model's weights untouched. It adds small extra tables of
weights (adapters) next to some layers and trains only those. Here they sit on the
attention layers, the parts that decide which earlier words matter for the next one.
The saved result is a few megabytes that sit on top of the original model.
``train_lora(config, train_df)`` trains and saves the adapter. :func:`load_adapter`
puts the original model and the adapter back together for use.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from math import ceil

import pandas as pd

from dskit import settings
from dskit.finetune.data import chat_dataset, chat_prompt, clip_prompt, prompt_token_budget
from dskit.finetune.device import resolve_output_dir, show_path

#: Attention layer names in Llama-style models (SmolLM2, Llama, Mistral, Qwen)
LLAMA_ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]

DEFAULTS = {
    "PROMPT_COLUMN": "prompt",
    "RESPONSE_COLUMN": "response",
    "LORA_RANK": 8,
    "LORA_ALPHA": 16,
    "LORA_DROPOUT": 0.05,
    "TARGET_MODULES": LLAMA_ATTENTION,
    "MAX_LENGTH": 256,
    "EPOCHS": 1,
    "BATCH_SIZE": 8,
    "LEARNING_RATE": 2e-4,
    "MAX_STEPS": None,
    "OUTPUT_DIR": "lora-adapter",
    "SAVE": True,
}


@dataclass
class LoraRun:
    """The model with its adapter, the tokenizer, the trainer, the loss log, and the run time."""

    model: object
    tokenizer: object
    trainer: object
    history: pd.DataFrame
    train_seconds: float
    output_dir: str


def _config(config: dict) -> dict:
    return {**DEFAULTS, **{k: v for k, v in config.items() if v is not None}}


def _prepare_tokenizer(tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(base_model: str, *, seed: int = settings.SEED):
    """Load and return a ready-made text-generating model (float32) and its tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(seed)
    tokenizer = _prepare_tokenizer(AutoTokenizer.from_pretrained(base_model))
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float32)
    return model, tokenizer


def attach_lora(
    model,
    rank: int = DEFAULTS["LORA_RANK"],
    *,
    alpha: int | None = None,
    dropout: float = DEFAULTS["LORA_DROPOUT"],
    target_modules=None,
):
    """Return ``model`` with LoRA adapters added. The original weights stay fixed."""
    from peft import LoraConfig, TaskType, get_peft_model

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=alpha or 2 * rank,
        lora_dropout=dropout,
        target_modules=list(target_modules or LLAMA_ATTENTION),
        bias="none",
    )
    return get_peft_model(model, lora_config)


def trainable_summary(model) -> dict:
    """Return the trainable and total parameter counts, and the share that is trainable."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"trainable": trainable, "total": total, "trainable_share": trainable / total}


def _history(log_history: list[dict]) -> pd.DataFrame:
    rows = [
        {"step": e["step"], "epoch": round(e["epoch"], 2), "train_loss": e["loss"]}
        for e in log_history
        if "loss" in e
    ]
    return pd.DataFrame(rows, columns=["step", "epoch", "train_loss"])


def train_lora(config: dict, train_df: pd.DataFrame, *, model=None, tokenizer=None) -> LoraRun:
    """Train LoRA adapters on prompt and response pairs, save only the adapter, return the run.

    Config keys (defaults in :data:`DEFAULTS`): ``BASE_MODEL``, ``PROMPT_COLUMN``,
    ``RESPONSE_COLUMN``, ``LORA_RANK``, ``LORA_ALPHA``, ``LORA_DROPOUT``,
    ``TARGET_MODULES``, ``MAX_LENGTH``, ``EPOCHS``, ``BATCH_SIZE``, ``LEARNING_RATE``,
    ``MAX_STEPS``, ``OUTPUT_DIR``, and ``SAVE``. Pass ``model`` and ``tokenizer`` to skip
    loading ``BASE_MODEL``. A model that already has adapters is used as is.
    """
    from transformers import (
        DataCollatorForSeq2Seq,
        PrinterCallback,
        Trainer,
        TrainingArguments,
    )

    cfg = _config(config)
    if model is None or tokenizer is None:
        model, tokenizer = load_causal_lm(cfg["BASE_MODEL"])
    tokenizer = _prepare_tokenizer(tokenizer)
    if not hasattr(model, "peft_config"):
        model = attach_lora(
            model,
            cfg["LORA_RANK"],
            alpha=cfg["LORA_ALPHA"],
            dropout=cfg["LORA_DROPOUT"],
            target_modules=cfg["TARGET_MODULES"],
        )
    model.config.use_cache = False
    tokenizer.padding_side = "right"
    train_ds = chat_dataset(
        train_df, tokenizer, cfg["PROMPT_COLUMN"], cfg["RESPONSE_COLUMN"],
        max_length=cfg["MAX_LENGTH"],
    )  # fmt: skip

    out = resolve_output_dir(cfg["OUTPUT_DIR"])
    steps = ceil(len(train_df) / cfg["BATCH_SIZE"]) * cfg["EPOCHS"]
    max_steps = cfg["MAX_STEPS"] if cfg["MAX_STEPS"] and cfg["MAX_STEPS"] < steps else -1
    on_cpu = next(model.parameters()).device.type == "cpu"
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=cfg["EPOCHS"],
        max_steps=max_steps,
        per_device_train_batch_size=cfg["BATCH_SIZE"],
        learning_rate=cfg["LEARNING_RATE"],
        warmup_steps=steps // 20,
        lr_scheduler_type="linear",
        logging_strategy="steps",
        logging_steps=max(1, steps // 10),
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        label_names=["labels"],
        dataloader_pin_memory=not on_cpu,
        seed=settings.SEED,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.remove_callback(PrinterCallback)
    start = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - start
    model.config.use_cache = True
    if cfg["SAVE"]:
        # Save the adapter only.
        # Skipping embedding layers avoids a Hugging Face Hub lookup.
        model.save_pretrained(str(out), save_embedding_layers=False)
        tokenizer.save_pretrained(str(out))
    return LoraRun(model, tokenizer, trainer, _history(trainer.state.log_history), seconds,
                   show_path(out))  # fmt: skip


def generate(
    model,
    tokenizer,
    prompts,
    *,
    max_length: int = 256,
    max_new_tokens: int = 12,
    batch_size: int = 16,
) -> list[str]:
    """Return answers to ``prompts``, always picking the most likely next token.

    Each prompt is wrapped in the chat format and cut so prompt plus answer fit in
    ``max_length`` tokens, as in training. Returns only the new text.
    """
    import torch
    from transformers import GenerationConfig

    tokenizer = _prepare_tokenizer(tokenizer)
    device = next(model.parameters()).device
    budget = prompt_token_budget(tokenizer, max_length - max_new_tokens, "")
    texts = [chat_prompt(clip_prompt(str(p), tokenizer, budget), tokenizer) for p in prompts]
    gen_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    previous_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()
    answers = []
    try:
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                enc = tokenizer(
                    texts[i : i + batch_size],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(device)
                out = model.generate(**enc, generation_config=gen_config)
                new = out[:, enc["input_ids"].shape[1] :]
                answers.extend(tokenizer.batch_decode(new, skip_special_tokens=True))
    finally:
        tokenizer.padding_side = previous_side
    return [a.strip() for a in answers]


def load_adapter(base_model: str, adapter_dir: str):
    """Load and return the original model plus a saved LoRA adapter, ready to generate."""
    from peft import PeftModel

    model, tokenizer = load_causal_lm(base_model)
    return PeftModel.from_pretrained(model, str(resolve_output_dir(adapter_dir))), tokenizer
