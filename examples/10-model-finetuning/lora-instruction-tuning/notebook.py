# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Can a tiny open language model learn one exact job?
#
# Small chat models are cheap to run anywhere. But out of the box they answer in their
# own words, which a program cannot rely on.
#
# This notebook tests whether one, `SmolLM2-135M-Instruct`, can learn a single narrow
# task, in an exact format, cheaply. It must read
# a movie review and reply with exactly one line: `sentiment: positive` or
# `sentiment: negative`. A language model like this one writes text one token at a time,
# each time picking a likely next piece.
#
# This task was picked because you can score it exactly. An answer is either in the
# required format or not, and either right or wrong. The model is tested on 200
# held-out reviews, ones it never trains on. Then it is trained with LoRA, a cheap way
# to adjust a model explained below, on 1,000 instruction/response pairs. Then it is
# tested again.
#
# **Data:** IMDb Large Movie Review Dataset, Maas et al. (2011), released for research.
#
# **Base model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (Apache-2.0, free to download
# without sign-up; built like Meta's Llama models). It has 135M parameters, the numbers
# it learned in training. The trained adapter is saved under `data/outputs/`. It is
# never committed and never uploaded.

# %%
# Stop here with the install command if the libraries this notebook needs are missing.
from dskit.extras import require

require("finetune")

# %%
# dskit: network hf-model=HuggingFaceTB/SmolLM2-135M-Instruct
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from dskit import device as hardware
from dskit import settings
from dskit.data import load_dataset
from dskit.finetune import data, device, evaluate, lora

pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 80)

DEVICE = hardware.pick("auto", "torch")  # DSKIT_DEVICE overrides "auto"
device.limit_threads()  # DSKIT_THREADS limits the CPU threads PyTorch uses
print(device.describe_device(DEVICE))

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUTPUT_DIR = "lora-sentiment-adapter"  # inside data/outputs/
LORA_RANK = 8
EPOCHS = settings.pick(1, 2)
BATCH_SIZE = 8
MAX_NEW_TOKENS = 12
# The run size is fixed, so every rerun repeats the same experiment. FAST mode shrinks
# it. An epoch is one pass over the training pairs.
TRAIN_ROWS = settings.pick(64, 1_000)
MAX_LENGTH = settings.pick(64, 256)

# %% [markdown]
# ## Build instruction/response pairs
#
# Each review becomes one pair. The prompt is a fixed instruction followed by the
# review. The response is the single line the model should produce. Training pairs come
# from the official training reviews. The 200 held-out pairs come from the test reviews,
# half positive and half negative.

# %%
reviews = load_dataset("imdb_reviews")
held_out_reviews = data.test_subset(reviews, n=settings.pick(32, 200))
pool = data.training_pool(reviews, held_out_reviews)

held_out = data.make_sentiment_pairs(held_out_reviews)
print(f"training pool {len(pool):,} reviews; held-out pairs {len(held_out)}")
print(held_out["prompt"].iloc[0][:400], "...")
print("->", held_out["response"].iloc[0])

# %% [markdown]
# ## The model's own chat template
#
# Chat models learn from text wrapped in special markers that say who is speaking. Wrap
# the training pairs with the model's own template (`tokenizer.apply_chat_template`).
# Then the model trains on exactly the layout it will see when you use it.
#
# A token is a word or piece of a word. The loss is the error the model learns to
# shrink. Here it counts the answer tokens only. The prompt tokens are hidden from it,
# because the model only needs to learn to write the answer.

# %%
model, tokenizer = lora.load_causal_lm(BASE_MODEL)
model.to(DEVICE)
example = data.chat_prompt("<prompt goes here>", tokenizer)
print(example + "sentiment: positive<|im_end|>")

# %%
prompt_ids = tokenizer(held_out["prompt"].tolist())["input_ids"]
prompt_tokens = pd.Series([len(ids) for ids in prompt_ids])
print(f"median prompt length: {prompt_tokens.median():.0f} tokens")
pd.DataFrame(
    {
        "share of prompts that fit": [
            (prompt_tokens <= max_tokens).mean() for max_tokens in (128, 256, 512)
        ]
    },
    index=pd.Index([128, 256, 512], name="max tokens"),
)

# %% [markdown]
# ## The run size, and how long it should take
#
# The run uses a fixed size: 1,000 training pairs of at most 256 tokens, 2 epochs.
#
# Before training, time one real training step and one batch of answers. A step is one
# small batch of pairs followed by one update of the weights. Scale that up to the whole
# run: training, plus answering the held-out set twice. That tells you how long to wait.
# FAST mode skips the timing and uses 64 pairs of 64 tokens.

# %%
if settings.FAST:
    print(f"FAST mode: {TRAIN_ROWS} training pairs, max length {MAX_LENGTH}")
else:
    timing_model = lora.attach_lora(model, LORA_RANK)  # adapters only for timing; removed below
    step_seconds = device.time_train_step(timing_model, BATCH_SIZE, MAX_LENGTH, task="causal_lm")

    # Time 16 answers, then scale to the held-out set answered twice (before and after)
    start_time = time.perf_counter()
    lora.generate(timing_model, tokenizer, held_out["prompt"].iloc[:16], max_length=MAX_LENGTH,
                  max_new_tokens=MAX_NEW_TOKENS)  # fmt: skip
    answer_seconds = (time.perf_counter() - start_time) * 2 * len(held_out) / 16
    model = timing_model.unload()  # back to the plain base model

    estimated_seconds = answer_seconds + device.estimate_run_seconds(
        step_seconds, TRAIN_ROWS, BATCH_SIZE, EPOCHS
    )
    print(f"estimated run: about {max(10, round(estimated_seconds / 600) * 10)} min")

# training_split keeps the pool's label mix. Its 16 validation rows are not used here.
train_reviews, _ = data.training_split(pool, TRAIN_ROWS, 16)
train_pairs = data.make_sentiment_pairs(train_reviews)
print(f"training pairs: {len(train_pairs):,}  held-out pairs: {len(held_out)}  "
      f"max length: {MAX_LENGTH} tokens  epochs: {EPOCHS}")  # fmt: skip

# %% [markdown]
# ## Before: the base model as published
#
# The model always picks its single most likely next token, with no randomness. This is
# called greedy generation. Answers stop after a few new tokens. That is more than the
# five or so tokens a valid answer needs. Two levels of format are scored:
#
# * **valid format**: exactly the line `sentiment: positive` or `sentiment: negative`.
#   Only spaces around it are ignored. A program reading the answers would need this.
# * **readable**: the same answer with any letter case or spacing. A forgiving program
#   could still read it.
#
# **Accuracy** is the share of answers that are readable and have the right label. An
# unreadable answer counts as wrong.

# %%
before = lora.generate(model, tokenizer, held_out["prompt"], max_length=MAX_LENGTH,
                       max_new_tokens=MAX_NEW_TOKENS)  # fmt: skip
before_scores = evaluate.score_generations(before, held_out["response"])
print(f"generated {len(before)} answers")
pd.Series(before).value_counts().head(8).rename("count of the most common raw answers")

# %% [markdown]
# ## Attach LoRA adapters and train
#
# **Full fine-tuning vs LoRA.** Fine-tuning means training an already-trained model a
# little more on your own task. Full fine-tuning changes every weight of the model,
# every number it learned. You must then store a complete new copy of it.
#
# LoRA (low-rank adaptation) freezes all the original weights, so they no longer change.
# It adds pairs of small extra weight tables next to the attention layers. Attention
# layers are the parts that decide which earlier words matter for the next one. The
# rank, 8 here, sets the size of the extra tables. In this model those layers are
# `q_proj`, `k_proj`, `v_proj`, and `o_proj`.
#
# Only the small tables are trained. That needs far less memory. Together they form an
# adapter: a small add-on file, not a second copy of the model.

# %%
model = lora.attach_lora(model, LORA_RANK)
summary = lora.trainable_summary(model)
print(f"trainable parameters: {summary['trainable']:,} of {summary['total']:,} "
      f"({summary['trainable_share']:.2%})")  # fmt: skip

config = {
    "BASE_MODEL": BASE_MODEL,
    "PROMPT_COLUMN": "prompt",
    "RESPONSE_COLUMN": "response",
    "LORA_RANK": LORA_RANK,
    "MAX_LENGTH": MAX_LENGTH,
    "EPOCHS": EPOCHS,
    "BATCH_SIZE": BATCH_SIZE,
    "MAX_STEPS": settings.pick(20, None),
    "OUTPUT_DIR": OUTPUT_DIR,
}
run = lora.train_lora(config, train_pairs, model=model, tokenizer=tokenizer)
print(f"trained; adapter saved to {run.output_dir}/")

# %%
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(run.history["step"], run.history["train_loss"], marker="o", color="#4C72B0")
ax.set_xlabel("optimizer step")
ax.set_ylabel("training loss (answer tokens)")
ax.set_title("LoRA training loss")
plt.show()

# %% [markdown]
# ## After: base model plus adapter

# %%
after = lora.generate(run.model, tokenizer, held_out["prompt"], max_length=MAX_LENGTH,
                      max_new_tokens=MAX_NEW_TOKENS)  # fmt: skip
after_scores = evaluate.score_generations(after, held_out["response"])

comparison = pd.DataFrame(
    {"before (base model)": before_scores, "after (base + LoRA)": after_scores}
).T
comparison[["valid_format", "readable", "accuracy", "accuracy_if_readable"]]

# %% [markdown]
# 200 held-out reviews leave room for chance. Below, each accuracy gets a 95% interval.
# Ranges built this way cover the true accuracy 95 times in 100. It is a Wilson
# interval, a version that stays sensible near 0% or 100%.
#
# Then the gain from training is measured on the same 200 reviews. Only reviews where
# exactly one of the two answers is right count. An unreadable answer counts as wrong.
#
# The p-value is from McNemar's test, a test for two sets of answers on the same items.
# A p-value is how often chance alone would give a gain this big if training changed
# nothing. A small one means the gain is unlikely to be luck.

# %%
truth_names = held_out["response"].map(evaluate.parse_sentiment).to_numpy()
parsed_before = [evaluate.parse_sentiment(answer) for answer in before]
parsed_after = [evaluate.parse_sentiment(answer) for answer in after]
intervals = pd.DataFrame(
    {
        "before (base model)": evaluate.accuracy_interval(parsed_before == truth_names),
        "after (base + LoRA)": evaluate.accuracy_interval(parsed_after == truth_names),
    }
).T[["accuracy", "low", "high"]]
gain = evaluate.paired_difference(truth_names, parsed_after, parsed_before)
print(f"gain from training: {gain['difference']:+.3f} "
      f"(95% interval {gain['low']:+.3f} to {gain['high']:+.3f}); "
      f"only after right {gain['a_only']}, only before right {gain['b_only']}, "
      f"p = {gain['p_value']:.2g}")  # fmt: skip
intervals

# %% [markdown]
# ## A plain baseline on the same reviews
#
# A baseline, a simple model to beat, checks whether a 135M chat model is needed at all.
# Here it is a bag of words: a model that sees only which words appear, not their
# order. TF-IDF turns each review into word counts that favor rare, telling words.
# Logistic regression then weighs those words into a yes/no answer.
#
# It uses the settings of the companion notebook and learns from the same 1,000 training
# reviews. It is scored on the same 200 held-out reviews. The gain is paired, as above:
# adapter minus baseline.

# %%
bag_of_words = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    LogisticRegression(max_iter=2_000, C=4.0),
)
bag_of_words.fit(train_reviews["text"].map(data.clean_review), train_reviews["label"])
tfidf_pred = bag_of_words.predict(held_out_reviews["text"].map(data.clean_review))
tfidf_names = np.where(tfidf_pred == 1, "positive", "negative")
tfidf_interval = evaluate.accuracy_interval(tfidf_names == truth_names)
adapter_vs_tfidf = evaluate.paired_difference(truth_names, parsed_after, tfidf_names)
print(f"adapter minus TF-IDF: {adapter_vs_tfidf['difference']:+.3f} "
      f"(95% interval {adapter_vs_tfidf['low']:+.3f} to {adapter_vs_tfidf['high']:+.3f}); "
      f"only adapter right {adapter_vs_tfidf['a_only']}, "
      f"only TF-IDF right {adapter_vs_tfidf['b_only']}, "
      f"p = {adapter_vs_tfidf['p_value']:.2g}")  # fmt: skip

companion_path = settings.ROOT / "examples/10-model-finetuning/sentiment-finetune/metrics.json"
companion_metrics = json.loads(companion_path.read_text())["test_metrics"]
companion_accuracy = companion_metrics["Fine-tuned DistilBERT (ours)"]["accuracy"]
print(f"companion notebook, fine-tuned DistilBERT on its 1,000 test reviews: "
      f"{companion_accuracy:.1%}")  # fmt: skip
pd.DataFrame(
    {
        "TF-IDF + logistic regression (same 1,000 reviews)": tfidf_interval,
        "after (base + LoRA)": intervals.loc["after (base + LoRA)"],
    }
).T[["accuracy", "low", "high"]]

# %% [markdown]
# Here are five held-out reviews side by side, showing the first 150 characters of each.

# %%
side_by_side = pd.DataFrame(
    {
        "review": [prompt.split("Review: ", 1)[1][:150] + "..." for prompt in held_out["prompt"]],
        "expected": held_out["response"].to_numpy(),
        "before": before,
        "after": after,
    }
)
side_by_side.sample(n=5, random_state=settings.SEED)

# %%
# A confusion matrix counts, for each true label, how many answers gave each label.
print("After training, confusion matrix over the readable answers")
after_labels = pd.Series(parsed_after)
valid_rows = after_labels.notna().to_numpy()
true_labels = held_out["label"].to_numpy()[valid_rows]
predicted_positive = (after_labels[valid_rows] == "positive").astype(int).to_numpy()
evaluate.confusion_table(true_labels, predicted_positive)

# %% [markdown]
# ## Only the adapter is saved
#
# `save_pretrained` on a LoRA model writes only the adapter tables and their settings.
# It skips the frozen base weights, because anyone can download those again from the
# model id.
#
# To use it later, load the base model and attach the adapter with
# `lora.load_adapter(BASE_MODEL, OUTPUT_DIR)`. That calls
# `PeftModel.from_pretrained(base_model, adapter_dir)`. The cell below does exactly that
# and checks the reloaded model gives the same answers.

# %%
adapter_dir = device.resolve_output_dir(OUTPUT_DIR)
adapter_mb = sum(path.stat().st_size for path in adapter_dir.glob("adapter_model*")) / 1e6
base_mb = summary["total"] * 4 / 1e6
print(f"adapter on disk: {adapter_mb:.1f} MB; base model in float32: about {base_mb:.0f} MB")

reloaded, reloaded_tokenizer = lora.load_adapter(BASE_MODEL, OUTPUT_DIR)
reloaded_answers = lora.generate(reloaded, reloaded_tokenizer, held_out["prompt"].iloc[:4],
                                 max_length=MAX_LENGTH, max_new_tokens=MAX_NEW_TOKENS)  # fmt: skip
print("reloaded answers match:", reloaded_answers == after[:4])

# %% [markdown]
# ## Save the metrics

# %%
metrics = {
    "base_model": BASE_MODEL,
    "device": DEVICE,
    "train_pairs": len(train_pairs),
    "held_out_pairs": len(held_out),
    "max_length": MAX_LENGTH,
    "epochs": EPOCHS,
    "lora_rank": LORA_RANK,
    "trainable_parameters": summary["trainable"],
    "total_parameters": summary["total"],
    "before": {metric: round(value, 4) for metric, value in before_scores.items()},
    "after": {metric: round(value, 4) for metric, value in after_scores.items()},
    "accuracy_interval_95": {
        "before": [
            round(intervals.loc["before (base model)", bound], 4) for bound in ("low", "high")
        ],
        "after": [
            round(intervals.loc["after (base + LoRA)", bound], 4) for bound in ("low", "high")
        ],
        "tfidf_same_reviews": [round(tfidf_interval[bound], 4) for bound in ("low", "high")],
    },
    "tfidf_same_reviews_accuracy": round(tfidf_interval["accuracy"], 4),
}
print("metrics.json written:", evaluate.save_metrics(metrics))
print(json.dumps({"before": metrics["before"], "after": metrics["after"]}, indent=2))

# %% [markdown]
# ## Findings
#
# The numbers below come from the full-data run (the executed notebook in this folder).
# It trains on 1,000 pairs of at most 256 tokens for 2 epochs (passes over the data).
# The adapter is trained once, with one seed. The intervals cover the chance in the
# held-out reviews, not the spread between training runs.
#
# * **After training, every answer is in the required format.** Before training, 0 of
#   the 200 held-out answers were in it, and after training **100%** are. The base model
#   writes `Sentiment: positive` with a capital S, and sometimes adds formatting or a
#   whole sentence, so a strict program could read none of its answers.
# * **Training also made the answers more accurate, by more than chance would explain.**
#   Reading answers forgivingly, accuracy rises from **70.5%** (95% interval 63.8% to
#   76.4%) to **82.5%** (76.6% to 87.1%), against 50% for always guessing one label. On
#   the same 200 reviews that is a gain of 12.0 percentage points (interval 5.4 to 18.6,
#   McNemar p < 0.001), so it is very unlikely to be luck.
# * **The base model leans positive.** Of its 200 answers, 128 are a readable
#   "positive", and a few of the unreadable ones say positive too, while only half the
#   reviews are positive.
# * **The adapter is balanced.** It gets 82 of 100 negative reviews and 83 of 100
#   positive ones right. So training also removed the lean toward positive.
# * **A bag of words trained on the same reviews ties with the adapter.** TF-IDF plus
#   logistic regression, trained on the same 1,000 reviews, scores **81.0%** on the same
#   200 (75.0% to 85.8%), against the adapter's 82.5%. The adapter is 1.5 points ahead,
#   a gap of 3 reviews (interval -4.9 to +7.9 points, p = 0.76). The interval spans
#   zero, so the trained chat model is no better than a bag of words here.
# * **A plain classifier from the companion notebook scores higher.** The fine-tuned
#   DistilBERT classifier scores 91.2% on 1,000 test reviews that include these 200. If
#   a plain classifier can do the job, use one, not a chat model. It differs in model,
#   training rows (it uses more), reading length (512 tokens), and test set, so this is
#   not a like-for-like comparison.
# * **Fewer than half the reviews fit in this model's reading length.** At most 256
#   tokens fit, and only 45.5% of prompts are that short (83.5% fit in 512). Longer
#   reviews are cut to fit, so this model sees less of each review than the companion
#   classifier does.
# * **LoRA trains a small share of the model.** Only 921,600 of 135,436,608 parameters
#   (0.68%) are trained. That is why it needs far less memory than full fine-tuning.
# * **The adapter is small to store.** The saved adapter is 3.7 MB, against about 542
#   MB for the base model in float32 (4 bytes per number). So you can keep many adapters
#   for one base model. Reloading base plus adapter gives the same answers, checked on
#   the first 4 held-out reviews only.
#
# This example shows the workflow. It does not give a strong sentiment model.
#
# ## Reuse
#
# * Template: `templates/10-model-finetuning/lora_finetune.py`. Edit `CONFIG` to point
#   it at your own prompt/response pairs.
# * Functions: `dskit.finetune.lora.train_lora`, `attach_lora`, `generate`,
#   `load_adapter`, `trainable_summary`; `dskit.finetune.data.make_sentiment_pairs`,
#   `chat_prompt`, `chat_dataset`; `dskit.finetune.evaluate.score_generations`,
#   `parse_sentiment`, `accuracy_interval`, `paired_difference`, `save_metrics`;
#   `dskit.finetune.device.time_train_step`, `estimate_run_seconds`.
