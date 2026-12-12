# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Does training an open model on your own labels beat using one off the shelf?
#
# You can train a language model on your own labeled examples, or use one someone else
# already trained. Training takes from minutes on a GPU to half an hour or more on a
# CPU, so it pays to know when it helps. This notebook tests that for movie-review
# sentiment, against a cheap classic model too.
#
# Fine-tuning means taking a model that is already trained and training it a little more
# on your own task. The movie-review sentiment project used a ready-made sentiment model
# as published. It is a DistilBERT, a small transformer language model, that someone
# else fine-tuned on short movie-review sentences (the SST-2 dataset). A transformer is
# the model design behind most modern language models.
#
# This notebook takes the next step. It starts from the plain, openly published
# `distilbert-base-uncased`. That model knows English but has never seen a sentiment
# label. You train it on a few thousand of your own labeled reviews. Then you score it
# on the same 1,000 test reviews as the classic models and the ready-made one.
#
# The baseline is the simple model to beat. Here it is TF-IDF plus logistic regression,
# trained on the same reviews. TF-IDF turns each review into word counts that favor
# rare, telling words. Logistic regression then weighs those words into a yes/no answer.
# The baseline shows what the extra computing buys, and where the two models disagree.
#
# **Data:** IMDb Large Movie Review Dataset, Maas et al. (2011), released for research.
# 50,000 reviews, half positive and half negative, split 25,000 / 25,000 into train and
# test.
#
# **Base model:** `distilbert/distilbert-base-uncased` (Apache-2.0, free to download
# without sign-up). It has 67M parameters, the numbers it learns during training. The
# weights download once into the local Hugging Face cache. The fine-tuned model is saved
# under `data/outputs/`. It is never committed and never uploaded.

# %%
# Stop here with the install command if the libraries this notebook needs are missing.
from dskit.extras import require

require("finetune")

# %%
# dskit: network hf-model=distilbert/distilbert-base-uncased
# dskit: network hf-model=distilbert/distilbert-base-uncased-finetuned-sst-2-english
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from dskit import device as hardware
from dskit import settings
from dskit.data import load_dataset
from dskit.finetune import classifier, data, device, evaluate

pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 120)

DEVICE = hardware.pick("auto", "torch")  # DSKIT_DEVICE overrides "auto"
device.limit_threads()  # DSKIT_THREADS limits the CPU threads PyTorch uses
print(device.describe_device(DEVICE))

BASE_MODEL = "distilbert/distilbert-base-uncased"
OFF_THE_SHELF = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
OUTPUT_DIR = "sentiment-finetune"  # inside data/outputs/
# The run size is fixed, so every rerun repeats the same experiment. FAST mode shrinks
# it. An epoch is one pass over the training rows.
TRAIN_ROWS = settings.pick(64, 4_000)
N_VALID = settings.pick(32, 500)
MAX_LENGTH = settings.pick(64, 256)
EPOCHS = settings.pick(1, 2)
BATCH_SIZE = 16

# %% [markdown]
# ## Load the reviews and fix the evaluation subset
#
# The test set is the same 1,000 reviews the movie-review sentiment project used. That
# is 500 positive and 500 negative reviews, picked from the official test reviews with a
# fixed random seed (`dskit.finetune.data.test_subset`). A seed fixes the random draw,
# so every run picks the same reviews.
#
# Validation reviews are held back from training to tune choices along the way. Training
# and validation reviews come only from the official training reviews. So no test review
# leaks into training.

# %%
reviews = load_dataset("imdb_reviews")
reviews["text"] = reviews["text"].map(data.clean_review)

test = data.test_subset(reviews, n=settings.pick(32, data.TEST_SUBSET_SIZE))
pool = data.training_pool(reviews, test)
print(f"{len(reviews):,} reviews; test subset {len(test):,}; training pool {len(pool):,}")
pd.crosstab(reviews["split"], reviews["label"].map({0: "negative", 1: "positive"}))

# %% [markdown]
# ## How long are the reviews, in model tokens?
#
# A token is a word or piece of a word. A transformer reads up to a set number of tokens
# and cuts off the rest; this cut is called truncation. See what share of reviews fit in
# 128, 256, and 512 tokens. It tells you how much text each limit throws away.

# %%
model, tokenizer = classifier.load_classifier(BASE_MODEL)
sample = pool.sample(n=min(len(pool), 2_000), random_state=settings.SEED)
sample_ids = tokenizer(sample["text"].tolist())["input_ids"]
token_counts = pd.Series([len(ids) for ids in sample_ids])

print(f"median review length: {token_counts.median():.0f} tokens")
pd.DataFrame(
    {
        "share of reviews that fit": [
            (token_counts <= max_tokens).mean() for max_tokens in (128, 256, 512)
        ]
    },
    index=pd.Index([128, 256, 512], name="max tokens"),
)

# %%
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(token_counts.clip(upper=1_000), bins=50, color="#4C72B0")
for cutoff in (128, 256, 512):
    ax.axvline(cutoff, color="black", linestyle="--", linewidth=1)
ax.set_xlabel("review length in tokens (clipped at 1,000)")
ax.set_ylabel("reviews")
ax.set_title("Review lengths and the truncation points")
plt.show()

# %% [markdown]
# ## Off the shelf: the published sentiment model, unchanged
#
# This is the model the movie-review sentiment project used unchanged. It reads up to
# its limit of 512 tokens.

# %%
sst2_model, sst2_tokenizer = classifier.load_trained_classifier(OFF_THE_SHELF)
sst2_model.to(DEVICE)
off_the_shelf = classifier.predict_classifier(
    sst2_model, sst2_tokenizer, test["text"], max_length=512
)
print(f"scored {len(test):,} reviews")
del sst2_model

# %% [markdown]
# ## The run size, and how long it should take
#
# The run uses a fixed size: 4,000 training reviews of at most 256 tokens, 2 epochs.
#
# Before training, time one real training step and scale it up to the whole run. A step
# is one small batch of reviews followed by one update of the weights. The estimate
# tells you how long to wait. FAST mode skips the timing and uses 64 rows of 64 tokens.

# %%
model.to(DEVICE)
if settings.FAST:
    print(f"FAST mode: {TRAIN_ROWS} training rows, max length {MAX_LENGTH}")
else:
    step_seconds = device.time_train_step(model, BATCH_SIZE, MAX_LENGTH)
    estimated_seconds = device.estimate_run_seconds(
        step_seconds, TRAIN_ROWS, BATCH_SIZE, EPOCHS,
        # Prediction time counts too: validation after every epoch, then the test set.
        eval_rows=N_VALID * EPOCHS + len(test),
    )  # fmt: skip
    print(f"estimated run: about {max(10, round(estimated_seconds / 600) * 10)} min")

# %%
train, valid = data.training_split(pool, TRAIN_ROWS, N_VALID)
print(f"training rows: {len(train):,}  validation rows: {len(valid):,}  "
      f"test rows: {len(test):,}  max length: {MAX_LENGTH} tokens  epochs: {EPOCHS}")  # fmt: skip

# %% [markdown]
# ## Baseline: TF-IDF and logistic regression
#
# The classic model is trained twice. Once on exactly the reviews the transformer sees,
# for a fair comparison. Once on all 25,000 training reviews, which takes it only
# seconds.
#
# Here every review has its `<br />` line-break tags removed first. The movie-review
# sentiment project keeps them. That alone moves TF-IDF on the 1,000 test reviews from
# 90.8% there to 91.1% here (3 reviews).


# %%
def tfidf_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2_000, C=4.0),
    )


tfidf_same = tfidf_model().fit(train["text"], train["label"])
tfidf_all = tfidf_model().fit(pool["text"], pool["label"])
print(f"TF-IDF trained on {len(train):,} and on {len(pool):,} reviews")

# %% [markdown]
# ## Fine-tune DistilBERT on your own labels
#
# `train_classifier` splits each review into tokens and cuts it at the length limit. It
# adds a new final layer that picks between the two labels. Then it trains with the
# `transformers` `Trainer`.
#
# After every epoch it scores the validation reviews. At the end it keeps the epoch with
# the best F1. F1 is a score from 0 to 1 that balances missed cases against false
# alarms. Only that best model is saved, under `data/outputs/`.

# %%
config = {
    "BASE_MODEL": BASE_MODEL,
    "TEXT_COLUMN": "text",
    "LABEL_COLUMN": "label",
    "MAX_LENGTH": MAX_LENGTH,
    "EPOCHS": EPOCHS,
    "BATCH_SIZE": BATCH_SIZE,
    "MAX_STEPS": settings.pick(20, None),
    "OUTPUT_DIR": OUTPUT_DIR,
}
run = classifier.train_classifier(config, train, valid, model=model, tokenizer=tokenizer)
print(f"trained; saved to {run.output_dir}/")
run.history

# %% [markdown]
# ## Pick the reading length on the validation reviews
#
# Training cut reviews at 256 tokens. At prediction time the model can read up to 512,
# like the ready-made model does. Score the 500 validation reviews at both lengths. Keep
# the one with the higher accuracy, the share of reviews labeled correctly. A tie keeps
# the shorter, cheaper length. The test reviews are then scored once, at that length.

# %%
length_options = sorted({MAX_LENGTH, 512})
valid_by_length = {
    length: classifier.predict_classifier(run.model, tokenizer, valid["text"], max_length=length)
    for length in length_options
}
y_valid = valid["label"].to_numpy()
length_check = pd.DataFrame(
    {
        "validation accuracy": [
            (valid_by_length[length]["label"] == y_valid).mean() for length in length_options
        ],
    },
    index=pd.Index(length_options, name="max tokens at prediction"),
)
INFER_LENGTH = int(length_check["validation accuracy"].idxmax())  # first max = shorter
print(f"chosen prediction length: {INFER_LENGTH} tokens")
length_check

# %% [markdown]
# ## Evaluate on the 1,000-review test subset
#
# Precision is the share of predicted positives that are right. Recall is the share of
# real positives the model finds. F1 balances the two.

# %%
finetuned = classifier.predict_classifier(
    run.model, tokenizer, test["text"], max_length=INFER_LENGTH
)
y_test = test["label"].to_numpy()

predictions = {
    "Fine-tuned DistilBERT (ours)": finetuned["label"],
    "Off-the-shelf DistilBERT (SST-2)": off_the_shelf["label"],
    f"TF-IDF + logistic regression ({len(train):,} rows)": tfidf_same.predict(test["text"]),
    f"TF-IDF + logistic regression ({len(pool):,} rows)": tfidf_all.predict(test["text"]),
}
results = pd.DataFrame(
    {
        name: evaluate.classification_metrics(y_test, predicted)
        for name, predicted in predictions.items()
    }
).T.sort_values("accuracy", ascending=False)
results

# %%
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.barh(results.index[::-1], results["accuracy"][::-1], color="#4C72B0")
for bar_row, value in enumerate(results["accuracy"][::-1]):
    ax.text(value + 0.003, bar_row, f"{value:.3f}", va="center")
ax.set_xlim(max(0.0, results["accuracy"].min() - 0.1), 1.0)
ax.set_xlabel("accuracy on the test subset")
ax.set_title("Same 1,000 test reviews, four models")
plt.show()

# %% [markdown]
# ## Are the gaps bigger than the noise?
#
# 1,000 test reviews leave room for chance. The first table gives each model's accuracy
# with a 95% interval. Ranges built this way cover the true accuracy 95 times in 100.
# It is a Wilson interval, a version that stays sensible near 0 or 1.
#
# The second table compares every pair of models on the same reviews. Only reviews where
# exactly one of the two is right count. A gap whose interval includes zero is a tie.
# That table runs six tests at once, so a p-value just under 0.05 in it could be luck.
# The smallest one stays far below 0.05 after a Holm correction, which raises the bar
# when you run several tests.
#
# The p-value is from McNemar's test, a test for two models scored on the same items. A
# p-value is how often chance alone would give a gap this big if the models were equal.
# A small one, such as below 0.05, means the gap is unlikely to be luck.

# %%
correct = {name: predicted == y_test for name, predicted in predictions.items()}
intervals = pd.DataFrame(
    {name: evaluate.accuracy_interval(is_correct) for name, is_correct in correct.items()}
).T
intervals[["accuracy", "low", "high"]].sort_values("accuracy", ascending=False)

# %%
# Every pair of models, each listed once
names = list(predictions)
gap_rows = {}
for i, first in enumerate(names):
    for second in names[i + 1 :]:
        gap_rows[f"{first} minus {second}"] = evaluate.paired_difference(
            y_test, predictions[first], predictions[second]
        )
gaps = pd.DataFrame(gap_rows).T
gaps[["difference", "low", "high", "a_only", "b_only", "p_value"]].rename(
    columns={"a_only": "only first right", "b_only": "only second right"}
)

# %%
# A confusion matrix counts, for each true label, how many reviews got each predicted
# label.
print("Fine-tuned DistilBERT, confusion matrix on the test subset")
evaluate.confusion_table(y_test, finetuned["label"])

# %% [markdown]
# ## Where the fine-tuned model and TF-IDF disagree
#
# First, ten validation reviews the fine-tuned model gets right and TF-IDF (trained on
# the same reviews) gets wrong. Then the reverse. Each shows the first 200 characters.
# Label 1 means positive.

# %%
valid_finetuned = valid_by_length[INFER_LENGTH]["label"]
valid_tfidf = tfidf_same.predict(valid["text"])
both = pd.crosstab(
    pd.Series(valid_finetuned == y_valid, name="fine-tuned right"),
    pd.Series(valid_tfidf == y_valid, name="TF-IDF right"),
)
both

# %%
evaluate.disagreements(valid["text"], y_valid, valid_finetuned, valid_tfidf, n=10)

# %%
evaluate.disagreements(valid["text"], y_valid, valid_tfidf, valid_finetuned, n=10)

# %% [markdown]
# ## Which words did the fine-tuned model rest on? (LIME)
#
# LIME is a tool that asks which words one prediction rested on. It deletes words at
# random from one review and watches the model's probability of "positive" move. A
# straight line fitted to those edited reviews gives each word a weight. A positive
# weight pushes toward "positive".
#
# Every edited review is a full pass through the transformer, so this runs on four
# short test reviews only (100 words at most), with 500 edits each. They are:
#
# * the most confident right call each way;
# * the most confident wrong call;
# * the most confident call that TF-IDF (25,000 rows) gets wrong.
#
# LIME is random, so each review runs with five seeds. Stability is how much the top
# words agree between seeds. The same LIME runs on TF-IDF for the same reviews, to
# compare the words. FAST mode skips this section.

# %%
LIME_SAMPLES, LIME_SEEDS = 500, range(5)
lime_summary = None
if settings.FAST:
    print("FAST mode: skipping LIME (it runs the transformer on thousands of edited reviews).")
else:
    from dskit.explain import lime_stability, lime_text, top_inputs_agree

    def finetuned_proba(texts):
        positive = classifier.predict_classifier(run.model, tokenizer, texts,
                                                 max_length=INFER_LENGTH)["score"]  # fmt: skip
        return np.column_stack([1 - positive, positive])

    tfidf_test = tfidf_all.predict(test["text"])
    finetuned_pred = finetuned["label"]
    confidence = np.abs(finetuned["score"] - 0.5)
    is_short = (test["text"].str.split().str.len() <= 100).to_numpy()
    picks = {
        "confident positive": is_short & (finetuned_pred == 1) & (y_test == 1),
        "confident negative": is_short & (finetuned_pred == 0) & (y_test == 0),
        "confident but wrong": is_short & (finetuned_pred != y_test),
        "right where TF-IDF is wrong": (
            is_short & (finetuned_pred == y_test) & (tfidf_test != y_test)
        ),
    }
    lime_rows = {name: int(np.where(mask, confidence, -1).argmax())
                 for name, mask in picks.items() if mask.any()}  # fmt: skip
    lime_cache = {}

    def lime_once(model_name, row, seed):
        """One LIME run, cached so the plot below reuses it."""
        key = (model_name, row, seed)
        if key not in lime_cache:
            proba = finetuned_proba if model_name == "fine-tuned" else tfidf_all.predict_proba
            lime_cache[key] = lime_text(proba, test["text"].iloc[row].lower(), num_features=8,
                                        num_samples=LIME_SAMPLES, seed=seed)  # fmt: skip
        return lime_cache[key]

    summary_rows = []
    for name, row in lime_rows.items():
        finetuned_words = lime_once("fine-tuned", row, 0)
        tfidf_words = lime_once("tfidf", row, 0)
        stability = lime_stability(
            lambda seed, row=row: lime_once("fine-tuned", row, seed), LIME_SEEDS, top=5
        )
        summary_rows.append({
            "review": name, "true": y_test[row], "P(positive)": finetuned["score"][row],
            "fine-tuned top 5": ", ".join(finetuned_words["word"].head(5)),
            "TF-IDF top 5": ", ".join(tfidf_words["word"].head(5)),
            "shared": top_inputs_agree(finetuned_words, tfidf_words, top=5, column="word"),
            "stability": stability["agreement"].mean(),
        })  # fmt: skip
        print(f"{name} (true {y_test[row]}): {test['text'].iloc[row][:250]}...")
    lime_summary = pd.DataFrame(summary_rows).set_index("review")
lime_summary

# %%
if lime_summary is not None:
    fig, axes = plt.subplots(1, len(lime_rows), figsize=(4.2 * len(lime_rows), 3.8))
    for ax, (name, row) in zip(np.atleast_1d(axes), lime_rows.items()):
        words = lime_once("fine-tuned", row, 0).iloc[::-1]
        ax.barh(words["word"], words["weight"],
                color=np.where(words["weight"] > 0, "#4C72B0", "#C44E52"))  # fmt: skip
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("LIME weight (toward positive)")
    fig.suptitle("Words that pushed the fine-tuned model (LIME, seed 0)", fontweight="bold")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## Save the metrics
#
# The notebook build (`uv run poe build`) writes a small `metrics.json` next
# to this notebook. Test runs and FAST runs do not, so they never change the saved file.
# Other notebooks read it to add the fine-tuned row to their tables without retraining.

# %%
metrics = {
    "base_model": BASE_MODEL,
    "device": DEVICE,
    "train_rows": len(train),
    "validation_rows": len(valid),
    "test_rows": len(test),
    "test_subset_rule": "imdb_reviews rows with split == 'test'; "
    "groupby('label').sample(n=500, random_state=42); sorted by original index",
    "max_length": MAX_LENGTH,
    "inference_max_length": INFER_LENGTH,
    "inference_length_rule": "higher accuracy on the validation rows; a tie keeps the shorter",
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "test_metrics": {
        name: {metric: round(value, 4) for metric, value in scores.items()}
        for name, scores in results.iterrows()
    },
}
print("metrics.json written:", evaluate.save_metrics(metrics))
print(json.dumps(metrics["test_metrics"], indent=2))

# %% [markdown]
# ## Findings
#
# The official test subset includes four reviews whose text also appears in the full
# training pool. These scores describe this split. A test of entirely new texts
# would need to keep repeat copies together throughout selection and evaluation.
#
# The numbers below come from the full-data run (the executed notebook in this folder).
# It trains on 4,000 reviews of at most 256 tokens for 2 epochs.
# Scores can vary slightly from one build to the next.
# The model is trained once, with one seed. The intervals cover the chance in the test
# reviews, not the spread between training runs.
#
# * **Reading 512 tokens scores slightly higher on validation.** On the 500 validation
#   reviews, 512 tokens score 0.918 accuracy and 256 score 0.906, a gap of 6 reviews.
#   Only 59.5% of reviews fit in 256 tokens, against 86.0% in 512, so the test reviews
#   are scored at 512, like the ready-made model. The gap is small enough to be chance.
# * **The fine-tuned model labels about 9 test reviews in 10 correctly.** On the shared
#   1,000 test reviews it reaches **0.912 accuracy** (95% interval 0.893 to 0.928, F1
#   0.910), against 0.5 for a coin flip, since half the reviews are positive. It is
#   trained once, with one seed, so the interval does not show the spread between runs.
# * **It ties TF-IDF trained on all 25,000 reviews.** TF-IDF scores **0.911**, and it
#   trains in seconds. The gap is 0.1 points (interval -1.8 to +2.0, McNemar p = 1.0),
#   so there is no sign of a real difference.
# * **It also ties the ready-made DistilBERT.** The ready-made model scores 0.899. The
#   gap is 1.3 points (interval -0.5 to +3.1, p = 0.20), so it could be chance.
# * **Like for like, fine-tuning is clearly ahead.** Trained on the same 4,000 reviews,
#   TF-IDF reaches 0.872, and the fine-tuned model is 4.0 points ahead (interval +1.8 to
#   +6.2, p = 0.0005). It is right on 84 reviews TF-IDF gets wrong, and wrong on 44, so
#   the gap is very unlikely to be luck.
# * **More data closes that gap for TF-IDF.** TF-IDF on 25,000 reviews beats TF-IDF on
#   4,000 by 3.9 points (interval +2.2 to +5.6). So with few labels, fine-tuning goes
#   with higher accuracy, and with many labels TF-IDF catches up. Fine-tuning on all
#   25,000 is not tried here.
# * **One epoch is nearly enough.** Validation accuracy at 256 tokens is 0.904 after
#   epoch 1 and 0.906 after epoch 2. A second epoch adds about one review in 500.
# * **The two kinds of model make different mistakes.** On 500 validation reviews, the
#   fine-tuned model is right where TF-IDF is wrong 34 times. The reverse happens 20
#   times, and both are wrong on only 21. Averaging their probabilities is a cheap next
#   step to test.
# * **The fine-tuned model misses more positives than negatives.** It calls 53 positive
#   test reviews negative and 35 negative reviews positive.
# * **LIME is not stable on the fine-tuned model, so read its word lists loosely.** On
#   four short held-out reviews, with 500 edits and five seeds each, the top 5 words
#   agree only 0.40 to 0.66 on average between seeds, below the 0.7 bar. So a new seed
#   often gives a different top 5. More edits would steady LIME, but each edit costs one
#   more prediction.
# * **The clearest LIME words still make sense.** "wonderful", "beautiful", and
#   "memorable" push toward praise, and "waste" and "painful" toward a pan. TF-IDF
#   shares 0.4 to 0.6 of the top 5 words on the same reviews.
# * **LIME explains the model, not the world.** A heavy word goes with the rating but is
#   not a cause of it. Words that appear together share credit in ways that can mislead.
#
# ## Reuse
#
# * Template: `templates/10-model-finetuning/finetune_text_classifier.py`. Edit `CONFIG`
#   to point it at your own labeled text.
# * Functions: `dskit.finetune.classifier.train_classifier`, `predict_classifier`,
#   `load_trained_classifier`; `dskit.finetune.data.test_subset`, `training_split`;
#   `dskit.finetune.device.time_train_step`, `estimate_run_seconds`;
#   `dskit.finetune.evaluate.classification_metrics`, `accuracy_interval`,
#   `paired_difference`, `confusion_table`, `disagreements`, `save_metrics`;
#   `dskit.explain.lime_text`, `lime_stability`, `top_inputs_agree`.
# * Load the saved model later with
#   `classifier.load_trained_classifier("sentiment-finetune")`, which looks in
#   `data/outputs/`.
