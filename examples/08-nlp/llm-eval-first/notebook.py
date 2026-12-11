# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Does a small chat model beat a word-count model at sorting movie reviews?
#
# A large language model (LLM) is a model trained on a huge amount of text that answers
# written instructions. The text you send it is the prompt. It is tempting to write a
# prompt, try it on a few examples, and ship it.
#
# This notebook works the other way round: it starts with the evaluation. Before any
# prompt runs, you fix three things:
#
# 1. **The evaluation set (eval set):** 100 reviews with known labels, committed to the
#    repository, so every model and every prompt is scored on the same items.
# 2. **The metric and the bar:** accuracy with a 95% interval, compared on the same
#    reviews with the baseline you already have.
# 3. **The baseline:** TF-IDF word weights plus logistic regression, a word-count model
#    from the [movie-review sentiment](../movie-review-sentiment/README.md) example.
#
# Then the chat model runs once, and you read every miss by hand. This reading is called
# error analysis. It tells you which change would help most.
#
# **Data:** IMDb Large Movie Review Dataset, Maas et al. (2011), released for research.
#
# **Model:** `HuggingFaceTB/SmolLM2-360M-Instruct`, a small open chat model (Apache-2.0
# license, 360M parameters). It runs on your own computer, with no account and no key.
# To score a different model, see "Use another model" below.

# %%
# Stop here with the install command if the libraries this notebook needs are missing.
from dskit.extras import require

require("finetune")

# %%
# dskit: network hf-model=HuggingFaceTB/SmolLM2-360M-Instruct
# dskit: network hf-model=HuggingFaceTB/SmolLM2-135M-Instruct
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from dskit import device as hardware
from dskit import llm, settings
from dskit.data import load_dataset
from dskit.finetune import data, evaluate

pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 120)

HERE = settings.ROOT / "examples" / "08-nlp" / "llm-eval-first"
DEVICE = hardware.pick("auto", "torch")  # DSKIT_DEVICE overrides "auto"
# FAST mode uses a model a third of the size, from the same family, on 20 reviews.
MODEL = settings.pick(llm.FAST_MODEL, llm.LOCAL_MODEL)
print(llm.describe(MODEL))

# %% [markdown]
# ## Step 1: fix the evaluation set
#
# The 100 reviews live in [`eval_set.csv`](eval_set.csv), next to this notebook. They
# were chosen once, by `dskit.llm.build_eval_set`, like this:
#
# * only from the official test reviews, so the baseline never trained on them;
# * only reviews of at most 1,200 characters, so the whole review fits in a small
#   model's reading length and nothing is cut off;
# * 50 positive and 50 negative, drawn at random with the fixed seed 42.
#
# The length rule makes the set easier than IMDb as a whole: long, rambling reviews are
# left out. Keep that in mind when you read the scores.
#
# 100 is small on purpose. You can read every miss, and the interval still tells you how
# much the score could move by chance. The `id` column is each review's row number among
# the 25,000 test reviews, so anyone can trace a review back to the source.

# %%
eval_set = pd.read_csv(HERE / "eval_set.csv")
if settings.FAST:
    eval_set = eval_set.groupby("label").head(10).reset_index(drop=True)
review_lengths = eval_set["text"].str.len()
print(f"{len(eval_set)} reviews; characters per review: median "
      f"{review_lengths.median():.0f}, longest {review_lengths.max()}")  # fmt: skip
eval_set["label"].value_counts().rename("reviews")

# %%
# With the full data downloaded, rebuild the set and check it matches the committed file.
reviews = load_dataset("imdb_reviews")
if reviews["split"].nunique() == 2:
    rebuilt = llm.build_eval_set(reviews)
    committed = pd.read_csv(HERE / "eval_set.csv")
    print("rebuilding gives the committed set:", rebuilt.equals(committed))
else:
    print("only the small sample is here, so the set is not rebuilt")

# %% [markdown]
# ## Step 2: the metric and the bar, decided before any run
#
# * **Accuracy:** the share of the 100 reviews labeled right. Half are positive, so
#   always guessing one label scores 50%.
# * **A 95% interval around each accuracy:** a Wilson interval. Ranges built this way
#   hold the true accuracy 95 times in 100.
# * **Format failures, counted apart:** an answer a program cannot read, because it is
#   not exactly the word `positive` or `negative`. Letter case, spaces, and one final
#   period are forgiven. A format failure also counts as wrong in the accuracy.
# * **The gap, on the same reviews:** chat model minus baseline, with a 95% interval
#   and McNemar's test, which counts only the reviews where exactly one model is right.
#
# **The bar:** the chat model is worth more work only if it beats the baseline by more
# than chance on these reviews.

# %% [markdown]
# ## Step 3: the baseline
#
# The baseline uses the same settings as the movie-review sentiment example. It learns
# from the 25,000 official training reviews, and then labels the same 100 reviews. It
# reads the raw review text, `<br />` line-break tags included, while the chat model's
# prompt in Step 4 has those tags removed.

# %%
train = reviews[reviews["split"] == "train"]
if train.empty:  # the small sample has test reviews only, so train on the rest of it
    train = reviews[~reviews["text"].isin(eval_set["text"])]
baseline = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    LogisticRegression(C=4.0, max_iter=1000),
)
baseline.fit(train["text"], train["label"])
tfidf_labels = np.where(baseline.predict(eval_set["text"]) == 1, "positive", "negative")
print(f"trained on {len(train):,} reviews")

# %% [markdown]
# ## Step 4: the chat model, once
#
# One prompt, written once and not tuned on these reviews. Tuning a prompt until it
# looks good on the eval set would make the set useless for judging it. The model always
# picks its most likely next word, so a rerun gives the same answers, and it may write
# at most 5 tokens (words or word pieces).

# %%
PROMPT = (
    "Is this movie review positive or negative? "
    "Answer with one word: positive or negative.\n\nReview: {review}"
)
prompts = [PROMPT.format(review=data.clean_review(text)) for text in eval_set["text"]]
answers = llm.ask(prompts, MODEL, device=DEVICE)
pd.Series(answers).value_counts().rename("count of each raw answer")

# %% [markdown]
# ## Step 5: score both models on the same reviews

# %%
truth = eval_set["label"].to_numpy()
chat_labels = np.array([llm.parse_label(answer) or "format failure" for answer in answers])
chat_score = llm.score_answers(answers, truth)
scores = pd.DataFrame(
    {
        "TF-IDF + logistic regression": evaluate.accuracy_interval(tfidf_labels == truth),
        "chat model": evaluate.accuracy_interval(chat_labels == truth),
    }
).T[["accuracy", "low", "high"]]
scores["format failures"] = [0, chat_score["format_failures"]]
gap = evaluate.paired_difference(truth, chat_labels, tfidf_labels)
print(f"chat model minus TF-IDF: {gap['difference']:+.2f} "
      f"(95% interval {gap['low']:+.2f} to {gap['high']:+.2f}); "
      f"only the chat model right {gap['a_only']}, only TF-IDF right {gap['b_only']}, "
      f"McNemar p = {gap['p_value']:.2g}")  # fmt: skip
print(f"chat model accuracy on its {chat_score['n'] - chat_score['format_failures']} "
      f"well-formed answers: {chat_score['accuracy_if_well_formed']:.1%}")  # fmt: skip
scores

# %%
# Which way does each model lean? Rows are the true labels.
pd.crosstab(pd.Series(truth, name="true label"), pd.Series(chat_labels, name="chat model says"))

# %% [markdown]
# ## Step 6: read every miss
#
# Every miss of both models was read by hand, and sorted into a few plain groups. The
# groups are in [`miss_notes.csv`](miss_notes.csv), one row per miss: the review id,
# the model, and the group. They were written after reading the reviews, not by a
# program.
#
# A miss with no row in that file shows as "not read yet". That happens in FAST mode,
# or after you change the model or the prompt. Then read those reviews and add rows.

# %%
notes = pd.read_csv(HERE / "miss_notes.csv")
right = {"chat model": chat_labels == truth, "TF-IDF": tfidf_labels == truth}
missed_rows = [
    eval_set.loc[~is_right, ["id", "label", "text"]].assign(model=name)
    for name, is_right in right.items()
]
misses = pd.concat(missed_rows).merge(notes, on=["id", "model"], how="left")
misses["category"] = misses["category"].fillna("not read yet")

chat_missed, tfidf_missed = ~right["chat model"], ~right["TF-IDF"]
print(f"misses: chat model {chat_missed.sum()}, TF-IDF {tfidf_missed.sum()}; "
      f"missed by both: {(chat_missed & tfidf_missed).sum()}")  # fmt: skip
counts = pd.crosstab(misses["category"], misses["model"]).reindex(
    columns=["chat model", "TF-IDF"], fill_value=0
)
counts.sort_values("chat model", ascending=False)

# %% [markdown]
# Each group points at a different fix. That is the use of error analysis: the biggest
# group tells you what to try first.

# %%
SUGGESTS = {
    "clear opinion, wrong label": "the model itself is too weak or leans one way; "
    "try a larger model before rewording the prompt",
    "mixed or hedged, wrong side": "agree with the decision's owner how to label a mixed "
    "review, then say so in the prompt",
    "answered in a sentence": "show one example answer in the prompt, or use a model "
    "that can be forced to answer with one of the two words",
    "dark subject in a positive review": "ask about the reviewer's opinion of the film, "
    "not about the story, in the prompt",
    "sarcasm, jokes, or broken English": "hard for people too; accept a few misses or send "
    "such reviews to a person",
    "not read yet": "read these reviews and add a row for each to miss_notes.csv",
}
suggestions = [SUGGESTS.get(category, "") for category in counts.index]
plan = counts.assign(**{"what it suggests": suggestions})
plan.sort_values("chat model", ascending=False)

# %%
# One short example of each group, from the chat model's misses.
examples = misses[misses["model"] == "chat model"].groupby("category").head(1)
short_reviews = examples["text"].map(lambda text: data.clean_review(text)[:160] + "...")
examples.assign(review=short_reviews)[["category", "label", "review"]]

# %% [markdown]
# ## Use another model
#
# The same steps work for any chat model. Set three environment variables before you
# start Jupyter, and `llm.ask` sends each prompt to that service instead of running the
# local model:
#
# * `DSKIT_LLM_BASE_URL`: the address of any OpenAI-compatible endpoint, a web address
#   that accepts the same chat requests as OpenAI's API. Many hosted services and local
#   model servers offer one.
# * `DSKIT_LLM_MODEL`: the model name that service expects.
# * `DSKIT_LLM_API_KEY`: the key, if it needs one. Keep keys out of files and notebooks.
#
# Keep the eval set, the metric, and the bar as they are. Then read the new misses and
# add them to `miss_notes.csv`. If you compare several models this way, score the one
# you pick on a fresh set of reviews too, because the best of several scores on the
# same 100 looks better than it is. The committed results come from the local model, and
# the metrics file is only written for it.

# %% [markdown]
# ## Save the metrics

# %%
metrics = {
    "model": MODEL,
    "reviews": len(eval_set),
    "chat_model": {
        "accuracy": round(scores.loc["chat model", "accuracy"], 4),
        "interval_95": [round(scores.loc["chat model", bound], 4) for bound in ("low", "high")],
        "format_failures": chat_score["format_failures"],
    },
    "tfidf": {
        "accuracy": round(scores.loc["TF-IDF + logistic regression", "accuracy"], 4),
        "interval_95": [
            round(scores.loc["TF-IDF + logistic regression", bound], 4) for bound in ("low", "high")
        ],
    },
    # The gap as TF-IDF minus chat model, so its numbers match the printed line's sign.
    "tfidf_minus_chat_model": {
        "difference": round(-gap["difference"], 4),
        "interval_95": [round(-gap["high"], 4), round(-gap["low"], 4)],
        "p_value": float(f"{gap['p_value']:.2g}"),
    },
    "chat_model_misses": {
        category: int(count) for category, count in counts["chat model"].items() if count
    },
}
if llm.endpoint() is None:
    print("metrics.json written:", evaluate.save_metrics(metrics))
print(json.dumps(metrics["chat_model"], indent=2))

# %% [markdown]
# ## Findings
#
# The numbers below come from the full run, the executed notebook in this folder, with
# the local model on a CPU.
#
# * **The small chat model does not clear the bar.** TF-IDF plus logistic regression
#   labels **93%** of the 100 reviews right (95% interval 86.3% to 96.6%). The chat
#   model labels **71%** right (61.5% to 79.0%). On the same reviews the gap is 22
#   points in favor of TF-IDF (interval 13 to 31 points). Only 1 review is right for the
#   chat model alone, against 23 for TF-IDF alone (McNemar p = 3e-06).
# * **Format failures are real but not the main problem.** 7 of 100 answers are a
#   sentence or a cut-off phrase instead of one word. Among the 93 well-formed answers,
#   the chat model is still only 76.3% right.
# * **The chat model leans negative.** It calls 21 of the 50 positive reviews negative,
#   but only 1 of the 50 negative reviews positive.
# * **Reading the misses points at the model, not the prompt.** Of the chat model's 29
#   misses, 8 are clear opinions given the wrong label, and 8 are mixed or hedged
#   reviews. 7 are format failures, 3 are positive reviews of a dark story, and 3 are
#   sarcasm, jokes, or broken English.
# * **Mixed reviews are hard for both models.** TF-IDF misses 7 reviews, 5 of them mixed
#   or hedged. The chat model misses 6 of those 7 too.
#
# **What to do next:** the largest groups are clear opinions labeled wrong, and a lean
# toward one label. A better prompt is unlikely to fix those. Score a larger model on
# the same 100 reviews, through `DSKIT_LLM_BASE_URL` or locally. If none beats TF-IDF by
# more than chance, use TF-IDF: it is faster, cheaper, and easier to check.
# Once you compare several models or prompts on these 100, they act as a
# [validation set](../../../docs/glossary.md#splitting-and-validation): the best score
# among them looks better than it is. So score the winner once on a fresh set of
# reviews before you trust its number.
#
# **Limits:** the set is 100 short reviews, so it is easier than IMDb as a whole. The
# prompt was written once and never tuned. One person sorted the misses into groups,
# so another reader might draw some lines differently. The labels come from the
# reviewers' own star ratings, so a few may not match the text.
#
# ## Read more
#
# * Hamel Husain, [Your AI product needs evals](https://hamel.dev/blog/posts/evals/)
#   and [A field guide to rapidly improving AI products](https://hamel.dev/blog/posts/field-guide/):
#   why error analysis comes first, and how to do it.
# * Eugene Yan and others, [What we've learned from a year of building with
#   LLMs](https://applied-llms.org/): practical lessons, including how to evaluate.
# * Eugene Yan, [Task-specific LLM evals that do and don't work](https://eugeneyan.com/writing/evals/):
#   which metrics suit classification and which suit other tasks.
#
# ## Reuse
#
# * Functions: `dskit.llm.ask` (local model or any OpenAI-compatible endpoint),
#   `parse_label`, `score_answers`, `build_eval_set`;
#   `dskit.finetune.evaluate.accuracy_interval`, `paired_difference`.
# * Files: copy `eval_set.csv` and `miss_notes.csv` as the shape for your own eval set
#   and your own notes on the misses.
