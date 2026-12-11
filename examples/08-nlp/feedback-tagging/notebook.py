# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Can a small chat model tag every piece of feedback with a theme and a subcategory?
#
# A product team wants counts it can plan with: how many items are about chat answers,
# how many about the terminal, and how that changes by month. The
# [feedback themes](../feedback-themes/README.md) example found the main topics without
# labels. The [LLM eval first](../llm-eval-first/README.md) example showed how to score a
# chat model before trusting it. This notebook puts the two together: it writes the
# topics down as a fixed list, and asks a chat model to put one theme and one
# subcategory from that list on every item.
#
# The steps:
#
# 1. Put feedback from every source into one table with the same five columns.
# 2. Write the list of themes and subcategories, the taxonomy, into a file.
# 3. Fix an evaluation set (eval set) of 100 items, labeled by an AI assistant before
#    any model ran. Step 3 says how.
# 4. Score two baselines: always the most common label, and a word-count model.
# 5. Ask the chat model once per item, and save every answer.
# 6. Ask a decisions model the same, when a key for it is set.
# 7. Score them all on the same items, and read the chat model's misses.
# 8. Tag a sample of all the feedback and count the tags.
#
# **Data:** issues people opened on VS Code, the code editor, from December 2025 to
# November 2026, as in the feedback themes example. Each one has a link. The text
# belongs to the people who wrote it, so only the eval set's short excerpts of up to 250
# characters are committed. Get the rest with `uv run poe fetch --only customer_feedback`.
#
# **Model:** `HuggingFaceTB/SmolLM2-360M-Instruct`, a small open chat model (Apache-2.0
# license, 360M parameters) that runs on your own computer. Only this model has been
# run. To try another, see "Use another model" below. A second kind of model, a
# decisions model reached through a hosted service, is built in but **has not been
# run**: no key was available. Without a key, its step prints one line and moves on.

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
from IPython.display import display
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from dskit import decisions, llm, settings
from dskit import device as hardware
from dskit.data import load_dataset
from dskit.finetune import evaluate
from dskit.nlp import tagging

pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 120)

HERE = settings.ROOT / "examples" / "08-nlp" / "feedback-tagging"
TAXONOMY = HERE / "taxonomy.csv"
ANSWERS = settings.OUTPUT_DIR / "feedback_tagging" / "answers.csv"
DEVICE = hardware.pick("auto", "torch")  # DSKIT_DEVICE overrides "auto"
# FAST mode uses a model a third of the size, from the same family, on fewer items.
MODEL = settings.pick(llm.FAST_MODEL, llm.LOCAL_MODEL)
ASK = {"device": DEVICE, "max_new_tokens": 40, "max_length": 1024}
print(llm.describe(MODEL))

# %% [markdown]
# ## Step 1: one table for every source
#
# Feedback arrives from many places: a feedback board, a support desk, call notes, an
# issue tracker. Each export has its own columns. Map every export onto the same five
# columns, and the rest of the notebook works on any of them:
#
# | column | what it holds | issue tracker (here) | feedback board | support desk | call transcripts |
# |---|---|---|---|---|---|
# | `source` | where the item came from | "VS Code issues" | the board's name | the desk's name | the tool's name |
# | `source_id` | the item's id in that source | issue number | post id | ticket id | call id |
# | `url` | a link back to the item | issue link | post link | ticket link | recording link |
# | `created_at` | when it was written | date opened | date posted | date opened | call date |
# | `text` | what the person wrote | title and body | title and description | first message | what the customer said |
#
# The VS Code team also files issues while it tests new features. These say "Testing #"
# and are not feedback from users, so they are set aside. FAST mode uses made-up
# customer messages with no links instead.

# %%
issues = load_dataset("customer_feedback")
has_links = {"number", "url"} <= set(issues.columns)
if not has_links:
    print("This download has no issue links. Run uv run poe fetch --only customer_feedback "
          "again to get them; until then the links are left empty.")  # fmt: skip
feedback = pd.DataFrame(
    {
        "source": "VS Code issues" if has_links else "stand-in messages",
        "source_id": issues["number"] if has_links else issues.index,
        "url": issues["url"] if has_links else "",
        "created_at": pd.to_datetime(issues["date"]),
        "text": issues["text"],
    }
)
team_test = feedback["text"].str.contains(r"\bTesting #", regex=True)
feedback = feedback[~team_test].reset_index(drop=True)
print(f"{team_test.sum():,} team test items set aside; {len(feedback):,} items left")
feedback.head(3)

# %% [markdown]
# ## Step 2: the taxonomy is a file
#
# [`taxonomy.csv`](taxonomy.csv) holds one row per subcategory, with its theme and a
# one-line definition. It was drafted from the themes the feedback themes example found
# (chat, agents and tools, files and editors, the terminal, language models, and
# extensions), then edited by hand so every common kind of issue has one place. It ends
# with an "other" row for items that fit nowhere.
#
# Six themes with two to four subcategories each is small on purpose. A person can keep
# it in mind, and a small model has fewer names to confuse. `tagging.load_taxonomy`
# checks the file: the three columns, no empty cells, no subcategory named twice, and an
# "other" row.

# %%
taxonomy = tagging.load_taxonomy(TAXONOMY)
print(f"{taxonomy['theme'].nunique() - 1} themes and {len(taxonomy) - 1} subcategories, "
      "plus other")  # fmt: skip
taxonomy

# %% [markdown]
# ## Step 3: fix the evaluation set
#
# The 100 items live in [`eval_set.csv`](eval_set.csv), next to this notebook. They
# were chosen once, at random with the fixed seed 42, from the issues that are left
# after Step 1. Each row keeps the five columns, with the text cut to an excerpt of at
# most 250 characters, plus the true `theme` and `subcategory`.
#
# **How the labels were made.** The labels were written by an AI assistant (Claude),
# working for the repository's owner, before any model in this notebook ran. It read
# each excerpt and the taxonomy definitions, and chose the one subcategory that fits
# best, with no model answers in sight. Where an item fits two subcategories, the label
# follows what the person mainly asks for. Where the excerpt is too short to tell, the
# label is "other". This is a first draft for the owner to review, not a gold standard.
#
# The chat model reads the same 250-character excerpt for every item, in the eval set
# and in Step 8, so the eval set measures what the model really sees.

# %%
eval_set = pd.read_csv(HERE / "eval_set.csv", parse_dates=["created_at"])
if settings.FAST:
    eval_set = eval_set.head(20)
print(f"{len(eval_set)} items, from {eval_set['created_at'].min():%B %Y} to "
      f"{eval_set['created_at'].max():%B %Y}")  # fmt: skip
eval_set.groupby(["theme", "subcategory"]).size().rename("items").to_frame()

# %%
# With the issue links downloaded, rebuild the sample and check it matches the committed file.
if has_links:
    rebuilt = feedback.sample(n=100, random_state=settings.SEED).sort_values("created_at")
    committed = pd.read_csv(HERE / "eval_set.csv")
    same = rebuilt["source_id"].tolist() == committed["source_id"].tolist()
    print("rebuilding gives the committed items:", same)
else:
    print("no issue links here, so the sample is not rebuilt")

# %% [markdown]
# ## Step 4: the metric, the bar, and two baselines
#
# * **Theme accuracy** and **subcategory accuracy:** the share of items with the right
#   label, each with a 95% Wilson interval. A subcategory is right only if it matches
#   exactly.
# * **Format failures, counted apart:** an answer a program cannot read, or one whose
#   theme and subcategory are not a pair in the taxonomy. A format failure also counts
#   as wrong in both accuracies.
# * **The bar:** the chat model is worth using only if it beats both baselines.
#
# The baselines:
#
# * **Majority class:** always the most common label.
# * **TF-IDF plus logistic regression:** a word-count model. There is no separate set of
#   labeled items to train it on, so it is scored by 5-fold cross-validation on the same
#   100: it learns from 80 items and labels the other 20, five times over. It learns the
#   subcategory, and the theme follows from it. Both baselines are refit inside each
#   fold, so no item is labeled by a model that saw it.

# %%
truth_theme = eval_set["theme"].to_numpy()
truth_sub = eval_set["subcategory"].to_numpy()
theme_of = dict(zip(taxonomy["subcategory"], taxonomy["theme"], strict=True))
folds = KFold(n_splits=settings.pick(2, 5), shuffle=True, random_state=settings.SEED)
word_model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
    LogisticRegression(C=10.0, max_iter=2000),
)
excerpts = eval_set["text"].map(tagging.excerpt)
predicted = {
    "majority class": cross_val_predict(
        DummyClassifier(strategy="most_frequent"), excerpts, truth_sub, cv=folds
    ),
    "TF-IDF + logistic regression": cross_val_predict(word_model, excerpts, truth_sub, cv=folds),
}
majority_theme = cross_val_predict(
    DummyClassifier(strategy="most_frequent"), excerpts, truth_theme, cv=folds
)
predicted_theme = {
    "majority class": majority_theme,
    "TF-IDF + logistic regression": np.array(
        [theme_of[sub] for sub in predicted["TF-IDF + logistic regression"]]
    ),
}

# %% [markdown]
# The majority-class theme is fit on themes, not taken from the majority subcategory,
# because the most common theme can hold several small subcategories.
#
# ## Step 5: the chat model, once
#
# One prompt, not tuned on these items. It lists every theme and subcategory with its
# definition, then the excerpt, and asks for three labeled lines: the theme, the
# subcategory, and a few words copied from the feedback as support. The model always
# picks its most likely next word, so a rerun gives the same answers. It may write at
# most 40 tokens.
#
# How the prompt was settled: it was first run on 16 of these items, and 15 answers
# could not be read. Three other answer formats were then tried on 30 issues that are
# not in the eval set, counting only how many answers could be read, with no labels.
# This prompt gave 5 readable answers of 30. One format gave 23, but only because the
# model copied its example answer word for word, and the other two gave 1 and 0. So the
# first prompt stayed. Those checks were run by hand and are not part of this notebook.
#
# Before any text goes into a prompt, `tagging.build_prompt` masks email addresses,
# links, and phone numbers. With a hosted model set (see "Use another model"), that
# service receives the masked text.
#
# Every answer is saved to a CSV in the outputs folder as soon as its batch finishes.
# Its key is a hash of the prompt (which holds the text), the taxonomy file, and the
# model name. A rerun skips items already answered, so a long run can stop and start
# again, and a changed text, prompt, taxonomy, or model never reuses old answers.

# %%
print(tagging.build_prompt(eval_set["text"].iloc[0], taxonomy))

# %%
chat = tagging.tag(eval_set["text"], TAXONOMY, ANSWERS, MODEL, **ASK)
print(f"{chat['format_failure'].sum()} format failures out of {len(chat)}")
chat["answer"].str.replace("\n", " | ").value_counts().head(8).rename("most common answers")

# %% [markdown]
# ## Step 6: a decisions model, when a key is set
#
# A decisions model writes no text. It reads the item and a question with fixed options,
# and returns a probability for each option, so there is no answer format to get wrong.
# JEV, from TypeSafe AI, is one. It is reached through OpenRouter's Decisions API, a
# hosted service that needs a key, so `dskit.decisions` calls it instead of `llm.ask`.
#
# **This model has not been run here.** No key was available when this notebook was
# built, so the cell below prints one line and moves on, and no number in this notebook
# comes from it. The README's "How to test the decisions model" says how to run it.
#
# How it asks: first the theme, with each theme described by its subcategories'
# definitions, and then the subcategory, among that theme's subcategories only. A theme
# with one subcategory, such as "other", needs no second question. The service's pages
# give no limit on the number of options and no advice on two-level labels, so two short
# questions were chosen over one question with all 16 pairs. It reads the same masked
# excerpt of up to 250 characters as the chat model. A refusal, or an option that was not
# offered, counts as a format failure. Its answers go into the same saved-answers file
# under their own model name, with both questions' probabilities and the cost the
# service reports.

# %%
decision_tags = None
if decisions.endpoint() is None:
    print("decisions model skipped: set DSKIT_DECISIONS_API_KEY and rebuild to run it")
else:
    print(decisions.describe())
    decision_tags = tagging.tag(eval_set["text"], TAXONOMY, ANSWERS, backend="decisions")
    cost = decision_tags["cost"].astype(float)
    print(f"{decision_tags['format_failure'].sum()} format failures out of "
          f"{len(decision_tags)}; cost reported for {cost.notna().sum()} items: "
          f"${cost.sum():.4f}")  # fmt: skip

# %% [markdown]
# ## Step 7: score them all on the same items

# %%
chat_sub = chat["subcategory"].fillna("format failure").to_numpy()
chat_theme = chat["theme"].fillna("format failure").to_numpy()
contenders = [
    ("majority class", predicted_theme["majority class"], predicted["majority class"]),
    ("TF-IDF + logistic regression", predicted_theme["TF-IDF + logistic regression"],
     predicted["TF-IDF + logistic regression"]),
    ("chat model", chat_theme, chat_sub),
]  # fmt: skip
failures = [0, 0, int(chat["format_failure"].sum())]
if decision_tags is not None:
    contenders.append(("decisions model",
                       decision_tags["theme"].fillna("format failure").to_numpy(),
                       decision_tags["subcategory"].fillna("format failure").to_numpy()))  # fmt: skip
    failures.append(int(decision_tags["format_failure"].sum()))
rows = {}
for name, theme_labels, sub_labels in contenders:
    theme_score = evaluate.accuracy_interval(theme_labels == truth_theme)
    sub_score = evaluate.accuracy_interval(sub_labels == truth_sub)
    rows[name] = {
        "theme accuracy": theme_score["accuracy"],
        "theme low": theme_score["low"],
        "theme high": theme_score["high"],
        "subcategory accuracy": sub_score["accuracy"],
        "subcategory low": sub_score["low"],
        "subcategory high": sub_score["high"],
    }
scores = pd.DataFrame(rows).T
scores["format failures"] = failures
scores

# %%
# The gap on the same items, for the theme and the subcategory.
for name, model_theme, model_sub in contenders[2:]:
    for level, model_labels, word_labels, truth in [
        ("theme", model_theme, predicted_theme["TF-IDF + logistic regression"], truth_theme),
        ("subcategory", model_sub, predicted["TF-IDF + logistic regression"], truth_sub),
    ]:
        gap = evaluate.paired_difference(truth, model_labels, word_labels)
        print(f"{level}: {name} minus TF-IDF {gap['difference']:+.2f} "
              f"(95% interval {gap['low']:+.2f} to {gap['high']:+.2f}); only the {name} "
              f"right {gap['a_only']}, only TF-IDF right {gap['b_only']}, "
              f"McNemar p = {gap['p_value']:.2g}")  # fmt: skip
well_formed = ~chat["format_failure"].to_numpy()
if well_formed.any():
    print(f"chat model theme accuracy on its {well_formed.sum()} well-formed answers: "
          f"{(chat_theme == truth_theme)[well_formed].mean():.1%}")  # fmt: skip

# %% [markdown]
# ### Use the probabilities
#
# A model that returns probabilities adds two things. Items whose confidence is under a
# threshold, here 0.5, go to a person instead of straight into the counts. Confidence is
# the probability of the chosen theme times that of the chosen subcategory within it.
# And accuracy by confidence band, on the eval set, shows whether a confident answer is
# right more often, which is how to choose that threshold. The chat model gives no
# probabilities, so without the decisions model the cell prints one line.

# %%
with_probabilities = {
    name: tags
    for name, tags in [("chat model", chat), ("decisions model", decision_tags)]
    if tags is not None and tagging.has_probabilities(tags)
}
if not with_probabilities:
    print("no model here returned probabilities, so the confidence checks are skipped")
for name, tags in with_probabilities.items():
    review = tagging.needs_person(tags, threshold=0.5)
    print(f"{name}: {len(review)} of {len(tags)} items need a person "
          "(confidence under 0.5, or no answer)")  # fmt: skip
    display(pd.concat([eval_set[["source_id", "url"]], tags], axis=1).loc[review.index,
            ["source_id", "url", "theme", "subcategory", "confidence"]].head(10))  # fmt: skip
    right = tags["subcategory"].fillna("format failure").to_numpy() == truth_sub
    display(tagging.accuracy_by_band(tags["confidence"], right))

# %%
# Which themes does the chat model pick? Rows are the true themes.
pd.crosstab(pd.Series(truth_theme, name="true theme"), pd.Series(chat_theme, name="chat model"))

# %% [markdown]
# ### Read the misses
#
# Every miss of the chat model, at the subcategory level, was read by hand after the
# run and sorted into a few plain groups. The groups are in
# [`miss_notes.csv`](miss_notes.csv), one row per miss: the item's `source_id` and the
# group. A miss with no row shows as "not read yet". That happens in FAST mode, or after
# you change the model, the prompt, or the taxonomy.

# %%
notes = pd.read_csv(HERE / "miss_notes.csv")
missed = eval_set.loc[chat_sub != truth_sub, ["source_id", "theme", "subcategory", "text"]]
missed = missed.assign(answer=chat.loc[missed.index, "answer"].str.replace("\n", " | "))
missed = missed.merge(notes, on="source_id", how="left")
missed["group"] = missed["group"].fillna("not read yet")
print(f"chat model misses: {len(missed)} of {len(eval_set)}")
SUGGESTS = {
    "copied the list back": "the model is too small to follow a long list; try a larger model",
    "readable, wrong subcategory": "the model picks one pair for most items; try a larger model",
    "copied the feedback or the answer template": "the same: the model does not follow the "
    "instruction",
    "names not in the list": "a looser match on names might save a few, but not enough to "
    "matter here",
    "not read yet": "read these items and add a row for each to miss_notes.csv",
}
groups = missed["group"].value_counts().rename("misses").to_frame()
groups.assign(**{"what it suggests": [SUGGESTS.get(group, "") for group in groups.index]})

# %%
# The subcategories in the chat model's readable answers.
chat.loc[~chat["format_failure"], "subcategory"].value_counts().rename("readable answers")

# %%
# One short example of each group.
example_misses = missed.groupby("group").head(1)
example_misses.assign(text=example_misses["text"].map(lambda text: tagging.excerpt(text, 140)))[
    ["group", "subcategory", "answer", "text"]
]

# %% [markdown]
# ## Step 8: tag a sample of all the feedback, and count
#
# Tagging all the issues with a model on a CPU takes hours, so this step tags a random
# sample of up to 40 items from each month, leaving out the eval items. The saved
# answers make it cheap to rerun, and to grow the sample later: only new items are sent
# to the model.
#
# Both models tag the sample. The word-count model now learns from all 100 labeled
# items. The counts, the monthly shares, and the examples then come from whichever
# of the two had the higher subcategory accuracy in Step 7. Its tags carry its errors,
# so read them next to its scores. The decisions model, when run, tags only the eval
# set. In Step 7 the word-count model was no better than always guessing the most
# common theme, so its theme counts and monthly theme shares say little.

# %%
per_month = settings.pick(5, 40)
rest = feedback[~feedback["source_id"].isin(eval_set["source_id"])] if has_links else feedback
month = rest["created_at"].dt.to_period("M")
shuffled = rest.sample(frac=1, random_state=settings.SEED)
sample = (
    shuffled.groupby(month.loc[shuffled.index])
    .head(per_month)
    .sort_values("created_at")
    .reset_index(drop=True)
)
chat_tags = tagging.tag(sample["text"], TAXONOMY, ANSWERS, MODEL, **ASK)
word_model.fit(excerpts, truth_sub)
word_sub = word_model.predict(sample["text"].map(tagging.excerpt))
word_tags = pd.DataFrame({"theme": [theme_of[sub] for sub in word_sub], "subcategory": word_sub})
print(f"{len(sample)} items tagged; chat model format failures: "
      f"{chat_tags['format_failure'].sum()} ({chat_tags['format_failure'].mean():.1%})")  # fmt: skip
pd.concat(
    {
        "chat model %": tagging.summarize(chat_tags)["share %"],
        "TF-IDF %": tagging.summarize(word_tags)["share %"],
    },
    axis=1,
).fillna(0)

# %%
winner = scores.loc[["TF-IDF + logistic regression", "chat model"], "subcategory accuracy"].idxmax()
chosen = word_tags if winner == "TF-IDF + logistic regression" else chat_tags
tagged = pd.concat([sample, chosen[["theme", "subcategory"]]], axis=1)
tagged["month"] = tagged["created_at"].dt.to_period("M")
print(f"counts below come from: {winner}")
theme_share = 100 * tagged["theme"].value_counts(normalize=True)
print("share of the sample in each theme (%):", theme_share.round(1).to_dict())
tagging.summarize(tagged)

# %%
# By source. With one source the column is the same as the counts above; a second
# source adds a column.
tagging.summarize(tagged, by="source")

# %%
# Share of each theme by month, in percent.
by_month = 100 * pd.crosstab(
    tagged["month"], tagged["theme"].fillna("format failure"), normalize="index"
)
by_month.round(1)

# %%
other_share = (tagged["theme"] == tagging.OTHER).mean()
print(f"share tagged other: {other_share:.1%}")

# %% [markdown]
# Watch the "other" share. If it grows from month to month, people are writing about
# something the taxonomy has no place for, and it needs a new theme or subcategory.
#
# Two examples per theme, with their links, so anyone can check a count against the
# items behind it. Each example is the start of the item's own text, cut to 120
# characters. The chat model's own quotes are not shown: most of them copy the list
# instead of the feedback.

# %%
examples = tagged.dropna(subset=["theme"]).groupby("theme").head(2)
examples.assign(text=examples["text"].map(lambda text: tagging.excerpt(text, 120)))[
    ["theme", "subcategory", "text", "url"]
]

# %% [markdown]
# ## Use another model
#
# The same steps work for any chat model. Set three environment variables before you
# start Jupyter, and `llm.ask` sends each prompt to that service instead of running the
# local model:
#
# * `DSKIT_LLM_BASE_URL`: the address of any OpenAI-compatible endpoint, a web address
#   that accepts the same chat requests as OpenAI's API.
# * `DSKIT_LLM_MODEL`: the model name that service expects.
# * `DSKIT_LLM_API_KEY`: the key, if it needs one. Keep keys out of files and notebooks.
#
# A hosted model receives the text of every item it tags, after contact details are
# masked. Its answers are saved under its own model name, so they never mix with the
# local model's. Keep the eval set, the metric, and the bar as they are, and read the
# new misses. The committed results come from the local model only, and the metrics
# file is only written for it. The notebook still needs the optional `finetune` group
# installed, because its first cells check for it and pick a device.
#
# A decisions model has three settings of its own, read by `dskit.decisions`:
#
# * `DSKIT_DECISIONS_API_KEY`: the key. Step 6 runs only when it is set.
# * `DSKIT_DECISIONS_BASE_URL`: the address that ends before `/decisions`. It defaults to
#   OpenRouter's, `https://openrouter.ai/api/alpha`.
# * `DSKIT_DECISIONS_MODEL`: the model name. It defaults to `typesafe/jev-1.13`.
#
# Any service that takes the same request and sends the same reply works by changing
# these; `dskit.decisions` describes both shapes.

# %% [markdown]
# ## Save the metrics

# %%
metrics = {
    "model": MODEL if llm.endpoint() is None else llm.describe(MODEL),
    "items": len(eval_set),
    **{
        name.split(" ")[0].lower().replace("tf-idf", "tfidf"): {
            "theme_accuracy": round(row["theme accuracy"], 4),
            "theme_interval_95": [round(row["theme low"], 4), round(row["theme high"], 4)],
            "subcategory_accuracy": round(row["subcategory accuracy"], 4),
            "subcategory_interval_95": [
                round(row["subcategory low"], 4),
                round(row["subcategory high"], 4),
            ],
        }
        for name, row in scores.iterrows()
    },
    "chat_format_failures": int(chat["format_failure"].sum()),
    "tagged_sample": len(sample),
    "tagged_sample_chat_format_failures": int(chat_tags["format_failure"].sum()),
    "counts_from": winner,
}
if decision_tags is not None:
    metrics["decisions_model"] = decisions.describe()
    metrics["decisions_format_failures"] = int(decision_tags["format_failure"].sum())
    metrics["decisions_cost_reported"] = round(float(decision_tags["cost"].astype(float).sum()), 6)
if llm.endpoint() is None:
    print("metrics.json written:", evaluate.save_metrics(metrics, HERE / "metrics.json"))
print(json.dumps(metrics, indent=2))

# %% [markdown]
# ## Findings
#
# The numbers below come from the full run, the executed notebook in this folder, with
# the local model on a CPU.
#
# * **The small chat model cannot do this task.** 83 of its 100 answers are format
#   failures. It gets the theme right for 7 items (95% interval 3.4% to 13.7%) and the
#   subcategory for 4 (1.6% to 9.8%). Always guessing the most common theme gets 64.
# * **Most answers copy the prompt back.** Of the chat model's 96 misses, 78 repeat the
#   list of themes, 3 repeat the feedback or the answer template, 2 use names that are
#   not in the list, and 13 are readable but name the wrong subcategory. Its 17 readable answers all say "chat views and sessions", so
#   even its well-formed answers do not follow the feedback (theme right for 41.2% of
#   them).
# * **The word-count model wins, but only on subcategories.** TF-IDF plus logistic
#   regression, cross-validated on the 100 items, gets the subcategory right for 41
#   (31.9% to 50.8%), against 16 for the majority class (10.1% to 24.4%). On themes it
#   ties the majority class at 64 (54.2% to 72.7%). Against the chat model, it is right
#   on 37 more subcategories and 57 more themes, and the chat model is never right
#   alone (McNemar p = 1.5e-11 and 1.4e-17).
# * **Its counts are not fit to plan with yet.** On the sample of 480 issues, it puts
#   46.2% in agent tools, 39.2% in chat views and sessions, 9.2% in models and access,
#   and 3.5% in chat answers, and almost nothing elsewhere. That is 98.1% in the AI
#   theme, against 64 of 100 items in the eval set, and chat answers holds 10 of those
#   100. So the counts overstate the AI theme as a whole and misjudge the split inside
#   it. The "other" share is 1.0%, too small to judge.
# * **The chat model fails the same way on the sample.** 409 of its 480 answers (85.2%)
#   are format failures.
# * **The decisions model has not been run.** Its code is built and tested against
#   canned replies, but no key was available, so it has no scores here.
#
# **What this means for a decision:** do not plan from these counts. Score a larger
# model on the same 100 items first. If none clears the word-count model by more than
# chance, label more items by hand: 100 labels across 15 subcategories leave most
# subcategories with only a few examples to learn from.
#
# **Limits:** one assistant labeled the 100 items, and the labels have not been
# reviewed yet. Nearly two thirds of them fall in one theme, so the other themes rest on few
# items. The prompt was not tuned on the eval set, but its first 16 answers were seen
# before the answer format was checked on other issues. The model reads only the first
# 250 characters of each item.
#
# ## What to try next
#
# None of these has been built or run here:
#
# * **A hosted model:** point the three settings at one, rerun, and compare it with the
#   baselines on the same 100 items.
# * **The decisions model:** set its key, rebuild, and read its row in the Step 7 table
#   and the accuracy by confidence band.
# * **A second source:** map another export onto the five columns and add its rows;
#   the counts by source then get a second column.
# * **Long call transcripts:** split each into parts of a few hundred words, tag each
#   part, and keep every theme that comes up.
# * **A cheap classifier for large volumes:** train a word-count model on the chat
#   model's tags, check it against the eval set, and use it where the chat model is too
#   slow or costly.
#
# ## Reuse
#
# * Functions: `dskit.nlp.tagging`: `load_taxonomy`, `build_prompt`, `parse_answer`,
#   `tag`, `summarize`, `needs_person`, `accuracy_by_band`; `dskit.llm.ask`;
#   `dskit.decisions.decide`;
#   `dskit.finetune.evaluate.accuracy_interval`, `paired_difference`.
# * Files: copy `taxonomy.csv`, `eval_set.csv`, and `miss_notes.csv` as the shape for
#   your own list, eval set, and notes on the misses.
