# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Feedback context pipeline, stages 1 to 5: invented feedback, read, cleaned, tagged, flagged, and packed
#
# This notebook is an experiment and a work in progress. Its code, file formats, and
# store schema may change without notice, and every number in it comes from invented
# data, not from real customers.
#
# What works today: a seeded generator that invents feedback from six made-up tools,
# with planted noise, text made hard on purpose, and a hidden truth file; one reader
# per tool; one SQLite store; cleaning rules per source type; splitting into passages;
# a cheap step that marks passages that state something; measures of all three against
# the planted truth; a check that the text stays hard for word counts; and tagging
# through one interface with four channels, rolled up to items, stored with cost and
# time, and scored against the truth. Two of the channels, the decisions model and a
# hosted chat model, need keys and have not been run. A taxonomy found in the text by
# clustering, with no labels; tagging against it; flags on wrong tags that win for
# their items, retrain the tagger, and propose new versions of the taxonomy; and a
# simulated person who flags, to measure how much the flags correct. Summary tables
# and context packs within a token budget, read from the store, with a small phrase
# parser from a question to filters, scored on questions with known answers.
#
# What is not built yet: a language model channel for marking passages, and a chat
# model reading questions or naming nodes. The decisions model and a hosted chat model
# have never been run.
#
# The aim of the whole experiment: take feedback from many tools, put it in one format,
# tag it, and hand a language model a small, well-chosen pack of it, so a product team
# gets the context it needs without filling the model's context window. Stage 1 makes
# the data and loads it. Stage 2 cleans it, splits it into passages, and marks the
# passages worth tagging, with cue rules as the baseline for a small classifier. Stage 3
# tags every passage through several channels, rolls the tags up to each item, and
# compares the channels on accuracy, cost, and time. Stage 4 finds a taxonomy without
# the generator's list, and measures how much flags on wrong tags correct. Stage 5
# answers questions with small summary tables and context packs that fit a budget.
#
# The steps:
#
# 1. Invent a company, its customers, and six tools' exports, and keep the truth apart.
# 2. Read every export into common records, and store them in one SQLite file.
# 3. Look at what was loaded: items per source, lengths, touches per ticket, and the
#    true themes over time.
# 4. Read a few raw items, to see the noise a later stage must clean.
# 5. Clean every item by its source type and split it into passages, in new tables that
#    leave the raw text as it was.
# 6. Measure the cleaning against the planted truth, by source type, including what it
#    breaks.
# 7. Mark the passages that state a problem, a request, or a decision: cue rules, then a
#    small TF-IDF classifier, scored on a held-out share.
# 8. Tag every passage through each channel that can run, roll the tags up to items,
#    keep every run in the store, and compare the channels on a test share.
# 9. Find a taxonomy in the text with no labels, score it against the true one, tag
#    against it, and measure how much flags on wrong tags correct the tags.
# 10. Turn a question into filters, and answer it with summary tables and a context pack
#     within a token budget, scored on questions with known answers against a pack of
#     the most recent passages.

# %%
import hashlib
import json
import random
import shutil
import time
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from dskit import device as hardware
from dskit import llm, settings
from dskit.feedback import clean, context, readers, score, signal, store, synth, tag
from dskit.feedback import flags as flagging
from dskit.feedback import taxonomy as taxonomies

pd.set_option("display.max_colwidth", 100)

OUT = settings.OUTPUT_DIR / "feedback_context"
WORLD = OUT / "world"
STORE = OUT / "store.sqlite"
# FAST mode makes a few hundred items; the full build makes the default 10,000.
N_ITEMS = settings.pick(300, 10_000)
DEVICE = hardware.pick("auto", "torch")  # DSKIT_DEVICE overrides "auto"

# %% [markdown]
# ## Step 1: invent the world
#
# `synth.generate` makes Quillmere, an invented company that sells a planning app, with
# customers of three sizes on four plans, ten releases a few weeks apart, and six tools:
#
# | tool | export | one item is |
# |---|---|---|
# | help desk | JSON pages of tickets | a ticket: a thread of 1 to 30 messages by email, chat, or phone |
# | feedback board | one JSON file | a request with votes, a status, and comments |
# | team chat | one JSON file per day | a message, or a thread, in one internal channel |
# | call recorder | a JSON file and a WebVTT transcript per call | a demo call with a prospect |
# | interviews | one text file each | a long interview transcript |
# | survey | a CSV file | a score from 0 to 10 and a short comment |
#
# Every item gets a true path in a hidden three-level taxonomy: 6 themes, 18
# categories, and 54 subcategories, with a few common issues and a long tail of rare
# ones. Two subcategories spike in the three weeks after a release. Some items raise a
# second issue. The generator plants noise as it writes: greetings, small talk,
# signatures, legal footers, quoted replies, auto-replies, agent macros, typos, and near
# duplicates. It writes the truth, including the exact sentences that carry the signal,
# to a separate folder that the readers never open.
#
# The text is made hard on purpose, so simple methods are useful but imperfect:
#
# * An issue can be stated directly or indirectly: as a workaround, with sarcasm, as a
#   comparison, as a question that implies a gap, through a competitor, or inside praise.
#   Subcategories of one category often share a noun and differ only in a detail.
# * About one item in eight is vague on purpose. Its truth records a depth of 1 or 2,
#   meaning the text supports only the theme or the category.
# * Noise can look like signal: problem words in small talk, macros, footers, pasted
#   logs, and asides, features named with praise or a how-to question, and problems
#   mentioned as fixed, heard about, or from another tool.
# * Signal can hide where cleaning looks for noise: in a forwarded quote, restated by an
#   agent, host, or interviewer, or only at a later touch of a ticket.
# * Structure is messier: tickets that change topic, crosstalk and fillers in calls,
#   chat replies posted outside their thread (each becomes an item of its own), varied
#   hand-typed signatures, shorthand, typos, and a few messages in other languages.
#
# All of it goes to the outputs folder, which git ignores. Nothing generated is
# committed.

# %%
shutil.rmtree(WORLD, ignore_errors=True)
started = time.perf_counter()
made = synth.generate(WORLD, N_ITEMS, seed=settings.SEED)
print(f"{made['items']:,} items generated in {time.perf_counter() - started:.1f} seconds")
pd.Series(made["by_tool"], name="items").to_frame()

# %% [markdown]
# ## Step 2: read every export, and store it
#
# Each reader turns its tool's export into the same two kinds of record. A document is
# one item: its source, a link, the customer when the export names one, the time, and
# the tool's own fields as JSON. A segment is one piece of it in order, with who spoke:
# one message of a ticket, one turn of a call, one comment on a post. The text is kept
# exactly as exported; cleaning comes in a later stage.

# %%
started = time.perf_counter()
documents, segments = readers.read_all(made["exports"])
store.load(STORE, documents, segments)
print(f"{len(documents):,} documents and {len(segments):,} segments read and stored in "
      f"{time.perf_counter() - started:.1f} seconds; store size "
      f"{STORE.stat().st_size / 1e6:.1f} MB")  # fmt: skip

# %% [markdown]
# ## Step 3: what was loaded
#
# From here on, everything comes from the store with plain SQL, the way a later stage
# will read it.

# %%
per_source = store.query(
    STORE,
    """
    SELECT d.source_tool AS source, d.source_type AS type, COUNT(DISTINCT d.id) AS items,
           COUNT(s.id) AS segments, SUM(d.customer IS NOT NULL) * 1.0 / COUNT(*) AS rows_linked
    FROM documents d LEFT JOIN segments s ON s.document_id = d.id
    GROUP BY 1, 2 ORDER BY items DESC
    """,
)
per_source

# %% [markdown]
# `rows_linked` is the share of items tied to a customer account through an email
# address or a company name. The team chat names customers only in its text, so none of
# its items are linked yet.

# %%
lengths = store.query(
    STORE,
    """
    SELECT d.source_tool AS source, d.id, COALESCE(SUM(LENGTH(s.raw_text)), 0) AS characters
    FROM documents d LEFT JOIN segments s ON s.document_id = d.id
    GROUP BY d.id
    """,
)
summary = lengths.groupby("source")["characters"].describe(percentiles=[0.5, 0.9])
summary[["count", "50%", "90%", "max"]].astype(int).sort_values("50%")

# %% [markdown]
# Lengths have a long tail. A survey comment is a sentence or none, a long ticket runs
# to over a thousand characters, a call to one or two thousand, and an interview to
# around eleven thousand. Most of those characters are not about an issue at all, which
# is why a later stage splits and cleans before it tags.

# %%
fig, ax = plt.subplots(figsize=(10, 4))
order = summary.sort_values("50%").index
ax.boxplot([lengths.loc[lengths["source"] == s, "characters"].clip(lower=1) for s in order],
           orientation="horizontal", tick_labels=order)  # fmt: skip
ax.set_xscale("log")
ax.set_xlabel("characters per item (log scale)")
ax.set_title("Item length by source")
plt.tight_layout()
plt.show()

# %%
tickets = store.query(
    STORE,
    "SELECT json_extract(fields, '$.touches') AS touches FROM documents "
    "WHERE source_tool = 'helpdesk'",
)
touches = tickets["touches"]
print(f"touches per ticket: median {touches.median():.0f}, 90th percentile "
      f"{touches.quantile(0.9):.0f}, most {touches.max()}; one-touch tickets "
      f"{(touches == 1).mean():.1%}")  # fmt: skip
fig, ax = plt.subplots(figsize=(10, 3))
touches.value_counts().sort_index().plot.bar(ax=ax, color="tab:blue")
ax.set_xlabel("messages in the ticket")
ax.set_ylabel("tickets")
ax.set_title("Touches per help desk ticket")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### The true themes over time
#
# This cell opens the truth file, which no reader sees. It is here to check that the
# world has the shape it should, and later stages will use it to score their cleaning
# and tagging. Items with no issue, such as a blank survey comment or a bot message, have
# no path.

# %%
labels = pd.DataFrame(
    [json.loads(line) for line in (made["truth"] / "labels.jsonl").read_text("utf-8").splitlines()]
)
timed = store.query(STORE, "SELECT id, created_at FROM documents").merge(labels, on="id")
print(f"items in the truth file found in the store: {len(timed):,} of {len(labels):,}")
timed["week"] = pd.to_datetime(timed["created_at"]).dt.tz_localize(None).dt.to_period("W")
timed["theme"] = timed["path"].map(lambda path: path[0] if path else "no issue")
timed["subcategory"] = timed["path"].map(lambda path: path[2] if path else "no issue")
releases = pd.read_csv(
    made["exports"] / "releases.csv", dtype={"version": str}, parse_dates=["released_on"]
)
print("share of items per true theme (%):")
print((100 * timed["theme"].value_counts(normalize=True)).round(1).to_string())

# %%
weekly = pd.crosstab(timed["week"], timed["theme"]).drop(columns="no issue", errors="ignore")
spiking = pd.crosstab(timed["week"], timed["subcategory"]).reindex(
    columns=list(synth.SPIKES), fill_value=0
)
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
weekly.index = weekly.index.start_time
spiking.index = spiking.index.start_time
weekly.plot(ax=axes[0])
spiking.plot(ax=axes[1])
for ax in axes:
    for when in releases["released_on"]:
        ax.axvline(when, color="gray", linestyle=":", linewidth=1)
axes[0].set_title("Items per week by true theme (dotted lines: releases)")
axes[1].set_title("The two subcategories planted to spike after a release")
axes[0].legend(fontsize=8, ncol=3)
axes[1].set_xlabel("week")
for ax in axes:
    ax.set_ylabel("items")
plt.tight_layout()
plt.show()

# %%
# The spike, in numbers: items per week in the three weeks after its release, against
# every other week.
for sub, version in synth.SPIKES.items():
    released = releases.loc[releases["version"] == version, "released_on"].iloc[0]
    after = (spiking.index >= released) & (spiking.index < released + pd.Timedelta(days=21))
    print(f"{sub}: {spiking.loc[after, sub].mean():.1f} items a week in the three weeks after "
          f"release {version}, {spiking.loc[~after, sub].mean():.1f} in other weeks")  # fmt: skip

# %%
noise = labels["noise"].explode().value_counts().rename("items with this noise")
two_issues = labels["second_path"].notna().mean()
duplicates = labels["duplicate_of"].notna().sum()
print(f"items that raise a second issue: {two_issues:.1%}; near duplicates: {duplicates}")
noise.to_frame()

# %% [markdown]
# ## Step 4: a few raw items, noise and all
#
# Two items per source, as the store holds them. Each segment is shown with its speaker
# role, cut to 300 characters.

# %%
picks = store.query(
    STORE,
    """
    SELECT id, source_tool FROM (
        SELECT id, source_tool, ROW_NUMBER() OVER (PARTITION BY source_tool ORDER BY id) AS k
        FROM documents WHERE id IN (SELECT DISTINCT document_id FROM segments)
    ) WHERE k <= 2
    """,
)
for row in picks.itertuples():
    parts = store.query(
        STORE,
        "SELECT speaker_role, raw_text FROM segments WHERE document_id = ? ORDER BY position "
        "LIMIT 6",
        [row.id],
    )
    print(f"===== {row.id}")
    for part in parts.itertuples():
        text = part.raw_text if len(part.raw_text) <= 300 else part.raw_text[:297] + "..."
        print(f"[{part.speaker_role}] {text}")
    print()

# %% [markdown]
# ## Step 5: clean, and split into passages
#
# `dskit.feedback.clean` picks its rules by source type. Each rule is a small function
# from text to text, written by reading the exports above, the way a person would read a
# real tool's exports before cleaning them:
#
# | source type | turns dropped | rules, in order |
# |---|---|---|
# | support ticket | agent | auto-reply, quoted reply, legal footer, signature, greeting, repeated sentences |
# | feature request | staff | repeated sentences, sparing the post's title |
# | internal message | bot | repeated sentences |
# | sales call | host | repeated sentences |
# | customer interview | interviewer | repeated sentences |
# | survey answer | none | placeholder answers such as "n/a", repeated sentences |
#
# Contact details are masked last, with the same masking the other examples use. The
# repeated-sentence rule drops a sentence that at least 2% of a source's documents share
# (5% on the board, where people repeat each other's requests on purpose), such as "+1"
# or "Any update on this?". It is fitted on the documents being cleaned, with no labels.
#
# A near duplicate is marked, not deleted: when an item's opening message repeats most of
# an earlier item's longer sentences from the same tool (at least two of them), its
# passages point at the earlier item. An opening with only one longer sentence is never
# matched, since one templated sentence matches unrelated items too often.
#
# Passages are short enough for any tagging channel, at most 128 rough tokens (about four
# characters a token). A ticket, a post, a chat thread, or a survey answer gives a passage
# per kept message; a call or an interview gives windows of kept turns; anything longer
# is split between sentences. A single sentence longer than the limit would stay whole;
# none is in this data.
#
# Two cleaning channels run, and both go into the store: `rules`, with every rule, and
# `layout rules`, without the repeated-sentence rule. Each passage records its channel
# and version, so a cleaning can be rerun and compared without touching the raw text.


# %%
def raw_fingerprint() -> str:
    rows = store.query(STORE, "SELECT id, raw_text FROM segments ORDER BY id")
    return hashlib.sha256("\x00".join(rows["id"] + "\x01" + rows["raw_text"]).encode()).hexdigest()


before = raw_fingerprint()
started = time.perf_counter()
passages = {channel: clean.passages(documents, segments, channel) for channel in clean.CHANNELS}
for found in passages.values():
    store.add_passages(STORE, found)
print(f"cleaned and split in {time.perf_counter() - started:.1f} seconds; store version "
      f"{store.schema_version(STORE)}, size {STORE.stat().st_size / 1e6:.1f} MB")  # fmt: skip
print("raw text unchanged:", raw_fingerprint() == before)
store.query(
    STORE,
    """
    SELECT p.channel, d.source_type AS source, COUNT(*) AS passages,
           ROUND(AVG(p.tokens), 1) AS mean_tokens, MAX(p.tokens) AS most_tokens
    FROM passages p JOIN documents d ON d.id = p.document_id
    GROUP BY 1, 2 ORDER BY 1 DESC, passages DESC
    """,
)

# %% [markdown]
# ## Step 6: measured against the planted truth
#
# This is the first place stage 2 opens the truth folder, through `dskit.feedback.score`,
# the only module that reads it. Cleaning and splitting ran without it.
#
# For each source type: the share of planted noise pieces no longer found in the item's
# passages, the share of true signal sentences still found there, and rough tokens before
# (raw segments) and after (passages). Text is compared as whole words, after the same
# contact masking, with case and spacing ignored.

# %%
truth = score.read_truth(made["truth"])
measures = {
    channel: score.cleaning(documents, segments, found, truth)
    for channel, found in passages.items()
}
columns = ["noise removed %", "signal kept %", "tokens before", "tokens after", "tokens kept %"]
pd.concat({channel: table[columns] for channel, table in measures.items()}).round(1)

# %%
score.noise_by_kind(documents, passages["rules"], truth).round(3)

# %%
print("near duplicates, rules channel:")
score.duplicates(documents, passages["rules"], truth)

# %% [markdown]
# ### What cleaning breaks
#
# A rule that removes noise can also remove signal. These are true signal sentences that
# a rule removed, with the rule that did it, taken from both channels.

# %%
lost = pd.concat(
    {
        channel: score.lost_signal(
            clean.Cleaner(documents, segments, use), documents, segments, truth
        )
        for channel, use in clean.CHANNELS.items()
    }
)
print("signal sentences a rule removed from their segment, by channel and source:")
print(lost.groupby(level=0)["source"].value_counts().to_string() if len(lost) else "none")
if len(lost):
    print()
    print("in the rules channel, by the rules that removed them (top 8):")
    by_rule = lost.loc["rules"].groupby(["source", "removed by"]).size()
    print(by_rule.sort_values(ascending=False).head(8).to_string())
for (channel, _), row in lost.drop_duplicates("signal").head(4).iterrows():
    print()
    print(f"[{channel} / {row['source']}] removed by {row['removed by']}")
    print(f"  signal: {row['signal']}")
    print(f"  raw:    {row['raw text'][:240]!r}")

# %% [markdown]
# And noise that stays: planted pieces still found in the `rules` passages, by kind.

# %%
missed = score.noise_by_kind(documents, passages["rules"], truth)
missed = missed[missed["removed"] < 1]
missed.assign(left=lambda t: (t["pieces"] * (1 - t["removed"])).round().astype(int))[
    ["pieces", "left"]
]

# %% [markdown]
# ## Step 7: mark the passages that state something
#
# A passage is labeled as signal when it holds a true signal sentence of its item. The
# cue rules need no training. The TF-IDF classifier is trained on the passages of a 30%
# share of items, picked by a hash of the item id, with the regularization strength
# chosen by 5-fold cross-validation grouped by item. The other 70% is scored once.
#
# Marking runs on the `layout rules` passages. After every rule, so few passages without
# signal are left that marking has little to do; the share with signal is printed below.

# %%
labeled = score.train_documents(documents, share=0.3, seed=settings.SEED)
held_out = {doc["id"] for doc in documents} - labeled
sources = {doc["id"]: doc["source_type"] for doc in documents}
for channel, found in passages.items():
    share = score.labels(found, truth).mean()
    print(f"{channel}: {len(found):,} passages, {share:.1%} hold a true signal sentence")

found = passages["layout rules"]
texts = [p["text"] for p in found]
true = score.labels(found, truth)
train = np.array([p["document_id"] in labeled for p in found])
started = time.perf_counter()
model = signal.TfidfMarker(seed=settings.SEED).fit(
    [t for t, keep in zip(texts, train, strict=True) if keep],
    true[train],
    [p["document_id"] for p, keep in zip(found, train, strict=True) if keep],
)
marks = {"cue rules": signal.rule_scores(texts), "tf-idf logistic": model.scores(texts)}
print(f"classifier trained in {time.perf_counter() - started:.1f} seconds on "
      f"{train.sum():,} passages; chosen C {model.best_c}, cross-validated F1 "
      f"{model.cv_f1:.3f}")  # fmt: skip
ids = [p["id"] for p in found]
store.add_marks(
    STORE, signal.RULES_NAME, signal.RULES_VERSION, dict(zip(ids, marks["cue rules"], strict=True))
)
store.add_marks(
    STORE, model.name, model.version, dict(zip(ids, marks["tf-idf logistic"], strict=True))
)
marking = score.marking(found, true, marks, held_out, sources)
marking.round(3)

# %% [markdown]
# Many held-out passages repeat a passage from the labeled share word for word, since the
# invented text comes from phrase banks. A model can score those by memory. The same
# measures on held-out passages whose text never appears in the labeled share:

# %%
unseen = score.marking(found, true, marks, held_out, sources, unseen=True)
print(f"held-out passages with unseen text: {unseen.loc[('all', 'cue rules'), 'passages']:,} "
      f"of {marking.loc[('all', 'cue rules'), 'passages']:,}")  # fmt: skip
unseen.round(3)

# %% [markdown]
# ### How hard is the text for word counts?
#
# Tagging comes in a later stage. As a check on the invented text alone, a plain TF-IDF
# and logistic regression model, with default settings and no tuning, predicts each
# item's true subcategory from its `rules` passages. It trains on the same labeled share
# and is scored on the rest. Items true only at theme or category level are left out.
# Chance is the share of the most common subcategory.

# %%
depths = pd.Series([label["depth"] for label in truth.values() if label["path"]])
print("items by how deep their text supports the true path:")
print(
    depths.value_counts()
    .sort_index()
    .rename({1: "theme", 2: "category", 3: "subcategory"})
    .to_string()
)
hardness = score.subcategory_baseline(documents, passages["rules"], truth, labeled)
pd.Series(hardness).round(3).to_frame("plain TF-IDF")

# %% [markdown]
# Passages the markers disagree on, from the held-out share, with their true label:

# %%
held = [i for i, p in enumerate(found) if p["document_id"] in held_out]
split = [i for i in held if (marks["cue rules"][i] >= 0.5) != (marks["tf-idf logistic"][i] >= 0.5)]
print(f"held-out passages the markers disagree on: {len(split):,} of {len(held):,}")
for i in split[:6]:
    print(f"[true {true[i]} | rules {marks['cue rules'][i]:.0f} | model "
          f"{marks['tf-idf logistic'][i]:.2f}] {texts[i][:160]!r}")  # fmt: skip

# %% [markdown]
# ## Step 8: a taxonomy file, and one interface for every tagging channel
#
# Stage 3 puts a label path on every item. The taxonomy for this stage is the invented
# world's own: `tag.write_taxonomy` writes every theme, category, and subcategory to a
# file with a short definition, as if a person who knows the product had supplied it.
# Finding the taxonomy without that file comes in a later stage. The channels read this
# file and the `rules` passages, and never the truth labels of the items they tag.
#
# Items are split by a hash of their id: half to train on, a tenth to choose thresholds
# on, and the rest, the test share, scored once at the end.

# %%
stage_3_started = time.perf_counter()
taxonomy = tag.load_taxonomy(tag.write_taxonomy(OUT / "taxonomy.csv"))
print(f"taxonomy version {taxonomy.version}:",
      taxonomy.table["level"].value_counts().reindex(tag.LEVELS).to_dict())  # fmt: skip
display(taxonomy.table[taxonomy.table["level"] == "subcategory"].head(3))

split = score.split_items(documents, seed=settings.SEED)
shares = {name: sorted(item for item, found in split.items() if found == name)
          for name in score.SPLIT}  # fmt: skip
print({name: len(items) for name, items in shares.items()})
found = passages["rules"]
by_share = {name: [p for p in found if split[p["document_id"]] == name] for name in score.SPLIT}

# %% [markdown]
# Four channels share the interface in `dskit.feedback.tag`. Each takes passages and the
# taxonomy, and returns per passage a path that may stop at theme or category level, a
# confidence per level when it has one, and the cost and seconds spent:
#
# * **word and character n-grams**: TF-IDF on words and short character runs, and a
#   logistic regression per level, trained on passages a person has labeled. Its cost
#   is the labels, so it is scored at several numbers of labeled items.
# * **local chat model**: the playbook's small open chat model, on the CPU, reading one
#   passage and the whole taxonomy at a time. It is slow, so it runs on a small sample
#   of test items.
# * **decisions model**: theme, then category, then subcategory, each question limited
#   to the children of the previous answer. It needs a key.
# * **hosted chat model**: any OpenAI-compatible endpoint, through the three
#   `DSKIT_LLM_*` settings, on the same sample as the local model.
#
# A channel that cannot run here says so in one line and adds no rows.

# %%
CHAT_MODEL = settings.pick(llm.FAST_MODEL, llm.LOCAL_MODEL)
channels = {
    "local chat model": tag.ChatChannel(CHAT_MODEL, device=DEVICE),
    "decisions model": tag.DecisionsChannel(),
    "hosted chat model": tag.ChatChannel(hosted=True),
}
for name, channel in channels.items():
    missing = channel.missing()
    print(f"{name}: " + (f"not run, because {missing}" if missing else f"runs ({channel.model})"))

# %% [markdown]
# ### The n-gram channel and the number of labels
#
# The labeled items are drawn in a fixed random order from the training half. A
# passage that holds a true signal sentence is labeled with its item's path, cut at the
# depth its item's text supports; any other passage is labeled "other". Items with two
# issues are left out of training, because the truth does not say which sentence
# belongs to which issue. For each number of labeled items, the roll-up thresholds are
# chosen on the validation share, and the result is scored on the test share.

# %%
pool = list(shares["train"])
random.Random(settings.SEED).shuffle(pool)
labeled_rows = score.passage_paths(found, truth, set(pool))
to_tag = by_share["validation"] + by_share["test"]
SIZES = [size for size in (100, 300, 1_000, 3_000) if size < len(pool)] + [len(pool)]
curve, ngram = [], {}
for size in SIZES:
    chosen = set(pool[:size])
    rows = [row for row in labeled_rows if row[2] in chosen]
    channel = tag.NgramChannel(seed=settings.SEED).fit(*zip(*rows, strict=True))
    run_id, tags, _ = tag.run(STORE, channel, to_tag, taxonomy, "rules")
    thresholds = score.choose_thresholds(by_share["validation"], tags, truth,
                                         shares["validation"], tag.roll_up)  # fmt: skip
    items = tag.roll_up(by_share["test"], tags, shares["test"], thresholds)
    measures = score.tagging(items, truth, shares["test"], sources)
    curve.append({"labeled items": size, "labeled passages": len(rows),
                  "fit seconds": channel.fit_seconds,
                  **{k: measures[k] for k in ("theme", "category", "subcategory", "path")}})  # fmt: skip
    ngram = {"channel": channel, "run": run_id, "tags": tags, "items": items,
             "thresholds": thresholds, "measures": measures}  # fmt: skip
curve = pd.DataFrame(curve).set_index("labeled items")
print("thresholds chosen on the validation share, with every label:", ngram["thresholds"])
curve.round(3)

# %%
fig, ax = plt.subplots(figsize=(6, 3.5))
for level in ("theme", "subcategory", "path"):
    ax.plot(curve.index, curve[level], marker="o", label=level)
ax.set_xscale("log")
ax.set_xlabel("labeled items (log scale)")
ax.set_ylabel("test accuracy")
ax.set_ylim(0, 1)
ax.set_title("n-gram channel: accuracy against labeled items")
ax.legend()
plt.show()

# %% [markdown]
# Every run and tag is in the store. Running the last channel again, with the same
# settings, finds its run and tags nothing new:

# %%
_, _, new = tag.run(STORE, ngram["channel"], to_tag, taxonomy, "rules")
print(f"passages tagged on the second run: {new}")
ngram_rollup = tag.save_roll_up(STORE, ngram["run"], ngram["items"], ngram["thresholds"],
                                taxonomy, "rules")  # fmt: skip
store.query(STORE, "SELECT id, channel, cleaning_channel, settings FROM runs")

# %% [markdown]
# ### The local chat model, on a sample
#
# The local model reads the taxonomy as a list of theme, subcategory, and definition
# lines, and answers in three lines; the prompt and the answer check are the ones in
# `dskit.nlp.tagging`. It gives no confidence, so its paths are never cut. The sample
# is drawn at random from the test share.

# %%
SAMPLE = sorted(random.Random(settings.SEED).sample(shares["test"], settings.pick(3, 30)))
sample_passages = [p for p in by_share["test"] if p["document_id"] in set(SAMPLE)]
no_cut = {"category": 0.0, "subcategory": 0.0, "second": 1.01}
empty = len(set(SAMPLE) - {p["document_id"] for p in sample_passages})
print(f"sample items that cleaning left with no passage: {empty}; every channel tags "
      "them 'other', and is right when they raise no issue")  # fmt: skip
chat = {}
for name, channel in channels.items():
    if channel.missing():
        continue
    started = time.perf_counter()
    run_id, tags, _ = tag.run(STORE, channel, sample_passages, taxonomy, "rules", batch_size=8)
    keep = no_cut  # no thresholds were chosen for these channels, so paths are not cut
    chat[name] = {"run": run_id, "tags": tags,
                  "items": tag.roll_up(sample_passages, tags, SAMPLE, keep),
                  "seconds": time.perf_counter() - started}  # fmt: skip
    tag.save_roll_up(STORE, run_id, chat[name]["items"], keep, taxonomy, "rules")
    failures = tags["theme"].isna().sum()
    print(f"{name}: {len(SAMPLE)} items, {len(tags)} passages, {failures} format failures, "
          f"{chat[name]['seconds']:.0f} seconds")  # fmt: skip
    if name == "local chat model":
        said = tags.assign(path=tags["subcategory"].fillna("format failure"))
        print("most common answers:", said["path"].value_counts().head(3).to_dict())

# %% [markdown]
# ### Accuracy next to cost
#
# Every channel that ran is scored on the test share, or on the sample for the chat
# channels, next to the n-gram channel on the same sample. The majority row always
# answers the most common node in the training half. Cost is in US dollars per 1,000
# items, from what a service reports; the local channels spend no money, and the
# n-gram channel's cost is its labeled items instead. Seconds per 1,000 items count
# tagging only, not training.


# %%
def row(name, items, ids, labels=0):
    found = score.tagging(items, truth, ids)
    main = items[items["rank"] == 0]
    cost = main["cost"].sum() / len(ids) * 1000 if main["cost"].notna().all() else None
    seconds = main["seconds"].sum() / len(ids) * 1000
    return {"channel": name, "items": found["items"], "labeled items": labels,
            **{k: found[k] for k in ("theme", "category", "subcategory", "path", "overreach",
                                     "second issue found")},
            "$ per 1,000 items": cost, "seconds per 1,000 items": seconds}  # fmt: skip


base = score.majority(truth, set(shares["train"]), shares["test"])
table = [{"channel": f"majority ({base['guess']})", "items": base["items"],
          **{k: base[k] for k in ("theme", "category", "subcategory", "path")}}]  # fmt: skip
table.append(row("word and character n-grams", ngram["items"], shares["test"], len(pool)))
in_sample = ngram["items"][ngram["items"]["target_id"].isin(SAMPLE)]
table.append(row("word and character n-grams, sample", in_sample, SAMPLE, len(pool)))
for name, found in chat.items():
    table.append(row(f"{name}, sample", found["items"], SAMPLE))
comparison = pd.DataFrame(table).set_index("channel")
comparison.round(3)

# %%
by_source = pd.DataFrame({
    "test items": pd.Series([sources[item] for item in shares["test"]]).value_counts(),
    "path accuracy": pd.Series(ngram["measures"]["by source"]),
})  # fmt: skip
print("n-gram channel, on the test share by source type:")
print(by_source.round(3).to_string())

# %% [markdown]
# ### A cascade from the n-gram channel to the chat model
#
# An item goes to the costlier channel when the n-gram channel's confidence in its main
# subcategory is under a threshold. With no keys, the costlier channel is the local
# chat model on the sample; the same `tag.cascade` call takes a keyed channel's roll-up
# when one has run.

# %%
if "local chat model" in chat:
    rows = []
    for threshold in (0.0, 0.3, 0.5, 0.7, 0.9, 1.01):
        mixed = tag.cascade(in_sample, chat["local chat model"]["items"], threshold)
        sent = mixed.loc[mixed["rank"] == 0, "escalated"].mean()
        rows.append({"threshold": threshold, "share escalated": sent,
                     "path accuracy": score.tagging(mixed, truth, SAMPLE)["path"]})  # fmt: skip
    display(pd.DataFrame(rows).set_index("threshold").round(3))
else:
    print("cascade not run, because the local chat model did not run")

# %% [markdown]
# ### The n-gram channel's worst confusions
#
# The most common pairs of true and tagged subcategory among test items whose text
# names a subcategory, with every label:

# %%
main = ngram["items"][ngram["items"]["rank"] == 0].set_index("target_id")
pairs = []
for item in shares["test"]:
    true = score.true_path(truth[item])
    said = main.loc[item, "subcategory"]
    if len(true) == 3 and isinstance(said, str) and said != true[2]:
        pairs.append((true[1], true[2], said))
confusions = pd.Series(pairs).value_counts().head(8)
confusions.index = [f"{c}: {t} tagged as {s}" for c, t, s in confusions.index]
print(f"wrong subcategories among test items: {len(pairs):,}")
print(confusions.to_string())
print(f"\nstage 3 ran in {time.perf_counter() - stage_3_started:.0f} seconds")

# %% [markdown]
# ## Step 9: a taxonomy found in the text, and flags that correct it
#
# Stage 3 was handed the generator's own taxonomy. Stage 4 finds one with no labels and
# no hosted model. `taxonomies.discover` reads only the text of the passages the cue
# rules mark as signal. It weighs words with TF-IDF, clusters the passages into fine
# nodes with k-means, and joins the fine nodes into categories and themes with Ward
# linkage. How many nodes to look for is a fixed rule on the number of passages, not a
# choice made by looking at the answers. The tenth of passages that sit farthest from
# their node go to "other", and "other" is clustered again to propose new nodes.
#
# Each node is named from its top terms. A `namer` argument is the place for a chat
# model to write better names later. Every node gets an id that it keeps in a later
# version while at least half of its members stay the same, and each version is stored
# with its nodes, its lineage, and its passages' nodes.

# %%
stage_4_started = time.perf_counter()
rules_passages = passages["rules"]
cue_marks = signal.rule_scores([p["text"] for p in rules_passages])
signal_passages = [p for p, mark in zip(rules_passages, cue_marks, strict=True) if mark >= 0.5]
discovered = taxonomies.discover(signal_passages, seed=settings.SEED)
taxonomies.save(STORE, discovered, note="found in the text")
print(f"{len(signal_passages):,} of {len(rules_passages):,} passages marked as signal by the "
      f"cue rules; sizes looked for (themes, categories, fine nodes): "
      f"{tuple(discovered.settings['sizes'])}")  # fmt: skip
print(f"{(discovered.assignment['theme'].isna()).sum():,} passages in 'other'; "
      f"{len(discovered.proposals)} new nodes proposed from 'other'")  # fmt: skip
display(discovered.nodes[discovered.nodes["level"] == "theme"][["node_id", "name", "size"]])

# %% [markdown]
# ### How well the found tree matches the true one
#
# Only the scorer reads the truth. It looks at passages that hold a true signal
# sentence of an item with one issue, and that the tree did not put in "other". Purity
# is the share of those passages whose node's most common true node is their own. The
# adjusted Rand index is 0 for a match no better than chance and 1 for a perfect one.
# "True nodes found" counts the true nodes that are the most common one in at least one
# found node.

# %%
match = score.discovery(discovered.assignment, rules_passages, truth)
missed = score.never_found(discovered.assignment, rules_passages, truth)
print(f"true subcategories never found: {len(missed)} of "
      f"{match.loc['subcategory', 'true nodes']}")  # fmt: skip
print("for example:", ", ".join(missed[:8]))
match.round(3)

# %% [markdown]
# A tree that changes a lot with the random seed, or with one more month of data, would
# make tags and flags hard to keep. The cell below runs the same method with two other
# seeds, and on the first eleven months before adding the twelfth, and compares the
# assignments with the adjusted Rand index.

# %%
stability = {f"seed {seed}": score.agreement(discovered.assignment, taxonomies.discover(
    signal_passages, seed=seed).assignment) for seed in (1, 2)}  # fmt: skip
created = {d["id"]: d["created_at"] for d in documents}
month_cut = sorted(created.values())[int(len(created) * 11 / 12)]
first_months = taxonomies.discover(
    [p for p in signal_passages if created[p["document_id"]] < month_cut], seed=settings.SEED
)
with_month = taxonomies.discover(signal_passages, seed=settings.SEED, previous=first_months,
                                 version="with a twelfth month")  # fmt: skip
stability["a twelfth month added"] = score.agreement(first_months.assignment,
                                                     with_month.assignment)  # fmt: skip
kept_ids = set(first_months.nodes["node_id"]) & set(with_month.nodes["node_id"])
print(f"node ids kept when the twelfth month is added: {len(kept_ids)} of "
      f"{len(first_months.nodes)}")  # fmt: skip
pd.DataFrame(stability).T.round(3)

# %% [markdown]
# ### Tagging with no true labels
#
# The cluster assignments are the first labels: the n-gram channel from stage 3 is
# trained on the training half's passages with their cluster paths, and tags the test
# share. With no true labels there are no thresholds to tune, so the roll-up keeps every
# path. To score it, the scorer gives each found node the true node most common among
# its training passages, and the item's path is read in those true names.

# %%
NO_CUT = {"category": 0.0, "subcategory": 0.0, "second": 1.01}
found_paths = discovered.paths()
found_tree = discovered.for_tagging()
meaning = score.node_meaning(discovered.assignment, rules_passages, truth, shares["train"])
train_passages = [p for p in rules_passages if split[p["document_id"]] == "train"]
test_passages = [p for p in rules_passages if split[p["document_id"]] == "test"]


def train_and_tag(fixed, tree=discovered):
    """Fit the n-gram channel on cluster labels and corrections; return test item tags."""
    rows = flagging.training_rows(train_passages, tree.paths(), fixed)
    channel = tag.NgramChannel(seed=settings.SEED).fit(*rows)
    tags = pd.DataFrame(channel.tag(test_passages, tree.for_tagging()))
    return channel, tag.roll_up(test_passages, tags, shares["test"], NO_CUT)


def in_truth(item_tags, names=meaning):
    """Return the scorer's measures for item tags read in true names."""
    return score.tagging(score.in_true_names(item_tags, names), truth, shares["test"], sources)


majority_base = score.majority(truth, set(shares["train"]), shares["test"])
unlabeled_channel, unlabeled = train_and_tag({})
unlabeled_measures = in_truth(unlabeled)
levels = ["theme", "category", "subcategory", "path"]
versus = pd.DataFrame({
    "majority": {k: majority_base[k] for k in levels},
    "n-gram, no true labels (stage 4)": {k: unlabeled_measures[k] for k in levels},
    f"n-gram, {len(shares['train']):,} items drawn for labels (stage 3)":
        {k: ngram["measures"][k] for k in levels},
}).T  # fmt: skip
versus.round(3)

# %% [markdown]
# ### Flags
#
# A flag says an item's tag is wrong. It may name the right node or ask for a new one,
# and it is stored with who made it, when, the taxonomy version, and the node it
# disputes. The latest flag with a correction wins for its item, in later runs and in
# later versions made from that one, mapped through each merge and split. Corrections become training examples weighted five times a cluster label,
# and the 20 items most like a flagged one are queued to be tagged again.
#
# Here the flags come from a simulated person, who reads the truth. The person goes
# through training items in a random order and flags each one whose main subcategory,
# in true names, is wrong. The correction is the found node that holds most of the true
# subcategory's passages, or a request for a new node named after it when no found node
# means it. One correction in ten names a random node instead, as people make mistakes
# too.
#
# The curve compares three ways to use the same effort, at each number of flags:
#
# * **flags, retrain**: train again on the cluster labels plus the corrections.
# * **random labels, retrain**: as many correct labels as there are corrections, on
#   items drawn at random rather than on items found wrong. None of these is wrong,
#   while one flag correction in ten is, so the comparison favors the random labels.
# * **flags, re-tag queue only**: keep every tag, and replace only the tags of items in
#   the re-tag queue with the retrained channel's.

# %%
FLAG_COUNTS = [count for count in (0, 25, 100, 400, 1_600) if count <= settings.pick(40, 1_600)]
pool_tags = pd.DataFrame(unlabeled_channel.tag(train_passages, found_tree))
pool_items = tag.roll_up(train_passages, pool_tags, shares["train"], NO_CUT)
home = score.homes(discovered.assignment, rules_passages, truth, shares["train"])
simulated = score.simulate_flags(pool_items, truth, meaning, home, shares["train"],
                                 max(FLAG_COUNTS), seed=settings.SEED)  # fmt: skip
print(
    f"{len(simulated):,} simulated flags: {sum(f['correct'] is not None for f in simulated):,} "
    f"name a node, {sum(f['new_name'] is not None for f in simulated):,} ask for a new one"
)
labelable = [item for item in pool if len(score.true_path(truth[item])) == 3
             and score.true_path(truth[item])[2] in home]  # fmt: skip
item_ids, item_matrix = flagging.item_vectors(rules_passages)
self_correction, stored = [], 0
for count in FLAG_COUNTS:
    for made_flag in simulated[stored:count]:
        flag_id = flagging.flag(STORE, made_flag["item_id"], discovered.version,
                                made_flag["disputed"], made_flag["correct"],
                                made_flag["new_name"], who="simulated person",
                                source="simulated")  # fmt: skip
        flagging.queue_similar(STORE, flag_id, made_flag["item_id"], item_ids, item_matrix)
    stored = min(count, len(simulated))
    fixed = {item: discovered.path_of(node)
             for item, node in flagging.corrections(STORE, discovered.version).items()}  # fmt: skip
    random_fixed = {item: discovered.path_of(home[score.true_path(truth[item])[2]])
                    for item in labelable[: len(fixed)]}  # fmt: skip
    flagged_items = train_and_tag(fixed)[1] if fixed else unlabeled
    random_items = train_and_tag(random_fixed)[1] if random_fixed else unlabeled
    queued = set(flagging.pending(STORE)) & set(shares["test"])
    queue_only = pd.concat([unlabeled[~unlabeled["target_id"].isin(queued)],
                            flagged_items[flagged_items["target_id"].isin(queued)]])  # fmt: skip
    self_correction.append({
        "flags": stored, "with a correction": len(fixed), "test items queued": len(queued),
        **{f"{name}, {level}": in_truth(items)[level]
           for name, items in (("flags, retrain", flagged_items),
                               ("random labels, retrain", random_items),
                               ("flags, re-tag queue only", queue_only))
           for level in ("subcategory", "path")},
    })  # fmt: skip
self_correction = pd.DataFrame(self_correction).set_index("flags")
self_correction.round(3)

# %%
fig, ax = plt.subplots(figsize=(6, 3.5))
steps = range(len(self_correction))
for name in ("flags, retrain", "random labels, retrain", "flags, re-tag queue only"):
    ax.plot(steps, self_correction[f"{name}, subcategory"], marker="o", label=name)
ax.set_xticks(list(steps), [f"{count:,}" for count in self_correction.index])
ax.set_xlabel("flags, or random labels")
ax.set_ylabel("test subcategory accuracy")
ax.set_ylim(0, 1)
ax.set_title("Self-correction: accuracy against effort")
ax.legend()
plt.show()

# %% [markdown]
# ### Proposals, and a new version
#
# A node with three or more corrected flags is proposed for a merge, when two thirds of
# its corrections name one other node, or for a split. A new node name asked for three
# or more times is proposed as a new node. Proposals are applied as a new version, never
# in place, and every correction is mapped forward to it. The cell below applies every
# proposal as one version, and, from the first version again, only the new nodes as
# another, then trains on each.

# %%
proposals = flagging.propose(STORE, discovered.version, min_flags=3)
print("pending proposals:", proposals["kind"].value_counts().to_dict())
after = []
for name, kinds in (("every merge, split, and new node", {"merge", "split", "new node"}),
                    ("new nodes only", {"new node"})):  # fmt: skip
    chosen_ids = [int(i) for i in proposals[proposals["kind"].isin(kinds)]["id"]]
    if not chosen_ids:
        continue
    tree = flagging.apply_proposals(STORE, chosen_ids, discovered, rules_passages,
                                    f"v{len(taxonomies.versions(STORE)) + 1}")  # fmt: skip
    fixed = {item: tree.path_of(node)
             for item, node in flagging.corrections(STORE, tree.version, tree).items()}  # fmt: skip
    names = score.node_meaning(tree.assignment, rules_passages, truth, shares["train"])
    measures = in_truth(train_and_tag(fixed, tree)[1], names)
    after.append({"applied": name, "version": tree.version, "nodes": len(tree.nodes),
                  "corrections carried": len(fixed), "subcategory": measures["subcategory"],
                  "path": measures["path"]})  # fmt: skip
display(taxonomies.versions(STORE))
pd.DataFrame(after).set_index("applied").round(3) if after else print("no proposals applied")

# %%
print(f"stage 4 ran in {time.perf_counter() - stage_4_started:.0f} seconds")

# %% [markdown]
# ## Step 10: context packs, small enough for a person or a language model
#
# Stage 5 serves what the store knows in a bounded form. It builds on the stage 3 tags,
# the supplied taxonomy and the n-gram channel trained on every label. The taxonomy
# found in stage 4 is too weak to answer questions with. `context.load` takes
# the tagging run and its taxonomy as arguments, so a better found taxonomy can be
# swapped in later.
#
# The stage 3 run tagged the validation and test shares. Running the same channel again
# resumes that run and tags the training half too, so every item has tags. Training
# items were labeled for the channel, so their tags are likely better than the rest.
# The store also gets the product's releases, for questions such as "since the last
# release", and the cue rules' marks on the `rules` passages, so a pack can prefer
# passages that state something.

# %%
stage_5_started = time.perf_counter()
store.add_releases(STORE, readers.read_releases(made["exports"]))
store.add_marks(STORE, signal.RULES_NAME, signal.RULES_VERSION,
                dict(zip([p["id"] for p in rules_passages], cue_marks, strict=True)))  # fmt: skip
every_item = sorted({doc["id"] for doc in documents})
run_all, all_tags, newly = tag.run(STORE, ngram["channel"], rules_passages, taxonomy, "rules")
all_items = tag.roll_up(rules_passages, all_tags, every_item, ngram["thresholds"])
item_run = tag.save_roll_up(STORE, run_all, all_items, ngram["thresholds"], taxonomy, "rules")
print(f"stage 3 run {run_all}: {newly:,} more passages tagged; item run {item_run}")
known = context.load(STORE, item_run, taxonomy)
topics = context.topic_index(known)
print(f"{len(known.items):,} items, {len(known.passages):,} passages, "
      f"{len(known.releases)} releases")  # fmt: skip

# %% [markdown]
# ### Summary tables
#
# `context.summarize` returns small tables for any filters: counts by node and their
# change from the period before, counts by source type and customer segment, and help
# desk measures from the tickets' own fields. Here, support tickets:

# %%
tables = context.summarize(known, context.Filters(source_types=("support ticket",)))
for name, table in tables.items():
    print(name)
    display(table.head(6))

# %% [markdown]
# ### From a question to a pack
#
# `context.parse` reads a question with a few fixed phrases ("since the last release",
# "sales demos", "slow to resolve", "enterprise customers", "problems", "requests")
# and picks a topic from the words left over: a node whose name they cover, or the node
# most like them by TF-IDF over names, definitions, and passages. It says which words it
# ignored. No chat model is used; `context_pack` takes the parser as its `reader`
# argument, the place for a chat model to do this step later.
#
# The pack states the question, how it was read, the filters, how many items matched,
# and what it leaves out. Then come the top nodes with counts and their split between
# the first and second half of the period, each with a few cleaned passages. Passages
# marked as signal come first, near duplicates are dropped, and quotes rotate across
# sources and customers. Contact details in quotes are masked.

# %%
reader = partial(context.parse, index=topics)
example = context.context_pack(known, score.QUESTIONS[0][0], 600, reader=reader)
print(example.text)
print(f"\n{example.tokens} rough tokens, budget {example.budget}")

# %% [markdown]
# ### What a question costs
#
# The same question costs far more as raw documents or as every cleaned passage of the
# matching items. Rough tokens are about four characters each, as stored on passages.

# %%
BUDGETS = (300, 600, 1_200)
token_rows = []
for question, _ in score.QUESTIONS[:4]:
    reading = reader(question, known)
    matched = context.apply(known, reading.filters).index
    row = {"question": question, "items matched": len(matched),
           **context.costs(known, STORE, matched)}  # fmt: skip
    for budget in BUDGETS:
        row[f"pack, budget {budget:,}"] = context.context_pack(known, question, budget,
                                                               reader=reader).tokens  # fmt: skip
    token_rows.append(row)
token_costs = pd.DataFrame(token_rows).set_index("question")
token_costs

# %% [markdown]
# ### Questions with known answers
#
# Each question below comes with the scorer's own reading of it in the truth's terms;
# the parser never sees that reading. For each, the scorer takes the three true
# subcategories most often raised by the items the question is about. A pack scores
# the number of those it lists among its top nodes. The baseline is a pack of the most
# recent passages, cut to the same budget, whose nodes are the tags of the items it
# quotes. A second baseline ignores the question: it lists the nodes most common over
# all items, as many as the pack lists. The last question cannot be read on purpose: the pack should say it ignored
# the words, and it has no right answer.

# %%
answers = {question: score.expected_nodes(reading, truth, documents,
                                          readers.read_releases(made["exports"]))
           for question, reading in score.QUESTIONS}  # fmt: skip
overall = list(context.node_counts(known.items).index)
question_rows = []
for budget in BUDGETS:
    baseline = context.recent_pack(known, budget)
    for question, _ in score.QUESTIONS:
        pack = context.context_pack(known, question, budget, reader=reader)
        mine = score.pack_scores(pack.nodes, answers[question], pack.tokens, budget)
        theirs = score.pack_scores(baseline.nodes, answers[question], baseline.tokens, budget)
        common = score.pack_scores(overall[: len(pack.nodes)], answers[question], 0, budget)
        question_rows.append({
            "budget": budget, "question": question, "expected": len(answers[question]),
            "pack found": mine["expected found"], "baseline found": theirs["expected found"],
            "most common found": common["expected found"],
            "pack first found": mine["first found"],
            "baseline first found": theirs["first found"],
            "pack within budget": mine["within budget"],
            "baseline within budget": theirs["within budget"],
            "ignored": ", ".join(pack.reading.ignored), "pack nodes": ", ".join(pack.nodes),
            "answer": ", ".join(answers[question]),
        })  # fmt: skip
question_scores = pd.DataFrame(question_rows)
by_budget = question_scores.groupby("budget")[
    ["expected", "pack found", "baseline found", "most common found", "pack first found",
     "baseline first found", "pack within budget", "baseline within budget"]
].sum()  # fmt: skip
by_budget

# %%
at_600 = question_scores[question_scores["budget"] == 600].set_index("question")
at_600[["answer", "pack nodes", "pack found", "baseline found", "most common found", "ignored"]]

# %% [markdown]
# The misses at the middle budget, read one by one:

# %%
for question, row in at_600.iterrows():
    if row["expected"] and row["pack found"] < row["expected"]:
        missing = set(row["answer"].split(", ")) - set(row["pack nodes"].split(", "))
        print(f"{question}\n  missed: {', '.join(sorted(missing))}")
    if row["ignored"]:
        print(f"{question}\n  ignored: {row['ignored']}")
print(f"\nstage 5 ran in {time.perf_counter() - stage_5_started:.0f} seconds")

# %% [markdown]
# ## Findings
#
# The numbers below come from the full run, the executed notebook in this folder, which
# makes the default 10,000 items. They describe invented data and say nothing about real
# feedback.
#
# * **The world loads end to end.** Six readers turn 10,084 items into 52,849 segments
#   in one SQLite file of 15.3 MB, and every item in the truth file is found in the
#   store. There are a few more items than the 10,000 asked for, because a chat reply
#   posted outside its thread becomes an item of its own.
# * **Lengths have the long tail they should.** Survey comments are a sentence or none,
#   while calls run to one or two thousand characters and interviews to around eleven
#   thousand, most of which are not about any issue.
# * **The planted spikes show.** In the three weeks after its release, the timeline
#   zoom issue comes up 15.3 times a week, against 1.0 in other weeks, and the offline
#   edits issue 10.7 times, against 0.9.
# * **The invented text is now hard on purpose, and the stage 2 rules show it.** They
#   ran unchanged. With every rule, they remove 83.6% of planted noise pieces from
#   tickets but only 51.8% from the board, 38.3% from interviews, and 46.0% from survey
#   answers, and they keep 92.3% of true signal sentences in tickets, 87.6% in
#   interviews, and 74.6% in calls.
# * **What now fails, and why.**
#   * Signal spoken by staff is lost with their turns. Dropping agent, host, and
#     interviewer turns removes restatements such as "Just to confirm, ...?": all 190
#     signal sentences lost from calls, 255 of 270 from interviews, and 311 of 545
#     from tickets.
#   * Signal in a forwarded quote is lost with the quoted-reply rule: 120 more
#     sentences in tickets.
#   * The repeated-sentence rule removes 90 signal sentences from the board, where
#     many people ask for the same thing in the same words.
#   * Noise that looks like signal stays. No rule removes a feature named with praise,
#     a how-to question, or a problem mentioned as already fixed, so all 1,736 such
#     mentions in tickets stay, as do 3,639 of 3,776 in interviews.
#   * Hand-typed sign-offs stay, with no closing line or with a short one such as
#     "Thx," that the sign-off rule does not know: 492 of 2,368 signatures in
#     tickets.
#   * The masking rule takes log timestamps for phone numbers.
# * **Most tokens are still noise in the long sources.** Calls keep 25.9% of their
#   tokens, interviews 40.9%, and tickets 44.0%, while survey answers keep 98.0%.
# * **The near-duplicate rule finds few duplicates.** It found 18 of 163 planted
#   duplicate tickets and none of 41 board posts, and it flagged 8 survey answers that are
#   not duplicates.
# * **Cue rules are useful but clearly imperfect; the passage classifier is not
#   tested hard.** 82.5% of `rules` passages hold a signal sentence, against 55.0% of
#   `layout rules` passages. On held-out `layout rules` passages, the cue rules have
#   precision 0.860 and recall 0.730. The TF-IDF classifier has precision 0.996 and
#   recall 0.990, and recall 0.989 on the 9,199 held-out passages with unseen text.
#   Its signal and noise still come from a few hundred templates, and it trains on a
#   labeled share drawn from the same templates.
# * **Word counts name most subcategories, but not all.** A plain TF-IDF model reaches
#   0.821 accuracy on the true subcategory, against 0.157 for always guessing the most
#   common one. Category accuracy is 0.859 and theme accuracy 0.876. Another 300 items
#   are true only at theme level and 715 only at category level.
# * **Stage 3 ran two of its four channels.** The decisions model and the hosted chat
#   model need keys, which this build did not have, so they have not been run and add
#   no numbers. Their code is in place and passes tests against stand-in services, but
#   it has not been run against a real one.
# * **Word and character n-grams tag well when they have labels.** With every one of
#   the 5,088 training items drawn for labels, the n-gram channel's main path is right at theme
#   level for 0.950 of test items, at category level for 0.934, and at subcategory level
#   for 0.935, against 0.242, 0.197, and 0.160 for always answering the most common
#   node. The whole path, cut at the depth the text supports, is right for 0.913.
# * **Its cost is the labels.** Path accuracy is 0.461 with 100 labeled items, 0.637
#   with 300, 0.806 with 1,000, 0.897 with 3,000, and 0.913 with 5,088. These are items
#   drawn for labels; those with two issues or no passage are left out of training, as
#   the runs table shows. Tagging takes about two seconds per 1,000 items, and spends no
#   money.
# * **It goes too deep on vague items, and finds half the second issues.** Of the test
#   items whose text supports only a theme or a category, 0.292 get a deeper path.
#   Among items with two issues, the second one is among the paths for 0.513.
# * **Sales calls are the hardest source.** Path accuracy is 0.633 on calls, 0.871 on
#   tickets, and 0.982 on survey answers, in line with what cleaning loses from calls.
# * **Its most common confusions are small.** Of 111 wrong subcategories, the most common
#   wrong answer is charts: for time tracking 4 times, and for dashboard sharing, tool
#   migration, and data loss twice each. Real-time updates are tagged as calendar sync 4
#   times. The counts are small, so these are examples to read, not a pattern.
# * **The small local chat model does badly, as expected.** On a sample of 30 test
#   items, 34 of its 52 answers are not a pair from the taxonomy, and every other answer
#   is card drag, the first subcategory in the list. It is right on 0.233 of the sample:
#   the 7 of 30 items that cleaning left with no passage, which every channel tags
#   "other". It takes several seconds per passage on a CPU.
# * **The found taxonomy matches the true one poorly, worst at the top.** The tree
#   has 7 themes, 21 categories, and 64 fine nodes, 61 of which hold scored passages,
#   against 6 true themes in the items scored, 18 categories, and 54 subcategories. Purity is 0.455 at theme
#   level, 0.660 at category level, and 0.711 at fine level, with adjusted Rand index
#   0.051, 0.315, and 0.285. The themes are close to chance. One theme, named "last /
#   api / every", holds 3,239 passages, and its top terms are about how people write,
#   not what they write about. The fine nodes are better, but 32 of 54 true
#   subcategories are not the most common one in any fine node.
# * **The fine nodes are steadier than the themes.** Against two other seeds, the
#   adjusted Rand index is 0.862 and 0.846 at fine level, but 0.341 and 0.266 at theme
#   level. Adding a twelfth month to the first eleven keeps 62 of 87 node ids.
# * **Tagging with no true labels is far below tagging with them.** Trained on the
#   cluster labels, the n-gram channel's path is right for 0.372 of test items and its
#   subcategory for 0.253, read in true names. With 5,088 items drawn for labels in
#   stage 3 it was 0.913 and 0.935. Both beat always answering the most common node,
#   at 0.194 and 0.160.
# * **Self-correction fixed little, and no more than random labels.** With 1,600
#   simulated flags, 1,079 of them naming a node, retraining lifts subcategory
#   accuracy from 0.253 to 0.281 and path accuracy from 0.372 to 0.391. As many
#   correct labels as there are corrections, 1,079, on random items give 0.279 and
#   0.390, so flag-driven re-tagging did not beat plain retraining here, even though
#   one flag correction in ten is wrong and the random labels never are. With 25, 100, and 400 flags,
#   subcategory accuracy is 0.255, 0.260, and 0.263. Replacing only the queued items'
#   tags gives 0.275.
# * **What the flags did not fix.** A correction can only point at a node that
#   exists, and most true subcategories have none, so 521 of the 1,600 flags ask for
#   a new node instead. Applying the 29 new nodes they propose leaves subcategory
#   accuracy at 0.281. Applying every proposal, with the splits and merges too, goes
#   with lower accuracy, 0.266.
# * **The cascade to the local model only loses accuracy.** Sending the n-gram channel's
#   unsure items to the local model lowers path accuracy on the sample from 0.933 to
#   0.833 when 0.133 of items are sent, and to 0.233 when all are. A cascade is worth
#   testing again with a keyed channel.
# * **Packs list most expected nodes, in a world where most questions share an answer.**
#   At a budget of 600 rough tokens, the packs list 44 of the 45 expected nodes for the
#   15 readable questions, and the most common one for all 15. A pack of the most
#   recent passages lists 16, and the nodes most common over all items, which ignore
#   the question, list 38. Charts, data loss, and invoice details are the answer to 10
#   of the 15 questions; the questions whose topic narrows the items, billing on the
#   free plan, exports, and dashboards, are where the packs and the most common nodes
#   differ most. At 300 tokens the packs list 26, at 1,200 they list 44, and every
#   pack stays within its budget.
# * **The one miss and the ignored words.** For requests in sales demos the pack lists
#   PDF export and rate limits but not data loss. The parser ignored "feature", "cut",
#   and "volume" in the question about repeated support issues, "team" in internal
#   chat, and "raise" for phone tickets, and the packs say so. The question about the
#   weather in Lisbon cannot be read: its pack says it ignored both words and shows
#   every item.
# * **Packs are small next to the text they stand for.** For the pain points since the
#   last release, 343 items match: 48,380 rough tokens as raw documents and 22,689 as
#   cleaned passages, against 453 for the pack at a budget of 600. For the support
#   tickets handled repeatedly, 4,500 items match: 449,535 tokens raw and 197,680
#   cleaned, against 559 for the pack.
#
# **Limits:** the text comes from phrase banks and templates. It is harder than before,
# but still more regular than what people write. A hosted language model could rewrite
# it to be less regular; that has not been tried. The rules were written by reading the
# earlier, easier exports and were not changed for this data, on purpose. The invented
# data plants no decisions, so marking is scored on problems and requests only. The few
# messages in other languages cannot be read by any method here, and their truth names
# only a theme or a category. The taxonomy given to the channels is the generator's
# own, so stage 3 measures tagging with a perfect list of nodes; a list found from the
# text would be harder. The n-gram channel learns from the same templates it is tested
# on, which likely makes its scores higher than they would be on real feedback. The chat
# sample is 30 items, so its numbers move a lot from sample to sample. In stage 4, the
# simulated person reads the truth and is right nine times in ten, which real people
# may not be; their corrections are scored by a scorer that names each found node by
# its most common true node, which flatters a node that mixes several. The sizes of
# the tree come from a fixed rule, and other sizes or methods were not tried here. In
# stage 5, half the items were labeled to train the tagger, so their tags are likely
# better than real tags would be; the questions were written by the same hand as the
# parser's phrases, so the parser reads them better than it would read questions from
# other people; and a pack is scored only on which nodes it lists, not on whether its
# quotes are the best ones.
#
# ## What comes next
#
# The five planned stages are built. None of these is, and each would be worth adding
# only when a need shows:
#
# * Embeddings for topics, when questions use words the feedback does not, such as
#   "flaky" for "keeps logging me out". The TF-IDF topic step cannot match those.
# * A vector database, only once the store is too big to compare every passage in
#   memory; tens of thousands of passages are not.
# * A knowledge graph, if questions start to follow links between customers, tickets,
#   and releases that filters cannot express.
# * A chat model reading the question, through the `reader` argument, when the phrase
#   rules ignore too much of what people ask.
#
# The found taxonomy needs better node names and a better top level; a chat model with a
# key could write the names through the `namer` argument, which has not been tried.
#
# Running the decisions model and a hosted chat model needs keys; the code for both is
# in place.
#
# A language model channel for marking passages, and a meaning-based near-duplicate
# check, are not built either; the store already has room for their results.
#
# ## Reuse
#
# * Functions: `dskit.feedback.synth.generate`, `dskit.feedback.readers.read_all`,
#   `dskit.feedback.store.load`, `add_passages`, `add_marks`, and `query`,
#   `dskit.feedback.clean.passages`, `dskit.feedback.signal.rule_scores` and
#   `TfidfMarker`, `dskit.feedback.tag` (`write_taxonomy`, `NgramChannel`,
#   `ChatChannel`, `DecisionsChannel`, `run`, `roll_up`, `cascade`),
#   `dskit.feedback.taxonomy` (`discover`, `save`, `load`, `versions`),
#   `dskit.feedback.flags` (`flag`, `corrections`, `training_rows`, `queue_similar`,
#   `propose`, `apply_proposals`), `dskit.feedback.browse`, `dskit.feedback.context`
#   (`load`, `Filters`, `summarize`, `parse`, `context_pack`, `recent_pack`, `costs`),
#   and `dskit.feedback.score`.
# * App page: Feedback flags browses a small invented world and writes flags to its
#   store.
# * Expect all of them to change as the later stages are built.
