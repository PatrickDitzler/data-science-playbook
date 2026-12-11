# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Feedback context pipeline, stage 1: an invented world of feedback, read into one store
#
# This notebook is an experiment and a work in progress. Its code, file formats, and
# store schema may change without notice, and every number in it comes from invented
# data, not from real customers.
#
# What works today: a seeded generator that invents feedback from six made-up tools,
# with planted noise and a hidden truth file; one reader per tool; and one SQLite store.
#
# What is not built yet: cleaning and splitting into passages, tagging by several
# methods and comparing them, an automatic taxonomy with flagging and correction, and
# small context packs for a language model.
#
# The aim of the whole experiment: take feedback from many tools, put it in one format,
# tag it, and hand a language model a small, well-chosen pack of it, so a product team
# gets the context it needs without filling the model's context window. This first stage
# only makes the data and loads it. No model is fit, so there is no baseline yet; the
# tagging comparison comes in a later stage.
#
# The steps:
#
# 1. Invent a company, its customers, and six tools' exports, and keep the truth apart.
# 2. Read every export into common records, and store them in one SQLite file.
# 3. Look at what was loaded: items per source, lengths, touches per ticket, and the
#    true themes over time.
# 4. Read a few raw items, to see the noise a later stage must clean.

# %%
import json
import shutil
import time

import matplotlib.pyplot as plt
import pandas as pd

from dskit import settings
from dskit.feedback import readers, store, synth

pd.set_option("display.max_colwidth", 100)

OUT = settings.OUTPUT_DIR / "feedback_context"
WORLD = OUT / "world"
STORE = OUT / "store.sqlite"
# FAST mode makes a few hundred items; the full build makes the default 10,000.
N_ITEMS = settings.pick(300, 10_000)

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
# around ten thousand. Most of those characters are not about an issue at all, which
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
# ## Findings
#
# The numbers below come from the full run, the executed notebook in this folder, which
# makes the default 10,000 items. They describe invented data and say nothing about real
# feedback.
#
# * **The world loads end to end.** Six readers turn 10,000 items into 51,175 segments
#   in one SQLite file of 14.4 MB, and every item in the truth file is found in the
#   store.
# * **Lengths have the long tail they should.** Survey comments are a sentence or none,
#   while calls run to one or two thousand characters and interviews to around ten
#   thousand, most of which are not about any issue.
# * **The planted spikes show.** In the three weeks after its release, the timeline
#   zoom issue comes up 14.7 times a week, against 0.8 in other weeks, and the offline
#   edits issue 9.7 times, against 0.9.
#
# **Limits:** the text comes from phrase banks and templates. It is far more regular
# than what people write, so any score a later stage gets on it will be higher than on
# real feedback. A rewrite pass by a hosted language model could make it less regular;
# that has not been tried.
#
# ## What comes next
#
# None of these is built yet, and each will be its own stage:
#
# 1. Cleaning and splitting: per-source rules, passages, and a cheap step that marks
#    passages stating a problem, a request, or a decision, scored against the planted
#    noise.
# 2. Tagging by several methods, from word counts to language models, compared on cost,
#    time, and accuracy against the truth.
# 3. An automatic taxonomy, flagging of wrong tags, and correction.
# 4. Context packs: a small, budgeted set of counts, trends, and quotes with links for a
#    language model to read.
#
# ## Reuse
#
# * Functions: `dskit.feedback.synth.generate`, `dskit.feedback.readers.read_all`,
#   `dskit.feedback.store.load` and `query`.
# * Expect all three to change as the later stages are built.
