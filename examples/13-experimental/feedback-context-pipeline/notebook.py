# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Feedback context pipeline, stages 1 and 2: invented feedback, read, cleaned, and split
#
# This notebook is an experiment and a work in progress. Its code, file formats, and
# store schema may change without notice, and every number in it comes from invented
# data, not from real customers.
#
# What works today: a seeded generator that invents feedback from six made-up tools,
# with planted noise and a hidden truth file; one reader per tool; one SQLite store;
# cleaning rules per source type; splitting into passages; a cheap step that marks
# passages that state something; and measures of all three against the planted truth.
#
# What is not built yet: tagging by several methods and comparing them, an automatic
# taxonomy with flagging and correction, small context packs for a language model, and
# a language model channel for marking passages.
#
# The aim of the whole experiment: take feedback from many tools, put it in one format,
# tag it, and hand a language model a small, well-chosen pack of it, so a product team
# gets the context it needs without filling the model's context window. Stage 1 makes
# the data and loads it. Stage 2 cleans it, splits it into passages, and marks the
# passages worth tagging, with cue rules as the baseline for a small classifier. Tagging
# itself comes in a later stage.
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

# %%
import hashlib
import json
import shutil
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dskit import settings
from dskit.feedback import clean, readers, score, signal, store, synth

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
# Passages the markers disagree on, from the held-out share, with their true label:

# %%
held = [i for i, p in enumerate(found) if p["document_id"] in held_out]
split = [i for i in held if (marks["cue rules"][i] >= 0.5) != (marks["tf-idf logistic"][i] >= 0.5)]
print(f"held-out passages the markers disagree on: {len(split):,} of {len(held):,}")
for i in split[:6]:
    print(f"[true {true[i]} | rules {marks['cue rules'][i]:.0f} | model "
          f"{marks['tf-idf logistic'][i]:.2f}] {texts[i][:160]!r}")  # fmt: skip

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
# * **Cleaning removes most of the planted noise and almost no signal.** With every
#   rule, all planted noise pieces with recorded text are removed from tickets, chat,
#   calls, interviews, and survey answers, and 81.2% from the board. Much of that comes
#   from dropping whole speaker roles (agents, hosts, interviewers), so calls score the
#   same under the layout rules alone. Typos and blank answers carry no text and are not
#   measured. Every true signal sentence is kept except in interviews, where 99.5% are.
# * **Most tokens are noise in the long sources.** Calls keep 7.4% of their tokens,
#   interviews 18.1%, and tickets 31.0%, while survey answers keep 95.4%.
# * **What cleaning breaks.** The repeated-sentence rule removed one signal sentence
#   from 10 interviews, because many participants said the same thing in the same words.
#   On the board it leaves small talk: 220 of 348 pieces stay, because the board needs a
#   higher bar before a sentence counts as boilerplate.
# * **The near-duplicate rule is narrow.** It found 34 of 149 planted duplicate tickets
#   and flagged 51, so 17 flags are wrong. Tickets that open with one longer sentence are
#   never compared. On the board it found none of 47 and flagged 42 posts wrongly: board
#   duplicates are reworded, so they need a method that compares meaning.
# * **Marking has little to do after full cleaning.** 98.7% of `rules` passages hold a
#   signal sentence, against 60.1% of `layout rules` passages. On the held-out
#   `layout rules` passages, the cue rules have precision 0.986 and recall 0.924; the
#   TF-IDF classifier has precision 1.000 (as rounded) and recall 0.996. Only 7,112 of
#   the 12,989 held-out passages have text never seen in the labeled share; on those,
#   recall is 0.926 for the cue rules and 0.995 for the classifier.
#
# **Limits:** the text comes from phrase banks and templates. It is far more regular
# than what people write, so every score here is likely higher than it would be on
# real feedback. The repeated-sentence rule is likely helped by how small the phrase banks
# are; real boilerplate varies more, and real signal repeats less. The rules were
# written by reading these invented exports, so real exports need their own. A rewrite
# pass by a hosted language model could make the text less regular; that has not been
# tried. The invented data plants no decisions, so marking is scored on problems and
# requests only.
#
# ## What comes next
#
# None of these is built yet, and each will be its own stage:
#
# 1. Tagging by several methods, from word counts to language models, compared on cost,
#    time, and accuracy against the truth.
# 2. An automatic taxonomy, flagging of wrong tags, and correction.
# 3. Context packs: a small, budgeted set of counts, trends, and quotes with links for a
#    language model to read.
#
# A language model channel for marking passages, and a meaning-based near-duplicate
# check, are not built either; the store already has room for their results.
#
# ## Reuse
#
# * Functions: `dskit.feedback.synth.generate`, `dskit.feedback.readers.read_all`,
#   `dskit.feedback.store.load`, `add_passages`, `add_marks`, and `query`,
#   `dskit.feedback.clean.passages`, `dskit.feedback.signal.rule_scores` and
#   `TfidfMarker`, and `dskit.feedback.score`.
# * Expect all of them to change as the later stages are built.
