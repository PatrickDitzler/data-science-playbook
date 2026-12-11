# Feedback context pipeline (experimental, work in progress)

This example is an experiment and a work in progress.
Its code, file formats, and store schema may change without notice.
Every result in it comes from invented data, not from real customers.

What works today:
- A seeded generator that invents a company and feedback from six made-up tools, with planted noise and a hidden truth file.
  The text is hard on purpose: issues are stated in many ways, noise and signal look alike, and some items are true only at theme or category level.
- One reader per tool that turns its export into common records.
- One SQLite store that holds those records, and leaves the raw text untouched as later stages add tables.
- Cleaning rules chosen by source type, and splitting each item into short passages, with two cleaning channels stored side by side.
- A cheap step that marks the passages that state something: cue rules as the baseline, and a small TF-IDF classifier.
- Measures of cleaning, splitting, and marking against the planted truth, by source type, including what cleaning breaks.
- A check on how hard the text is: a plain TF-IDF model predicting the true subcategory, and a test that fails if the text becomes easy again.
- Tagging through one interface with four channels: word and character n-grams, the small local chat model, a decisions model, and a hosted chat model.
  Tags are rolled up to one main path per item, cut at the deepest confident level, plus up to two secondary paths.
  Every run and tag is kept in the store, a rerun resumes, and the channels are scored against the truth with cost and time.
  The decisions model and the hosted chat model need keys and have not been run.
- A taxonomy found in the text with no labels: TF-IDF, k-means fine nodes, and Ward joins into categories and themes, with an "other" node, names from top terms, ids kept from the previous version when at least half of a node's members stay, and every version kept in the store.
- Tagging against that taxonomy with no true labels, by training the n-gram channel on the cluster assignments.
- Flags on wrong tags: the latest correction wins for its item and is mapped forward through merges and splits to later versions, corrections retrain the tagger, similar items are queued to be tagged again, and repeated flags propose a split, a merge, or a new node, applied as a new version.
- A simulated person who flags wrong tags, to measure how much the flags correct.
- A page in the app, Feedback flags, that browses a small invented world by source and node and lets you flag a tag.
- Summary tables and context packs read from the store: counts by node with their change, counts by source and segment, help desk measures, and one text block within a token budget that says what was asked, how it was read, what matched, and what it leaves out.
- A small phrase parser from a plain question to filters, with no chat model, that says which words it ignored.
- 16 questions with known answers, one of them unreadable on purpose, scored against a pack of the most recent passages and against the nodes most common overall.

What is not built yet:
- Runs of the decisions model and a hosted chat model, which need keys.
- A language model channel for marking passages, and a near-duplicate check that compares meaning rather than words.
- A chat model that reads questions or names the found nodes; both have a place to plug in.
- An app page for context packs.

The aim is to take feedback from many tools, put it in one format, tag it, and serve a small, well-chosen pack of it to a language model.
The [notebook](notebook.ipynb) makes the data and loads it (stage 1), then cleans it, splits it into passages, marks the passages worth tagging, and scores each step against the truth (stage 2).
It then tags every passage, rolls the tags up to items, and compares the tagging channels (stage 3).
The taxonomy the channels read in stage 3 is the invented world's own, written to a file with a definition per node as if a person had supplied it.
Stage 4 finds a taxonomy from the text instead, tags against it with no true labels, and measures how much flags on wrong tags correct.
Stage 5 answers questions with summary tables and context packs within a token budget.
It reads the stage 3 tags, not the found taxonomy, which is too weak to answer questions with; the tagging run and its taxonomy are arguments, so a better taxonomy can be swapped in later.
The cleaning rules were written by reading these invented exports, so they fit these invented formats only; real exports need their own rules.

## What you'll learn
- How to invent a test world for a text pipeline, with a fixed seed, so every later stage can be scored against a known truth.
- How six tools export the same kind of feedback in six different shapes: JSON pages, threads, per-day files, transcripts, text files, and a CSV.
- How to read every shape into the same two records, a document and its segments, and store them in one SQLite file with the standard library.
- How to clean text with small rules chosen by source type, and split it into passages short enough for any tagging channel.
- How to keep the truth apart from cleaning and marking, so only the scoring code reads it and a score cannot leak.
- How to put several tagging channels behind one interface, roll passage tags up to items, and keep every run so a stopped run resumes.
- How accuracy grows with the number of labeled items, and how to set a cost next to it.
- How to find a taxonomy by clustering, keep node ids stable across versions, and score a found tree against a true one with purity and the adjusted Rand index.
- How to turn a question into filters with readable rules, keep a pack within a token budget, and check it against a baseline on questions with known answers.
- How to let people's corrections win over a model, feed them back as weighted training examples, and change a taxonomy only by making a new version.
- How a cue-rule [baseline](../../../docs/glossary.md#splitting-and-validation) compares with a [TF-IDF](../../../docs/glossary.md#patterns-time-and-text) classifier tuned by [cross-validation](../../../docs/glossary.md#splitting-and-validation) and scored once on a [holdout](../../../docs/glossary.md#splitting-and-validation).

## Result
### Stage 2: cleaning and marking
**On text made hard on purpose, the unchanged stage 2 rules keep 92.3% of true signal sentences in tickets but only 74.6% in calls, and remove 83.6% of planted noise pieces from tickets but about half or less from the board, interviews, and survey answers.**
The cleaning rules and the classifier were not changed for the harder text, so this shows where they fail.
Signal spoken by staff is lost when their turns are dropped: all 190 lost sentences in calls, 255 of 270 in interviews, and 311 of 545 in tickets.
Signal in a forwarded quote is lost with the quoted-reply rule, and no rule removes noise that names a feature with praise, a how-to question, or a problem already fixed.
The near-duplicate rule found 18 of 163 planted duplicate tickets and none of 41 reworded board posts.
On held-out passages cleaned by the layout rules alone, the cue rules mark signal with [precision](../../../docs/glossary.md#scores-for-predicting-categories) 0.860 and [recall](../../../docs/glossary.md#scores-for-predicting-categories) 0.730.
The TF-IDF classifier still reaches precision 0.996 and recall 0.990.
Its signal and noise still come from a few hundred templates, and it trains on a labeled share drawn from the same templates.
A plain TF-IDF model names the true subcategory with 0.821 accuracy, against 0.157 for always guessing the most common one.
The invented text is still more regular than what people write, so these scores are likely higher than they would be on real feedback.

### Stage 3: tagging
**With all 5,088 training items drawn for labels, word and character n-grams tag the whole path right, cut at the depth the text supports, for 0.913 of test items, against 0.194 for always answering the most common path.**
The decisions model and the hosted chat model need keys, which this build did not have, so they have not been run and add no numbers.

| channel | items | theme | category | subcategory | path | labeled items | $ per 1,000 items |
|---|---|---|---|---|---|---|---|
| majority | 3,991 | 0.242 | 0.197 | 0.160 | 0.194 | | |
| word and character n-grams | 3,991 | 0.950 | 0.934 | 0.935 | 0.913 | 5,088 | 0 |
| word and character n-grams, sample | 30 | 1.000 | 0.957 | 0.900 | 0.933 | 5,088 | 0 |
| local chat model, sample | 30 | 0.233 | 0 | 0 | 0.233 | 0 | 0 |

Items with two issues or no passage are drawn but left out of training.
The n-gram channel's path accuracy is 0.461 with 100 labeled items, 0.637 with 300, 0.806 with 1,000, and 0.897 with 3,000.
It goes deeper than the text supports on 0.292 of vague items, and finds the second issue on 0.513 of items with two.
The small local chat model answers outside the taxonomy for 34 of 52 passages and otherwise always picks the first subcategory in the list; its 0.233 comes from the 7 of 30 sample items that cleaning left with no passage, which every channel tags "other".
A cascade that sends the n-gram channel's unsure items to the local model lowers path accuracy on the sample, from 0.933 to 0.833 when 0.133 of items are sent.

### Stage 4: a taxonomy found in the text, and flags
**A taxonomy found by clustering, with no labels, matches the true one poorly, and flags on wrong tags corrected little: subcategory accuracy rose from 0.253 to 0.281 with 1,600 flags, about the same as 1,079 random correct labels, one for each flag that named a node.**
The found tree has 7 themes, 21 categories, and 64 fine nodes, 61 of which hold passages that can be scored.

| level | purity | adjusted Rand index | true nodes found |
|---|---|---|---|
| theme | 0.455 | 0.051 | 3 of 6 |
| category | 0.660 | 0.315 | 9 of 18 |
| subcategory | 0.711 | 0.285 | 22 of 54 |

The top level is worst: one theme holds 3,239 passages, and its top terms are about how people write, not what they write about.
The fine nodes are steadier across seeds than the themes, with adjusted Rand index 0.862 and 0.846 against 0.341 and 0.266, and adding a twelfth month keeps 62 of 87 node ids.

| tagging, test items, in true names | theme | category | subcategory | path |
|---|---|---|---|---|
| majority | 0.242 | 0.197 | 0.160 | 0.194 |
| n-gram, no true labels (stage 4) | 0.419 | 0.243 | 0.253 | 0.372 |
| n-gram, 5,088 items drawn for labels (stage 3) | 0.950 | 0.934 | 0.935 | 0.913 |

| flags (random labels: one per flag that named a node) | 0 | 25 | 100 | 400 | 1,600 |
|---|---|---|---|---|---|
| flags, retrain: subcategory | 0.253 | 0.255 | 0.260 | 0.263 | 0.281 |
| random labels, retrain: subcategory | 0.253 | 0.253 | 0.256 | 0.264 | 0.279 |
| flags, re-tag queue only: subcategory | 0.253 | 0.252 | 0.254 | 0.257 | 0.275 |

The flags come from a simulated person who reads the truth and names a random node for one correction in ten; the random labels are never wrong, so the comparison favors them.
Flag-driven re-tagging did not beat plain retraining.
Most true subcategories have no found node to point at, so 521 of the 1,600 flags ask for a new node instead.
Applying the new nodes they propose leaves accuracy at 0.281, and applying every split and merge as well goes with lower accuracy, 0.266.
Every flag, version, and proposal is kept in the store, and no version is changed in place.

### Stage 5: context packs
**At a budget of 600 rough tokens, the packs list 44 of the 45 expected nodes for the 15 readable questions of 16, against 16 for a pack of the most recent passages and 38 for the nodes most common over all items, which ignore the question.**
Charts, data loss, and invoice details, the most common issues in the invented world, are the answer to 10 of the 15 questions.
The packs and the most common nodes differ most on the questions whose topic narrows the items: billing on the free plan, exports, and dashboards.

| budget, rough tokens | expected | pack | most recent passages | most common overall | packs within budget |
|---|---|---|---|---|---|
| 300 | 45 | 26 | 16 | 21 | 16 of 16 |
| 600 | 45 | 44 | 16 | 38 | 16 of 16 |
| 1,200 | 45 | 44 | 26 | 39 | 16 of 16 |

| question | items | raw documents | cleaned passages | pack, budget 600 |
|---|---|---|---|---|
| pain points since the last release | 343 | 48,380 | 22,689 | 453 |
| requests in sales demos | 106 | 43,359 | 11,603 | 461 |
| support tickets slow to resolve | 889 | 142,421 | 48,882 | 468 |
| issues support handles repeatedly | 4,500 | 449,535 | 197,680 | 559 |

The one miss: for requests in sales demos, the pack lists PDF export and rate limits but not data loss.
The parser ignored "feature", "cut", and "volume" in the question about repeated support issues, "team" in the one about internal chat, and "raise" in the one about phone tickets, and the packs say so; a question about the weather in Lisbon cannot be read, and its pack says that too.
The questions were written by the same hand as the parser's phrases, so it reads them better than it would read questions from other people.
No embeddings, vector database, or knowledge graph are used.
Embeddings would be worth adding when questions use words the feedback does not, a vector database only once the passages no longer fit in memory, and a knowledge graph if questions start to follow links between customers, tickets, and releases.

### Where the whole experiment stands
- **What works:** the invented world, the readers, the store, cleaning, and marking run end to end and are measured against a planted truth.
  Word and character n-grams tag well when they have labels, at 0.913 path accuracy with 5,088 items drawn for labels.
  Context packs built on those tags answer most questions within a small budget, and say what they leave out.
- **What does not:** the taxonomy found without labels matches the true one poorly, worst at the top, and tagging against it reaches 0.372 path accuracy.
  Flags on wrong tags lifted subcategory accuracy from 0.253 to 0.281, about as much as random correct labels.
  The small local chat model answers outside the taxonomy or picks the first node in the list.
- **What has never been run:** the decisions model and a hosted chat model, which need keys, and a rewrite of the invented text by a language model.
- **What this cannot tell you:** every number comes from invented text built from templates, which is more regular than what people write, so real feedback would likely score lower at every stage.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Code: `dskit.feedback`: `synth` makes the world, `readers` reads each tool, `store` keeps the records, `clean` cleans and splits, `signal` marks passages, `tag` tags them, `taxonomy` finds a taxonomy, `flags` handles flags and proposals, `browse` builds the app page's store, `context` answers questions with tables and packs, and `score`, the only module that reads the truth, measures them, simulates the flags, and holds the questions with known answers.
  The chat channels reuse `dskit.nlp.tagging`, `dskit.llm`, and `dskit.decisions`.
- App page: Feedback flags builds a world of 300 invented items once, then reads and writes only its store.
- Data: invented by `dskit.feedback.synth` with a fixed seed: Quillmere, a made-up company with a planning app, its customers, and its tools.
  No real company, product, tool, or person is named, and every address ends in `.example`.
  The exports, the truth file, and the store go to `data/outputs/feedback_context/`, which git ignores, so nothing generated is committed.
- Size: the full build makes the default 10,000 items; FAST mode makes 300.
  The local chat model runs on a sample of 30 test items in the full build and 3 in FAST mode, and only when it is already downloaded.
- Text: phrase banks and templates, so an issue is not given away by one fixed sentence.
  Issues are stated directly or through a workaround, sarcasm, a comparison, a question, a competitor, or praise, and subcategories of one category often share a noun.
  Noise names features and past problems, signal hides in quotes, staff restatements, and late ticket touches, and a few messages are in other languages or mostly pasted logs.
  The truth records a depth for each item: 3 when the text names the subcategory, 2 or 1 when it supports only the category or the theme.
  A chat reply posted outside its thread becomes an item of its own, so the full build has a few more items than the 10,000 asked for.
  A rewrite pass by a hosted language model could make the text less regular; that has not been tried.
  The invented data plants no decisions, so marking is scored on problems and requests only.
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[seed](../../../docs/glossary.md#data-and-set-up), [taxonomy](../../../docs/glossary.md#patterns-time-and-text), [stand-in data](../../../docs/glossary.md#data-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)
