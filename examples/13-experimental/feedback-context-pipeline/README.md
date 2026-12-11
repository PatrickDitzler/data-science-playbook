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

What is not built yet:
- Tagging by several methods, and comparing them on cost, time, and accuracy.
- An automatic taxonomy, flagging of wrong tags, and correction.
- Small context packs that give a language model what a product team needs without filling its context window.
- A language model channel for marking passages, and a near-duplicate check that compares meaning rather than words.

The aim is to take feedback from many tools, put it in one format, tag it, and serve a small, well-chosen pack of it to a language model.
The [notebook](notebook.ipynb) makes the data and loads it (stage 1), then cleans it, splits it into passages, marks the passages worth tagging, and scores each step against the truth (stage 2).
The cleaning rules were written by reading these invented exports, so they fit these invented formats only; real exports need their own rules.

## What you'll learn
- How to invent a test world for a text pipeline, with a fixed seed, so every later stage can be scored against a known truth.
- How six tools export the same kind of feedback in six different shapes: JSON pages, threads, per-day files, transcripts, text files, and a CSV.
- How to read every shape into the same two records, a document and its segments, and store them in one SQLite file with the standard library.
- How to clean text with small rules chosen by source type, and split it into passages short enough for any tagging channel.
- How to keep the truth apart from cleaning and marking, so only the scoring code reads it and a score cannot leak.
- How a cue-rule [baseline](../../../docs/glossary.md#splitting-and-validation) compares with a [TF-IDF](../../../docs/glossary.md#patterns-time-and-text) classifier tuned by [cross-validation](../../../docs/glossary.md#splitting-and-validation) and scored once on a [holdout](../../../docs/glossary.md#splitting-and-validation).

## Result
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

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Code: `dskit.feedback`: `synth` makes the world, `readers` reads each tool, `store` keeps the records, `clean` cleans and splits, `signal` marks passages, and `score`, the only module that reads the truth, measures them.
- Data: invented by `dskit.feedback.synth` with a fixed seed: Quillmere, a made-up company with a planning app, its customers, and its tools.
  No real company, product, tool, or person is named, and every address ends in `.example`.
  The exports, the truth file, and the store go to `data/outputs/feedback_context/`, which git ignores, so nothing generated is committed.
- Size: the full build makes the default 10,000 items; FAST mode makes 300.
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
