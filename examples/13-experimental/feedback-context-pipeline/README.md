# Feedback context pipeline (experimental, work in progress)

This example is an experiment and a work in progress.
Its code, file formats, and store schema may change without notice.
Every result in it comes from invented data, not from real customers.

What works today:
- A seeded generator that invents a company and feedback from six made-up tools, with planted noise and a hidden truth file.
- One reader per tool that turns its export into common records.
- One SQLite store that holds those records, and leaves the raw text untouched as later stages add tables.
- Cleaning rules chosen by source type, and splitting each item into short passages, with two cleaning channels stored side by side.
- A cheap step that marks the passages that state something: cue rules as the baseline, and a small TF-IDF classifier.
- Measures of cleaning, splitting, and marking against the planted truth, by source type, including what cleaning breaks.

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
**Cleaning removes all planted noise pieces with recorded text from five of six sources, and 81.2% from the board, while keeping every true signal sentence except in interviews, where 99.5% are kept.**
Much of that removal comes from dropping whole speaker roles, such as agents, hosts, and interviewers.
Calls keep 7.4% of their [tokens](../../../docs/glossary.md#patterns-time-and-text) after cleaning, interviews 18.1%, and tickets 31.0%.
What cleaning breaks: one sentence that many participants said in the same words was taken for boilerplate in 10 interviews.
The near-duplicate rule is narrow: it found 34 of 149 planted duplicate tickets with 17 wrong flags, and none of the 47 reworded board posts.
On held-out passages cleaned by the layout rules alone, the cue rules mark signal with [precision](../../../docs/glossary.md#scores-for-predicting-categories) 0.986 and [recall](../../../docs/glossary.md#scores-for-predicting-categories) 0.924, and the classifier with precision 1.000 (as rounded) and recall 0.996.
Many held-out passages repeat training text word for word; on the 7,112 that do not, recall is 0.926 for the cue rules and 0.995 for the classifier.
The invented text is far more regular than what people write, so all of these scores are likely higher than they would be on real feedback.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Code: `dskit.feedback`: `synth` makes the world, `readers` reads each tool, `store` keeps the records, `clean` cleans and splits, `signal` marks passages, and `score`, the only module that reads the truth, measures them.
- Data: invented by `dskit.feedback.synth` with a fixed seed: Quillmere, a made-up company with a planning app, its customers, and its tools.
  No real company, product, tool, or person is named, and every address ends in `.example`.
  The exports, the truth file, and the store go to `data/outputs/feedback_context/`, which git ignores, so nothing generated is committed.
- Size: the full build makes the default 10,000 items; FAST mode makes 300.
- Text: phrase banks and templates, so an issue is not given away by one fixed sentence.
  The repeated-sentence rule is likely helped by how small those banks are; real boilerplate varies more, and real signal repeats less.
  A rewrite pass by a hosted language model could make the text less regular; that has not been tried.
  The invented data plants no decisions, so marking is scored on problems and requests only.
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[seed](../../../docs/glossary.md#data-and-set-up), [taxonomy](../../../docs/glossary.md#patterns-time-and-text), [stand-in data](../../../docs/glossary.md#data-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)
