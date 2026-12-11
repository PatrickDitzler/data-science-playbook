# Feedback context pipeline (experimental, work in progress)

This example is an experiment and a work in progress.
Its code, file formats, and store schema may change without notice.
Every result in it comes from invented data, not from real customers.

What works today:
- A seeded generator that invents a company and feedback from six made-up tools, with planted noise and a hidden truth file.
- One reader per tool that turns its export into common records.
- One SQLite store that holds those records.

What is not built yet:
- Cleaning and splitting items into passages.
- Tagging by several methods, and comparing them on cost, time, and accuracy.
- An automatic taxonomy, flagging of wrong tags, and correction.
- Small context packs that give a language model what a product team needs without filling its context window.

The aim is to take feedback from many tools, put it in one format, tag it, and serve a small, well-chosen pack of it to a language model.
This first stage makes the data and loads it, as the [notebook](notebook.ipynb) shows.
No model is fit yet, so there is no baseline; the tagging comparison comes in a later stage.

## What you'll learn
- How to invent a test world for a text pipeline, with a fixed seed, so every later stage can be scored against a known truth.
- How six tools export the same kind of feedback in six different shapes: JSON pages, threads, per-day files, transcripts, text files, and a CSV.
- How to read every shape into the same two records, a document and its segments, without cleaning anything yet.
- How to keep the truth apart from what the readers see, so a later score cannot leak.
- How to store the records in one SQLite file with the standard library, and read them back with SQL.

## Result
**The invented world loads end to end: 10,000 items from six tools become 51,175 segments in one SQLite file of 14.4 MB.**
Lengths have a long tail, from one-line survey comments to calls of one or two thousand characters and interviews of around ten thousand.
The two issues planted to spike after a release show up: one comes up 14.7 times a week in the three weeks after its release, against 0.8 in other weeks.
These numbers describe invented data only.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Code: `dskit.feedback`: `synth` makes the world, `readers` reads each tool, and `store` keeps the records.
- Data: invented by `dskit.feedback.synth` with a fixed seed: Quillmere, a made-up company with a planning app, its customers, and its tools.
  No real company, product, tool, or person is named, and every address ends in `.example`.
  The exports, the truth file, and the store go to `data/outputs/feedback_context/`, which git ignores, so nothing generated is committed.
- Size: the full build makes the default 10,000 items; FAST mode makes 300.
- Text: phrase banks and templates, so an issue is not given away by one fixed sentence.
  Invented text is still far more regular than what people write, so later scores on it will be higher than on real feedback.
  A rewrite pass by a hosted language model could make it less regular; that has not been tried.
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[seed](../../../docs/glossary.md#data-and-set-up), [taxonomy](../../../docs/glossary.md#patterns-time-and-text), [stand-in data](../../../docs/glossary.md#data-and-set-up), [baseline](../../../docs/glossary.md#splitting-and-validation), [FAST mode](../../../docs/glossary.md#data-and-set-up)
