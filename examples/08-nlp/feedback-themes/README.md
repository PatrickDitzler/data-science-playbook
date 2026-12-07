# What are people writing in about, and which topics are growing?

A support team cannot read every message, but it needs to know the main topics and which ones are growing.
This example finds those themes in 5,994 issues that people opened on VS Code over 12 months, with classic methods and no language model.
It compares two ways to find themes, checks them against shuffled words, and charts each theme's share by month, as the [notebook](notebook.ipynb) shows in detail.

## What you'll learn
- How to turn text into [TF-IDF](../../../docs/glossary.md#patterns-time-and-text) word weights: counts that make rare, telling words count for more.
- How to find themes with a [topic model (NMF)](../../../docs/glossary.md#patterns-time-and-text), which treats each message as a mix of themes.
- How to find themes with k-means [clustering](../../../docs/glossary.md#patterns-time-and-text), which puts each message in one group.
- How to choose the number of themes with the [silhouette score](../../../docs/glossary.md#patterns-time-and-text), a measure of how well groups separate, and the top words.
- How to compare two groupings with the [adjusted Rand index](../../../docs/glossary.md#patterns-time-and-text), where 0 is chance and 1 is identical.
- How to check each theme against a noise [baseline](../../../docs/glossary.md#splitting-and-validation): the same words shuffled across messages.
- How to set aside text that a form or a test wrote, and track each theme's share by month.

## Result
**The two agent themes grew the most, and the growth is linked with issues that name two new agent features.**
The agent host theme went from 11.3% of issues in the first three months to 20.1% in the last three.
Chat sessions and the agents window went from 7.2% to 15.5%.
Agent host issues that name neither feature went from 11.3% to 8.6% of all issues, so the growth sits in issues about the new features.
The themes are not much more stable than shuffled words, and these are shares of a sample of about 500 issues a month, not volumes.

## Terms
[TF-IDF](../../../docs/glossary.md#patterns-time-and-text), [topic model (NMF)](../../../docs/glossary.md#patterns-time-and-text), [clustering](../../../docs/glossary.md#patterns-time-and-text), [silhouette score](../../../docs/glossary.md#patterns-time-and-text), [adjusted Rand index](../../../docs/glossary.md#patterns-time-and-text), [cluster stability](../../../docs/glossary.md#patterns-time-and-text), [baseline](../../../docs/glossary.md#splitting-and-validation), [stand-in data](../../../docs/glossary.md#data-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: issues opened on microsoft/vscode from December 2025 to November 2026, read through GitHub's public search with no login.
  `uv run poe fetch --only customer_feedback` downloads them.
  Only the title, the text, the date, and the labels are kept.
  @mentions, account names in pasted diagnostics, email addresses, links, IP and MAC addresses, folder paths, code, and logs are removed.
  The text belongs to its authors, so the data is not committed, and the notebook shows short excerpts only.
  The complaint database of the US Consumer Financial Protection Bureau (CFPB) would fit better, but it no longer publishes complaint text.
  Offline, the loader falls back to 20 Newsgroups help-forum posts, which have no dates.
- Template: [`templates/08-nlp/feedback_themes.py`](../../../templates/08-nlp/feedback_themes.py)
- App page: Feedback themes runs the same steps on these issues once downloaded, on stand-in data, or on your own CSV.

## Run it

```powershell
uv run poe test-notebooks -k feedback-themes
```
