# What are people writing in about, and which topics are growing?

A support team cannot read every message, but it needs to know the main topics and which
ones are getting bigger. This example finds those themes in 5,994 issues that people
opened on VS Code over 12 months. It uses classic methods and no language model.

It sets aside issues written by a report button and the team's own test items, which
leaves 5,127. Topic modelling (here NMF, non-negative matrix factorisation) finds groups
of words that tend to appear together. k-means puts similar messages into a fixed number
of groups. The example compares the two and checks each theme on random halves of the
data. It runs the same checks on shuffled words as a noise baseline: the result you get
when there is no real topic. Only three themes beat that baseline.

It names each theme from its top words and shows short example excerpts. It charts each
theme's share of issues month by month. The growth of the two fastest-growing themes
sits in issues that name two new agent features.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** issues opened on microsoft/vscode from December 2025 to November 2026, read
  through GitHub's public search with no login by `uv run poe fetch --only customer_feedback`.
  Only the title, the text, the date and the labels are kept. @mentions, account names
  in pasted diagnostics, email addresses, links, IP and MAC addresses, folder paths, code
  and logs are removed. The text belongs to its authors, so the data is not committed.
  The notebook shows short excerpts only. The complaint database of the US Consumer
  Financial Protection Bureau (CFPB) would fit better, but it no longer publishes
  complaint text. Offline, the loader falls back to 20 Newsgroups help-forum posts,
  which have no dates. FAST mode uses made-up customer messages with dates.
* **Techniques:** word weights, two ways to find themes, their agreement, a check against noise.
* **Template:** [`templates/08-nlp/feedback_themes.py`](../../../templates/08-nlp/feedback_themes.py)
* **App:** the Feedback themes page runs the same steps on these issues once downloaded, on
  made-up messages, or on your own CSV.

This quick run only checks that the notebook works, on made-up messages.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k feedback-themes
```
