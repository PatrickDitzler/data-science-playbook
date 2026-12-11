# 12 Anomaly detection

## Use this when
You want the few rows that look unlike the rest, with no labels, so a person can check them.
Example: "Which forest survey plots look unlike the usual lodgepole pine?"
Unusual is not the same as wrong: a flag says where to look, not what is there.

## Your data needs
- One row per case and number columns that describe it; anomaly scores are only as good as the columns.
- Enough typical rows for the method to learn what typical looks like: a few thousand is plenty.
- If you can, a small set of rows you know are anomalies, used only to check the flags.

## Steps
1. Pick a template.
   | Your situation | Template |
   |---|---|
   | Start here: flag rows and check them by hand | `12-anomaly-detection/anomaly_detection` (isolation forest) |
   | Many columns, and you want to try a network | `12-anomaly-detection/autoencoder_anomalies` (against PCA and an isolation forest) |
2. Run `uv run dskit new 12-anomaly-detection/<template> projects/<name>` and fill in `CONFIG`.
3. For PCA and the autoencoder, put the columns on one scale, so no column decides the scores alone. An isolation forest does not need it.
4. Score every row: `dskit.anomaly.forest_scores`, or PCA rebuild error with `fit_pca` and `rebuild_error`.
5. Choose how many rows to flag from how many you can check by hand: `dskit.anomaly.flag_top` and `flag_table`.
6. For each flagged row, list the columns that make it unusual: `dskit.anomaly.unusual_columns`.
7. With known anomalies, compare methods against a random order: `dskit.anomaly.check_methods`.

## A good result looks like
- Flags a person can check, each with the columns that make it unusual.
- On known anomalies, every method beats a random order, and the network beats PCA and the isolation forest before you prefer it.
- Plausible: a method finds a fair share of the known anomalies in its top few percent, and misses others.
- Suspicious: every known anomaly in the top flags (check for a column that gives the label away), or methods that flag completely different rows.

## Watch out for
- [No baseline](../../docs/pitfalls.md#no-baseline): PCA and an isolation forest are quick and often as good as a network.
- [Features on different scales](../../docs/pitfalls.md#features-on-different-scales)
- [Scores that are too good to be true](../../docs/pitfalls.md#scores-that-are-too-good-to-be-true)
- [Result within noise](../../docs/pitfalls.md#result-within-noise): a few known anomalies make a small test.
- Ask the `fit-auditor` and `evaluation-skeptic` reviewers (in `ai/agents/`) to check the work.
