# 08 Natural language processing

## Use this when
You want to sort pieces of text into categories.
Example: "Label each customer review as positive or negative."
No labels, and you want the main themes and how they change? Use `feedback_themes` instead.

## Your data needs
- One row per document, with a text column and a label column.
- At least a few hundred labelled documents per class. Subtle categories need more.
- Labels given the same way throughout. Read twenty examples per class before you model.

## Steps
1. Run `uv run dskit new 08-nlp/text_classification projects/<name>` and fill in `CONFIG` (text column, label column).
2. Look at label balance and text lengths, on the training part only. Clean training and test text
   the same way. The template's pipelines do this for you.
3. Compare the models in the template, starting from the `majority` baseline (always guess the
   most common label). The others are word-count Naive Bayes, TF-IDF with logistic regression,
   and TF-IDF with a linear SVM (support vector machine). TF-IDF scores words by how special they are to a document.
4. See what the best linear model learned: the template lists its top words per label. To show which
   words pushed one prediction, set `EXPLAIN` to `True`. LIME then deletes words at random and watches
   the prediction move. Check it is stable across seeds.
5. Score once on the test set (`dskit.eda.plots.confusion_heatmap`). Only then try a pretrained
   transformer (`dskit.nlp.transformer`) or fine-tuning (`10`).
- Themes are a separate template, `feedback_themes`: `dskit.nlp.themes.choose_n_themes`, `find_themes`
  (NMF and k-means), then read `example_texts` for every theme before naming it. Trends: `theme_trends`.

## A good result looks like
- Accuracy (share labelled right) well above the majority baseline. With unbalanced labels, use macro F1 (each label's score, averaged).
- Top words that make sense to a person reading them.
- Plausible: 85 to 92% on clear positive/negative reviews with TF-IDF.
- Suspicious: near-perfect scores, or top words like names, IDs or "label".

## Watch out for
- [Target leakage](../../docs/pitfalls.md#target-leakage): text that contains the label (star ratings, "Rating: 5/5").
- [Duplicated rows across splits](../../docs/pitfalls.md#duplicated-rows-across-splits): reposted or templated texts.
- [Wrong metric for imbalanced classes](../../docs/pitfalls.md#wrong-metric-for-imbalanced-classes)
- [Preprocessing fitted outside the pipeline](../../docs/pitfalls.md#preprocessing-fitted-outside-the-pipeline): fit the word counter (vectoriser) on training text only.
- [Reading too much into a theme's top words](../../docs/pitfalls.md#reading-too-much-into-a-themes-top-words) and [A theme that is really one product or one customer](../../docs/pitfalls.md#a-theme-that-is-really-one-product-or-one-customer)
- Ask the `leakage-auditor` and `evaluation-skeptic` reviewers (`ai/agents/`); for themes, `stats-skeptic`.
