# 08 Natural language processing

## Use this when
You want to sort pieces of text into categories, or find the main themes in text that has no labels.
Example: "Label each customer review as positive or negative."

## Your data needs
- One row per document, with a text column. Classification also needs a label column.
- At least a few hundred labeled documents per class, and more for subtle categories.
- Check label consistency on training examples only. Keep repeat authors and duplicate text together if you need to predict new authors or texts.

## Steps
1. Pick a template.
   | Your situation | Template |
   |---|---|
   | Labeled text to sort into categories | `text_classification` |
   | No labels, and you want the main themes and how they change | `feedback_themes` (see step 7) |
2. Run `uv run dskit new 08-nlp/<template> projects/<name>` and fill in `CONFIG` (text column, label column).
3. Look at label balance and text lengths on the training part only, and clean training and test text the same way (the template's pipelines do this for you).
4. Compare the models in the template, starting from the `majority` [baseline](../../docs/glossary.md#splitting-and-validation) (always guess the most common label). The others are word-count [Naive Bayes](../../docs/glossary.md#fitting), [TF-IDF](../../docs/glossary.md#patterns-time-and-text) with logistic regression, and TF-IDF with a linear [SVM](../../docs/glossary.md#fitting).
5. See what the best linear model learned: the template lists its top words per label. To show which words pushed one prediction, set `EXPLAIN` to `True` and check that [LIME](../../docs/glossary.md#fitting), which deletes words at random and watches the prediction move, is stable across seeds.
6. Choose between word counts, transformers, and fine-tuning on validation rows. Score the chosen method and baseline together once on the test set.
7. Themes (`feedback_themes`): `dskit.nlp.themes.choose_n_themes`, `find_themes` ([NMF](../../docs/glossary.md#patterns-time-and-text) and k-means), then read `example_texts` for every theme before naming it, and use `theme_trends` for trends.

## A good result looks like
- [Accuracy](../../docs/glossary.md#scores-for-predicting-categories) (share labeled right) well above the majority baseline, or macro [F1](../../docs/glossary.md#scores-for-predicting-categories) (each label's score, averaged) when labels are unbalanced.
- Top words that make sense to a person reading them.
- For trends, report unassigned messages, compare another seed, and check whether the groups survive shuffled words.
- Suspicious: near-perfect scores, or top words like names, IDs, or "label".

## Watch out for
- [Target leakage](../../docs/pitfalls.md#target-leakage): text that contains the label (star ratings, "Rating: 5/5").
- [Duplicated rows across splits](../../docs/pitfalls.md#duplicated-rows-across-splits): reposted or templated texts.
- [Wrong metric for imbalanced classes](../../docs/pitfalls.md#wrong-metric-for-imbalanced-classes)
- [Preprocessing fitted outside the pipeline](../../docs/pitfalls.md#preprocessing-fitted-outside-the-pipeline): fit the word counter (vectorizer) on training text only.
- [Reading too much into a theme's top words](../../docs/pitfalls.md#reading-too-much-into-a-themes-top-words) and [A theme that is really one product or one customer](../../docs/pitfalls.md#a-theme-that-is-really-one-product-or-one-customer)
- Ask the `leakage-auditor` and `evaluation-skeptic` reviewers (`ai/agents/`); for themes, `stats-skeptic`.
