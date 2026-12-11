# Data science pitfalls

This page lists common mistakes in a data analysis, with how to spot and fix each one.
Every reviewer in `ai/agents/` works from this checklist.
Each entry has the same fields: What it is, Example, Why it hurts, How to spot it, and How to fix it.
A last line, "In this repo", names the code and the reviewer for that entry, so you can stop before it if you do not write code.

## Leakage (checked by `leakage-auditor`)
### Target leakage
- **What it is:** a column in your data gives away the [target](glossary.md#data-and-set-up) (the answer you want to predict), or holds something you only know after the answer.
  This is one kind of [leakage](glossary.md#splitting-and-validation): the model sees information in training that it would not have in real use.
- **Example:** you predict whether an order will be refunded, using a "refund date" column.
- **Why it hurts:** the model looks great in testing and fails in real use.
- **How to spot it:** one column does almost all the work, or scores are near perfect.
  Check when each column is recorded: a column filled in after the outcome gives the answer away.
- **How to fix it:** drop the column, or rebuild it from what you know at prediction time.
- **In this repo:** the `leakage-auditor` reviewer checks for this.

### Train/test contamination
- **What it is:** information from the [test set](glossary.md#splitting-and-validation) (rows kept back to score the final model) reaches training.
- **Example:** you scale every column using averages taken over all rows, and only then split off the test rows.
  The training rows have then seen numbers computed partly from the test rows.
- **Why it hurts:** the test score is no longer a fair preview of how the model does on new data.
- **How to spot it:** a step such as scaling, filling gaps, picking columns, or target encoding (replacing each label with the average outcome for that label) runs before the split, or on all the data.
- **How to fix it:** split first.
  Then fit every step on the training rows only.
- **In this repo:** look for these steps before `train_test_split`.
  The `leakage-auditor` reviewer checks for this.

### Preprocessing fitted outside the pipeline
- **What it is:** a [preprocessing](glossary.md#fitting) step, such as a scaler or an encoder, learned from all [rows](glossary.md#data-and-set-up), including the rows later used to score the model.
- **Example:** you fill gaps with each column's average over the whole table, then run [cross-validation](glossary.md#splitting-and-validation), which trains and scores the model on several splits (folds) of the training rows.
  Each fold is then scored on rows that helped set those averages.
- **Why it hurts:** the cross-validation score is no longer a fair preview, because the scored rows shaped the preprocessing.
- **How to spot it:** a scaler or encoder is fitted on the full table before cross-validation, instead of inside a [pipeline](glossary.md#splitting-and-validation) (a chain of steps fitted together).
- **How to fix it:** put every transformation inside the pipeline, so cross-validation refits it on each fold.
- **In this repo:** look for `fit` or `fit_transform` called on a table before cross-validation, not inside `dskit.tabular.pipelines.make_pipeline`.
  The `leakage-auditor` reviewer checks for this.

### Duplicated rows across splits
- **What it is:** the same row, person, or item sits in both training and test data.
- **Example:** one patient has several visits in the table, and a random split puts some visits in training and others in the test set.
- **Why it hurts:** the model is then tested on what it memorized, so the test score is better than it will be for new people.
- **How to spot it:** count exact duplicates and repeated IDs.
  Check whether test rows also appear in training.
- **How to fix it:** drop duplicates before splitting, or keep each group, such as all rows for one person, on one side of the split.
- **In this repo:** scikit-learn's `GroupKFold` and `GroupShuffleSplit` keep each group on one side.
  The `leakage-auditor` reviewer checks for this.

### Time-ordered data split at random
- **What it is:** a random split of a [time series](glossary.md#patterns-time-and-text) (values in time order) lets the model learn from the future to predict the past.
- **Example:** you forecast daily sales, and a random split puts days from late in the year in training and earlier days in the test set.
- **Why it hurts:** in real use the future is never available, so the test score is better than any real forecast will be.
- **How to spot it:** the data has dates and the split shuffles them.
  The test period overlaps the training period.
- **How to fix it:** train on earlier data and test on later data, for example with a holdout at the end.
- **In this repo:** scikit-learn's `TimeSeriesSplit` does this inside cross-validation.
  The `leakage-auditor` reviewer checks for this.

## Fit (checked by `fit-auditor`)
### No baseline
- **What it is:** the results have no [baseline](glossary.md#splitting-and-validation), a simple benchmark such as always predicting the average.
- **Example:** a house-price model reports its typical miss, with no row showing the typical miss of always guessing the average price.
- **Why it hurts:** without the benchmark, nobody can tell if the model helps.
- **How to spot it:** the comparison table has no simple-guess row, such as a naive forecast (the next value equals the last one) or the most common class.
- **How to fix it:** add the baseline as the first row of every comparison table.
- **In this repo:** scikit-learn's `DummyRegressor` and `DummyClassifier` give these rows.
  The `fit-auditor` reviewer checks for this.

### Overfitting
- **What it is:** [overfitting](glossary.md#fitting) means the model memorized the training data, noise included.
- **Example:** a very deep decision tree gets almost every training row right and many new rows wrong.
- **Why it hurts:** the model does worse on new data than its training score suggests.
- **How to spot it:** the training score is clearly better than the [validation](glossary.md#splitting-and-validation) score (the score on rows kept aside to compare models).
  The gap grows as the model gets more complex.
- **How to fix it:** use a simpler model, more regularization (a penalty that keeps the model simple), fewer features, or more data.
  For neural networks, use [early stopping](glossary.md#fitting) or dropout (switching off random units during training).
  Tune with cross-validation.
- **In this repo:** the `fit-auditor` reviewer checks for this.

### Underfitting
- **What it is:** [underfitting](glossary.md#fitting) means the model is too simple to catch the pattern.
- **Example:** a straight line fitted to sales that rise and fall with the seasons.
- **Why it hurts:** the model does poorly everywhere, on training and new data alike.
- **How to spot it:** training and validation scores are both close to the baseline.
- **How to fix it:** add more useful features, use a more flexible model, or lower the regularization.
- **In this repo:** the `fit-auditor` reviewer checks for this.

### Unstable cross-validation scores
- **What it is:** the score swings a lot between folds.
- **Example:** a model scores well on some folds and poorly on others, and the report gives only the average.
- **Why it hurts:** one number hides how unsure the score is.
- **How to spot it:** report the [standard deviation](glossary.md#statistics) (typical distance from the average) across folds.
  Watch for a spread as big as the gap between models.
- **How to fix it:** use more folds or repeats, more data, or a simpler model.
  Report the mean and spread together.
- **In this repo:** the `fit-auditor` reviewer checks for this.

### Too little data for the model
- **What it is:** a model with many settings to learn is trained on too few rows.
- **Example:** a neural network with several layers, trained on a few hundred rows.
- **Why it hurts:** the model learns noise instead of the pattern.
- **How to spot it:** there are few rows per [feature](glossary.md#data-and-set-up) (a column the model uses).
  The [learning curve](glossary.md#fitting), the score plotted against the number of training rows, is still climbing.
- **How to fix it:** use a simpler model or fewer features, collect more data, or call the result exploratory.
- **In this repo:** the `fit-auditor` reviewer checks for this.

### A physics-informed model with no simple check
- **What it is:** a [PINN](glossary.md#patterns-time-and-text) (a neural network also trained to obey a known equation) is only as good as its equation.
  Its answer also moves with the physics weight, which sets how much training counts the equation against the data.
- **Example:** a PINN predicts a pendulum slowed by friction past the last measurement, trained with one physics weight and shown with no curve fit beside it.
- **Why it hurts:** a wrong equation or a poor weight still gives a confident answer, and nothing shows that it is off.
- **How to spot it:** one physics weight, no plain network or curve fit beside it, or an equation nobody checked against data.
- **How to fix it:** compare with a plain network and a simple curve fit, try two or three weights, and score held-back measurements.
- **In this repo:** the `fit-auditor` reviewer checks for this.

## Evaluation (checked by `evaluation-skeptic`)
### Wrong metric for imbalanced classes
- **What it is:** [accuracy](glossary.md#scores-for-predicting-categories), the share of predictions that are right, is the headline score when one class is rare ([class imbalance](glossary.md#data-and-set-up)).
- **Example:** with 95% negatives, a model that always says "no" scores 95% accuracy.
- **Why it hurts:** that model catches no positives at all, so it is useless, and the accuracy hides it.
- **How to spot it:** accuracy is the headline score and one class is rare.
- **How to fix it:** report [recall](glossary.md#scores-for-predicting-categories), [precision](glossary.md#scores-for-predicting-categories), [F1](glossary.md#scores-for-predicting-categories), [balanced accuracy](glossary.md#scores-for-predicting-categories), or [PR-AUC](glossary.md#scores-for-predicting-categories), next to the baseline.
  Recall (also called sensitivity) is the share of real positives the model catches, and precision is the share of flagged cases that are real.
- **In this repo:** the `evaluation-skeptic` reviewer checks for this.

### Default threshold accepted without thought
- **What it is:** the model calls a row positive at the default [threshold](glossary.md#scores-for-predicting-categories) of 0.5, the score cut-off nobody chose.
- **Example:** a fraud model flags payments at 0.5, when a missed fraud costs far more than checking a false alarm.
- **Why it hurts:** a 0.5 cut-off is rarely right.
  The right one depends on what a miss costs compared with a false alarm.
- **How to spot it:** the model's yes or no answers are used directly.
  There is no threshold table and no stated cost for each mistake.
- **How to fix it:** choose the threshold on validation or [out-of-fold](glossary.md#splitting-and-validation) scores.
- **In this repo:** `predict()` used directly is the sign to look for.
  Choose the threshold with `dskit.tabular.thresholds`.
  The `evaluation-skeptic` reviewer checks for this.

### Test set reused for tuning
- **What it is:** you look at the test set more than once to pick a model or a setting ([tuning](glossary.md#fitting)).
- **Example:** you try several tree depths, score each on the test set, and keep the best one.
- **Why it hurts:** each look at the test set makes the final score look better than it is.
- **How to spot it:** the test set appears in more than one cell, or before the final model is fixed.
- **How to fix it:** tune with cross-validation or a validation split.
  Use the test set once, at the end.
- **In this repo:** the `evaluation-skeptic` reviewer checks for this.

### Result within noise
- **What it is:** two models differ by less than the normal wobble in their scores.
- **Example:** one model beats another on the test set, but the gap is smaller than how much either score moves between folds.
- **Why it hurts:** the difference is not real, so the "winner" may lose on the next sample.
- **How to spot it:** the gap is smaller than the spread across folds, or the test set has only a few dozen positives.
- **How to fix it:** report the spread or [confidence intervals](glossary.md#statistics) (a range of believable values).
  When scores tie, pick the simpler model.
- **In this repo:** the `evaluation-skeptic` reviewer checks for this.

### Scores that are too good to be true
- **What it is:** near-perfect results on a hard problem.
- **Example:** a model that predicts which customers will leave reports accuracy close to 1.
- **Why it hurts:** such scores usually mean a bug or leakage, not a breakthrough.
- **How to spot it:** accuracy or [R²](glossary.md#scores-for-predicting-numbers) is close to 1 where experts would not expect it.
- **How to fix it:** look for leakage and duplicates first.
  Only then believe it, and explain why the problem allows such high scores.
- **In this repo:** the `evaluation-skeptic` reviewer checks for this.

### Explanations read as causes
- **What it is:** [SHAP](glossary.md#fitting) and [LIME](glossary.md#fitting) explain the model, not the world.
  SHAP splits one prediction into a share per input, and LIME explains one prediction with a small straight-line model.
- **Example:** a report says "income raises the chance of a claim" because SHAP gives income a large share.
- **Why it hurts:** inputs that vary together share credit, so the credit can land on the wrong one.
  LIME is random, so one run can mislead.
- **How to spot it:** "X raises Y" from SHAP or LIME.
  No additivity check (do the shares add up to the prediction) and no permutation importance (how much the score drops when one column is shuffled).
  LIME run once, or training rows explained.
- **How to fix it:** say "the model leans on X".
  Check that the shares add up and that LIME gives the same answer across several seeds.
  See [explaining-models.md](explaining-models.md).
- **In this repo:** `dskit.explain.additivity_gap` checks the shares and `lime_stability` checks LIME across seeds.
  The `evaluation-skeptic` reviewer checks for this.

## Statistics (checked by `stats-skeptic`)
### Violated test assumptions
- **What it is:** tests like the [t-test](glossary.md#statistics) rely on [assumptions](glossary.md#statistics), such as independent rows, roughly normal (bell-shaped) data, and equal spread.
- **Example:** you compare two small groups with a t-test, and one group has a long tail of very high values.
- **Why it hurts:** if the assumptions fail, the [p-value](glossary.md#statistics) is unreliable.
- **How to spot it:** no check for normal shape or equal spread.
  Small, lopsided samples.
- **How to fix it:** use the rank-based or [Welch](glossary.md#statistics) version, and for repeated or grouped rows, use a paired or grouped method.
- **In this repo:** `dskit.stats.tests.normality_by_group` and `equal_variance` run the checks.
  `dskit.stats.tests.compare_groups` picks the test for you.
  The `stats-skeptic` reviewer checks for this.

### Multiple comparisons
- **What it is:** [multiple comparisons](glossary.md#statistics) means running many tests, so some look "significant" by chance alone.
- **Example:** run twenty tests and expect about one to look "significant" by chance alone.
- **Why it hurts:** the significant results you report may be luck.
- **How to spot it:** many p-values, no correction, and only the significant ones reported.
  Or predictors kept for being significant, then their p-values read from the same data.
- **How to fix it:** correct for it with [Holm or Bonferroni](glossary.md#statistics), or after [ANOVA](glossary.md#statistics) with a test that compares every pair of groups and allows for how many pairs there are.
  Report every test you ran.
- **In this repo:** `tukey_hsd` is the pairwise test to use after ANOVA.
  The `stats-skeptic` reviewer checks for this.

### Effect too small to matter
- **What it is:** with lots of data, tiny differences that do not matter still come out statistically significant.
- **Example:** a large survey finds a significant gap in average sleep between two groups, and the gap is a few minutes a night.
- **Why it hurts:** "significant" sounds important, so readers act on a gap that changes nothing in practice.
- **How to spot it:** a p-value is reported with no [effect size](glossary.md#statistics) (how big the difference is) and no real-world units.
- **How to fix it:** report the effect size and the difference in real units.
- **In this repo:** `cohens_d` and `cramers_v` give effect sizes.
  The `stats-skeptic` reviewer checks for this.

### Correlation read as causation
- **What it is:** two things moving together does not show that one causes the other.
- **Example:** ice cream sales and drownings rise together, because both go up in hot weather.
- **Why it hurts:** acting on a link that is not a cause does not bring the change you expect.
- **How to spot it:** words like "causes", "drives", or "leads to" about observed data or model coefficients.
- **How to fix it:** say "is linked with" and name likely [confounders](glossary.md#statistics) (third factors that move both).
  Proving a cause needs an experiment or a causal study design.
- **In this repo:** the `stats-skeptic` reviewer checks for this.

### Cleaning that depends on the outcome
- **What it is:** rows removed by gaps, outlier fences (cut-offs that mark extreme values), or filters differ by outcome.
- **Example:** patients who left a study early have gaps in their records, so dropping rows with gaps removes them.
- **Why it hurts:** the result then describes the kept rows only.
- **How to spot it:** a step that drops rows with gaps, or a fence, removes many rows.
  Count the removed rows in each outcome group.
- **How to fix it:** keep the rows (fill gaps inside the pipeline), or show the result with and without the filter.
  Filling does not fix gaps that depend on the outcome, so show both in that case.
- **In this repo:** look for `dropna()`.
  The `stats-skeptic` reviewer checks for this.

## Clustering and themes (checked by `fit-auditor`, `stats-skeptic`, and `evaluation-skeptic`)
### Clustering always returns groups
- **What it is:** [clustering](glossary.md#patterns-time-and-text) methods such as k-means, hierarchical clustering, a [topic model (NMF)](glossary.md#patterns-time-and-text), and the rest return the number of groups you ask for, even from random noise.
- **Example:** give k-means a table of random numbers, and it returns exactly as many groups as you asked for.
- **Why it hurts:** groups found in noise lead to decisions about people or texts that do not differ.
- **How to spot it:** groups are reported with no [silhouette score](glossary.md#patterns-time-and-text), no stability check, and no second method.
  A good silhouette alone does not prove groups: noise can pass it.
- **How to fix it:** compare more than one method and check that the groups stay the same across reruns.
  A density method ([HDBSCAN](glossary.md#patterns-time-and-text)) that finds no groups is a warning.
- **In this repo:** use `compare_methods` and `stability` in `dskit.cluster.segmentation`.
  The `fit-auditor`, `stats-skeptic`, and `evaluation-skeptic` reviewers check for this.

### Number of groups treated as a fact
- **What it is:** the number of groups or themes is a choice you make, not something the data proves.
- **Example:** "there are 4 kinds of customer", with no comparison of other numbers.
- **Why it hurts:** readers take a setting you picked as a finding about the world.
- **How to spot it:** one number of groups is reported, and no other number was tried.
- **How to fix it:** show a few values side by side and say why you picked one.
- **In this repo:** `silhouette_by_k` and `choose_n_themes` show the values side by side.
  The `fit-auditor` reviewer checks for this.

### Features on different scales
- **What it is:** distance-based methods let the column with the biggest numbers decide the groups alone.
- **Example:** income in thousands next to ratings from 1 to 5, with no scaling before clustering.
- **Why it hurts:** the groups then follow that one column and ignore the others.
- **How to spot it:** columns with very different ranges go into clustering unscaled.
- **How to fix it:** scale first, or say why one column should count for more.
- **In this repo:** `scale_frame` does the scaling.
  The `fit-auditor` reviewer checks for this.

### Groups that change when the seed changes
- **What it is:** a rerun with another random start, set by the [seed](glossary.md#data-and-set-up), gives different groups.
- **Example:** you rerun k-means with a different seed, and customers move between groups.
- **Why it hurts:** groups that change between reruns are not real enough to act on.
- **How to spot it:** one run, one seed, no agreement score between runs.
- **How to fix it:** report [cluster stability](glossary.md#patterns-time-and-text), the [adjusted Rand index](glossary.md#patterns-time-and-text) (agreement between two groupings) across reruns on a random 90% of the rows, each with a new seed.
  Stability below about 0.8 means the groups change too much between runs, so don't act on them.
  A score above 0.8 is not proof either.
  Shuffled columns with no real groups can also score high.
- **In this repo:** `stability` reports this score.
  The `fit-auditor` reviewer checks for this.

### Reading too much into a theme's top words
- **What it is:** a list of top words is not a theme name.
- **Example:** a theme's top words come from greetings, signatures, or one long message.
- **Why it hurts:** the theme gets a name that does not match what its messages are about.
- **How to spot it:** themes named from top words only, with no example messages read.
- **How to fix it:** read example messages for every theme and rename it in plain words.
  Drop themes made of filler.
- **In this repo:** `example_texts` shows the messages for each theme.
  The `stats-skeptic` reviewer checks for this.

### A theme that is really one product or one customer
- **What it is:** a "topic" can be one product, one customer writing many times, or one copied template.
- **Example:** most messages in a theme come from one customer who wrote in many times.
- **Why it hurts:** the theme looks like a common concern when it is one source.
- **How to spot it:** most of a theme's messages share one product, author, or near-identical text.
- **How to fix it:** cross-tabulate themes with product or author.
  Report such themes as what they are.
- **In this repo:** the `stats-skeptic` reviewer checks for this.
