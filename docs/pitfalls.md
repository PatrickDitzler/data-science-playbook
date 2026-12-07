# Data science pitfalls

Every reviewer in `ai/agents/` works from this checklist: what each mistake means, how to spot it and how to fix it. Terms are in [glossary.md](glossary.md).

## Leakage (checked by `leakage-auditor`)
### Target leakage
- **Meaning:** a feature holds the answer, or something only known after the answer. The model looks brilliant in testing and fails in real use.
- **Detect:** one feature dominates. A feature is recorded after the outcome, such as a refund date when predicting a refund. Scores are near perfect.
- **Fix:** drop the feature, or rebuild it from information you would have at prediction time.

### Train/test contamination
- **Meaning:** information from the test set reaches training, so the test score is no longer a fair preview.
- **Detect:** a step such as scaling, filling gaps, picking features or target encoding runs before `train_test_split`, or on all the data.
- **Fix:** split first. Then fit every step on the training rows only.

### Preprocessing fitted outside the pipeline
- **Meaning:** a scaler or encoder learned from all rows, including the rows later used to score the model.
- **Detect:** `fit` or `fit_transform` is called on a table before cross-validation, not inside `dskit.tabular.pipelines.make_pipeline`.
- **Fix:** put every transformation inside the pipeline, so cross-validation refits it on each fold.

### Duplicated rows across splits
- **Meaning:** the same row, person or item sits in both training and test data. The model is then tested on what it memorised.
- **Detect:** count exact duplicates and repeated IDs. Check whether test rows also appear in training.
- **Fix:** drop duplicates before splitting, or keep each group on one side (`GroupKFold`, `GroupShuffleSplit`).

### Time-ordered data split at random
- **Meaning:** a random split lets the model learn from the future to predict the past.
- **Detect:** the data has dates and the split shuffles them. The test period overlaps the training period.
- **Fix:** train on earlier data and test on later data (`TimeSeriesSplit`, or a holdout at the end).

## Fit (checked by `fit-auditor`)
### No baseline
- **Meaning:** without a simple benchmark, such as always predicting the average, nobody can tell if the model helps.
- **Detect:** the results have no `DummyRegressor`, `DummyClassifier`, naive forecast or most-common-class row.
- **Fix:** add the baseline as the first row of every comparison table.

### Overfitting
- **Meaning:** the model memorised the training data, noise included, and does worse on new data.
- **Detect:** the training score is clearly better than the validation score. The gap grows as the model gets more complex.
- **Fix:** use a simpler model, more regularisation, fewer features or more data. For neural networks, use early stopping or dropout. Tune with cross-validation.

### Underfitting
- **Meaning:** the model is too simple to catch the pattern, so it does poorly everywhere.
- **Detect:** training and validation scores are both close to the baseline.
- **Fix:** add more useful features, use a more flexible model or lower the regularisation.

### Unstable cross-validation scores
- **Meaning:** the score swings a lot between folds, so one number hides how unsure it is.
- **Detect:** report the standard deviation across folds. Watch for a spread as big as the gap between models.
- **Fix:** use more folds or repeats, more data or a simpler model. Report the mean and spread together.

### Too little data for the model
- **Meaning:** a model with many settings to learn, trained on a few hundred rows, learns noise.
- **Detect:** there are few rows per feature. The learning curve is still climbing.
- **Fix:** use a simpler model or fewer features, collect more data, or call the result exploratory.

### A physics-informed model with no simple check
- **Meaning:** a PINN is only as good as its equation, and its answer moves with the physics weight.
- **Detect:** one physics weight, no plain network or curve fit beside it, or an equation nobody checked against data.
- **Fix:** compare with a plain network and a simple curve fit, try two or three weights, and score held-back measurements.

## Evaluation (checked by `evaluation-skeptic`)
### Wrong metric for imbalanced classes
- **Meaning:** with 95% negatives, a model that always says "no" scores 95% accuracy and is useless.
- **Detect:** accuracy is the headline score and one class is rare.
- **Fix:** report recall, precision, F1, balanced accuracy or PR-AUC, next to the baseline.

### Default threshold accepted without thought
- **Meaning:** a 0.5 cut-off is rarely right. The right one depends on what a miss costs compared with a false alarm.
- **Detect:** `predict()` is used directly. There is no threshold table and no stated cost for each mistake.
- **Fix:** choose the threshold on validation or out-of-fold scores with `dskit.tabular.thresholds`.

### Test set reused for tuning
- **Meaning:** each look at the test set to pick a model or setting makes the final score look better than it is.
- **Detect:** the test set appears in more than one cell, or before the final model is fixed.
- **Fix:** tune with cross-validation or a validation split. Use the test set once, at the end.

### Result within noise
- **Meaning:** if two models differ by less than the normal wobble in their scores, the difference is not real.
- **Detect:** the gap is smaller than the spread across folds, or the test set has only a few dozen positives.
- **Fix:** report the spread or confidence intervals. When scores tie, pick the simpler model.

### Scores that are too good to be true
- **Meaning:** near-perfect results on a hard problem usually mean a bug or leakage, not a breakthrough.
- **Detect:** accuracy or R² is close to 1 where experts would not expect it.
- **Fix:** look for leakage and duplicates first. Only then believe it, and explain why the problem is easy.

### Explanations read as causes
- **Meaning:** SHAP and LIME explain the model, not the world. Inputs that vary together share credit. LIME is random.
- **Detect:** "X raises Y" from SHAP or LIME. No additivity check or permutation importance. LIME run once. Training rows explained.
- **Fix:** say "the model leans on X". Check `dskit.explain.additivity_gap` and `lime_stability`. See [explaining-models.md](explaining-models.md).

## Statistics (checked by `stats-skeptic`)
### Violated test assumptions
- **Meaning:** tests like the t-test assume things, such as independent rows, roughly normal data and equal spread. If these fail, the p-value is unreliable.
- **Detect:** no check for normal shape or equal spread (`dskit.stats.tests.normality_by_group`, `equal_variance`). Small, lopsided samples.
- **Fix:** use the rank-based or Welch version. `dskit.stats.tests.compare_groups` picks for you.

### Multiple comparisons
- **Meaning:** run twenty tests and expect about one to look "significant" by chance alone.
- **Detect:** many p-values, no correction, and only the significant ones reported. Or predictors kept for being significant, then their p-values read from the same data.
- **Fix:** correct for it (Holm or Bonferroni, or `tukey_hsd` after ANOVA). Report every test you ran.

### Effect too small to matter
- **Meaning:** with lots of data, tiny differences that do not matter still come out statistically significant.
- **Detect:** a p-value is reported with no effect size and no real-world units.
- **Fix:** report the effect size (`cohens_d`, `cramers_v`) and the difference in real units.

### Correlation read as causation
- **Meaning:** two things moving together does not show that one causes the other.
- **Detect:** words like "causes", "drives" or "leads to" about observed data or model coefficients.
- **Fix:** say "is linked with" and name likely confounders. Proving a cause needs an experiment or a causal study design.

### Cleaning that depends on the outcome
- **Meaning:** rows removed by gaps, outlier fences or filters differ by outcome, so the result describes the kept rows only.
- **Detect:** a `dropna()` or a fence removes many rows. Count the removed rows in each outcome group.
- **Fix:** keep the rows (fill gaps inside the pipeline), or show the result with and without the filter.

## Clustering and themes (checked by `fit-auditor`, `stats-skeptic` and `evaluation-skeptic`)
### Clustering always returns groups
- **Meaning:** k-means, hierarchical clustering, NMF and the rest return the number of groups you ask for, even from random noise.
- **Detect:** groups are reported with no silhouette score, no stability check and no second method. A good silhouette alone does not prove groups: noise can pass it.
- **Fix:** check `compare_methods` and `stability` in `dskit.cluster.segmentation`. A density method (HDBSCAN) that finds no groups is a warning.

### Number of groups treated as a fact
- **Meaning:** the number of groups or themes is a choice you make, not something the data proves.
- **Detect:** "there are 4 kinds of customer" with no comparison of other numbers.
- **Fix:** show a few values side by side (`silhouette_by_k`, `choose_n_themes`) and say why you picked one.

### Features on different scales
- **Meaning:** distance-based methods let the column with the biggest numbers decide the groups alone.
- **Detect:** income in thousands next to ratings from 1 to 5, with no scaling before clustering.
- **Fix:** scale first (`scale_frame`), or say why one column should count for more.

### Groups that change when the seed changes
- **Meaning:** if a rerun with another random start gives different groups, they are not real enough to act on.
- **Detect:** one run, one seed, no agreement score between runs.
- **Fix:** report `stability` (adjusted Rand index across reruns). Below about 0.8, do not act on the groups. Above it is needed but not enough: shuffled columns with no groups can also score high.

### Reading too much into a theme's top words
- **Meaning:** a list of top words is not a theme name. Words can come from greetings, signatures or one long message.
- **Detect:** themes named from top words only, with no example messages read.
- **Fix:** read `example_texts` for every theme and rename it in plain words. Drop themes made of filler.

### A theme that is really one product or one customer
- **Meaning:** a "topic" can be one product, one customer writing many times, or one copied template.
- **Detect:** most of a theme's messages share one product, author or near-identical text.
- **Fix:** cross-tabulate themes with product or author. Report such themes as what they are.
