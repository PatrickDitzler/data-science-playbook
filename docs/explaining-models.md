# Explaining a model with SHAP and LIME

A model can score well and still leave people asking, "Why did it say that?"
Two tools help answer it.

[SHAP](glossary.md#fitting) gives each input a share of the credit for one prediction.
[LIME](glossary.md#fitting) builds changed copies of one row, watches how the prediction moves, and fits a simple model to what it sees.

The helper code is in `src/dskit/explain.py`.
It returns plain tables, so you draw the charts yourself.
To try both on your own CSV, start from the `04-classification/explain_a_model` template:

```powershell
uv run dskit new 04-classification/explain_a_model projects/my-explainer
```

The `tabular_regression` and `text_classification` templates also have an optional "Explain the model" section.
Turn it on with `EXPLAIN` in `CONFIG`.

## When to use which

| | SHAP | LIME |
|---|---|---|
| What it does | Splits one prediction into a contribution from each input | Fits a straight-line model to changed copies of one row |
| Adds up? | Yes | No |
| Overall ranking | Yes, the average size of each input's contribution | No, one row at a time |
| Speed | Fast and exact for tree models; slower for other models | Fast; you choose the number of samples |
| Text | Awkward | Yes, word by word |
| Random? | No, for tree models | Yes |

SHAP adds up: the average prediction plus the contributions equals the prediction.
LIME's weights do not add up.
Each one compares the row's value range with the other ranges, not a share of the prediction.
On tables, LIME samples its changed rows from the whole training data, so its weights change little between rows.
Because LIME is random, run it with several seeds.

The unit of a SHAP contribution depends on what you explain.
The template explains the whole pipeline, the preprocessing and the model together, so its contributions are in probability.
A pipeline gets SHAP's general method, which is slower than the tree method and samples its values when there are more than 10 inputs.
A boosted tree classifier with two classes, explained on its own, gives contributions in [log-odds](glossary.md#fitting), the scale where 0 means 50/50.

Use **SHAP** for tables: the overall ranking, single rows, and dependence plots.
Use **LIME** for text, and as a second opinion on single table rows.
On tables, LIME's view is close to a whole-data ranking, so agreement with SHAP is weak evidence about one row.
For how predictions change with one input, a SHAP dependence plot covers most needs.
scikit-learn's `PartialDependenceDisplay` is the standard alternative.

## How to read each chart

* **SHAP ranking** (bars from zero): the average size of each input's contribution over the test rows.
  A long bar means the input moves predictions a lot.
  It says nothing about direction.
* **SHAP for one row** (bars left and right of zero): the prediction starts at the average.
  Each bar to the right pushes it up, and each bar to the left pushes it down.
  The bars add up to the gap between the average and this row's prediction.
* **LIME for one row**: the same layout.
  Labels such as `fare <= 7.90` show the value range LIME compared.
  Each bar compares the row's range with the other ranges, so bars need not add up.
* **Dependence plot**: one dot per row, the input's value across, its SHAP contribution up.
  A rising cloud means higher values push predictions up.
  A wide spread at one value means other inputs change how hard this one pushes.
* **Word weights** (text): words with positive weight pushed toward the class explained.

## A worked reading

This is test row 0 in the `explain_a_model` template, run on the Titanic data.
The model is a gradient-boosted tree model.
Its test [ROC-AUC](glossary.md#scores-for-predicting-categories) is 0.811, against 0.5 for the baseline.
It ranks a random survivor above a random non-survivor about 81 times in 100, where guessing manages 50.
The passenger is a 24-year-old man in third class.
He paid a fare of 24.15 and traveled with two siblings or a spouse.

* The average prediction is 0.39.
  The model gives him 0.01.
  He did not survive.
* SHAP: being male pulls him down by 0.111, the fare by 0.084, and his age by 0.070.
  Third class pulls him down by 0.067.
  Each input lowers his chance a little.
* LIME agrees on the biggest one: `sex=male` gets a weight of -0.349.
  After that the two differ.
  LIME puts third class and traveling with family next.
  It gives the fare range almost nothing (0.020).
  They share one of their top three inputs (33%).
* LIME is stable for this row (mean agreement 0.8 across seeds, lowest 0.67).

In plain words: the model scores him far below average, and being a man matters most.
SHAP and LIME agree on that and differ on the rest.
When the two views differ, report only what they share.
This is how the model reasons.
It does not say that being a man made anyone less likely to survive.

## Checks to run every time

1. **Additivity:** the average plus the SHAP contributions must equal the model's output.
   `dskit.explain.additivity_gap` should be near 0.
   With more than 10 inputs, a pipeline's values are sampled and add up either way, so a gap near 0 does not show that they are steady.
2. **Second ranking:** compare the SHAP ranking with permutation importance on test rows (how much the score drops when one input's values are shuffled).
   Look into any input the two rank far apart.
3. **Held-out rows only:** explain test rows, never the rows the model trained on.
4. **LIME stability:** run `dskit.explain.lime_stability` with several seeds.
   A mean agreement below about 0.7 means the LIME view of that row is not reliable.

## Limits

* **It explains the model, not the world.**
  A large contribution says the model leans on an input.
  It does not say the input causes the outcome.
  The pitfall [explanations read as causes](pitfalls.md#explanations-read-as-causes) covers this.
* **Inputs that move together share credit.**
  Class and fare carry much the same information.
  The split of credit between them can look arbitrary.
* **A weak model gives weak explanations.**
  Check the model beats its baseline first.
* **LIME is random.**
  One run can mislead.
  Report its stability.
