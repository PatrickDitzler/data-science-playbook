# Explaining a model with SHAP and LIME

A model that scores well still leaves people asking "why did it say that?". Two standard
tools answer that question. SHAP (SHapley Additive exPlanations) shares out each prediction
among the inputs. LIME (Local Interpretable Model-agnostic Explanations) fits a small, simple
model on made-up rows weighted towards the one explained. The shared helpers live in `src/dskit/explain.py`. They return
plain tables, so you draw the charts yourself. To try both on your own CSV, start from the
`04-classification/explain_a_model` template:

```powershell
uv run dskit new 04-classification/explain_a_model projects/my-explainer
```

The `tabular_regression` and `text_classification` templates also
have an optional "Explain the model" section. Turn it on with `EXPLAIN` in `CONFIG`.

## When to use which

| | SHAP | LIME |
|---|---|---|
| What it does | Splits one prediction into a contribution from each input | Fits a small straight-line model on made-up rows weighted towards one row. On tables it samples from the whole training data, so its weights change little between rows |
| Adds up? | Yes. Average prediction plus contributions equals the prediction | No. Each weight compares the row's value range with the others, not a share of the prediction |
| Overall ranking | Yes, the average size of each input's contribution | No, one row at a time |
| Speed | Fast and exact for tree models; slower for other models | Fast; you choose the number of samples |
| Text | Awkward | Yes: which words pushed the prediction |
| Random? | No, for tree models | Yes. Run it with several seeds |

Use **SHAP** for tables: the overall ranking, single rows and dependence plots. Use
**LIME** for text, and as a second opinion on single table rows. On tables, LIME's view
is close to a whole-data ranking, so agreement with SHAP is weak evidence about one row.
For how predictions change with one input, a SHAP dependence plot covers most needs.
scikit-learn's `PartialDependenceDisplay` is the standard alternative.

## How to read each chart

* **SHAP ranking** (bars from zero): the average size of each input's contribution over
  the test rows. A long bar means the input moves predictions a lot. It says nothing about
  direction.
* **SHAP for one row** (bars left and right of zero): the prediction starts at the average.
  Each bar to the right pushes it up, each bar to the left pushes it down. The bars add up
  to the gap between the average and this row's prediction.
* **LIME for one row**: the same layout. Labels such as `fare <= 7.90` show the value range
  LIME compared. Each bar compares the row's range with the other ranges, so bars need
  not add up.
* **Dependence plot**: one dot per row, the input's value across, its SHAP contribution
  up. A rising cloud means higher values push predictions up. A wide spread at one value
  means other inputs change how hard this one pushes.
* **Word weights** (text): words with positive weight pushed towards the class explained.

## A worked reading

This is test row 0 in the `explain_a_model` template, run on the Titanic data. The model
is a gradient-boosted tree model. Its test ROC AUC is 0.811, against 0.5 for the baseline.
It ranks a random survivor above a random non-survivor about 81 times in 100, where
guessing manages 50. The passenger is a 24-year-old man in third class. He paid a fare
of 24.15 and travelled with two siblings or a spouse.

* The average prediction is 0.39. The model gives him 0.01. He did not survive.
* SHAP: being male pulls him down by 0.111, the fare by 0.084 and his age by 0.070.
  Third class pulls him down by 0.067. Each input lowers his chance a little.
* LIME agrees on the biggest one: `sex=male` gets a weight of -0.349. After that the two
  differ. LIME puts third class and travelling with family next. It gives the fare range
  almost nothing (0.020). They share one of their top three inputs (33%).
* LIME is stable for this row (mean agreement 0.8 across seeds, lowest 0.67).

In plain words: the model scores him far below average, and being a man matters most.
SHAP and LIME agree on that and differ on the rest. When the two views differ, report
only what they share. This is how the model reasons. It does not say that being a man
made anyone less likely to survive.

## Checks to run every time

1. **Additivity:** the average plus the SHAP contributions must equal the model's output.
   `dskit.explain.additivity_gap` should be near 0.
2. **Second ranking:** compare the SHAP ranking with permutation importance on test rows
   (how much the score drops when one input's values are shuffled).
   Look into any input the two rank far apart.
3. **Held-out rows only:** explain test rows, never the rows the model trained on.
4. **LIME stability:** run `dskit.explain.lime_stability` with several seeds. A mean
   agreement below about 0.7 means the LIME view of that row is not reliable.

## Limits

* **It explains the model, not the world.** A large contribution says the model leans on
  an input. It does not say the input causes the outcome.
* **Inputs that move together share credit.** Class and fare carry much the same
  information. The split of credit between them can look arbitrary.
* **A weak model gives weak explanations.** Check the model beats its baseline first.
* **LIME is random.** One run can mislead. Report its stability.

Pitfalls to watch: [Explanations read as causes](pitfalls.md#explanations-read-as-causes).
Terms: [glossary](glossary.md).
