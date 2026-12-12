# Model card: income over 50K, logistic regression at threshold 0.25

This card fills in the [model card template](../../../templates/model_card.md) for the model in this example.
Every number comes from the executed [notebook](notebook.ipynb).

## What it does
It predicts whether a person earns over 50K a year from census answers such as age, education, occupation, marital status, and hours worked.
It calls a person a high earner when the predicted probability is 0.25 or more, a line chosen so it finds at least 8 in 10 high earners.

## Intended use
A teaching example of choosing a threshold on purpose.
The made-up use case is a mailing that should reach most high earners and can afford some wasted letters.

## Not for
Any decision about a real person's pay, credit, job, or benefits.
The data is too old, and the model was never checked for fairness across groups.

## Data
The UCI Adult (Census Income) table has 48,842 records from the 1994 US census, split into 39,073 for training and 9,769 for the test.
About 24% earn over 50K.
The sample is used unweighted, and 50K is in 1994 dollars.

## Evaluation
- On the test set it finds 85.0% of high earners (recall 0.850), where always predicting "50K or less" finds none.
- Its precision is 0.562, so a little over half the people it flags really earn over 50K.
- Its test ROC-AUC is 0.904, against 0.5 for random ranking.
- The threshold was chosen on out-of-fold predictions, and the test set was used once.
- No interval is printed for the test scores.
  In cross-validation the AUC of the models varied between folds by 0.002 to 0.004.
- Scores by sex, race, or age group were not computed.

## Limits
- Of the test records, 19 match a training record in every column.
  The data has no person ID, so we cannot tell whether they describe the same people.
- It describes 1994, not today's workers.
- Marital status, relationship, and sex move together, so their share of the explanation is hard to split.
- Sex is an input, so the model can treat men and women differently for that reason alone.
- The explanations describe the model, not what causes high income.

## Monitoring
Not deployed.
If it were, watch the share of people it flags each month, and its recall once true incomes are known.
A clear change in either is a reason to review the threshold or retrain.

## Owner and review
The playbook's maintainers.
Reviewed December 2026.
