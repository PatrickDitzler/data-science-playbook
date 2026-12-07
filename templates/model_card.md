# Model card: <model name>

A model card is a short note that travels with a model.
It says what the model is for, how well it does, and where it should not be used.
Fill it in when a model leaves the notebook, and update it when the model changes.

## What it does
What the model predicts, from which inputs, and the decision it supports (see the decision brief).

## Intended use
Who uses it, for what, and how often.

## Not for
Uses it was not built or tested for.

## Data
Where the training data comes from, its time period, how many rows, and who is missing from it.

## Evaluation
- Metric, threshold, and score on the test set, with the baseline beside it.
- How the test set was chosen, and how sure the number is (an interval, or the spread across folds).
- Scores for the groups that matter, if the model treats people.

## Limits
What the model gets wrong, what the data cannot show, and any input that could stand in for a protected trait.

## Monitoring
What to watch after launch, how often, and the level that triggers a review or a retrain.

## Owner and review
Who answers questions about the model, and the date of the next review.
