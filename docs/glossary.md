# Glossary

Plain meanings of the terms you meet in this playbook, and why each one matters.

## Data and set-up
- **Row / observation:** one thing being described, such as a customer, a test or a day. Most methods assume rows do not copy each other.
- **Feature:** a column the model uses to make its guess, such as age or income. The model can only learn from what its features carry.
- **Target:** the column you want to predict or explain, such as churned yes/no or house price. Every choice of model and score follows from it.
- **Identifier column:** a label such as a customer ID, unique to each row. Used as a feature, it lets the model memorise rows instead of learning.
- **Categorical / numeric:** a column of labels (colour, country) versus a column of amounts (price, age). Each kind needs different handling.
- **Class imbalance:** one outcome is much rarer than the other, such as 2% fraud. Plain accuracy then hides a model that finds nothing.
- **Codebook:** the document that says what each code in a survey means, such as 7 for "don't know". Read it before you average anything.
- **Synthetic stand-in:** made-up data with the same columns as a real dataset. It lets code run when the real data is missing, but its results mean nothing.
- **FAST mode:** `DSKIT_FAST=1` runs every notebook on a small sample or a synthetic stand-in. It checks that code runs; its numbers are not results.
- **Template:** a notebook in `templates/` that you copy with `uv run dskit new` and point at your own data.
- **CONFIG:** the settings dictionary at the top of each template. It should be the only cell you edit.
- **Seed:** a fixed number that makes random steps repeat exactly (`dskit.settings.SEED`). It lets anyone rerun your work and get the same numbers.

## Splitting and validation
- **Training set / validation set:** the rows the model learns from, and rows kept aside to compare models and choose settings.
- **Test set / holdout:** rows locked away and used once at the end. They show how the final model does on data it has never seen.
- **Cross-validation:** split the training rows into k parts (**folds**), train on all but one, score on that one, and repeat. It gives a steadier score than one split.
- **Out-of-fold predictions:** each training row's prediction from the round where it was left out. They give a fair preview of new data.
- **Pipeline:** a chain of steps (fill gaps, scale, encode, model) fitted together. Each step then learns only from training rows, so test scores stay honest.
- **Leakage:** the model sees information in training that it would not have in real use. Scores look great and then fail. See [pitfalls](pitfalls.md#target-leakage).
- **Baseline:** the simplest possible guess, such as the average or "tomorrow equals today". A model is only worth using if it beats it.

## Fitting
- **Model:** a rule learned from data that turns features into a prediction.
- **Preprocessing / encoding:** filling gaps, scaling, and turning labels into numbers (**one-hot encoding**: one 0/1 column per label). Most models need numbers only.
- **Logistic regression:** turns a weighted sum of features into a probability. It is the standard first model for yes or no, and easy to read.
- **Log-odds:** the scale logistic regression works on. 0 means 50/50, and higher means "yes" is more likely. Its coefficients are in this unit.
- **Naive Bayes / SVM:** two classic classifiers. Naive Bayes counts how often each word goes with each class. An SVM finds the widest gap between classes.
- **Loss / early stopping:** loss is the error training tries to shrink. Early stopping ends training when the validation loss stops improving, which limits overfitting.
- **Gradient boosting (XGBoost):** many small decision trees, each fixing the mistakes of the ones before. It is often the strongest model on tables.
- **Hyperparameter / tuning:** a setting you choose before training, such as tree depth. Tuning tries values and keeps the one that scores best on validation data.
- **Overfitting:** the model memorises the training rows, noise included, like learning last year's exam answers. It looks great there and does worse on new data. Regularisation, a penalty that keeps a model simple, limits it.
- **Underfitting:** the model is too simple to catch the pattern. It does poorly on training and new data alike.
- **Learning curve:** score plotted against the number of training rows. It shows whether collecting more data would help.
- **Contribution:** how far one input pushed one prediction up or down from the average prediction. It describes the model, not a cause in the world.
- **SHAP:** splits a prediction into one contribution per input, so you can see what pushed it up or down. The average prediction plus the contributions equals the prediction.
- **LIME:** explains one prediction with a small straight-line model. It fits it on made-up rows drawn from the training data, weighted towards rows like this one. It is random, so check it with several seeds.

## Scores for predicting numbers
- **Residual:** the actual value minus the predicted value, for one row. Patterns in residuals show what the model gets wrong.
- **OLS / coefficient:** ordinary least squares fits the line with the smallest squared misses. A coefficient is how far the prediction changes per unit of one feature.
- **MAE / RMSE:** mean absolute error and root mean squared error, the typical miss in the target's own units. RMSE punishes big misses more.
- **MAPE:** mean absolute percentage error, the typical miss as a percentage. It breaks when true values are near zero.
- **R²:** the share of the ups and downs in the target that the model explains. 0 is no better than the average, and 1 is perfect.
- **Multicollinearity / VIF:** features that carry nearly the same information. A VIF (variance inflation factor) above about 5 to 10 makes coefficients unreliable.

## Scores for predicting categories
- **Accuracy:** the share of predictions that are right. It misleads when one class is rare.
- **Balanced accuracy:** the average recall across classes. It stays fair when one class is rare.
- **Precision:** of the cases flagged positive, the share that really are. Low precision means many false alarms.
- **Recall (sensitivity):** of the real positives, the share the model catches. Recall 0.56 means it finds 56 in 100 and misses 44.
- **F1:** one number that balances precision and recall. It is high only when both are high.
- **Confusion matrix:** a table counting right and wrong predictions for each class. It shows which mistakes the model makes, not only how many.
- **Probability / score:** how sure the model is that a row is positive, from 0 to 1.
- **Threshold:** the score at or above which a row is called positive. The default 0.5 is often wrong, so pick it from the cost of each mistake.
- **ROC-AUC:** the chance the model scores a random positive above a random negative. 0.5 is guessing, and 1 is perfect.
- **PR-AUC (average precision):** precision averaged across all levels of recall. It tells you more than ROC-AUC when positives are rare.
- **Calibration:** whether predicted probabilities match real rates. Of rows scored 0.8, about 80 in 100 should be positive. Reweighting or resampling the classes shifts the probabilities, so check before you read a score as a chance.

## Statistics
- **Hypothesis test:** a check of whether a difference in the data is bigger than chance alone would usually give.
- **p-value:** how often a gap this big would appear by chance if there were no real difference. It is not the chance the finding is true.
- **Significance level (alpha):** the p-value cut-off you pick in advance, usually 0.05. Picking it first stops you moving the goalposts.
- **Effect size:** how big a difference is, in real units or in units of the data's spread (Cohen's d, Cramér's V). A tiny p-value can still mean a tiny effect.
- **Standard deviation:** the typical distance of values from their average. It tells you whether a gap is large for this data.
- **Interquartile range (IQR) / skew:** the IQR is the span of the middle half of the values. Skew is a long tail on one side. Both shape how you spot outliers.
- **t-test / Welch test / ANOVA:** tests for a gap in averages. A t-test compares two groups, Welch's allows unequal spread, and ANOVA compares three or more.
- **Confidence interval:** a range of believable values for a quantity, given the data. A wide one means the data cannot pin the value down.
- **Assumption:** a condition a test relies on, such as normal data, equal spread or independent rows. Broken assumptions give wrong p-values. Non-parametric tests use ranks and assume less.
- **Multiple comparisons:** running many tests, so some come out "significant" by luck. Correct for it or report how many you ran.
- **Confounder:** a third factor that influences both things you compare. It can make a link appear where there is no cause.
- **Weighted estimate:** an average where each row counts by how many people it stands for (survey weights). It corrects for groups the sample covers too much or too little.

## Patterns, time and text
- **Clustering:** grouping similar rows without a target. **k-means** needs you to choose the number of groups, k.
- **Elbow plot:** how tightly the clusters fit for each k. Where the line stops falling fast is a sensible k.
- **Gaussian mixture:** clustering that lets groups overlap and gives each row a chance of belonging to each group.
- **Silhouette score:** how much closer each row is to its own cluster than to the next one, from -1 to 1. Higher means clearer groups.
- **Density clustering (HDBSCAN):** finds crowded areas of any shape and leaves rows in empty areas without a group.
- **Adjusted Rand index:** how much two groupings of the same rows agree. 1 is identical, and 0 is chance.
- **Cluster stability:** how much the groups stay the same when you rerun on slightly different rows. Unstable groups should not drive decisions.
- **Dimensionality reduction:** squeezing many columns into a few, for plotting or modelling.
- **PCA:** principal component analysis finds the directions in which the data varies most. **Explained variance** is how much each one keeps.
- **t-SNE:** draws similar rows close together in 2D. Distances between clusters on the plot mean little, so do not measure them.
- **Time series / trend / seasonality:** values in time order. The trend is the long-run rise or fall. Seasonality is a pattern that repeats each cycle.
- **Smoothing / moving average:** in forecasting, averaging recent values to forecast the next one. Compare it with the naive forecast, "next equals last". In counting text, smoothing adds a small number to every count (add-k), so unseen words do not get a chance of 0.
- **Token:** a word, a piece of a word or a single character. It is the unit a text model reads, and each model takes only so many at once.
- **TF-IDF:** word counts, weighted down for words that appear in almost every document, so rare telling words stand out.
- **Topic model (NMF):** treats each text as a mix of themes and each theme as a mix of words. It finds themes without labels.
- **Perplexity:** how surprised a language model is by new text, so lower is better. t-SNE uses the same word for a different thing: roughly how many neighbours each point looks at.
- **Neural network / epoch:** a model built from layers of simple units. An epoch is one pass over the training data.
- **Derivative / differential equation:** a derivative is a rate of change, such as speed for position. A differential equation links a quantity to its derivatives, as laws of motion do.
- **Physics-informed neural network (PINN) / extrapolation:** a network whose loss also counts how far it is from obeying a known equation. That keeps it sensible in extrapolation: predicting beyond the range of the data.
- **Pretrained, open-weight model / fine-tuning:** a published model whose weights you can download. Fine-tuning trains it a bit more on your own labelled examples.
- **LoRA adapter:** a small add-on you train instead of the whole model. It is cheap to train and store, and often nearly as good.
