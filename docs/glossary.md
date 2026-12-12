# Glossary

Plain meanings of the terms you meet in this playbook, and why each one matters.

## Data and set-up
- **NPZ:** a file that holds several NumPy arrays, such as images and their labels.
- **Metric:** the number you use to judge success, such as the average error in days.
- **Row / observation:** one thing being described, such as a customer, a test, or a day. Most methods assume rows do not copy each other.
- **Feature:** a column the model uses to make its guess, such as age or income. The model can only learn from what its features carry.
- **Target:** the column you want to predict or explain, such as churned yes/no or house price. Every choice of model and score follows from it.
- **Identifier column:** a label such as a customer ID, unique to each row. Used as a feature, it lets the model memorize rows instead of learning.
- **Categorical / numeric:** a column of labels (color, country) versus a column of amounts (price, age). Each kind needs different handling.
- **Z-score / standardize:** a z-score is how many standard deviations a value sits from its column's average. Standardizing puts every column on that scale.
- **Class imbalance:** one outcome is much rarer than the other, such as 2% fraud. Plain accuracy then hides a model that finds nothing.
- **Codebook:** the document that says what each code in a survey means, such as 7 for "don't know". Read it before you average anything.
- **UTC (Coordinated Universal Time):** a shared clock for comparing dates across time zones. A message near midnight can fall in a different month on your local clock.
- **Stand-in data:** made-up data with the same columns as a real dataset. It lets code run when the real data is missing, but its results mean nothing.
- **Parquet:** a file format for tables. It is smaller and faster to read than CSV, and pandas reads it with `read_parquet`.
- **Join / key:** a join matches the rows of two tables on a shared key column, such as a customer ID. A left join keeps every row of the first table.
- **Pivot table:** a summary table with one grouping down the side and another across the top.
- **Regular expression (regex):** a short code that describes a text pattern, used to find or pull out parts of text.
- **Target encoding:** replaces each label in a column with the average target for that label. Learn it from training rows only, or it leaks the answer.
- **FAST mode:** a way to check the code on smaller runs. See [FAST mode](commands.md#fast-mode) for what happens with your own file. It checks that the code runs, and its numbers are not results.
- **Decision brief:** a one-page note, written before you open the data, on the decision, its owner, success, the metric, and the action after each result.
- **Template:** a notebook in `templates/` that you copy with `uv run dskit new` and point at your own data.
- **Worked example:** a notebook in `examples/` that answers one real question from start to finish, most often with real data.
- **CONFIG:** the settings dictionary at the top of each template. It should be the only cell you edit.
- **Seed:** a fixed starting point for random steps (`dskit.settings.SEED`). Hardware and library versions can still change results.

## Splitting and validation
- **Training set / validation set:** the rows the model learns from, and rows kept aside to compare models and choose settings.
- **Test set / holdout:** rows locked away and used once at the end. They show how the final model does on data it has never seen.
- **Stratified split:** a split that keeps the share of each class the same in every part. Use it when one class is rare.
- **Cross-validation:** split the training rows into k parts (**folds**), train on all but one, score on that one, and repeat. It gives a steadier score than one split.
- **Out-of-fold predictions:** each training row's prediction from the round where it was left out. They give a fair preview of new data.
- **Pipeline:** a chain of steps (fill gaps, scale, encode, model) fitted together. Each step then learns only from training rows, so test scores stay honest.
- **Leakage:** the model sees information in training that it would not have in real use. Scores look great and then fail. See [pitfalls](pitfalls.md#target-leakage).
- **Baseline:** the simplest possible guess, such as the average or "tomorrow equals today". A model is only worth using if it beats it.
- **Experiment log / optimism:** a table of every try on one problem, with what changed and its validation score. Choosing the best of many tries also picks the luckiest, so its validation score is too high, and that excess is the optimism.
- **Rolling origin (rolling backtest):** repeat the holdout test from several starting points in time, so the score does not hang on one split.

## Fitting
- **Model:** a rule learned from data that turns features into a prediction.
- **Preprocessing / encoding:** filling gaps, scaling, and turning labels into numbers (**one-hot encoding**: one 0/1 column per label). Most models need numbers only.
- **Logistic regression:** turns a weighted sum of features into a probability. It is the standard first model for yes or no, and easy to read.
- **Log-odds:** the scale logistic regression works on. 0 means 50/50, and higher means "yes" is more likely. Its coefficients are in this unit.
- **Naive Bayes / SVM:** two classic classifiers. Naive Bayes counts how often each word goes with each class. An SVM finds the widest gap between classes.
- **Decision tree:** a flowchart of yes or no questions about the features, learned from the data. Each leaf gives a prediction.
- **SVR:** support-vector regression. It fits a band around the data and ignores misses smaller than the band.
- **Perceptron:** the simplest neural unit. It nudges its weights each time it gets a training row wrong.
- **Loss / early stopping:** loss is the error training tries to shrink. Early stopping ends training when the validation loss stops improving, which limits overfitting.
- **Gradient boosting (XGBoost):** many small decision trees, each fixing the mistakes of the ones before. It is often the strongest model on tables.
- **Hyperparameter / tuning:** a setting you choose before training, such as tree depth. Tuning tries values and keeps the one that scores best on validation data.
- **Grid search:** tuning that tries every combination of the listed hyperparameter values and keeps the one with the best cross-validated score.
- **Random search:** tuning with a fixed budget of tries, each drawing one value per hyperparameter at random. It often finds good settings sooner than a grid.
- **Overfitting:** the model memorizes the training rows, noise included, like learning last year's exam answers. It looks great there and does worse on new data.
- **Regularization:** a penalty during training that keeps a model simple, which limits overfitting.
- **Dropout:** switching off random units of a neural network during training, so it memorizes less.
- **Underfitting:** the model is too simple to catch the pattern. It does poorly on training and new data alike.
- **Learning curve:** score plotted against the number of training rows. It shows whether collecting more data would help.
- **Contribution:** how far one input pushed one prediction up or down from the average prediction. It describes the model, not a cause in the world.
- **Permutation importance:** shuffle one input and measure how much the score drops. A big drop means the model relies on that input.
- **Surrogate model:** a simple model trained to copy another model or a set of clusters, so you can read what drives them.
- **SHAP:** splits a prediction into one contribution per input, so you can see what pushed it up or down. The average prediction plus the contributions equals the prediction. The name is short for SHapley Additive exPlanations.
- **LIME:** explains one prediction with a small straight-line model. It fits it on made-up rows drawn from the training data, weighted toward rows like this one. It is random, so check it with several seeds. The name is short for Local Interpretable Model-agnostic Explanations.

## Scores for predicting numbers
- **Residual:** the actual value minus the predicted value, for one row. Patterns in residuals show what the model gets wrong.
- **OLS / coefficient:** ordinary least squares fits the line with the smallest squared misses. A coefficient is how far the prediction changes per unit of one feature.
- **SSE / least squares:** the sum of squared errors, the squared misses added up. Least squares picks the line that makes it smallest.
- **Standardized coefficient:** a coefficient measured in standard deviations, so inputs in different units can be compared.
- **Prediction interval:** the range expected to hold one new row's value. It is wider than the confidence interval for the average.
- **MAE / RMSE:** mean absolute error and root mean squared error, the typical miss in the target's own units. RMSE punishes big misses more.
- **MAPE:** mean absolute percentage error, the typical miss as a percentage. It breaks when true values are near zero.
- **R²:** the share of the ups and downs in the target that the model explains. 0 is no better than the average, and 1 is perfect. On held-out rows it can fall below 0, which is worse than the average.
- **Multicollinearity / VIF:** features that carry nearly the same information. A VIF (variance inflation factor) above about 5 to 10 makes coefficients unreliable.

## Scores for predicting categories
- **Accuracy:** the share of predictions that are right. It misleads when one class is rare.
- **Balanced accuracy:** the average recall across classes. It stays fair when one class is rare.
- **Precision:** of the cases flagged positive, the share that really are. Low precision means many false alarms.
- **Recall (also called sensitivity):** of the real positives, the share the model catches. Recall 0.56 means it finds 56 in 100 and misses 44.
- **Specificity:** of the real negatives, the share the model correctly leaves alone.
- **F1:** one number that balances precision and recall. It is high only when both are high.
- **Macro F1:** F1 averaged over all classes, so a rare class counts as much as a common one.
- **Macro and weighted average:** two ways to sum up a score over several classes. The macro average gives every class the same weight, so a weak rare class pulls it down. The weighted average counts each class by its share of the rows; its recall always equals accuracy.
- **Per-class recall:** recall worked out for each class on its own: of the real cases of that class, the share the model labels correctly.
- **Confusion matrix:** a table counting right and wrong predictions for each class. It shows which mistakes the model makes, not only how many.
- **Probability / score:** how sure the model is that a row is positive, from 0 to 1.
- **Threshold:** the score at or above which a row is called positive. The default 0.5 is often wrong, so pick it from the cost of each mistake.
- **ROC-AUC:** the chance the model scores a random positive above a random negative. 0.5 is guessing, and 1 is perfect.
- **PR-AUC (average precision):** precision averaged across all levels of recall. Guessing scores the share of positives, not 0.5. It tells you more than ROC-AUC when positives are rare.
- **Oversampling:** copying the rare cases so the model sees more of them in training. It can help when one outcome is much rarer than the other. Copy training rows only.
- **Class weights:** a setting that makes a mistake on the rare outcome cost more in training than a mistake on the common one.
- **Odds:** the chance that something happens divided by the chance that it does not. A chance of 0.2 gives odds of 0.25, or 1 to 4.
- **Odds ratio:** how many times larger the odds of an outcome are in one group than in another. It is not the ratio of the two chances. 1 means no difference, and 0.5 means half the odds.
- **Calibration:** whether predicted probabilities match real rates. Of rows scored 0.8, about 80 in 100 should be positive. Reweighting or resampling the classes shifts the probabilities, so check before you read a score as a chance.

## Statistics
- **Hypothesis test:** a check of whether a difference in the data is bigger than chance alone would usually give.
- **p-value:** how often a gap this big would appear by chance if there were no real difference. It is not the chance the finding is true.
- **Significance level (alpha):** the p-value cut-off you pick in advance, usually 0.05. Picking it first stops you moving the goalposts.
- **Effect size:** how big a difference is, in real units or in units of the data's spread (Cohen's d, Cramér's V). A tiny p-value can still mean a tiny effect.
- **Eta squared / rank-biserial correlation:** two effect sizes. Eta squared is the share of the variation that the groups explain. Rank-biserial correlation, from -1 to 1, is how much more often one group's values rank above the other's than below.
- **Standard deviation:** the typical distance of values from their average. It tells you whether a gap is large for this data.
- **Interquartile range (IQR) / skew:** the IQR is the span of the middle half of the values. Skew is a long tail on one side. Both shape how you spot outliers.
- **Outlier fence:** a cut-off for unusual values, often 1.5 IQRs below the lower quartile or above the upper one.
- **t-test / Welch test / ANOVA:** tests for a gap in averages. A t-test compares two groups, Welch's allows unequal spread, and ANOVA compares three or more.
- **Welch's ANOVA:** the version of ANOVA for three or more groups whose spreads differ.
- **Tukey HSD:** after an ANOVA, compares every pair of groups while keeping the overall false-alarm rate at the chosen alpha.
- **Chi-square test:** checks whether counts in categories differ from the counts you would expect by chance.
- **Sign test:** counts how many values fall above a reference value and how many below, and asks whether the split could be chance. It assumes less than a rank test, and it misses more real differences.
- **Binomial test:** how often a count this far from the expected one would appear if each pick were random.
- **McNemar's test:** compares two models scored on the same items, counting only the items where exactly one is right.
- **Confidence interval:** a range of believable values for a quantity, given the data. A wide one means the data cannot pin the value down.
- **Bootstrap:** redraw the rows at random many times, with repeats allowed, and recompute the figure each time. The spread of the results gives an interval.
- **Wilson interval:** a confidence interval for a share that stays sensible near 0% and 100%.
- **Percentage point:** the plain gap between two percentages. Going from 30% to 33% is 3 points, or 10% more.
- **Assumption:** a condition a test relies on, such as normal data, equal spread, or independent rows. Broken assumptions give wrong p-values. Non-parametric tests use ranks and assume less.
- **Multiple comparisons:** running many tests, so some come out "significant" by luck. Correct for it or report how many you ran.
- **Holm / Bonferroni correction:** ways to raise the bar for "significant" when you run many tests. Bonferroni divides alpha by the number of tests. Holm does it step by step and misses fewer real effects.
- **Confounder:** a third factor that influences both things you compare. It can make a link appear where there is no cause.
- **Weighted estimate:** an average where each row counts by how many people it stands for (survey weights). It corrects for groups the sample covers too much or too little.
- **A/B test:** an experiment that splits people at random into two groups, shows each a different version, and compares an outcome such as the sign-up rate. Random assignment is what lets a gap be read as the effect of the change.
- **Power / minimum detectable effect:** power is how often a test finds a real effect of a given size, usually set at 80%. The minimum detectable effect is the smallest effect the test finds that often, with the sample you have.
- **Peeking:** checking a test's p-value again and again as data arrives, and stopping at the first small one. It makes false alarms far more common than the 5% you planned.

## Patterns, time, and text
- **Clustering:** grouping similar rows without a target. **k-means** needs you to choose the number of groups, k.
- **Hierarchical clustering:** joins the closest rows, then the closest groups, step by step. The tree it builds shows groupings at every level.
- **Elbow plot:** how tightly the clusters fit for each k. Where the line stops falling fast is a sensible k.
- **Gaussian mixture:** clustering that lets groups overlap and gives each row a chance of belonging to each group.
- **Silhouette score:** how much closer each row is to its own cluster than to the next one, from -1 to 1. Higher means clearer groups.
- **Density clustering (HDBSCAN):** finds crowded areas of any shape and leaves rows in empty areas without a group.
- **Adjusted Rand index:** how much two groupings of the same rows agree. 1 is identical, and 0 is chance.
- **Cluster stability:** how much the groups stay the same when you rerun on slightly different rows. Unstable groups should not drive decisions.
- **Dimensionality reduction:** squeezing many columns into a few, for plotting or modeling.
- **PCA:** principal component analysis finds the directions in which the data varies most. **Explained variance** is how much each one keeps.
- **Covariance matrix / eigenvector:** the covariance matrix shows how each pair of columns moves together. Its eigenvectors are the new axes PCA finds.
- **Loadings:** how much each original column counts toward a principal component. Large loadings show what the component stands for.
- **t-SNE:** draws similar rows close together in 2D. Distances between clusters on the plot mean little, so do not measure them.
- **Embedding:** each row turned into a point in a few dimensions, such as a point on a flat map, so similar rows sit close together.
- **Time series / trend / seasonality:** values in time order. The trend is the long-run rise or fall. Seasonality is a pattern that repeats each cycle.
- **Smoothing / moving average:** in forecasting, averaging recent values to forecast the next one. Compare it with the naive forecast, "next equals last". In counting text, smoothing adds a small number to every count (add-k), so unseen words do not get a chance of 0.
- **Naive / seasonal naive forecast:** repeat the last value, or the value from the same point in the last season. Every forecast should beat them.
- **Drift:** in forecasting, the average change from one season to the next in the training periods. Adding it to the seasonal naive forecast gives a baseline for a series that keeps rising or falling.
- **Lag feature:** the value of a series a fixed number of periods back, used as a column so any model can learn from the past. Calendar features, such as the month or the day of the week, go next to them.
- **Token:** a word, a piece of a word, or a single character. It is the unit a text model reads, and each model takes only so many at once.
- **TF-IDF:** word counts, weighted down for words that appear in almost every document, so rare telling words stand out.
- **Topic model (NMF):** treats each text as a mix of themes and each theme as a mix of words. It finds themes without labels.
- **Corpus:** a large collection of text, often labeled by hand.
- **n-gram / backoff:** an n-gram is a run of n words or characters. Backoff uses a shorter run when the longer one never appeared in training.
- **Part-of-speech tag:** a label for the job a word does in a sentence, such as noun or verb.
- **Hidden Markov model / Viterbi:** a model that guesses hidden labels, such as word types, in sequence. Viterbi finds the most likely sequence of labels.
- **Perplexity:** how surprised a language model is by new text, so lower is better. t-SNE uses the same word for a different thing: roughly how many neighbors each point looks at.
- **Neural network / epoch:** a model built from layers of simple units. An epoch is one pass over the training data.
- **Gradient / backpropagation:** the gradient says which way and how far to nudge each weight to lower the loss. Backpropagation computes it from the output back.
- **CNN:** a convolutional neural network, built for images. It scans small patches of the image for patterns.
- **Transfer learning / feature extractor:** reuse a trained network's frozen layers to turn inputs into features for a new task.
- **Anomaly detection / isolation forest:** finding rows unlike the rest, with no labels. An isolation forest splits rows at random again and again, and an unusual row ends up alone after few splits.
- **Autoencoder / rebuild error:** a network that squeezes each row through a narrow middle layer and rebuilds it. The rebuild error is the gap between a row and its copy, and a large one marks a row that breaks the usual pattern.
- **Transformer:** the network design behind most language models. It weighs which other tokens matter for each one.
- **Derivative / differential equation:** a derivative is a rate of change, such as speed for position. A differential equation links a quantity to its derivatives, as laws of motion do.
- **Physics-informed neural network (PINN) / extrapolation:** a network whose loss also counts how far it is from obeying a known equation. That keeps it sensible in extrapolation: predicting beyond the range of the data.
- **Model card:** a short note that travels with a model: what it is for, how well it does, and where not to use it.
- **Data drift / concept drift:** data drift is a change in the inputs a model sees. Concept drift is a change in how inputs relate to the outcome. Both make a model less right over time.
- **Training-serving skew:** a gap between how a model does in training and in use, often because data is prepared differently in the two places.
- **Pretrained, open-weight model / fine-tuning:** a published model whose weights you can download. Fine-tuning trains it a bit more on your own labeled examples.
- **Zero-shot:** using a pretrained model on a task without training it on any examples of that task.
- **LoRA adapter:** a small add-on you train instead of the whole model. It is cheap to train and store, and often nearly as good.
- **Large language model (LLM) / prompt:** a language model trained on a huge amount of text that answers written instructions. The prompt is the text you send it, such as an instruction followed by one review.
- **Evaluation set (eval set):** a fixed set of examples with known right answers, chosen before you try any prompt or model. Every version is scored on the same items, so scores can be compared.
- **Error analysis:** reading every miss by hand and sorting the misses into a few plain groups. The biggest group tells you which fix to try first.
- **Taxonomy:** a fixed list of themes and subcategories, each with a one-line definition, that every item is sorted into. An "other" row catches items that fit nowhere, and a growing "other" share means the list needs a new entry.
- **Format failure:** an answer a program cannot read because it is not in the required shape, such as a sentence where one word was asked for. Count it apart from wrong answers.
- **Decisions model:** a model that writes no text. It reads an item and a question with fixed options, and returns a probability for each option, so a program never has to parse its answer.

## Tools and set-up
- **Notebook / cell:** a notebook combines explanations, code, and saved output. Each block is a cell.
- **Terminal:** the window where you type commands, such as PowerShell on Windows or Terminal on a Mac.
- **uv:** the tool that installs Python and this project's libraries. `uv run ...` runs a command inside the project.
- **poe:** a task runner. `uv run poe app` runs the saved command named `app` from `pyproject.toml`.
- **Streamlit:** the Python library the app is built with. It turns a Python script into a web page.
- **CPU / GPU:** the CPU is a computer's main processor, and it runs everything here. A GPU is a graphics chip that speeds up neural-network training. You never need one here.
