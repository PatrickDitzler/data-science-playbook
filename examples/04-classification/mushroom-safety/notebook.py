# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # When a wrong answer is dangerous: a cautious mushroom classifier
#
# Calling a poisonous mushroom edible is far worse than throwing away an edible one.
# So the question is not only "how often is the model right?" but "how often does it
# make the dangerous mistake?".
#
# This notebook trains a small neural network to tell the two apart. A
# [neural network](../../../docs/glossary.md#patterns-time-and-text) is a model built from layers of simple units that learn their weights from examples.
# It uses 22 field-guide attributes, such as cap shape, odor, gill color, and spore
# print. It asks two questions:
#
# * Where should you set the decision threshold when one kind of error can kill? The
#   [threshold](../../../docs/glossary.md#scores-for-predicting-categories) is the cut-off score at or above which the model says "poisonous".
# * Does PCA help? [PCA](../../../docs/glossary.md#patterns-time-and-text) (principal component analysis) squeezes many
#   columns into fewer ones. Here it keeps 95% of the variance, meaning 95% of the spread in the data. Does
#   that cost accuracy or save training time?
#
# A final check asks *why* the score is so high, and which attribute carries
# the answer.
#
# **Data:** UCI Mushroom dataset (Schlimmer, 1987), licensed CC BY 4.0. It holds 8,124
# gilled mushrooms of 23 species from the Agaricus and Lepiota families. Each is
# labeled edible (`e`) or poisonous (`p`). Poisonous also covers "unknown, not
# recommended".

# %%
# Stop with the install command if this notebook's libraries are missing.
from dskit.extras import require

require("deep")

# %%
from dskit import device

DEVICE = device.pick("auto", "keras")  # before TensorFlow loads; DSKIT_DEVICE overrides "auto"

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

from dskit import settings
from dskit.data import load_dataset
from dskit.deep.keras_tabular import (
    build_dense_classifier,
    count_parameters,
    predict_proba,
    save_and_reload,
    summary_frame,
)
from dskit.deep.training import early_stopping, epochs_run, plot_history, set_seed, timed_fit
from dskit.eda.plots import confusion_heatmap
from dskit.tabular.thresholds import threshold_table

pd.set_option("display.precision", 3)
set_seed(settings.SEED)

# %% [markdown]
# ## Load the data
#
# Every attribute is a one-letter code. For example, odor `a` means almond, `f` means
# foul, and `n` means none. No cells are empty. The one gap is an unrecorded stalk root,
# coded as `?`. Keep `?` as a category of its own.

# %%
mushrooms_data = load_dataset("mushroom")
mushrooms_data.head()

# %%
print("empty cells:", int(mushrooms_data.isnull().sum().sum()))
print("stalk_root recorded as '?':", int((mushrooms_data["stalk_root"] == "?").sum()))

# %% [markdown]
# ## Split
#
# Split before looking at how any attribute relates to the answer, so the test rows
# shape no choice. Both sets keep the same edible/poisonous mix. This is called a
# stratified split.
#
# Then carve a [validation set](../../../docs/glossary.md#splitting-and-validation) out of the training rows.
# You make every choice on it: the threshold, one-hot or PCA, and the checks on why the score is so high.
# The test set is scored once, at the end, for the one network you pick.

# %%
X = mushrooms_data.drop("class", axis=1)

y = mushrooms_data["class"]

# 80% train, 20% test. stratify keeps the class mix the same in both sets.
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=settings.SEED, stratify=y
)
# Then 20% of the training rows become the validation set, for every choice below.
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=settings.SEED, stratify=y_train_full
)

X_train_feature_count_before_encoding = X_train.shape[1]
print(f"train: {len(X_train):,} mushrooms, validation: {len(X_val):,}, test: {len(X_test):,}")
print(f"Features before encoding: {X_train_feature_count_before_encoding}")

# %% [markdown]
# ## Explore the training rows
#
# The two classes are close to equal in size. So [accuracy](../../../docs/glossary.md#scores-for-predicting-categories), the share
# of right answers, is a fair headline number. But the number that matters is how many poisonous
# mushrooms get called edible.

# %%
y_train.value_counts().rename(index={"e": "edible", "p": "poisonous"})

# %%
# Share of poisonous training mushrooms for each odor and each spore-print color
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, column in zip(axes, ["odor", "spore_print_color"], strict=True):
    share = (
        X_train.assign(poisonous=y_train.eq("p"))
        .groupby(column)["poisonous"]
        .agg(["mean", "size"])
        .sort_values("mean")
    )
    sns.barplot(x=share.index, y=share["mean"], ax=ax, color=sns.color_palette("colorblind")[3])
    for position, count in enumerate(share["size"]):
        ax.text(position, 1.02, str(count), ha="center", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Share poisonous")
    ax.set_title(f"{column} (counts above bars)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

# %% [markdown]
# Odor alone almost splits the two classes. Every training mushroom with a creosote,
# fishy, foul, musty, pungent, or spicy smell is poisonous. Every almond or anise one is
# edible. Only the odorless group is mixed.

# %% [markdown]
# ## Encode
#
# [One-hot encoding](../../../docs/glossary.md#fitting) turns each category into its own 0/1 column. Fit the
# encoder on
# the training rows only, then apply it to the validation and test rows. That way nothing about
# them leaks into the features. `handle_unknown="ignore"` turns a level never seen
# in training into all zeros, instead of an error.
#
# Keep every category (no `drop="first"`). In a linear model, one attribute's 0/1
# columns always add up to 1. The model then cannot tell their weights apart from its
# constant term, so one level is dropped as a reference. A neural network does not need
# that.

# %%
one_hot_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

# Fit on training data only, so the validation and test sets stay unseen.
X_train_encoded = one_hot_encoder.fit_transform(X_train).astype("float32")
X_val_encoded = one_hot_encoder.transform(X_val).astype("float32")
X_test_encoded = one_hot_encoder.transform(X_test).astype("float32")

# The network needs numbers: edible = 0, poisonous = 1
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_val_encoded = label_encoder.transform(y_val)
y_test_encoded = label_encoder.transform(y_test)
print("label order:", dict(enumerate(label_encoder.classes_)))

X_train_feature_count_after_encoding = X_train_encoded.shape[1]
print(f"Features after encoding: {X_train_feature_count_after_encoding}")

# %% [markdown]
# One-hot encoding turns the 22 attributes into one column per level seen. Some
# attributes have many levels. Gill color has 12. `veil_type` has only one level in
# this data, so it becomes one column that never changes.

# %% [markdown]
# ## A network on the one-hot features
#
# The network has one hidden layer of 128 units and a single output unit. The hidden
# units use ReLU, a simple rule that passes positive values and zeroes out negatives.
# The output uses a sigmoid, which squeezes any number into a probability between 0
# and 1.
#
# One output is enough for two classes. It gives the probability of class 1
# (poisonous). The probability of edible is one minus that. Training uses Adam, a
# standard rule for how far to move each weight at each step. The loss is binary
# cross-entropy, the standard one for yes/no answers.
#
# The [loss](../../../docs/glossary.md#fitting) is the error score the network tries to push down while it learns.
#
# Training watches the validation set, which the model does not learn from.
# It stops when the validation loss has not improved for five
# epochs (full passes over the data). It then keeps the weights from the best epoch.
# This is [early stopping](../../../docs/glossary.md#fitting). It guards against [overfitting](../../../docs/glossary.md#fitting): the
# network memorizing the
# training rows and then doing worse on new ones.
#
# Both networks here use the same width (128 units), batch size (32 rows per weight
# update), and stopping rule. So any difference between them comes from the inputs.

# %%
HIDDEN = (128,)
BATCH_SIZE = 32
MAX_EPOCHS = settings.pick(2, 100)

input_dim = X_train_encoded.shape[1]
model = build_dense_classifier(input_dim, hidden=HIDDEN, name="one_hot_model")
summary_frame(model)

# %%
history, encoded_seconds = timed_fit(
    model, X_train_encoded, y_train_encoded, epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
    validation_data=(X_val_encoded, y_val_encoded), callbacks=[early_stopping(patience=5, min_delta=1e-4)], verbose=0,
)  # fmt: skip
print(f"trained {epochs_run(history)} epochs in {encoded_seconds:.1f} s")
plot_history(history, "loss", title="One-hot network: loss")
plt.show()

# %% [markdown]
# ## Choosing the threshold
#
# By default, a mushroom is called poisonous when its poison score is 0.5 or more. Here
# you use a safer rule. **Call a mushroom edible only when its poison score is below
# 0.1.** Treat everything else as poisonous. The score is not calibrated: nobody checked
# that scores of 0.1 go with real rates near 10% (see
# [calibration](../../../docs/glossary.md#scores-for-predicting-categories)).
# So 0.1 does not mean a 10% risk. It is only a stricter cut-off.
#
# Get the direction right. If you required a score of 0.9 before calling something
# *poisonous*, you would do the opposite. Borderline mushrooms would be called edible.
#
# The results come as a [confusion matrix](../../../docs/glossary.md#scores-for-predicting-categories):
# a table of right and wrong answers by class. The report under it gives three scores
# per class:
#
# * [Precision](../../../docs/glossary.md#scores-for-predicting-categories): of the mushrooms called
#   poisonous, the share that really are.
# * [Recall](../../../docs/glossary.md#scores-for-predicting-categories) (also called sensitivity): of
#   the really poisonous mushrooms, the share the model catches. This is the one that keeps people safe.
# * [F1](../../../docs/glossary.md#scores-for-predicting-categories): one score that balances the two. It is high only when both are high.

# %%
poison_threshold = 0.1

# Compare thresholds on the validation set. The test set stays out of every choice.
poison_scores = predict_proba(model, X_val_encoded)
y_predicted = (poison_scores >= poison_threshold).astype(int)

borderline = ((poison_scores > poison_threshold) & (poison_scores < 0.9)).sum()
print(f"validation mushrooms with a poison score between 0.1 and 0.9: {borderline}")
errors = threshold_table(y_val_encoded, poison_scores, [0.9, 0.5, poison_threshold])
errors[["threshold", "fn", "fp"]].rename(
    columns={"threshold": "flag poisonous if score >=", "fn": "poisonous called edible",
             "fp": "edible called poisonous"}
)  # fmt: skip

# %%
labels = ["Edible", "Poisonous"]
confusion_heatmap(
    confusion_matrix(y_val_encoded, y_predicted, labels=[0, 1]), labels,
    title="One-hot network (validation set)",
)  # fmt: skip
plt.show()
print(
    classification_report(
        y_val_encoded, y_predicted, labels=[0, 1], target_names=labels, digits=4, zero_division=0
    )
)

# %% [markdown]
# ## Compress with PCA
#
# Fit PCA on the encoded training rows. It keeps as many components (new combined
# columns) as it needs to explain 95% of their variance. Then project the validation and
# test rows with the same fitted PCA.
#
# The new network's input layer must shrink to match. A dense layer has one row of
# weights per input column, so fewer inputs means fewer weights.

# %%
pca = PCA(n_components=0.95, random_state=settings.SEED)

# Fit on training data only, then apply the same projection to the other rows.
X_train_pca = pca.fit_transform(X_train_encoded)
X_val_pca = pca.transform(X_val_encoded)
X_test_pca = pca.transform(X_test_encoded)

X_train_feature_count_pca = X_train_pca.shape[1]
print(f"PCA components kept: {X_train_feature_count_pca} "
      f"(explained variance {pca.explained_variance_ratio_.sum():.3f})")  # fmt: skip

# %%
pca_input_dim = X_train_pca.shape[1]
pca_model = build_dense_classifier(pca_input_dim, hidden=HIDDEN, name="pca_model")

history_pca, pca_seconds = timed_fit(
    pca_model, X_train_pca, y_train_encoded, epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
    validation_data=(X_val_pca, y_val_encoded), callbacks=[early_stopping(patience=5, min_delta=1e-4)], verbose=0,
)  # fmt: skip
print(f"trained {epochs_run(history_pca)} epochs in {pca_seconds:.1f} s")
plot_history(history_pca, "loss", title="PCA network: loss")
plt.show()

# %%
poison_scores_pca = predict_proba(pca_model, X_val_pca)
y_predicted_pca = (poison_scores_pca >= poison_threshold).astype(int)

confusion_heatmap(
    confusion_matrix(y_val_encoded, y_predicted_pca, labels=[0, 1]), labels,
    title="PCA network (validation set)",
)  # fmt: skip
plt.show()
print(
    classification_report(
        y_val_encoded, y_predicted_pca, labels=[0, 1], target_names=labels, digits=4,
        zero_division=0,
    )
)  # fmt: skip

# %% [markdown]
# ## Compare the two networks
#
# Parameters are the numbers the network learns. Their count follows from the layer
# sizes. Each hidden unit has one weight per input plus a bias, a constant it adds. The
# output unit has one weight per hidden unit plus a bias.
#
# Times come from this run (wall clock, on a CPU), so they vary between machines.
# Compare the time per epoch. Early stopping may end the two runs at different epochs,
# so total time is less fair.
#
# The scores come from the validation set.
# The rule for the choice is set before you look: keep the smaller PCA network unless it calls more poisonous mushrooms edible, or scores lower, than the one-hot network.

# %%
comparison = pd.DataFrame(
    {
        "one-hot": {
            "input features": X_train_feature_count_after_encoding,
            "parameters": model.count_params(),
            "epochs trained": epochs_run(history),
            "training seconds": encoded_seconds,
            "seconds per epoch": encoded_seconds / epochs_run(history),
            "validation accuracy": accuracy_score(y_val_encoded, y_predicted),
            "poisonous called edible": int(((y_val_encoded == 1) & (y_predicted == 0)).sum()),
        },
        "PCA (95% variance)": {
            "input features": X_train_feature_count_pca,
            "parameters": pca_model.count_params(),
            "epochs trained": epochs_run(history_pca),
            "training seconds": pca_seconds,
            "seconds per epoch": pca_seconds / epochs_run(history_pca),
            "validation accuracy": accuracy_score(y_val_encoded, y_predicted_pca),
            "poisonous called edible": int(((y_val_encoded == 1) & (y_predicted_pca == 0)).sum()),
        },
    }
)
print("original attributes:", X_train_feature_count_before_encoding)
print("parameters by layer, one-hot:", count_parameters(input_dim, HIDDEN))
print("parameters by layer, PCA:    ", count_parameters(pca_input_dim, HIDDEN))

# The rule fixed above: PCA unless it is less safe or less accurate on validation.
pca_is_as_good = (
    comparison.loc["poisonous called edible", "PCA (95% variance)"]
    <= comparison.loc["poisonous called edible", "one-hot"]
) and (
    comparison.loc["validation accuracy", "PCA (95% variance)"]
    >= comparison.loc["validation accuracy", "one-hot"]
)
if pca_is_as_good:
    chosen_name, chosen_model, X_test_chosen = "PCA (95% variance)", pca_model, X_test_pca
else:
    chosen_name, chosen_model, X_test_chosen = "one-hot", model, X_test_encoded
print("chosen network:", chosen_name)
comparison

# %% [markdown]
# ## Why does it score so well?
#
# Be suspicious of a perfect or near-perfect score. Two short checks show where the
# signal lives.
#
# 1. A one-attribute rule. For each attribute, learn the most common class for each of
#    its levels on the training set. Then score that rule on the validation set.
# 2. A decision tree limited to depth 3. A decision tree is a flowchart of yes/no
#    questions learned from the data. At depth 3, it can ask at most three of them.
#
# Both checks use the validation set, because picking the best of 22 rules is itself a choice.
# The tree also reports feature importance: how much each column helps its questions
# separate the classes.


# %%
def one_attribute_accuracy(X_train, y_train, X_val, y_val):
    """Validation accuracy of 'predict the most common class for this level', one attribute at a time."""
    fallback = y_train.mode()[0]
    scores = {}
    for column in X_train.columns:
        rule = y_train.groupby(X_train[column]).agg(lambda labels: labels.mode()[0])
        predicted = X_val[column].map(rule).fillna(fallback)
        scores[column] = (predicted == y_val).mean()
    return pd.Series(scores, name="validation accuracy").sort_values(ascending=False)


one_attribute_accuracy(X_train, y_train, X_val, y_val).head(6).to_frame()

# %%
tree = DecisionTreeClassifier(max_depth=3, random_state=settings.SEED)
tree.fit(X_train_encoded, y_train_encoded)
tree_pred = tree.predict(X_val_encoded)
feature_names = one_hot_encoder.get_feature_names_out()
print(f"depth-3 tree validation accuracy: {accuracy_score(y_val_encoded, tree_pred):.4f}")
print("poisonous called edible:", int(((y_val_encoded == 1) & (tree_pred == 0)).sum()))
print(export_text(tree, feature_names=list(feature_names)))

# %%
# Add the one-hot columns back up, so you see importance per original attribute
importance = pd.Series(tree.feature_importances_, index=feature_names)
attribute = importance.index.str.rsplit("_", n=1).str[0]
importance.groupby(attribute).sum().sort_values(ascending=False).head(5).to_frame("importance")

# %% [markdown]
# ## Score the chosen network on the test set, once
#
# Every choice is made.
# Now score the one network you picked, with the cautious 0.1 threshold, on the test rows.
# Calling every mushroom edible is the baseline: it lets every poisonous one through.

# %%
poison_scores_test = predict_proba(chosen_model, X_test_chosen)
y_predicted_test = (poison_scores_test >= poison_threshold).astype(int)

print(f"chosen network: {chosen_name}")
print(f"test mushrooms: {len(y_test_encoded):,}, poisonous: {int((y_test_encoded == 1).sum()):,}")
print(f"test accuracy: {accuracy_score(y_test_encoded, y_predicted_test):.4f}")
print(
    "test poisonous called edible:",
    int(((y_test_encoded == 1) & (y_predicted_test == 0)).sum()),
)
print(
    "test edible called poisonous:",
    int(((y_test_encoded == 0) & (y_predicted_test == 1)).sum()),
)
confusion_heatmap(
    confusion_matrix(y_test_encoded, y_predicted_test, labels=[0, 1]), labels,
    title=f"{chosen_name} network (test set)",
)  # fmt: skip
plt.show()
print(
    classification_report(
        y_test_encoded, y_predicted_test, labels=[0, 1], target_names=labels, digits=4,
        zero_division=0,
    )
)  # fmt: skip

# %% [markdown]
# ## Save and reload
#
# Save the chosen network in Keras's `.keras` format, load it back, and check it. The
# reloaded model must give the same predictions. For real use you would also save the
# encoder, and the PCA if you chose it. The PCA network expects PCA components, not raw attributes.

# %%
loaded_model, max_difference = save_and_reload(chosen_model, X_test_chosen)
print(f"largest prediction difference after reload: {max_difference:.2e}")

# %% [markdown]
# ## Findings
#
# These numbers come from the full-data run (the executed notebook in this folder).
#
# * **Both networks make no mistakes on the validation set.**
#   With the cautious rule (edible only below a poison score of 0.1), the one-hot network is
#   right on 100% and the PCA network on 100% of the
#   1,300 validation mushrooms.
#   Every choice below rests on these validation scores, not on the test set.
# * **The chosen PCA network makes no mistakes on the test set.**
#   Scored once, it gets all 1,625 test mushrooms right, where calling every mushroom edible would let all 783
#   poisonous ones through.
#   It calls 0 poisonous mushrooms edible and throws away 0 edible ones.
#   Zero misses in 783 poisonous mushrooms still allows a true miss rate up to about
#   0.4% (3 in 783).
# * **The test set may flatter the network.**
#   The split is random, so one species can sit in both the training and the test rows.
#   So the test score says little about species the model never saw.
# * **The threshold did not have to do any work.**
#   No validation mushroom got a poison score between 0.1 and 0.9, so thresholds of 0.1, 0.5,
#   and 0.9 give the same results.
#   Keep the cautious rule as your default anyway: it costs nothing here and protects
#   you on harder data.
# * **PCA compresses the inputs with no loss of accuracy.**
#   95% of the variance fits in 40 components instead of 117 one-hot columns.
#   That cuts the network from 15,233 to 5,377 parameters, and on validation the PCA network is as safe and as accurate as the one-hot one.
#   So the rule fixed in advance picks the smaller PCA network.
# * **PCA saves little training time at this size.**
#   Per epoch, the PCA network is a little faster (0.151 s against 0.163 s).
#   With networks this small, much of the time goes on fixed overhead per batch, and the
#   PCA network needs more epochs before early stopping (26 against 19).
#   So in this run its total training time is longer (3.9 s against 3.1 s), though timings from a single run vary.
# * **Odor carries the answer.**
#   A rule using odor alone is right on 98.5% of validation mushrooms, and a depth-3 decision
#   tree reaches 98.7%.
#   The network's perfect score shows how clean this dataset is, not a deep pattern.
#   Do not expect the same from mushrooms picked in the field.
# * **The small tree errs on the safe side here.**
#   Its first question is "odorless or not".
#   At its default cut-off of 0.5, it lets 0 poisonous mushrooms through on the validation set.
#   So all its validation mistakes throw away edible mushrooms, but on other data a tree this simple has no such guarantee.
#
# ## Reuse
#
# * Template: `templates/04-classification/keras_tabular_classifier.py`
# * Functions: `dskit.deep.keras_tabular.build_dense_classifier`, `predict_proba`,
#   `count_parameters`, `save_and_reload`; `dskit.deep.training.early_stopping`,
#   `timed_fit`, `epochs_run`, `plot_history`, `set_seed`;
#   `dskit.tabular.thresholds.threshold_table`; `dskit.eda.plots.confusion_heatmap`.
