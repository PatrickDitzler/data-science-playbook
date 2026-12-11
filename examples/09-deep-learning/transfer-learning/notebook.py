# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Transfer learning to classes the network has never seen
#
# This notebook asks whether a network trained on some kinds of object can help you
# recognize kinds it has never seen. If it can, you can add new classes cheaply, without
# training a whole image model again. The notebook tests that on three new classes and
# checks whether the help is real.
#
# A convolutional neural network (CNN) is a network built for images. It scans small
# patches of the picture for patterns. One trained to recognize seven kinds of object
# also learns general visual features, such as edges, patches of color, and textures.
# Reusing a trained network's features for a new task is called transfer learning.
#
# This notebook trains a small CNN on seven CIFAR-10 classes, leaving out horses, ships,
# and trucks. It then cuts off the image-reading part as a fixed feature extractor. Its
# layers are frozen: their weights, the numbers the network learned, no longer change.
# On top it trains only a small "head". That is a few new layers that sort the features
# into all ten classes.
#
# **Data:** CIFAR-10 (Krizhevsky, 2009), 60,000 small color images (32x32 pixels) in
# ten classes, loaded through `keras.datasets`. FAST mode uses a small set of stand-in
# data with the same shapes instead.

# %%
# Stop here with the install command if the libraries this notebook needs are missing.
from dskit.extras import require

require("deep")

# %%
from dskit import device

DEVICE = device.pick("auto", "keras")  # before TensorFlow loads; DSKIT_DEVICE overrides "auto"

import dskit.deep  # noqa: F401  (selects the Keras backend; import before keras)

# isort: split
import itertools

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from dskit import settings
from dskit.data import load_dataset
from dskit.deep.keras_tabular import summary_frame
from dskit.deep.training import early_stopping, epochs_run, plot_history, set_seed
from dskit.eda.plots import confusion_heatmap

set_seed(42, deterministic=True)
pd.set_option("display.precision", 3)

# %% [markdown]
# ## Load the images

# %%
cifar = load_dataset("cifar10")
x_train, y_train = cifar["x_train"], cifar["y_train"].astype(int)
x_test, y_test = cifar["x_test"], cifar["y_test"].astype(int)

# FAST mode uses at most 2,000 training images, to check that the code runs.
n_images = settings.pick(2_000, len(x_train))
x_train, y_train = x_train[:n_images], y_train[:n_images]

class_names = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]  # fmt: skip
seen_classes = list(range(7))  # airplane ... frog
unseen_classes = [7, 8, 9]  # horse, ship, truck
print(f"train images: {len(x_train):,}, test images: {len(x_test):,}, shape {x_train.shape[1:]}")

# %%
fig, axes = plt.subplots(2, 10, figsize=(15, 3.4))
for label in range(10):
    for row, image_index in enumerate(np.flatnonzero(y_train == label)[:2]):
        axes[row, label].imshow(x_train[image_index])
        axes[row, label].set_xticks([])
        axes[row, label].set_yticks([])
    axes[0, label].set_title(
        class_names[label], fontsize=10, color="tab:red" if label in unseen_classes else "black"
    )
fig.suptitle("Two training images per class (red: held back from the base network)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Train a base network on seven classes
#
# The base network sees only airplanes, automobiles, birds, cats, deer, dogs, and frogs.
# It has three blocks that scan the image for patterns and shrink it. Together they
# turn each 32x32 image into a 4x4 grid with 64 features per cell. That layer is named
# `bottleneck`.
#
# After it comes a small classifier with dropout. Dropout switches off random units
# during training so the network memorizes less. The model rescales pixel values to
# 0-1 itself.
#
# 10% of the training images are held out for validation: the network never trains on
# them, so they show how it does on new images. Training runs in epochs, one full pass
# over the training images each. Early stopping ends training once the validation score
# stops improving.

# %%
seen_mask = np.isin(y_train, seen_classes)
x_seen, y_seen = x_train[seen_mask], y_train[seen_mask]

base_model = keras.Sequential(
    [
        keras.Input(shape=(32, 32, 3)),
        keras.layers.Rescaling(1 / 255),
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(name="bottleneck"),
        keras.layers.Flatten(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(len(seen_classes), activation="softmax"),
    ],
    name="base_model",
)
base_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
summary_frame(base_model)

# %%
base_history = base_model.fit(
    x_seen, y_seen, validation_split=0.1, epochs=settings.pick(1, 8),
    batch_size=64, callbacks=[early_stopping(patience=2)], verbose=0,
)  # fmt: skip
print(f"{len(x_seen):,} images, {epochs_run(base_history)} epochs")

test_seen = np.isin(y_test, seen_classes)
_, base_test_accuracy = base_model.evaluate(x_test[test_seen], y_test[test_seen], verbose=0)
print(f"base network test accuracy on the seven seen classes: {base_test_accuracy:.3f}")
plot_history(base_history, "accuracy", title="Base network (seven classes)")
plt.show()

# %% [markdown]
# The base network can answer only with one of its seven classes. So when you show it a
# ship, it has to call it something else.

# %%
ship_index = int(np.flatnonzero(y_test == 8)[0])
ship_image = np.expand_dims(x_test[ship_index], axis=0)
ship_probs = base_model.predict(ship_image, verbose=0)[0]
top_three = np.argsort(ship_probs)[::-1][:3]
print("base network's top guesses for a ship:",
      {class_names[label]: round(float(ship_probs[label]), 3) for label in top_three})  # fmt: skip

# %%
# Across the whole test set: what the base network calls the classes it never saw.
unseen_test = np.isin(y_test, unseen_classes)
guesses = base_model.predict(x_test[unseen_test], verbose=0).argmax(axis=1)
pd.crosstab(
    pd.Series([class_names[label] for label in y_test[unseen_test]], name="true class"),
    pd.Series([class_names[label] for label in guesses], name="base network's guess"),
    normalize="index",
).round(2)

# %% [markdown]
# ## Cut out the feature extractor
#
# Keep every layer up to and including `bottleneck`, with its trained weights. Throw
# away the base network's own classifier.
#
# Then pass every image, from all ten classes, through the extractor once and store
# the features. The new head can then train on these small arrays. It does not have to
# re-run the image layers on every pass.

# %%
extractor = keras.Model(inputs=base_model.inputs, outputs=base_model.get_layer("bottleneck").output)

x_train_features = extractor.predict(x_train, verbose=0)
x_test_features = extractor.predict(x_test, verbose=0)
print("feature shape per image:", x_train_features.shape[1:])

# %% [markdown]
# ## Train a new head on all ten classes
#
# The head lays the features out in one row, then adds one wide layer. A final softmax
# layer turns the scores into a probability for each of the ten classes.
#
# Dropout and early stopping guard against overfitting. Overfitting means the model
# memorizes the images it studied and then does worse on new ones. The cap is 60 epochs,
# high enough that early stopping ends every head. The head on the untrained extractor
# learns slowly and needs the room.
#
# `validation_split=0.1` holds back the last 10% of rows, unshuffled. CIFAR-10 comes
# shuffled, so that is safe here. On sorted data, shuffle first.


# %%
def build_head(input_shape, *, rescale=False, name="classification"):
    """The same small head for every set of features: flatten, one wide layer, softmax."""
    layers = [keras.Input(shape=input_shape)]
    if rescale:  # raw pixels arrive as 0-255
        layers.append(keras.layers.Rescaling(1 / 255))
    layers += [
        keras.layers.Flatten(),
        keras.layers.Dense(1024, activation="relu"),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(10, activation="softmax"),
    ]
    head = keras.Sequential(layers, name=name)
    head.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return head


def fit_head(head, features, labels):
    return head.fit(
        features, labels, validation_split=0.1, epochs=settings.pick(1, 60),
        batch_size=64, callbacks=[early_stopping(patience=3)], verbose=0,
    )  # fmt: skip


def recall_per_class(predicted):
    """Share of each class's test images that ``predicted`` labels correctly."""
    return np.array([(predicted[y_test == label] == label).mean() for label in range(10)])


transfer_head = build_head(extractor.output_shape[1:])
head_history = fit_head(transfer_head, x_train_features, y_train)
scores = head_history.history
print(f"{epochs_run(head_history)} epochs")

best_epoch = int(np.argmin(scores["val_loss"]))
print(f"kept epoch {best_epoch + 1}: training accuracy {scores['accuracy'][best_epoch]:.3f}, "
      f"validation accuracy {scores['val_accuracy'][best_epoch]:.3f}")  # fmt: skip
print(f"last epoch {epochs_run(head_history)}: training accuracy {scores['accuracy'][-1]:.3f}, "
      f"validation accuracy {scores['val_accuracy'][-1]:.3f}")  # fmt: skip
plot_history(head_history, "accuracy", title="New head (ten classes)")
plt.show()

# %% [markdown]
# ## Evaluate on the test set
#
# Accuracy is the share of test images labeled correctly. For one class, the share of
# its images the model gets right is called recall. The confusion matrix below shows,
# for each true class, which class the model picked.

# %%
test_pred = transfer_head.predict(x_test_features, verbose=0).argmax(axis=1)
per_class = pd.DataFrame(
    {
        "class": class_names,
        "seen by base network": [label in seen_classes for label in range(10)],
        "test accuracy (recall)": recall_per_class(test_pred),
    }
)
print(f"overall test accuracy: {(test_pred == y_test).mean():.3f}")
print(per_class.groupby("seen by base network")["test accuracy (recall)"].mean().round(3))
per_class

# %%
fig, ax = plt.subplots(figsize=(8, 7))
confusion_heatmap(confusion_matrix(y_test, test_pred, labels=range(10)), class_names,
                  title="Transfer model, test set", ax=ax)  # fmt: skip
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Baselines: the transfer, or the head alone
#
# A baseline is a simple comparison that tells you whether the clever part adds
# anything. A wide head trained on 45,000 images (50,000 less the 10% held back) can
# learn a lot by itself. So train the same head twice more, with the same settings and
# the same 60-epoch cap:
#
# * on the **raw pixels**, with no extractor at all;
# * on features from an **untrained extractor**: the same layers as the base network,
#   with random weights.
#
# If these also do better on horse, ship, and truck, the seen/unseen gap is linked with
# how hard each class is, not with transfer.

# %%
set_seed(42, deterministic=True)
untrained = keras.models.clone_model(base_model)  # same layers, fresh random weights
untrained_extractor = keras.Model(
    inputs=untrained.inputs, outputs=untrained.get_layer("bottleneck").output
)
baselines = {
    "raw pixels": (x_train, x_test, True),
    "untrained extractor": (
        untrained_extractor.predict(x_train, verbose=0),
        untrained_extractor.predict(x_test, verbose=0),
        False,
    ),
}
recall = {"trained extractor (transfer)": per_class["test accuracy (recall)"].to_numpy()}
overall = {"trained extractor (transfer)": (test_pred == y_test).mean()}
for name, (train_inputs, test_inputs, rescale) in baselines.items():
    head = build_head(train_inputs.shape[1:], rescale=rescale, name=name.replace(" ", "_"))
    baseline_history = fit_head(head, train_inputs, y_train)
    baseline_pred = head.predict(test_inputs, verbose=0).argmax(axis=1)
    recall[name] = recall_per_class(baseline_pred)
    overall[name] = (baseline_pred == y_test).mean()
    kept_epoch = int(np.argmin(baseline_history.history["val_loss"])) + 1
    print(f"{name}: {epochs_run(baseline_history)} epochs, kept epoch {kept_epoch}")

recall = pd.DataFrame(recall, index=pd.Index(class_names, name="class"))
is_seen = recall.index.isin([class_names[label] for label in seen_classes])
summary = pd.DataFrame(
    {
        "all ten classes": overall,
        "seven seen classes": recall[is_seen].mean(),
        "three unseen classes": recall[~is_seen].mean(),
    }
)
summary["unseen minus seen"] = summary["three unseen classes"] - summary["seven seen classes"]
summary

# %%
recall.round(3)

# %% [markdown]
# Next, measure how much transfer adds on each class. The gain is the transfer head's
# recall minus the recall of the head on the untrained extractor.
#
# Only three classes are unseen, so a gap between the two groups could be chance. To
# check, take every possible set of three classes out of ten. Count how often such a set
# shows a gain gap at least as unfavorable as horse, ship, and truck. A high share means
# the real gap is ordinary.

# %%
gain = recall["trained extractor (transfer)"] - recall["untrained extractor"]
observed_gap = gain[~is_seen].mean() - gain[is_seen].mean()
subset_gaps = []
for picked in itertools.combinations(range(10), 3):
    mask = np.isin(np.arange(10), picked)
    subset_gaps.append(gain[mask].mean() - gain[~mask].mean())

# The small tolerance counts the observed set itself despite rounding
share_as_low = np.mean(np.array(subset_gaps) <= observed_gap + 1e-12)
print(f"gain on unseen minus gain on seen: {observed_gap:+.3f}")
print(f"sets of 3 classes (of {len(subset_gaps)}) with a gap this low or lower: "
      f"{share_as_low:.1%}")  # fmt: skip
gain.rename("gain from transfer").round(3).to_frame()

# %% [markdown]
# ## Does the result hold for other seeds?
#
# One run with one seed can be lucky. A seed is the starting number for the random
# choices in training. So retrain the transfer head and the head on the untrained
# extractor with a few more seeds. Both read the stored features, so no run passes the
# images through the image layers again.
#
# The base network and the untrained extractor stay the same. Only the head's starting
# weights and the order of the training images change.

# %%
sweep_seeds = settings.pick([0], [0, 1, 2])
sweep_inputs = {
    "trained extractor (transfer)": (x_train_features, x_test_features, False),
    "untrained extractor": baselines["untrained extractor"],
}
sweep_rows, sweep_gains = [], []
for seed in sweep_seeds:
    seed_recall = {}
    for name, (train_inputs, test_inputs, rescale) in sweep_inputs.items():
        set_seed(seed, deterministic=True)
        head = build_head(train_inputs.shape[1:], rescale=rescale, name=name.split(" ")[0])
        seed_history = fit_head(head, train_inputs, y_train)
        seed_pred = head.predict(test_inputs, verbose=0).argmax(axis=1)
        seed_recall[name] = recall_per_class(seed_pred)
        sweep_rows.append(
            {
                "seed": seed,
                "head": name,
                "epochs run": epochs_run(seed_history),
                "all ten classes": (seed_pred == y_test).mean(),
                "seven seen classes": seed_recall[name][is_seen].mean(),
                "three unseen classes": seed_recall[name][~is_seen].mean(),
            }
        )
    sweep_gains.append(
        seed_recall["trained extractor (transfer)"] - seed_recall["untrained extractor"]
    )

sweep = pd.DataFrame(sweep_rows)
print(sweep.round(3).to_string(index=False))
score_columns = ["all ten classes", "seven seen classes", "three unseen classes"]
sweep.groupby("head")[score_columns].agg(["mean", "min", "max"]).round(3).T

# %%
# Gain from transfer per seed: on the seven seen classes, the three unseen, and each
# class.
sweep_gains = pd.DataFrame(
    sweep_gains, columns=class_names, index=pd.Index(sweep_seeds, name="seed")
)
sweep_gains.insert(0, "three unseen", sweep_gains.loc[:, ~is_seen].mean(axis=1))
sweep_gains.insert(0, "seven seen", sweep_gains.loc[:, class_names].loc[:, is_seen].mean(axis=1))
sweep_gains.agg(["mean", "min", "max"]).T.round(3)

# %% [markdown]
# Send the ship from earlier through the extractor and the new head.

# %%
ship_features = extractor.predict(ship_image, verbose=0)
head_ship_probs = transfer_head.predict(ship_features, verbose=0)[0]
print(f"probability of 'ship': {head_ship_probs[8]:.3f}; "
      f"predicted class: {class_names[int(head_ship_probs.argmax())]}")  # fmt: skip

# %% [markdown]
# ## Findings
#
# The numbers below come from the full-data run (the executed notebook in this folder).
#
# * **Borrowed features carry most of the score.** The new head on the frozen features
#   of a seven-class CNN gets **71.9%** of test images right across all ten classes,
#   about seven in ten, against 10% for guessing at random. The same head scores 59.8%
#   on an untrained extractor and 41.7% on raw pixels, so the borrowed features, not the
#   head alone, earn most of the score. No network was trained on all ten classes here,
#   so 71.9% does not measure the cost of never seeing three.
# * **Early stopping, not the 60-epoch cap, ended every head.** The heads kept epochs 5
#   (transfer), 34 (untrained extractor), and 17 (raw pixels). So the cap cut no head
#   short.
# * **The transfer model scores close to the base network.** For scale, the base network
#   scores 72.4% on its own seven classes, against 71.9% for the transfer model on all
#   ten. The two scores cover different classes, so they are not a like-for-like
#   comparison.
# * **The result holds across seeds.** Over three more seeds for the head, transfer
#   averages 72.1% (71.6% to 72.4%), against 60.2% (60.1% to 60.4%) for the untrained
#   extractor. The ranges do not overlap, so the gap does not come from the seed. These
#   seeds change only the head, not the base network.
# * **Transfer helps the new classes about as much as the old ones.** Over the three
#   seeds, the gain from transfer averages 0.123 on the seven seen classes and 0.107 on
#   horse, ship, and truck. That means transfer labels an extra 12.3% of each seen
#   class's test images correctly on average, and an extra 10.7% of each unseen class's.
#   With only three unseen classes, you cannot tell the two groups apart.
# * **A gap like the seen/unseen one is common by chance.** In the seed-42 run, 34.2% of
#   all 120 sets of 3 classes show a gain gap this low or lower. So horse, ship, and
#   truck do not stand out. Averaged over the three seeds, the gain per class varies
#   far more: 0.019 on ship, 0.150 on horse, and 0.153 on truck.
# * **The head's validation score is a little optimistic for the seen classes.** The
#   base network trained on the seen-class training images, and the head's validation
#   images come from the same training set. The test images are new to every network, so
#   the test scores above are not affected.
# * **Horse, ship, and truck are easier for every head.** All three heads score higher
#   on them than on the other seven: the gap in recall is 0.080 with transfer, 0.162 on
#   raw pixels, and 0.100 on the untrained extractor. So the gap is linked with how hard
#   these classes are, not with transfer.
# * **Cats remain the hardest class.** The transfer head labels 46.1% of test cats
#   correctly, fewer than half, against 71.9% across all ten classes.
# * **Never seen does not mean unfamiliar.** Before transfer, the base network called
#   71% of test ships airplanes and 70% of trucks automobiles. It split horses mainly
#   between deer and dog. The features already grouped these objects by shape and
#   setting.
# * **Single images can still fail.** The example ship goes to automobile. The head
#   gives "ship" a probability of only 0.17, less than one chance in five.
# * **The head overfits a little.** At the kept epoch, training accuracy is 0.790 and
#   validation 0.739, and by the last epoch training reaches 0.844 while validation
#   stays at 0.744. So it does somewhat better on images it trained on than on new ones.
#   Dropout is on while training accuracy is measured, so the real gap is larger.
# * **The transfer model is cheap to train.** The base CNN trains in minutes on a CPU
#   (35,000 images, 8 epochs). The transfer head trains on stored features faster still,
#   because each image passes through the base only once.
#
# ## Reuse
#
# * Pattern: `keras.Model(inputs=base.inputs, outputs=base.get_layer(name).output)` cuts
#   a feature extractor from any trained network. Compute the features once, then train
#   a small head. In real work, start from a network pretrained on millions of images,
#   such as one from `keras.applications`, and cut it the same way.
# * Functions: `dskit.deep.training.early_stopping`, `epochs_run`,
#   `plot_history`, `set_seed`; `dskit.deep.keras_tabular.summary_frame`;
#   `dskit.eda.plots.confusion_heatmap`.
