# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Image classifier template
#
# Which of a few kinds of object is in each picture? This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own labeled images. It uses
# [transfer learning](../../docs/glossary.md#patterns-time-and-text): a
# [CNN](../../docs/glossary.md#patterns-time-and-text) (a network built for images)
# already trained on a large set of photos turns each image into a list of numbers that
# describe it, its features. Only a small new layer on top learns your classes. That
# needs far fewer images and far less time than training a network from scratch.
#
# The trained network is MobileNetV2, a small CNN that Keras downloads (about 9 MB) the
# first time you run this. It was trained on ImageNet, a large set of labeled photos. It
# is a [pretrained model](../../docs/glossary.md#patterns-time-and-text).
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. The demo sorts small photos into ten
# classes, such as airplane, cat, and ship (CIFAR-10).
#
# The steps:
# 1. Look at some images with their labels.
# 2. Fit a simple [baseline](../../docs/glossary.md#splitting-and-validation): a
#    straight-line classifier on the raw pixels.
# 3. Turn every image into features with the pretrained network, once.
# 4. Train a small new layer on the features, with
#    [early stopping](../../docs/glossary.md#fitting) on
#    [validation](../../docs/glossary.md#splitting-and-validation) images.
# 5. Score both on the [test set](../../docs/glossary.md#splitting-and-validation), class
#    by class.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/09-deep-learning/transfer-learning/`. It cuts the feature layers
# out of a network it trains itself, to test transfer to classes that network never saw.

# %%
# Stop here with the install command if the libraries this notebook needs are missing.
from dskit.extras import require

require("deep")

# %%
CONFIG = {
    # Your images: a built-in dataset name that holds arrays x_train, y_train, x_test,
    # and y_test, with images as (count, height, width, 3) color pixels from 0 to 255.
    # To use your own images, load them into those four arrays in the next cell.
    "DATA": "cifar10",
    # The class names, in label order (label 0 first).
    "CLASS_NAMES": [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ],
    # How many training and test images to use. More images give a better model and a
    # firmer score, but take longer. None uses all of them.
    "MAX_TRAIN": 5_000,
    "MAX_TEST": 2_000,
    # The pretrained network reads images at this size, so small images are enlarged.
    # 96, 128, 160, 192, or 224. Bigger is often a little better and much slower.
    "IMAGE_SIZE": 96,
    # Dropout switches off this share of the features at random while training, which
    # helps stop the new layer memorizing the training images.
    "DROPOUT": 0.3,
    # The most passes over the training images (epochs). Early stopping can end sooner.
    "EPOCHS": 50,
    # "auto" uses a GPU if TensorFlow can (not on native Windows), else the CPU.
    # "cpu" or "gpu" forces one. The DSKIT_DEVICE environment variable overrides it.
    "DEVICE": "auto",
}

# %%
from dskit import device

DEVICE = device.pick(CONFIG["DEVICE"], "keras")  # before TensorFlow loads

import dskit.deep  # noqa: F401  (selects the Keras backend; import before keras)

# isort: split
import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dskit import settings
from dskit.data import load_dataset
from dskit.deep.training import early_stopping, epochs_run, plot_history, set_seed
from dskit.eda.plots import confusion_heatmap

set_seed(settings.SEED)
pd.set_option("display.precision", 3)

images = load_dataset(CONFIG["DATA"])
# Shuffle the training images once. Images sorted by class would otherwise give a first
# slice, and later a validation part, with only some of the classes.
order = np.random.default_rng(settings.SEED).permutation(len(images["x_train"]))
order = order[: CONFIG["MAX_TRAIN"]]
x_train = images["x_train"][order]
y_train = images["y_train"][order].astype(int).ravel()
x_test = images["x_test"][: CONFIG["MAX_TEST"]]
y_test = images["y_test"][: CONFIG["MAX_TEST"]].astype(int).ravel()
class_names = CONFIG["CLASS_NAMES"]
print(f"train images: {len(x_train):,}, test images: {len(x_test):,}, size {x_train.shape[1:]}")
pd.Series(y_train).map(dict(enumerate(class_names))).value_counts().rename("training images")

# %%
fig, axes = plt.subplots(2, len(class_names), figsize=(1.5 * len(class_names), 3.4))
for label, class_name in enumerate(class_names):
    first_two = np.flatnonzero(y_train == label)[:2]
    for row, image_index in enumerate(first_two):
        axes[row, label].imshow(x_train[image_index])
    axes[0, label].set_title(class_name, fontsize=10)
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("Two training images per class")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## A simple baseline first
#
# A [logistic regression](../../docs/glossary.md#fitting) on the raw pixels, after
# [PCA](../../docs/glossary.md#patterns-time-and-text) shrinks each image to 50 numbers.
# It sees colors and rough shapes, not objects. The pretrained network is only worth its
# weight if it beats this clearly. Guessing at random gets one image in the number of
# classes right. The baseline is fitted here and scored on the test images at the end,
# beside the network, so the test set is used once.

# %%
baseline = make_pipeline(
    StandardScaler(),
    PCA(n_components=50, random_state=settings.SEED),
    LogisticRegression(max_iter=2_000),
)
# Each image becomes one row of pixels scaled to 0 to 1.
baseline.fit(x_train.reshape(len(x_train), -1) / 255, y_train)
print(f"guessing at random: {1 / len(class_names):.3f}")

# %% [markdown]
# ## Turn every image into features
#
# The pretrained network, without its own final layer, turns each image into 1,280
# numbers. Its weights stay frozen: they do not change. So each image needs to pass
# through it only once, and the stored features train the new layer quickly.

# %%
image_size = CONFIG["IMAGE_SIZE"]
backbone = keras.applications.MobileNetV2(
    input_shape=(image_size, image_size, 3), include_top=False, pooling="avg",
    weights=settings.pick(None, "imagenet"),  # FAST mode skips the download
)  # fmt: skip

inputs = keras.Input(shape=x_train.shape[1:])
resized = keras.layers.Resizing(image_size, image_size)(inputs)
prepared = keras.applications.mobilenet_v2.preprocess_input(resized)
extractor = keras.Model(inputs, backbone(prepared, training=False), name="feature_extractor")

train_features = extractor.predict(x_train.astype("float32"), batch_size=128, verbose=0)
test_features = extractor.predict(x_test.astype("float32"), batch_size=128, verbose=0)
print(f"features per image: {train_features.shape[1]:,}")

# %% [markdown]
# ## Train a small new layer on the features
#
# One layer turns the features into a probability for each class. 10% of the training
# images are held back as validation images, and early stopping keeps the epoch where
# they scored best. `validation_split` takes the last 10% as they come. The training
# images were shuffled when they were loaded, so that part holds a mix of classes.

# %%
new_layer = keras.Sequential(
    [
        keras.Input(shape=train_features.shape[1:]),
        keras.layers.Dropout(CONFIG["DROPOUT"]),
        keras.layers.Dense(len(class_names), activation="softmax"),
    ],
    name="new_layer",
)
new_layer.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = new_layer.fit(
    train_features, y_train, validation_split=0.1, epochs=settings.pick(2, CONFIG["EPOCHS"]),
    batch_size=64, callbacks=[early_stopping(patience=3)], verbose=0,
)  # fmt: skip
print(f"trained {epochs_run(history)} epochs")
plot_history(history, "accuracy", title="New layer on pretrained features")
plt.show()

# %% [markdown]
# ## Score on the test set
#
# [Accuracy](../../docs/glossary.md#scores-for-predicting-categories) is the share of
# test images labeled right. Per class, the share of that class's images labeled right
# is its [recall](../../docs/glossary.md#scores-for-predicting-categories). The
# [confusion matrix](../../docs/glossary.md#scores-for-predicting-categories) shows
# which classes get mixed up.

# %%
if settings.FAST:
    print("FAST mode: the pretrained network is swapped for an untrained one and the run "
          "is cut short, so the scores below are not results.")  # fmt: skip
baseline_predicted = baseline.predict(x_test.reshape(len(x_test), -1) / 255)
predicted = new_layer.predict(test_features, verbose=0).argmax(axis=1)


def recall_per_class(predictions):
    """The share of each class's test images labeled right."""
    return [(predictions[y_test == label] == label).mean() for label in range(len(class_names))]


per_class = pd.DataFrame(
    {
        "baseline recall": recall_per_class(baseline_predicted),
        "pretrained recall": recall_per_class(predicted),
    },
    index=pd.Index(class_names, name="class"),
)
print(f"test accuracy: baseline {(baseline_predicted == y_test).mean():.3f}, "
      f"pretrained features {(predicted == y_test).mean():.3f}")  # fmt: skip
per_class

# %%
fig, ax = plt.subplots(figsize=(8, 7))
confusion_heatmap(confusion_matrix(y_test, predicted, labels=range(len(class_names))), class_names,
                  title="Pretrained features, test set", ax=ax)  # fmt: skip
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Next steps
#
# * Keep the pretrained network only if it beats the baseline by more than the gap
#   between repeat runs. Rerun with two or three seeds to see that gap.
# * More training images usually help more than a bigger network.
# * To go further, unfreeze the last few layers of the pretrained network and train
#   them a little with a small learning rate (fine-tuning). Compare the versions on the
#   validation images, and score only the one you choose on the test images, once.
