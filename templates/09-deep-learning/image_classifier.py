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
x_train, y_train = (
    images["x_train"][: CONFIG["MAX_TRAIN"]],
    images["y_train"][: CONFIG["MAX_TRAIN"]],
)
x_test, y_test = images["x_test"][: CONFIG["MAX_TEST"]], images["y_test"][: CONFIG["MAX_TEST"]]
y_train, y_test = y_train.astype(int).ravel(), y_test.astype(int).ravel()
names = CONFIG["CLASS_NAMES"]
print(f"train images: {len(x_train):,}, test images: {len(x_test):,}, size {x_train.shape[1:]}")
pd.Series(y_train).map(dict(enumerate(names))).value_counts().rename("training images")

# %%
fig, axes = plt.subplots(2, len(names), figsize=(1.5 * len(names), 3.4))
for label, name in enumerate(names):
    for row, idx in enumerate(np.flatnonzero(y_train == label)[:2]):
        axes[row, label].imshow(x_train[idx])
    axes[0, label].set_title(name, fontsize=10)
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
# classes right.

# %%
baseline = make_pipeline(
    StandardScaler(),
    PCA(n_components=50, random_state=settings.SEED),
    LogisticRegression(max_iter=2_000),
)
baseline.fit(x_train.reshape(len(x_train), -1) / 255, y_train)
baseline_pred = baseline.predict(x_test.reshape(len(x_test), -1) / 255)
print(f"baseline test accuracy: {(baseline_pred == y_test).mean():.3f}")
print(f"guessing at random: {1 / len(names):.3f}")

# %% [markdown]
# ## Turn every image into features
#
# The pretrained network, without its own final layer, turns each image into 1,280
# numbers. Its weights stay frozen: they do not change. So each image needs to pass
# through it only once, and the stored features train the new layer quickly.

# %%
size = CONFIG["IMAGE_SIZE"]
backbone = keras.applications.MobileNetV2(
    input_shape=(size, size, 3), include_top=False, pooling="avg",
    weights=settings.pick(None, "imagenet"),  # FAST mode skips the download
)  # fmt: skip
inputs = keras.Input(shape=x_train.shape[1:])
x = keras.layers.Resizing(size, size)(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x)
extractor = keras.Model(inputs, backbone(x, training=False), name="feature_extractor")

f_train = extractor.predict(x_train.astype("float32"), batch_size=128, verbose=0)
f_test = extractor.predict(x_test.astype("float32"), batch_size=128, verbose=0)
print(f"features per image: {f_train.shape[1]:,}")

# %% [markdown]
# ## Train a small new layer on the features
#
# One layer turns the features into a probability for each class. 10% of the training
# images are held back as validation images, and early stopping keeps the epoch where
# they scored best. `validation_split` takes the last 10% without shuffling, so shuffle
# your images first if they are sorted by class.

# %%
head = keras.Sequential(
    [
        keras.Input(shape=f_train.shape[1:]),
        keras.layers.Dropout(CONFIG["DROPOUT"]),
        keras.layers.Dense(len(names), activation="softmax"),
    ],
    name="new_layer",
)
head.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = head.fit(
    f_train, y_train, validation_split=0.1, epochs=settings.pick(2, CONFIG["EPOCHS"]),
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
pred = head.predict(f_test, verbose=0).argmax(axis=1)
per_class = pd.DataFrame(
    {
        "baseline recall": [(baseline_pred[y_test == c] == c).mean() for c in range(len(names))],
        "pretrained recall": [(pred[y_test == c] == c).mean() for c in range(len(names))],
    },
    index=pd.Index(names, name="class"),
)
print(f"test accuracy: baseline {(baseline_pred == y_test).mean():.3f}, "
      f"pretrained features {(pred == y_test).mean():.3f}")  # fmt: skip
per_class

# %%
fig, ax = plt.subplots(figsize=(8, 7))
confusion_heatmap(confusion_matrix(y_test, pred, labels=range(len(names))), names,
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
#   them a little with a small learning rate (fine-tuning). Compare on the same test
#   images.
