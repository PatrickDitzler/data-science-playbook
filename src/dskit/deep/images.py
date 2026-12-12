"""Keep the original image splits and sample paired images and labels within each."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dskit import settings
from dskit.data import load_dataset


def _sample(images, labels, cap, name, class_names, rng):
    if cap is not None and (type(cap) is not int or cap <= 0):
        raise ValueError(f"Set MAX_{name.upper()} to a positive whole number or None.")
    if images.ndim != 4 or images.shape[-1] != 3 or not images.size:
        raise ValueError(f"Use color images shaped (count, height, width, 3) in x_{name}.")
    if labels.shape not in {(len(images),), (len(images), 1)} or labels.dtype.kind not in "iu":
        raise ValueError(f"Give each image one integer label in y_{name}.")
    labels = labels.ravel()
    if labels.min() < 0 or labels.max() >= len(class_names):
        raise ValueError(
            f"Labels in y_{name} must run from 0 to {len(class_names) - 1}. Check CLASS_NAMES."
        )
    order = slice(cap) if rng is None else rng.permutation(len(images))[:cap]
    selected = images[order]
    if selected.dtype.kind not in "iuf" or not (0 <= selected.min() and selected.max() <= 255):
        raise ValueError(f"Check x_{name}. Each color value must be a number from 0 to 255.")
    return selected, labels[order].astype(int)


def image_splits(source, class_names, *, max_train=None, max_test=None, validation_share=0.1):
    """Load CIFAR-10 or a local .npz file with x_train, y_train, x_test, and y_test.

    Shuffle before applying each cap so sorting by class cannot decide the sample.
    The CIFAR-10 demo keeps its original shuffled test order for repeatable comparisons.
    Keras takes validation images from the end of the training sample.
    """
    if len(class_names) < 2 or len(set(class_names)) != len(class_names):
        raise ValueError("Use at least two distinct names in CLASS_NAMES, one per label.")
    if not 0 < validation_share < 1:
        raise ValueError("Choose a validation share between 0 and 1, such as 0.1.")
    demo = source == "cifar10"
    if demo:
        arrays = load_dataset(source)
    else:
        path = Path(source)
        if path.suffix.lower() != ".npz":
            raise ValueError("Set DATA to 'cifar10' or the path to your image .npz file.")
        if not path.is_absolute() and not path.exists():
            path = settings.DATA_DIR / path
        with np.load(path, allow_pickle=False) as archive:
            names = ("x_train", "y_train", "x_test", "y_test")
            missing = [key for key in names if key not in archive.files]
            if missing:
                raise ValueError(f"Image file is missing {missing}. Save all four arrays.")
            arrays = {key: archive[key] for key in names}

    rng = np.random.default_rng(settings.SEED)
    x_train, y_train = _sample(
        arrays["x_train"], arrays["y_train"], max_train, "train", class_names, rng
    )
    x_test, y_test = _sample(
        arrays["x_test"], arrays["y_test"], max_test, "test", class_names, None if demo else rng
    )
    if x_train.shape[1:] != x_test.shape[1:]:
        raise ValueError(
            "Training and test images have different sizes. Use the same size in both."
        )
    end = int(len(y_train) * (1 - validation_share))
    counts = np.bincount(y_train[:end], minlength=len(class_names))
    missing = np.flatnonzero(counts == 0).tolist()
    if missing:
        raise ValueError(
            f"No training images for labels {missing} after setting aside validation images. "
            "Raise MAX_TRAIN or add training examples of those classes."
        )
    return x_train, y_train, x_test, y_test
