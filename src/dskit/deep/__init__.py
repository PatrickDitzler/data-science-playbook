"""Keras 3 helpers. Importing this package picks the backend (TensorFlow) before Keras loads."""

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
if os.environ.get("DSKIT_DEVICE", "").strip().lower() == "cpu":
    # Hide any GPU before TensorFlow loads,
    # so DSKIT_DEVICE=cpu holds for every notebook.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
