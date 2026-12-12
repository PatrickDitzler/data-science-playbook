# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Fine-tune an open text classifier on your own labels
#
# Can a model that already knows a lot of language learn your labels better than a
# word-count model? [Fine-tuning](../../docs/glossary.md#patterns-time-and-text) starts
# from such a pretrained model (DistilBERT by default) and trains it a little more on
# your labeled texts. It can pick up meaning that word counts miss, such as "not good".
# This [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and
# point at your own data.
#
# **Practice only.** The saved demo uses a new random split across IMDb partitions.
# Its scores cannot be compared with an official test result. Set SPLIT_COLUMN
# to respect an existing split. Keep related texts together in validation too.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. Set `DATA`, `TEXT_COLUMN`, and
# `LABEL_COLUMN` first. The demo tells positive movie reviews from negative ones.
#
# Your data needs one row per document, with a text column and a label column. Labels
# can be text or whole numbers, with two or more different labels.
#
# The steps:
# 1. Split the rows into three sets, keeping the same share of each label in every set.
#    The model learns from the
#    [training set](../../docs/glossary.md#splitting-and-validation). The validation set
#    picks the best epoch. The
#    [test set](../../docs/glossary.md#splitting-and-validation) gives the final score.
# 2. Time one training step and print how long the whole run should take.
# 3. Train. After each [epoch](../../docs/glossary.md#patterns-time-and-text) (one pass
#    over the training rows), the model is scored on the validation set. The best epoch
#    is kept.
# 4. Score the model on the test set, beside two simple models scored on the same rows,
#    and show where it goes wrong (a
#    [confusion matrix](../../docs/glossary.md#scores-for-predicting-categories)).
# 5. Load the saved model and use it on new texts.
#
# The model is saved under `OUTPUT_DIR`, inside the output folder (`data/outputs/`),
# which git ignores. Nothing is uploaded.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/10-model-finetuning/sentiment-finetune/`.
#
# The saved demo keeps the earlier run's model outputs. The updated input checks
# do not establish that your data or split fits the question.

# %%
# Stop here with the install command if the libraries this notebook needs are missing.
from dskit.extras import require

require("finetune")

# %%
CONFIG = {
    # The model to start from: an open model id from the Hugging Face Hub. Check its
    # license on its model card first. Larger models can score higher but train slower.
    "BASE_MODEL": "distilbert/distilbert-base-uncased",
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "imdb_reviews",
    # Column with train/test assignments. None requests a new random split.
    # The saved demo mixes both IMDb partitions, so it is for practice only.
    # Use "split" on full IMDb data to keep the official test rows separate.
    "SPLIT_COLUMN": None,
    # The column with the text.
    "TEXT_COLUMN": "text",
    # The column with the label to predict.
    "LABEL_COLUMN": "label",
    # How many rows to train on. The size is fixed, so a rerun repeats the same
    # experiment. The split cell prints how long the run should take. Lower this or
    # MAX_LENGTH if that is too long for you.
    "TRAIN_ROWS": 2_000,
    # The longest text the model reads, in tokens (word pieces, about 3/4 of a word
    # each). Longer texts are cut. 256 or 512 reads more of each text but trains
    # slower.
    "MAX_LENGTH": 128,
    # How many passes over the training rows (epochs). 2 or 3 is usually enough. More
    # passes can overfit: the model memorizes the training texts and does worse on new
    # ones.
    "EPOCHS": 2,
    # How many texts the model sees before each update. Lower it if you run out of
    # memory.
    "BATCH_SIZE": 16,
    # "auto" uses a GPU if PyTorch can, else the CPU. "cpu" or "gpu" forces one.
    # The DSKIT_DEVICE environment variable overrides it.
    "DEVICE": "auto",
    # The folder where the trained model is saved, inside the output folder
    # (data/outputs/ unless DSKIT_OUTPUT_DIR says otherwise). Git ignores it, so it is
    # never committed.
    "OUTPUT_DIR": "my-text-classifier",
}

# %%
# dskit: network hf-model=distilbert/distilbert-base-uncased
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from dskit import device as hardware
from dskit import settings
from dskit.data import load_table
from dskit.data.validation import check_columns, marked_split
from dskit.finetune import classifier, data, device, evaluate

DEVICE = hardware.pick(CONFIG["DEVICE"], "torch")
device.limit_threads()  # DSKIT_THREADS limits the CPU threads PyTorch uses.
print(device.describe_device(DEVICE))

df = load_table(CONFIG["DATA"])
text_column, label_column = CONFIG["TEXT_COLUMN"], CONFIG["LABEL_COLUMN"]
check_columns(df, [text_column], label_column)
if df[[text_column, label_column]].isna().any().any():
    raise ValueError("Check missing text or labels before deciding which rows to use.")
if CONFIG["SPLIT_COLUMN"] in (text_column, label_column) or "label_id" in (
    text_column,
    CONFIG["SPLIT_COLUMN"],
):
    raise ValueError("Use distinct text, label, and split columns. Keep label_id for encoding.")
df[CONFIG["TEXT_COLUMN"]] = df[CONFIG["TEXT_COLUMN"]].map(data.clean_review)

# The model needs labels as numbers 0, 1, 2, and so on. Keep the names to show later.
label_names = [str(label) for label in sorted(df[CONFIG["LABEL_COLUMN"]].unique())]
df["label_id"] = df[CONFIG["LABEL_COLUMN"]].astype(str).map(label_names.index)
print(f"{len(df):,} rows; labels: {label_names}")
# Whole-table counts belong to the practice demonstration only.
practice = CONFIG["SPLIT_COLUMN"] is None and CONFIG["DATA"] == "imdb_reviews"
df["label_id"].map(dict(enumerate(label_names))).value_counts().to_frame(
    "rows"
) if practice else None

# %% [markdown]
# ## Split, then estimate the run time
#
# The test set is set aside first. Then the notebook times one training step and scales
# it up to the whole run. This tells you how long to wait.
# [FAST mode](../../docs/commands.md#fast-mode) uses 64 training rows, up to 32 test
# rows, and 64 tokens. A full run scores every row assigned to the test set.

# %%
n_test = settings.pick(32, min(1_000, len(df) // 5))
if CONFIG["SPLIT_COLUMN"] is None:
    rest_rows, test_rows = train_test_split(
        df, test_size=n_test, stratify=df["label_id"], random_state=settings.SEED
    )
else:
    rest_rows, test_rows = marked_split(
        df, CONFIG["SPLIT_COLUMN"], test_limit=settings.pick(32, None)
    )
    if set(rest_rows["label_id"]) != set(df["label_id"]):
        raise ValueError("Some classes have no training rows. Check the assigned split.")
    n_test = len(test_rows)
n_valid = settings.pick(32, min(500, len(rest_rows) // 10))
n_train = settings.pick(64, min(CONFIG["TRAIN_ROWS"], len(rest_rows) - n_valid))
max_length = settings.pick(64, CONFIG["MAX_LENGTH"])

model, tokenizer = classifier.load_classifier(CONFIG["BASE_MODEL"], label_names)
if not settings.FAST:
    model.to(DEVICE)
    step_seconds = device.time_train_step(model, CONFIG["BATCH_SIZE"], max_length)
    estimate = device.estimate_run_seconds(
        step_seconds, n_train, CONFIG["BATCH_SIZE"], CONFIG["EPOCHS"],
        eval_rows=n_valid * CONFIG["EPOCHS"] + n_test,
    )  # fmt: skip
    print(f"estimated run: about {max(10, round(estimate / 600) * 10)} min")

train_rows, valid_rows = data.training_split(rest_rows, n_train, n_valid, label_column="label_id")
print(f"train {len(train_rows):,}, validation {len(valid_rows):,}, test {len(test_rows):,}; "
      f"max length {max_length} tokens")  # fmt: skip

# %% [markdown]
# ## Train

# %%
run_config = {
    **CONFIG,
    "LABEL_COLUMN": "label_id",
    "LABEL_NAMES": label_names,
    "MAX_LENGTH": max_length,
    "EPOCHS": settings.pick(1, CONFIG["EPOCHS"]),
    "MAX_STEPS": settings.pick(20, None),
}
run = classifier.train_classifier(
    run_config, train_rows, valid_rows, model=model, tokenizer=tokenizer
)
print(f"trained; saved to {run.output_dir}/")
run.history

# %% [markdown]
# ## Evaluate on the test set
#
# [Accuracy](../../docs/glossary.md#scores-for-predicting-categories) is the share of
# test texts labeled right.
# [Precision](../../docs/glossary.md#scores-for-predicting-categories) is the share of
# predicted positives that are right.
# [Recall](../../docs/glossary.md#scores-for-predicting-categories) is the share of real
# positives the model finds.
# [F1](../../docs/glossary.md#scores-for-predicting-categories) balances the two. With
# more than two labels, each score is averaged over the labels. The confusion table
# shows which labels get mixed up.
#
# A few hundred test rows leave room for chance. The 95%
# [interval](../../docs/glossary.md#statistics) (a confidence interval) is a range built
# so that it covers the true accuracy 95 times in 100.
#
# The table also scores two simple models, fitted on the same training rows and scored
# on the same test rows. The first always guesses the most common label. The second is
# a logistic regression on TF-IDF, which scores words by how special they are to a
# text. It trains in seconds, so the fine-tuned model is worth its cost only if it
# clearly beats that row.

# %%
if settings.FAST:
    print("FAST mode: 64 training rows and at most 20 training steps, so the scores "
          "below are not results.")  # fmt: skip
predictions = classifier.predict_classifier(
    run.model, tokenizer, test_rows[CONFIG["TEXT_COLUMN"]], max_length=max_length
)
interval = evaluate.accuracy_interval(predictions["label"] == test_rows["label_id"].to_numpy())
print(f"test accuracy {interval['accuracy']:.3f} "
      f"(95% interval {interval['low']:.3f} to {interval['high']:.3f})")  # fmt: skip
scores = evaluate.classification_metrics(
    test_rows["label_id"], predictions["label"], n_labels=len(label_names)
)
simple_models = {
    "baseline: most common label": DummyClassifier(strategy="most_frequent"),
    "TF-IDF + logistic regression": make_pipeline(
        TfidfVectorizer(), LogisticRegression(max_iter=1000)
    ),
}
test_scores = {}
for name, simple_model in simple_models.items():
    simple_model.fit(train_rows[CONFIG["TEXT_COLUMN"]], train_rows["label_id"])
    test_scores[name] = evaluate.classification_metrics(
        test_rows["label_id"],
        simple_model.predict(test_rows[CONFIG["TEXT_COLUMN"]]),
        n_labels=len(label_names),
    )
test_scores["fine-tuned model"] = scores
pd.DataFrame(test_scores).T

# %%
evaluate.confusion_table(test_rows["label_id"], predictions["label"], label_names)

# %% [markdown]
# ## Reload the model
#
# The demo shows predictions on three test reviews. The notebook skips this
# preview for your own file to keep the original text out of the output.

# %%
saved_model, saved_tokenizer = classifier.load_trained_classifier(CONFIG["OUTPUT_DIR"])
if practice:
    demo_texts = test_rows[CONFIG["TEXT_COLUMN"]].head(3).tolist()
    demo_predictions = classifier.predict_classifier(
        saved_model, saved_tokenizer, demo_texts, max_length=max_length
    )
    preview = pd.DataFrame(
        {
            "text": [text[:100] + "..." for text in demo_texts],
            "predicted": [label_names[label_id] for label_id in demo_predictions["label"]],
        }
    )
preview if practice else None
