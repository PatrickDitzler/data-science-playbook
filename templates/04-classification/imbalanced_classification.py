# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Imbalanced classification template
#
# How do you find a case that is rare, such as fraud or a serious illness? If only 5 in
# 100 rows are "yes", a model that always says "no" is 95% accurate and finds nothing.
# This template tries four fixes for each model you choose, and shows which one finds
# the rare cases at a cost you can accept:
# - Do nothing.
# - Lower the threshold to the share of "yes" cases in the training data. The
#   threshold is the score at or above which the model says "yes".
# - Oversample: copy "yes" rows until both answers are equally common.
# - Class weights: tell the model that each "yes" row counts for more.
#
# Oversampling and class weights push the scores up, so they no longer match real rates.
# Lowering the threshold gives much the same trade-off and keeps the scores on the real
# scale. So it is the default choice for the final check.
#
# Edit only the `CONFIG` cell: your file, the column to predict, its rare "yes" value
# and the input columns. Then run every cell from the top. The fixes are scored on a
# validation set, rows kept aside for choosing. The demo finds census respondents
# earning over 50K. At about 24% they are not very rare, but the fixes work the same
# way.
#
# The steps:
# 1. Split the rows 60% training, 20% validation, 20% test.
# 2. Check how rare the "yes" cases are.
# 3. Compare the fixes in one table and on ROC curves.
#    Sensitivity (recall) is the share of real "yes" cases found. Specificity is the
#    share of real "no" cases left alone. Precision is the share of flags that are right.
#    AUC (area under the ROC curve) says how well the scores rank "yes" above "no":
#    0.5 is guessing, 1 is perfect. Average precision (AP) sums up precision across all
#    recall levels. Guessing scores the share of "yes" cases, so AP suits rare cases.
# 4. Check your chosen model and fix once on the test set, rows kept unseen until now.
#
# Worked example: `examples/04-classification/insurance-claims-imbalance/`.
#
# This notebook runs on the CPU; its libraries do not use a GPU.

# %%
CONFIG = {
    # Your data. Use a built-in dataset name (list them with `uv run python -m dskit.doctor --datasets`)
    # or a path to your own CSV, Parquet or Excel file.
    "DATA": "adult_income",
    # The yes/no column to predict.
    "TARGET": "class",
    # The value in TARGET that means "yes", the rare case you want to find.
    "POSITIVE_LABEL": ">50K",
    # Number columns to use as inputs.
    "NUMERIC": ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"],
    # Text columns whose values have no order.
    "CATEGORICAL": ["workclass", "marital_status", "occupation", "relationship", "sex"],
    # Text columns whose values have an order, with the values listed from low to high.
    # Use {} if you have none.
    "ORDINAL": {},
    # The models to compare. They must support class weights, so choose from:
    # logistic, tree, svc, random_forest, hist_gb, lightgbm. Each one adds four fits.
    "MODELS": ["logistic", "hist_gb"],
    # The (model, fix) pair to check on the test set at the end. Run once, read the
    # validation table, then set this to the row that suits your costs and run again.
    # The fix is one of: "none", "lower threshold", "oversample", "class weights".
    "FINAL": ("logistic", "lower threshold"),
    # Big tables are cut to a random sample of this many rows, so the run stays quick.
    # Set to None to use every row.
    "MAX_ROWS": 20_000,
}

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from dskit import settings
from dskit.data import load_table
from dskit.eda.plots import confusion_heatmap
from dskit.tabular.metrics import (
    apply_threshold,
    classification_summary,
    confusion_array,
    to_binary,
)
from dskit.tabular.model_selection import classifiers
from dskit.tabular.pipelines import build_preprocessor, make_pipeline
from dskit.tabular.thresholds import roc_plot, upsample_minority

df = load_table(CONFIG["DATA"])
# pandas "string" columns mark gaps with pd.NA, which scikit-learn cannot handle.
text_cols = df.select_dtypes("string").columns
df[text_cols] = df[text_cols].astype("str")
if CONFIG["MAX_ROWS"] and len(df) > CONFIG["MAX_ROWS"]:
    df = df.sample(n=CONFIG["MAX_ROWS"], random_state=settings.SEED)
df = df.dropna(subset=[CONFIG["TARGET"]])
ordinal_cols = list(CONFIG["ORDINAL"])
features = CONFIG["NUMERIC"] + CONFIG["CATEGORICAL"] + ordinal_cols
X = df[features]
y = pd.Series(to_binary(df[CONFIG["TARGET"]], CONFIG["POSITIVE_LABEL"]), index=df.index)

X_train, X_hold, y_train, y_hold = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=settings.SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_hold, y_hold, test_size=0.5, stratify=y_hold, random_state=settings.SEED
)
print(f"train {len(X_train):,}, validation {len(X_val):,}, test {len(X_test):,}")
print(f"positive rate: {y_train.mean():.3f}")

# %% [markdown]
# ## Compare strategies on the validation set
#
# The "always negative" row is the baseline. Its accuracy looks good, but its
# sensitivity is 0: it finds no "yes" cases at all. Pick the row whose mix of
# sensitivity and precision fits the cost of a miss and of a false alarm.

# %%
preprocessor = build_preprocessor(
    CONFIG["NUMERIC"],
    CONFIG["CATEGORICAL"],
    ordinal_cols,
    ordinal_categories=[CONFIG["ORDINAL"][c] for c in ordinal_cols] or "auto",
)
X_up, y_up = upsample_minority(X_train, y_train, random_state=settings.SEED)
positive_rate = float(y_train.mean())


def fit_strategy(model, strategy):
    """A fitted pipeline and its decision threshold for one imbalance strategy."""
    model = clone(model)
    if strategy == "class weights":
        model.set_params(class_weight="balanced")
    pipe = make_pipeline(clone(preprocessor), model)
    if strategy == "oversample":
        pipe.fit(X_up, y_up)
    else:
        pipe.fit(X_train, y_train)
    threshold = positive_rate if strategy == "lower threshold" else 0.5
    return pipe, threshold


strategies = ["none", "lower threshold", "oversample", "class weights"]
fitted, rows, val_curves = {}, {}, {}
for name, model in classifiers(CONFIG["MODELS"]).items():
    for strategy in strategies:
        pipe, threshold = fit_strategy(model, strategy)
        fitted[name, strategy] = (pipe, threshold)
        proba = pipe.predict_proba(X_val)[:, 1]
        val_curves[f"{name}, {strategy}"] = proba
        rows[f"{name}, {strategy} (t = {threshold:.2f})"] = {
            **classification_summary(y_val, apply_threshold(proba, threshold)),
            "AUC": roc_auc_score(y_val, proba),
            "AP": average_precision_score(y_val, proba),
        }

baseline = {**classification_summary(y_val, np.zeros(len(y_val), dtype=int)), "AUC": 0.5,
            "AP": float(y_val.mean())}  # fmt: skip
comparison = pd.DataFrame({"always negative": baseline, **rows}).T
comparison[["accuracy", "sensitivity", "specificity", "precision", "AUC", "AP"]]

# %%
roc_plot({k: v for k, v in val_curves.items() if "threshold" not in k}, y_true=y_val,
         title="ROC on the validation set")  # fmt: skip
plt.show()

# %% [markdown]
# ## Final check on the test set
#
# The confusion matrix counts each kind of answer: "yes" cases found and missed, and
# "no" cases left alone and wrongly flagged.

# %%
pipe, threshold = fitted[CONFIG["FINAL"]]
test_proba = pipe.predict_proba(X_test)[:, 1]
test_pred = apply_threshold(test_proba, threshold)
confusion_heatmap(confusion_array(y_test, test_pred), labels=["negative", "positive"],
                  title=f"Test: {', '.join(CONFIG['FINAL'])}")  # fmt: skip
plt.show()
pd.Series(
    {
        **classification_summary(y_test, test_pred),
        "AUC": roc_auc_score(y_test, test_proba),
        "AP": average_precision_score(y_test, test_proba),
    }
).to_frame("test").T
