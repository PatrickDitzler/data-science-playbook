# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # OLS diagnostics template
#
# Which inputs go with a higher or lower value of a number, and by how much? This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data. It checks whether such an association is stable enough to report.
#
# It fits a straight-line model
# ([OLS](../../docs/glossary.md#scores-for-predicting-numbers), ordinary least squares).
# A coefficient is the difference in the target between rows one unit apart on that
# input. The other inputs are held equal. It is not what would happen if you changed
# the input.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top): your file, the target, and the input columns. Then run every cell from the
# top. The demo describes credit-card balances. Its loader keeps only customers with a
# balance above 0, so the results speak only for them.
#
# The steps:
# 1. Set aside a [test set](../../docs/glossary.md#splitting-and-validation), rows the
#    model never sees until the final score. Then look at how the columns move together
#    (correlate).
# 2. Fit the full model and compute each input's
#    [VIF](../../docs/glossary.md#scores-for-predicting-numbers). VIF measures how much
#    an input overlaps with the others. High overlap makes coefficients unreliable.
# 3. Drop overlapping inputs, one at a time, until every VIF is under the limit. Of the
#    two highest, drop the one whose loss raises the error least.
#    [Cross-validation](../../docs/glossary.md#splitting-and-validation) measures that
#    error: fit on part of the training rows, score on the rest, and repeat on several
#    slices.
# 4. Check the [residuals](../../docs/glossary.md#scores-for-predicting-numbers), the
#    gaps between predictions and real values. Good residuals look like random noise.
#    The QQ plot compares them with a bell curve, and the count shows how many are
#    extreme.
# 5. Compare inputs on one scale with standardized coefficients. Each is the difference
#    in the target that goes with a typical-sized difference in that input.
# 6. Score the model on the test set and show prediction intervals, the likely range
#    for each prediction.
#
# In the coefficient tables, `P>|t|` is the
# [p-value](../../docs/glossary.md#statistics). If the input had no link, it says how
# often chance would put a coefficient this far from zero.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/03-regression/credit-balance-diagnostics/`.
#
# The saved demo keeps the earlier run's model outputs. The updated input checks
# do not establish that your data or split fits the question.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "credit",
    # The number column you want to explain (the target).
    "TARGET": "Balance",
    # Number columns that might explain the target. Names must work as Python names
    # (letters, digits, and underscores, no spaces), because they go into a formula.
    "NUMERIC": ["Income", "Limit", "Rating", "Cards", "Age", "Education"],
    # Category columns that might explain the target. Same naming rule.
    "CATEGORICAL": ["Student", "Gender", "Married"],
    # Inputs are dropped one at a time while any VIF is above this. 10 is a common
    # cut-off. Use 5 if you need each coefficient to be steadier.
    "VIF_LIMIT": 10,
    # The share of rows kept aside for the final test (0.3 = 30%). Lower it to about
    # 0.2 if you have thousands of rows.
    "TEST_SIZE": 0.3,
    # How sure the prediction ranges should be. 0.95 means the real value should fall
    # inside the range 95% of the time. Use 0.9 for narrower, less certain ranges.
    "LEVEL": 0.95,
}

# %%
import keyword

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold, train_test_split

from dskit import settings
from dskit.data import load_table
from dskit.data.validation import check_model_table
from dskit.eda.plots import correlation_heatmap
from dskit.tabular.diagnostics import (
    iqr_outliers,
    prediction_table,
    residual_diagnostic_plots,
    standardized_coefficients,
    standardized_residuals,
    vif_table,
)
from dskit.tabular.metrics import regression_report

df = load_table(CONFIG["DATA"])
check_model_table(df, CONFIG)
columns = CONFIG["NUMERIC"] + CONFIG["CATEGORICAL"] + [CONFIG["TARGET"]]
bad_names = [name for name in columns if not name.isidentifier() or keyword.iskeyword(name)]
if bad_names:
    raise ValueError(
        f"These column names cannot go into a formula: {bad_names}. "
        "A name may hold letters, digits, and underscores only, and must not start with a digit. "
        "Rename the columns in your file, then list the new names in CONFIG."
    )
df = df[columns].dropna()
for column in CONFIG["CATEGORICAL"]:
    df[column] = df[column].astype(str).str.strip()

train_rows, test_rows = train_test_split(
    df, test_size=CONFIG["TEST_SIZE"], random_state=settings.SEED
)
print(f"{len(df):,} rows; train {len(train_rows):,}, test {len(test_rows):,}")
for column in CONFIG["CATEGORICAL"]:
    unseen = sorted(set(test_rows[column]) - set(train_rows[column]))
    if unseen:
        raise ValueError(
            f"{column} has values that are in the test rows but in no training row: {unseen}. "
            "The model cannot predict for a value it never saw. "
            "Merge rare values into one value, such as 'Other', in your data."
        )


def formula(numeric, categorical):
    """A statsmodels formula such as 'Balance ~ Income + C(Student)'."""
    terms = list(numeric) + [f"C({column})" for column in categorical]
    return f"{CONFIG['TARGET']} ~ " + " + ".join(terms)


# %%
correlation_heatmap(train_rows[CONFIG["NUMERIC"] + [CONFIG["TARGET"]]])
plt.show()

# %% [markdown]
# ## Full model and overlapping inputs (multicollinearity)

# %%
full_model = smf.ols(formula(CONFIG["NUMERIC"], CONFIG["CATEGORICAL"]), data=train_rows).fit()
print(full_model.summary().tables[1])
vif_table(full_model)


# %%
def cv_rmse(numeric, n_folds=5):
    """Typical error (RMSE, in the target's units) over 5 training slices for these inputs."""
    errors = []
    skipped = 0
    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=settings.SEED)
    for fit_rows, check_rows in splitter.split(train_rows):
        fit_part = train_rows.iloc[fit_rows]
        check_part = train_rows.iloc[check_rows]
        # The model cannot predict for a category value that is in no fitting row,
        # so those check rows are left out and counted.
        seen = np.ones(len(check_part), dtype=bool)
        for column in CONFIG["CATEGORICAL"]:
            seen &= check_part[column].isin(fit_part[column]).to_numpy()
        skipped += int((~seen).sum())
        check_part = check_part[seen]
        if check_part.empty:
            continue
        fitted = smf.ols(formula(numeric, CONFIG["CATEGORICAL"]), data=fit_part).fit()
        misses = check_part[CONFIG["TARGET"]] - fitted.predict(check_part)
        errors.append(np.sqrt(np.mean(misses**2)))
    if skipped:
        print(f"  {skipped} check rows left out: their category value was in no fitting row")
    return float(np.mean(errors))


kept_inputs = list(CONFIG["NUMERIC"])
model = full_model
while True:
    vifs = vif_table(model)["VIF"]
    too_high = [
        name for name in vifs.index if name in kept_inputs and vifs[name] > CONFIG["VIF_LIMIT"]
    ]
    if not too_high:
        break

    # The two highest often carry the same information. Drop the one that costs least.
    rmse_without = {}
    for name in too_high[:2]:
        rmse_without[name] = cv_rmse([other for other in kept_inputs if other != name])
    for name, rmse in rmse_without.items():
        print(f"drop {name} (VIF {vifs[name]:.1f}): CV RMSE {rmse:.2f}")

    dropped = min(rmse_without, key=rmse_without.get)
    print(f"dropping {dropped}")
    kept_inputs.remove(dropped)
    model = smf.ols(formula(kept_inputs, CONFIG["CATEGORICAL"]), data=train_rows).fit()

print(model.summary().tables[1])
print(f"adjusted R-squared: full {full_model.rsquared_adj:.3f}, reduced {model.rsquared_adj:.3f}")
vif_table(model)

# %% [markdown]
# VIF says two inputs overlap, but not which of them predicts better. So each round
# compares the two highest-VIF inputs. It drops the one whose removal raises the
# cross-validated error least. CV RMSE is that error: the typical size of a miss, in the
# target's units. Adjusted
# [R-squared](../../docs/glossary.md#scores-for-predicting-numbers) is the share of the
# target's variation the model explains, with a small penalty for each extra input. The
# `credit-balance-diagnostics` example shows how much this choice can matter.

# %% [markdown]
# ## Residuals, outliers, and effect sizes
#
# The plots should show no pattern: a curve or a funnel means the straight line misses
# something. For a funnel, refit with `.fit(cov_type="HC3")` to get standard errors
# that allow for it. The count uses the IQR fences, a rough rule that flags values far
# outside the middle half of the data.

# %%
residual_diagnostic_plots(model)
plt.tight_layout()
plt.show()
n_outside = iqr_outliers(standardized_residuals(model)).sum()
print(f"standardized residuals outside the IQR fences: {n_outside}")

# %%
standardized_coefficients(model).sort_values(key=abs, ascending=False).to_frame()

# %% [markdown]
# ## Test set and prediction intervals
#
# [RMSE and MAE](../../docs/glossary.md#scores-for-predicting-numbers) are both typical
# miss sizes in the target's units. RMSE weighs big misses more. R² is the share of
# variation explained: 1 is perfect, 0 is no better than the average. The
# [baseline](../../docs/glossary.md#splitting-and-validation) always guesses the
# training average, so the model must beat it.

# %%
actual = test_rows[CONFIG["TARGET"]]
baseline = np.full(len(test_rows), train_rows[CONFIG["TARGET"]].mean())
pd.DataFrame(
    {
        "model": regression_report(actual, model.predict(test_rows)),
        "baseline (training mean)": regression_report(actual, baseline),
    }
).T

# %%
first_five = test_rows.head(5)
prediction_table(model, first_five, level=CONFIG["LEVEL"]).join(first_five[CONFIG["TARGET"]])
