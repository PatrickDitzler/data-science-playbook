# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # What is linked with a credit-card balance, and what happens when two predictors measure the same thing?
#
# A card company wants to know two things. Which customer details go with a higher
# balance on the card? And roughly what balance should it expect from a new customer?
# Both answers steer credit limits and risk planning, so a wrong formula costs money.
#
# A multiple linear regression answers both. It fits a straight-line formula from
# several inputs (predictors) to one outcome. Each predictor gets a coefficient. It is
# the difference in balance between customers one unit apart on that predictor, with
# the others held fixed. You can only trust the coefficients if the model's assumptions
# hold. This notebook walks through the checks:
#
# * predictors that move together, and the variance inflation factor
# * residual plots (a residual is actual minus predicted)
# * unusual customers
# * standardized coefficients, to compare the size of each association
# * a validation half, to test on unseen data
# * prediction intervals (a likely range) for new customers
#
# The main lesson is multicollinearity: two predictors that carry the same information.
# Credit limit and credit rating are almost the same number. Put both in one model and
# their coefficients become unstable: Rating's sign flips and Limit's standard error
# grows about sevenfold, even though the fit looks excellent.
#
# **Data:** the `Credit` table from the ISLR R package (simulated customers, GPL-2),
# loaded through statsmodels. Only active cardholders (balance above zero) are kept.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold

from dskit import settings
from dskit.data import load_dataset
from dskit.eda.plots import correlation_heatmap
from dskit.tabular.diagnostics import (
    iqr_fences,
    iqr_outliers,
    prediction_table,
    residual_diagnostic_plots,
    standardized_coefficients,
    standardized_residuals,
    vif_table,
)
from dskit.tabular.metrics import regression_report

pd.set_option("display.precision", 3)

# %% [markdown]
# ## Load and prepare
#
# Income is in thousands of dollars. Limit and balance are in dollars. The yes/no
# columns become 0/1 (Student: yes = 1, Gender: female = 1, Married: yes = 1). Leave
# out the ethnicity column, because it should never feed into a credit decision.

# %%
credit_df = load_dataset("credit")
text_cols = credit_df.select_dtypes(exclude="number").columns
credit_df[text_cols] = credit_df[text_cols].apply(lambda column: column.str.strip())

credit_df = credit_df.assign(
    Student=(credit_df["Student"] == "Yes").astype(int),
    Gender=(credit_df["Gender"] == "Female").astype(int),
    Married=(credit_df["Married"] == "Yes").astype(int),
).drop(columns="Ethnicity")
credit_df.head()

# %%
credit_df.describe().T

# %%
print(f"cardholders: {len(credit_df)}, of whom students: {credit_df['Student'].sum()}")

# %% [markdown]
# ## Split into training and validation halves
#
# The table is small, so split it 50/50. Build models on the training half. Use the
# validation half once, at the end, to check that the chosen model holds up on new
# customers. A model can look great on rows it studied and still fail on new ones. That
# is called overfitting, and a held-back half is how you catch it.

# %%
rng = np.random.default_rng(settings.SEED)
in_train = rng.choice([True, False], size=len(credit_df), p=[0.5, 0.5])

train_credit = credit_df[in_train]
validate_credit = credit_df[~in_train]
print(f"training: {len(train_credit)} rows, validation: {len(validate_credit)} rows")

# %% [markdown]
# ## Correlations among the quantitative predictors
#
# Correlation measures how closely two numbers move together, from -1 to 1. Near 1 or
# -1 means they carry almost the same information.

# %%
quant_vars = ["Income", "Limit", "Rating", "Cards", "Age", "Education"]
train_credit[quant_vars].corr()

# %%
correlation_heatmap(train_credit[quant_vars + ["Balance"]], title="Training-set correlations")
plt.show()

# %% [markdown]
# Limit and Rating are correlated almost perfectly. The card company's rating is close
# to a rescaled credit limit. Income is also strongly related to both.
#
# ## The full model
#
# OLS (ordinary least squares) is the standard way to fit a linear regression. It picks
# the line that makes the squared prediction errors as small as possible.
#
# Adjusted R-squared is the share of the variation in balance the model explains. It
# adds a small penalty for each extra predictor. 1 means a perfect fit; 0 means no
# better than guessing the average.
#
# In the table, the standard error (`std err`) is how uncertain each coefficient is.
# The p-value (`P>|t|`) is the chance of a slope at least this far from zero if the true
# slope were zero. Below 0.05 is called significant.

# %%
predictors = [column for column in credit_df.columns if column != "Balance"]
credit_full = smf.ols("Balance ~ " + " + ".join(predictors), data=train_credit).fit()
print(credit_full.summary().tables[1])
print(f"adjusted R-squared: {credit_full.rsquared_adj:.3f}")

# %% [markdown]
# ### Variance inflation factors
#
# The variance inflation factor (VIF) shows how much a predictor overlaps with the
# others. It is `1 / (1 - R2)`, where R2 comes from predicting that predictor from all
# the others. The coefficient's variance is VIF times larger than for a predictor that
# overlaps with nothing. So its standard error is sqrt(VIF) times larger.

# %%
vif_full = vif_table(credit_full)
vif_full

# %% [markdown]
# Limit and Rating are far beyond the usual cut-off of 5 or 10. With both in the model,
# the regression cannot tell their contributions apart. So it splits the slope between
# them almost at random. Here Rating even gets a negative slope that is not significant.
# No one would believe that on its own. One of them has to go.
#
# To choose which one goes, do not pick by a story about what each column means. Try
# both and compare how well each model predicts balances it did not see.
#
# Use 5-fold cross-validation on the training half. It splits the training rows into
# five parts. Each part takes a turn as unseen data while the other four fit the model.
# The validation half stays untouched for the final check.
#
# The score is RMSE (root mean squared error): the typical size of a miss, in dollars.
# Lower is better. `residual SE` is the same idea, measured on the rows the model fitted.
#
# The first row is a baseline: predict every balance as the training mean. Any useful
# model must beat it by a wide margin.


# %%
def cv_rmse(formula: str, data: pd.DataFrame, folds: int = 5) -> float:
    """Average RMSE over k folds for a statsmodels OLS formula."""
    errors = []
    splitter = KFold(n_splits=folds, shuffle=True, random_state=settings.SEED)
    for fit_idx, test_idx in splitter.split(data):
        fitted = smf.ols(formula, data=data.iloc[fit_idx]).fit()
        test = data.iloc[test_idx]
        errors.append(np.sqrt(np.mean((test["Balance"] - fitted.predict(test)) ** 2)))
    return float(np.mean(errors))


candidates = {
    "baseline (training mean)": {
        "adjusted R-squared": 0.0,
        "residual SE": train_credit["Balance"].std(),
        "5-fold CV RMSE": cv_rmse("Balance ~ 1", train_credit),
    }
}
for dropped in ["Limit", "Rating"]:
    kept = [column for column in predictors if column != dropped]
    formula = "Balance ~ " + " + ".join(kept)
    model = smf.ols(formula, data=train_credit).fit()
    candidates[f"drop {dropped}"] = {
        "adjusted R-squared": model.rsquared_adj,
        "residual SE": np.sqrt(model.scale),
        "5-fold CV RMSE": cv_rmse(formula, train_credit),
    }
candidates["keep both"] = {
    "adjusted R-squared": credit_full.rsquared_adj,
    "residual SE": np.sqrt(credit_full.scale),
    "5-fold CV RMSE": cv_rmse("Balance ~ " + " + ".join(predictors), train_credit),
}
candidate_table = pd.DataFrame(candidates).T
candidate_table

# %%
# Keep the column whose removal costs least in cross-validated error
choice = candidate_table.filter(like="drop ", axis=0)["5-fold CV RMSE"].idxmin()
drop_col = choice.removeprefix("drop ")
keep_col = "Rating" if drop_col == "Limit" else "Limit"
print(f"drop {drop_col}, keep {keep_col}")

predictors_reduced = [column for column in predictors if column != drop_col]
credit_reduced = smf.ols("Balance ~ " + " + ".join(predictors_reduced), data=train_credit).fit()
print(credit_reduced.summary().tables[1])

# %% [markdown]
# Dropping Rating costs almost nothing: the error matches keeping both. Dropping Limit
# makes the typical error about five times larger. So the two are not quite the same
# number. Limit carries extra information about balance that Rating lacks. Keep Limit.

# %%
# The kept column's coefficient should become believable and far less uncertain
pd.DataFrame(
    {
        "with both": [credit_full.params[keep_col], credit_full.bse[keep_col],
                      credit_full.rsquared_adj, vif_full.loc[keep_col, "VIF"]],
        f"without {drop_col}": [credit_reduced.params[keep_col], credit_reduced.bse[keep_col],
                                credit_reduced.rsquared_adj,
                                vif_table(credit_reduced).loc[keep_col, "VIF"]],
    },
    index=[f"{keep_col} coefficient", f"{keep_col} std. error", "adjusted R-squared",
           f"{keep_col} VIF"],
).map(lambda value: f"{value:.4g}")  # fmt: skip

# %% [markdown]
# ## Residual checks
#
# Two plots for the model without the dropped column:
#
# * **Residuals against predicted values.** Look for a random cloud. A curve means the
#   model misses a bend in the data. A funnel means errors grow with the balance.
# * **Normal probability plot** (QQ plot) of standardized residuals: residuals divided
#   by their standard deviation. The points should follow the line. If they do, the
#   errors are bell-shaped, which the p-values and intervals rely on.

# %%
residual_diagnostic_plots(credit_reduced, title=f"(without {drop_col})")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Unusual cardholders
#
# Flag cardholders whose balance the model misses by an unusual amount. Use 1.5 x IQR
# fences on the standardized residuals. The IQR (interquartile range) is the spread of
# the middle half of the values. Anything more than 1.5 IQRs beyond it is flagged.

# %%
std_residuals = standardized_residuals(credit_reduced)
low, high = iqr_fences(std_residuals)
flagged = iqr_outliers(std_residuals)
print(
    f"fences: {low:.2f} to {high:.2f}; flagged cardholders: {flagged.sum()} of {len(std_residuals)}"
)
train_credit.loc[flagged[flagged].index].assign(standardized_residual=std_residuals[flagged])

# %% [markdown]
# ## A smaller model
#
# Keep only the predictors that are significant at the 5% level (p-value below 0.05).
# Pick them from the model without the dropped column. A simpler model is easier to
# explain and to use. The p-values below are too optimistic, because you chose these
# predictors with the same data. The validation half at the end is the real check.

# %%
p_values = credit_reduced.pvalues.drop("Intercept")
significant = p_values[p_values < 0.05].index.tolist()
print("significant predictors:", significant)

credit_final = smf.ols("Balance ~ " + " + ".join(significant), data=train_credit).fit()
print(credit_final.summary().tables[1])
print(f"adjusted R-squared: {credit_final.rsquared_adj:.3f}")

# %% [markdown]
# The residual plots above were for the eight-predictor model. Repeat them for this
# final model, since it is the one you will use.

# %%
residual_diagnostic_plots(credit_final, title="(final model)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Standardized coefficients
#
# Raw slopes are in different units: dollars per rating point, per thousand dollars of
# income, per year of age. So you cannot compare their sizes. Rescale them to
# "standard deviations of balance per standard deviation of the predictor". Then you
# can. A standard deviation is the typical distance of a value from its average.
#
# These are associations in this sample. They do not say what a balance would do if
# the company changed someone's limit, or their income changed.

# %%
standardized_coefficients(credit_final).sort_values(key=abs, ascending=False).to_frame()

# %% [markdown]
# ## Check on the validation half
#
# First, check the training model's predictions for the validation cardholders. The
# baseline row predicts every validation balance as the training mean. MAE (mean
# absolute error) is the average miss in dollars, ignoring the sign. R2 is the share of
# variation explained; below zero means worse than the average.
#
# Second, refit the same model on the validation half. If the coefficients are
# similar, they describe customers in general, not the quirks of one sample.

# %%
validation_pred = credit_final.predict(validate_credit)
train_mean = np.full(len(validate_credit), train_credit["Balance"].mean())
pd.DataFrame(
    {
        "baseline, validation (training mean)": regression_report(
            validate_credit["Balance"], train_mean
        ),
        "training (in-sample)": regression_report(
            train_credit["Balance"], credit_final.fittedvalues
        ),
        "validation": regression_report(validate_credit["Balance"], validation_pred),
    }
).T

# %%
credit_final_val = smf.ols("Balance ~ " + " + ".join(significant), data=validate_credit).fit()
pd.DataFrame({"training fit": credit_final.params, "validation fit": credit_final_val.params})

# %% [markdown]
# ## Balances for new customers
#
# Here are three made-up applicants, each with a 95% prediction interval. The model only
# saw customers with a balance above zero. So each prediction answers "what balance,
# given this person carries one".
#
# The prediction interval (`PI`) is the range expected to contain that one person's
# balance 95% of the time. The confidence interval (`mean CI`) is the range for the
# average balance of customers like them. The first is wider, because single people
# vary more than averages do.

# %%
new_customers = pd.DataFrame(
    {
        "Income": [35.0, 60.0, 120.0],
        "Limit": [3500, 6500, 9000],
        "Rating": [280, 480, 650],
        "Cards": [2, 3, 4],
        "Age": [30, 45, 62],
        "Education": [16, 14, 12],
        "Student": [1, 0, 0],
        "Gender": [1, 0, 1],
        "Married": [0, 1, 1],
    },
    index=["applicant A", "applicant B", "applicant C"],
)
predictions = prediction_table(credit_final, new_customers, level=0.95)
new_customers[significant].join(predictions)

# %% [markdown]
# ## Findings
#
# These numbers come from the run on the full data (the executed notebook in this
# folder).
#
# * **Limit and Rating carry almost the same information.** Their correlation is 0.995,
#   where 1 would mean the same number, and their VIFs are about 160, against a usual
#   cut-off of 5 or 10. With both in the model, Rating's slope is -0.12 and not
#   significant. So the two coefficients cannot be read on their own.
# * **Dropping Rating costs nothing, but dropping Limit costs a lot.** In 5-fold
#   cross-validation on the training half, dropping Rating gives an RMSE of 11.3 dollars,
#   the same as keeping both (11.3), and dropping Limit gives 56.1 dollars. Predicting
#   every balance as the training mean gives 413.6 dollars, so both reduced models beat
#   that baseline by far. So keep Limit: its VIF falls to 3.2, a comfortable level.
# * **Five predictors are enough.** Income, Limit, Cards, Age, and Student status are the
#   significant ones (p-value below 0.05). You chose them by p-value on the same data, so
#   their p-values and intervals are too optimistic. The validation check below is the
#   honest test.
# * **Students and extra cards go with higher balances, and higher income with lower.**
#   Students owe about 499 dollars more, with the others held fixed. Each extra card goes
#   with about 24 dollars more, and each extra thousand dollars of income with about
#   10 dollars *less*, at the same limit.
# * **Limit has the largest standardized association.** Its coefficient is 1.54: with the
#   others held fixed, one standard deviation more limit goes with 1.54 standard
#   deviations more balance. Income gets -0.86 and student status 0.42, while cards
#   (0.08) and age (-0.04) go with little difference.
# * **Limit and Income still overlap, so read their coefficients together.** Limit's
#   standardized coefficient is above 1, and the two have a correlation of r = 0.82.
#   These are associations, not the result of changing someone's limit or income.
# * **The assumptions look reasonable.** Residuals scatter evenly around zero with no
#   curve or funnel, for the eight-predictor model and for the final model. The normal
#   probability plot follows its line, with slightly short tails. One cardholder of 160
#   falls outside the IQR fences (standardized residual -3.0).
# * **The model works on new customers.** Validation RMSE is 10.4 dollars, the same as in
#   training (10.7), against 414.7 dollars for the training-mean baseline. So the model
#   has not overfitted: it predicts new customers as well as the ones it studied. The
#   data is simulated (ISLR teaching data), so the fit is near-perfect, and real
#   balances vary far more.
# * **The model gives a narrow range for one new applicant.** Take an applicant who is
#   not a student, aged 45, with income 60 thousand, a 6,500 limit and 3 cards. Given
#   they carry a balance, the model predicts 850 dollars (95% prediction interval 828
#   to 871). On real data, expect a much wider range.
#
# ## Reuse
#
# * Template: `templates/03-regression/ols_diagnostics.py`
# * Functions: `dskit.tabular.diagnostics.vif_table`, `standardized_coefficients`,
#   `standardized_residuals`, `residual_diagnostic_plots`, `prediction_table`,
#   `iqr_fences`, `iqr_outliers`; `dskit.tabular.metrics.regression_report`;
#   `dskit.eda.plots.correlation_heatmap`.
