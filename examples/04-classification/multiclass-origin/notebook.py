# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Where was this car made? Reading a multiclass score
#
# **Can a car's size and fuel economy tell you whether it came from the USA, Japan, or
# Europe?** This short example is about how to read the answer. Most of the cars are
# from the USA, so one overall score can look good while the model misses the smaller
# classes. You will compare three ways to average over the classes:
#
# * **accuracy:** the share of all cars labeled correctly;
# * **macro average:** score each class on its own, then give each class the same
#   weight;
# * **weighted average:** the same, but each class counts by its share of the cars.
#
# Every score here comes from
# [out-of-fold predictions](../../../docs/glossary.md#splitting-and-validation): each
# car is predicted by a model that did not train on it. With only 398 cars, that is
# steadier than one small test set. The model, a random forest with default settings,
# is fixed in advance.
#
# **Data:** UCI Auto MPG, 398 cars from 1970 to 1982 (via seaborn, CC BY 4.0).

# %%
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from dskit import settings
from dskit.data import load_dataset
from dskit.eda.plots import confusion_heatmap
from dskit.tabular.model_selection import classifiers
from dskit.tabular.multiclass import confused_pairs, per_class_table
from dskit.tabular.pipelines import build_preprocessor, make_pipeline

pd.set_option("display.precision", 3)
print("FAST mode" if settings.FAST else "full data")

cars = load_dataset("mpg").dropna(subset=["origin"])
numeric = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration",
           "model_year"]  # fmt: skip
X, y = cars[numeric], cars["origin"].astype(str)
classes = sorted(y.unique())
print(f"{len(cars)} cars")
y.value_counts().to_frame("cars").assign(share=lambda table: table["cars"] / table["cars"].sum())

# %% [markdown]
# ## A baseline and a model
#
# The baseline always says the most common origin. The model reads the seven number
# columns. Both are scored on the same five folds.

# %%
folds = StratifiedKFold(n_splits=settings.CV_FOLDS, shuffle=True, random_state=settings.SEED)
preprocessor = build_preprocessor(numeric)
predictions = {}
for name in ["dummy", "random_forest"]:
    pipeline = make_pipeline(preprocessor, classifiers([name])[name])
    predictions[name] = cross_val_predict(pipeline, X, y, cv=folds)

summary = {}
for name, predicted in predictions.items():
    table = per_class_table(y, predicted, labels=classes)
    summary[name] = {
        "accuracy": (predicted == y).mean(),
        "macro recall": table.loc["macro average", "recall"],
        "weighted recall": table.loc["weighted average", "recall"],
        "macro F1": table.loc["macro average", "F1"],
    }
pd.DataFrame(summary).T

# %% [markdown]
# The baseline labels every car as from the USA. Its accuracy looks fair, because most
# cars are. Its macro recall shows the truth: it finds all of one class and none of the
# other two, so the average over three classes is one third.
#
# The weighted recall always equals the accuracy. Each class's recall is weighted by its
# share of the cars, which adds back up to the share of all cars labeled correctly. So
# when you want to know how the small classes do, the macro average is the one to read.

# %% [markdown]
# ## Class by class

# %%
model_table = per_class_table(y, predictions["random_forest"], labels=classes)
model_table

# %%
counts = pd.crosstab(y, pd.Series(predictions["random_forest"], index=y.index)).reindex(
    index=classes, columns=classes, fill_value=0
)
fig, ax = plt.subplots(figsize=(5, 4.5))
confusion_heatmap(counts.to_numpy(), labels=classes, title="Random forest, out-of-fold", ax=ax)
plt.show()
confused_pairs(y, predictions["random_forest"], labels=classes)

# %% [markdown]
# ## Findings
#
# * Always saying "usa" scores 0.626 accuracy, but only 0.333 macro recall: it never
#   finds a Japanese or European car.
# * The random forest labels 0.847 of the cars correctly. Its macro recall is 0.784,
#   lower than its accuracy, because it does worse on the two smaller classes.
# * It finds 0.924 of the US cars, but only 0.643 of the European ones. The most common
#   mix-up is a European car labeled Japanese: 14 cars.
# * Read the macro average whenever the classes differ in size. The weighted average and
#   accuracy hide a weak small class.
#
# **Limits:** one small dataset and one model with default settings. The columns
# describe size and economy, not the make, so cars of a similar size from Japan and
# Europe look alike to the model.
