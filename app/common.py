"""Shared helpers for the Streamlit pages: data loading and model training.

Streamlit caches these scikit-learn models in memory after the first visit.
Restart the app after downloading a dataset to use it for training.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
if str(ROOT / "src") not in sys.path:  # allow `streamlit run` without an installed package
    sys.path.insert(0, str(ROOT / "src"))

from dskit import settings
from dskit.data import load_dataset, registry
from dskit.data.loaders import is_stand_in
from dskit.data.validation import marked_split


@st.cache_data(show_spinner=False)
def dataset(name: str):
    """Load a listed dataset once and keep it in memory (full data, sample, or stand-in data).

    If the full data is not on this computer, it is downloaded once into data/raw when
    that is possible. Otherwise the small shared sample or stand-in data is used.
    """
    return load_dataset(name)


def data_source(name: str) -> str:
    """Return one plain line saying which data a page uses, and how to get the full data."""
    entry = registry.get(name)
    frame = dataset(name)
    rows = len(frame)
    if frame.attrs.get("fallback"):
        return f"Substitute data, {rows:,} rows, for practice only. Retry the download before reporting results."
    # A later download does not change the data already in Streamlit's cache.
    if not settings.FAST and not is_stand_in(frame) and not frame.attrs.get("shared_sample"):
        return f"Data: the full dataset, {rows:,} rows, saved on this computer in data/raw."

    # The shared sample can be the whole dataset, so it is not called small here.
    kind = "stand-in data with the same columns" if is_stand_in(frame) else "the shared sample"
    if settings.FAST:
        return (
            f"FAST mode uses {kind}, {rows:,} rows. These numbers only check that the code runs. "
            "Turn off FAST mode and restart the app to use the full data."
        )
    if entry.is_cached():
        how_to_get = "Restart the app to use the full data now on disk."
    elif entry.kind == "local":
        how_to_get = "Bring your own copy (see docs/data-sources.md), then restart the app."
    else:
        how_to_get = f"For the full data, run `{entry.how_to_get()}`, then restart the app."
    return f"Data: {kind}, {rows:,} rows. Use these numbers for practice only. {how_to_get}"


# Survival model

SURVIVAL_FEATURES = ["age", "sex", "pclass"]


def train_survival_model():
    """Train and return a logistic regression on age, sex, and passenger class, as one Pipeline."""
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    titanic = dataset("titanic")
    X = titanic[SURVIVAL_FEATURES].astype({"pclass": "string", "sex": "string"})
    y = titanic["survived"].astype(int)

    preprocessor = ColumnTransformer(
        [
            (
                "age",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                ["age"],
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["sex", "pclass"]),
        ]
    )
    model = Pipeline([("prep", preprocessor), ("model", LogisticRegression(max_iter=1000))])

    # Accuracy on passengers held out from training: 5 rounds, each holding out a fifth.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline_accuracy = cross_val_score(baseline, X, y, cv=5, scoring="accuracy").mean()
    held_out_accuracy = cross_val_score(model, X, y, cv=5, scoring="accuracy").mean()
    model.fit(X, y)
    model.held_out_accuracy_ = held_out_accuracy
    # The baseline: always guess the more common outcome.
    survived_share = float(y.mean())
    model.baseline_guess_ = "survived" if survived_share > 0.5 else "did not survive"
    model.baseline_accuracy_ = baseline_accuracy
    return model


@st.cache_resource(show_spinner="Training the survival model...")
def survival_model():
    """Return the survival model, trained once and kept in memory."""
    return train_survival_model()


def survival_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the model's three inputs, with sex and class as text, as the model expects."""
    return frame[SURVIVAL_FEATURES].astype({"age": float, "pclass": "string", "sex": "string"})


def survival_row(age: float, sex: str, pclass: int) -> pd.DataFrame:
    """Return one passenger as a one-row table of model inputs."""
    return survival_inputs(pd.DataFrame({"age": [age], "sex": [sex], "pclass": [str(pclass)]}))


def survival_probability(model, age: float, sex: str, pclass: int) -> float:
    """Return the model's chance of survival for one passenger, from 0 to 1."""
    return float(model.predict_proba(survival_row(age, sex, pclass))[0, 1])


# Explanations. Each one is cached, so moving a control only explains what changed.

#: altered copies of one review that LIME scores
LIME_TEXT_SAMPLES = 500
#: passengers explained for the "Across everyone" ranking
SHAP_SAMPLE = 200
#: passengers that stand for "typical" in SHAP's average
BACKGROUND_ROWS = 100


@st.cache_data(show_spinner=False)
def survival_background() -> pd.DataFrame:
    """Return a fixed sample of passengers: SHAP's typical passengers.

    Passengers with no recorded age stay in, because the model fills that gap itself.
    Dropping them would move SHAP's average away from the model's average.
    """
    passengers = survival_inputs(dataset("titanic"))
    rows = min(len(passengers), BACKGROUND_ROWS)
    return passengers.sample(rows, random_state=settings.SEED).reset_index(drop=True)


@st.cache_data(show_spinner="Working out why...")
def survival_why(age: float, sex: str, pclass: int) -> dict:
    """Explain one passenger with SHAP and return the pushes, in probability units.

    Returns the SHAP table (``shap_row``), the base value (the average chance over the
    background passengers) and the model's chance for this passenger.
    """
    from dskit.explain import shap_row, shap_values_for

    model, background = survival_model(), survival_background()
    explanation = shap_values_for(
        model, survival_row(age, sex, pclass), background=background, seed=settings.SEED
    )
    return {
        "shap": shap_row(explanation, 0),
        "base": explanation.base_value,
        "chance": float(explanation.model_output[0]),
    }


@st.cache_data(show_spinner="Ranking the inputs across passengers...")
def survival_ranking() -> pd.DataFrame:
    """Return SHAP's overall ranking: each input's mean push over sampled passengers."""
    from dskit.explain import shap_importance, shap_values_for

    passengers = survival_inputs(dataset("titanic"))
    sample = passengers.sample(min(len(passengers), SHAP_SAMPLE), random_state=settings.SEED)
    explanation = shap_values_for(
        survival_model(), sample, background=survival_background(), seed=settings.SEED
    )
    return shap_importance(explanation).assign(passengers=len(sample))


# Income model

INCOME_NUMERIC = ["age", "education_num", "hours_per_week", "capital_gain", "capital_loss"]
INCOME_CATEGORICAL = ["workclass", "marital_status", "occupation", "relationship", "sex"]


def train_income_model():
    """Prepare the slider on validation rows and reserve separate rows for the final check."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    from dskit.tabular.pipelines import build_preprocessor, make_pipeline
    from dskit.tabular.thresholds import threshold_table

    adult = dataset("adult_income").copy()
    y = (adult["class"].astype("str").str.strip().str.rstrip(".") == ">50K").astype(int)
    X = adult[INCOME_NUMERIC + INCOME_CATEGORICAL]

    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.2, random_state=settings.SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=settings.SEED, stratify=y_pool
    )
    # The baseline always says no. The slider covers every hundredth from 0.05 to 0.95.
    always_no = 1 - float(y_val.mean())
    model = make_pipeline(
        build_preprocessor(INCOME_NUMERIC, INCOME_CATEGORICAL), LogisticRegression(max_iter=2000)
    ).fit(X_train, y_train)
    return {
        "model": model,
        "validation": threshold_table(
            y_val, model.predict_proba(X_val)[:, 1], [i / 100 for i in range(5, 96)]
        ),
        "always_no": always_no,
        "X_test": X_test,
        "y_test": y_test.to_numpy(),
    }


@st.cache_resource(show_spinner="Training the income classifier...")
def income_model():
    """Keep the fitted income model and validation scores in memory between slider changes."""
    return train_income_model()


def income_test(trained: dict, threshold: float) -> pd.DataFrame:
    """Score the chosen rule and the baseline on the same untouched rows."""
    from dskit.tabular.thresholds import threshold_table

    y = trained["y_test"]
    scores = trained["model"].predict_proba(trained["X_test"])[:, 1]
    table = threshold_table(y, scores, [float("inf"), threshold])
    table.index = ["Always say no", f"Threshold {threshold:.2f}"]
    return table[["tp", "fp", "fn", "accuracy"]].rename(
        columns={"tp": "Found", "fp": "False alarms", "fn": "Missed", "accuracy": "Accuracy"}
    )


# Sentiment model

LINE_BREAK_TAG = re.compile(r"<br\s*/?>", re.IGNORECASE)


def clean_review(text: str) -> str:
    """Return a review in lower case, with HTML line-break tags replaced by a space.

    Many reviews hold ``<br />`` tags. Left in, "br" becomes a word the model weighs.
    """
    return LINE_BREAK_TAG.sub(" ", text).lower()


def split_reviews(reviews: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep official assignments intact and cap the app's workload on each side."""
    if reviews.attrs.get("shared_sample"):
        # The shipped practice sample contains only reviews marked test.
        from sklearn.model_selection import train_test_split

        shuffled = reviews.sample(frac=1, random_state=settings.SEED)
        return train_test_split(
            shuffled, test_size=0.2, random_state=settings.SEED, stratify=shuffled["label"]
        )
    train, test = marked_split(reviews, "split")
    return (
        train.sample(n=min(len(train), 16_000), random_state=settings.SEED),
        test.sample(n=min(len(test), 4_000), random_state=settings.SEED),
    )


def train_sentiment_model():
    """Train the word model and measure accuracy and text overlap on the same test rows."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    reviews = dataset("imdb_reviews")
    train, test = split_reviews(reviews)

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_review, min_df=2, ngram_range=(1, 2), sublinear_tf=True
                ),
            ),
            ("model", LogisticRegression(max_iter=2000, C=4.0)),
        ]
    )
    common_label = int(train["label"].astype(int).mean() > 0.5)
    model.fit(train["text"].astype(str), train["label"].astype(int))

    model.n_reviews_ = len(train)  # the page says how many reviews the model learned from
    model.n_test_ = len(test)
    model.practice_split_ = bool(reviews.attrs.get("shared_sample"))
    model.repeated_reviews_ = int(test["text"].isin(train["text"]).sum())
    model.test_accuracy_ = model.score(test["text"].astype(str), test["label"].astype(int))
    # The baseline: always guess the label that is more common in the training reviews.
    model.baseline_accuracy_ = float((test["label"].astype(int) == common_label).mean())
    return model


@st.cache_resource(show_spinner="Training the sentiment model...")
def sentiment_model():
    """Return the sentiment model, trained once and kept in memory."""
    return train_sentiment_model()


def word_contributions(model, text: str, top: int = 10) -> pd.DataFrame:
    """Return the words in ``text`` that push the score most toward positive or negative."""
    tfidf, classifier = model.named_steps["tfidf"], model.named_steps["model"]
    text_vector = tfidf.transform([text])
    terms = tfidf.get_feature_names_out()

    # Each word's TF-IDF value times its weight. Only words in the text are stored.
    contributions = text_vector.multiply(classifier.coef_[0]).tocsr()
    frame = pd.DataFrame(
        {"term": terms[contributions.indices], "contribution": contributions.data}
    ).sort_values("contribution")
    frame["direction"] = frame["contribution"].map(
        lambda value: "positive" if value > 0 else "negative"
    )

    picked = pd.concat([frame.head(top), frame.tail(top)]).drop_duplicates("term")
    return picked.sort_values("contribution", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner="Working out which words mattered...", scope="session", max_entries=8)
def sentiment_why(text: str) -> pd.DataFrame:
    """Return LIME's word weights for one review. Positive weights push toward positive."""
    from dskit.explain import lime_text

    model = sentiment_model()
    return lime_text(model.predict_proba, text, num_samples=LIME_TEXT_SAMPLES, seed=settings.SEED)
