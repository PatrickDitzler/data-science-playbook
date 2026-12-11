"""Offline tests for dskit.explain on tiny made-up data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from dskit import explain

pytest.importorskip("shap")
pytest.importorskip("lime")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    y = (X.a + 0.5 * X.b + rng.normal(scale=0.3, size=200) > 0).astype(int)
    return X, y


def test_tree_shap_adds_up_and_ranks_inputs(data):
    X, y = data
    model = GradientBoostingClassifier(n_estimators=30, random_state=0).fit(X, y)
    result = explain.shap_values_for(model, X.iloc[:20], background=X)
    assert result.output == "log-odds"
    assert explain.additivity_gap(result) < 1e-6
    ranking = explain.shap_importance(result)
    assert list(ranking.feature[:2]) == ["a", "b"]
    assert ranking.share.sum() == pytest.approx(1.0)


def test_regressor_shap_and_dependence(data):
    X, _ = data
    model = HistGradientBoostingRegressor(max_iter=30).fit(X, 2 * X.a + X.b)
    result = explain.shap_values_for(model, X.iloc[:15], background=X)
    assert result.output == "prediction"
    assert explain.additivity_gap(result) < 1e-6
    table = explain.dependence_table(result, "a")
    assert table.shape == (15, 2)
    assert np.corrcoef(table.a, table.contribution)[0, 1] > 0.9


def test_pipeline_with_text_column_uses_general_explainer(data):
    X, y = data
    X_text = X.assign(s=np.where(y == 1, "yes", "no"))  # s: a text column
    pipeline = Pipeline(
        [
            ("prep", ColumnTransformer([("cat", OneHotEncoder(), ["s"])], remainder="passthrough")),
            ("model", LogisticRegression()),
        ]
    ).fit(X_text, y)
    result = explain.shap_values_for(pipeline, X_text.iloc[:5], background=X_text)
    assert result.output == "probability"
    assert explain.additivity_gap(result) < 1e-6
    row = explain.shap_row(result, 0)
    assert row.feature[0] == "s"
    assert row.contribution.abs().is_monotonic_decreasing


def test_multiclass_needs_a_class_and_groups_split(data):
    X, _ = data
    three_classes = pd.cut(X.a, 3, labels=False)
    model = GradientBoostingClassifier(n_estimators=20, random_state=0).fit(X, three_classes)
    with pytest.raises(ValueError, match="class_index"):
        explain.shap_values_for(model, X.iloc[:5])
    result = explain.shap_values_for(model, X.iloc[:30], class_index=2, background=X)
    assert explain.additivity_gap(result) < 1e-6
    by_group = explain.shap_by_group(result, three_classes[:30])
    assert by_group.loc["a", 2] > by_group.loc["a", 0]


def test_lime_tabular_fixed_seed_and_stability(data):
    X, _ = data
    model = LinearRegression().fit(X, 3 * X.a - X.c)
    first = explain.lime_tabular_row(model, X, X.iloc[0], seed=0)
    again = explain.lime_tabular_row(model, X, X.iloc[0], seed=0)
    pd.testing.assert_frame_equal(first, again)
    assert first.feature[0] == "a"
    assert set(first.columns) == {"feature", "rule", "weight"}

    def explain_first_row(seed):
        return explain.lime_tabular_row(model, X, X.iloc[0], seed=seed)

    stability = explain.lime_stability(explain_first_row, seeds=range(3), top=2)
    assert len(stability) == 3
    assert stability.agreement.mean() == 1.0


def test_lime_text_finds_the_telling_words():
    texts = ["great fun film", "awful boring film", "great acting", "boring awful plot"] * 10
    labels = [1, 0, 1, 0] * 10
    pipeline = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(texts, labels)
    words = explain.lime_text(pipeline.predict_proba, "great film but boring plot", seed=0)
    weights = dict(zip(words.word, words.weight, strict=True))
    assert weights["great"] > 0 > weights["boring"]
    again = explain.lime_text(pipeline.predict_proba, "great film but boring plot", seed=0)
    pd.testing.assert_frame_equal(words, again)


def test_top_inputs_agree():
    first = pd.DataFrame({"feature": ["x", "y", "z"]})
    second = pd.DataFrame({"feature": ["y", "x", "w"]})
    assert explain.top_inputs_agree(first, second, top=2) == 1.0
    assert explain.top_inputs_agree(first, second, top=3) == pytest.approx(2 / 3)


def test_lime_tabular_fills_gaps_in_numbers(data):
    X, _ = data
    model = LinearRegression().fit(X, 3 * X.a - X.c)
    gappy = X.copy()
    gappy.loc[::5, "a"] = np.nan
    table = explain.lime_tabular_row(model, gappy, gappy.iloc[1], seed=0)  # row 0 has a gap
    assert table.feature[0] == "a"


def test_class_0_of_a_boosted_binary_model_is_the_flip_of_class_1(data):
    X, y = data
    model = HistGradientBoostingClassifier(max_iter=30).fit(X, y)
    one = explain.shap_values_for(model, X.iloc[:10], class_index=1)
    zero = explain.shap_values_for(model, X.iloc[:10], class_index=0)
    np.testing.assert_allclose(zero.values, -one.values)
    assert zero.base_value == pytest.approx(-one.base_value)
    assert explain.additivity_gap(zero) < 1e-6


def test_lime_depends_on_the_seed_and_the_class(data):
    X, y = data
    model = LogisticRegression().fit(X, y)
    first = explain.lime_tabular_row(model, X, X.iloc[0], num_samples=200, seed=0)
    other = explain.lime_tabular_row(model, X, X.iloc[0], num_samples=200, seed=1)
    assert not np.allclose(first.weight, other.weight)
    class_0 = explain.lime_tabular_row(model, X, X.iloc[0], num_samples=200, class_index=0, seed=0)
    np.testing.assert_allclose(class_0.weight, -first.weight)

    texts = ["great fun film", "awful boring film", "great acting", "boring awful plot"] * 10
    labels = [1, 0, 1, 0] * 10
    pipeline = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(texts, labels)
    review = "great film but boring plot and fun acting"
    seed_0 = explain.lime_text(pipeline.predict_proba, review, num_samples=100, seed=0)
    seed_1 = explain.lime_text(pipeline.predict_proba, review, num_samples=100, seed=1)
    # Line up the second run's words with the first run's order before comparing
    seed_1_weights = seed_1.set_index("word").weight[seed_0.word]
    assert not np.allclose(seed_0.set_index("word").weight, seed_1_weights)


def test_lime_text_with_no_words_is_empty():
    words = explain.lime_text(lambda texts: np.full((len(texts), 2), 0.5), "!!! ... ???")
    assert words.empty and list(words.columns) == ["word", "weight"]


def test_lime_names_a_missing_category(data):
    X, y = data
    X_text = X.assign(s=np.where(X.b > 0, "x", "y"))  # s: a text column
    pipeline = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [("cat", OneHotEncoder(handle_unknown="ignore"), ["s"])],
                    remainder="passthrough",
                ),
            ),
            ("model", LogisticRegression()),
        ]
    ).fit(X_text, y)
    row = X_text.iloc[0].copy()
    row["s"] = np.nan
    table = explain.lime_tabular_row(pipeline, X_text, row, seed=0)
    assert table.set_index("feature").loc["s", "rule"] == "s=(missing)"


def test_lime_stability_counts_shared_top_inputs():
    runs = {0: ["a", "b", "c"], 1: ["a", "b", "c"], 2: ["d", "e", "a"]}
    pairs = explain.lime_stability(lambda seed: pd.DataFrame({"feature": runs[seed]}), range(3))
    assert list(pairs.agreement.round(3)) == [1.0, 0.333, 0.333]
    two = explain.lime_stability(lambda seed: pd.DataFrame({"feature": ["a", "b"]}), range(2))
    assert two.agreement.tolist() == [1.0]  # two inputs, top 3: all of them shared
    small = pd.DataFrame({"feature": ["x", "y"]})
    assert explain.top_inputs_agree(small, small, top=3) == 1.0


def test_lime_weight_spread_flags_noise(data):
    X, _ = data
    X_noisy = X.assign(noise=np.random.default_rng(1).normal(size=len(X)))
    noisy_model = LinearRegression().fit(X_noisy, 3 * X_noisy.a - X_noisy.c)

    def explain_second_row(seed):
        row = X_noisy.iloc[1]
        return explain.lime_tabular_row(noisy_model, X_noisy, row, num_samples=300, seed=seed)

    spread = explain.lime_weight_spread(explain_second_row, seeds=range(4))
    assert list(spread.columns) == ["feature", "mean", "low", "high", "same_sign"]
    top = spread.iloc[0]
    assert top.feature == "a" and top.same_sign == 1.0 and top.low > 0


def test_only_real_tree_models_get_the_tree_explainer(data):
    from sklearn.ensemble import IsolationForest, RandomForestClassifier, VotingClassifier

    X, _ = data
    voting = VotingClassifier([("lr", LogisticRegression())], voting="soft")
    assert not explain.is_tree_model(voting)
    assert not explain.is_tree_model(IsolationForest())
    assert explain.is_tree_model(RandomForestClassifier())
    assert explain.is_tree_model(HistGradientBoostingRegressor())
    # an isolation forest's raw score is not its prediction, so the tree path did not add up
    forest = IsolationForest(n_estimators=20, random_state=0).fit(X)
    result = explain.shap_values_for(forest, X.iloc[:10], background=X)
    assert explain.additivity_gap(result) < 1e-6


def test_the_general_explainer_needs_background_rows(data):
    X, y = data
    model = LogisticRegression().fit(X, y)
    with pytest.raises(ValueError, match="background="):
        explain.shap_values_for(model, X.iloc[:1])
    with pytest.warns(UserWarning, match="background="):
        explain.shap_values_for(model, X.iloc[:5])


def test_lime_fills_a_gap_in_a_whole_number_column(data):
    X, y = data
    train = X.assign(age=np.arange(len(X)) % 50 + 20)  # whole numbers, no gap in training
    model = LogisticRegression().fit(train, y)
    row = train.iloc[0].astype(float)
    row["age"] = np.nan
    table = explain.lime_tabular_row(model, train, row, num_samples=200, seed=0)
    assert set(table.feature) == {"a", "b", "c", "age"}


def test_a_text_column_with_no_value_decodes_to_gaps():
    frame = pd.DataFrame({"n": [1.0, 2.0], "t": pd.Series([None, None], dtype=object)})
    codes = explain._Codes(frame)
    decoded = codes.decode(codes.encode(frame))
    assert decoded["t"].isna().all() and decoded["n"].tolist() == [1.0, 2.0]


def test_shap_by_group_keeps_an_input_named_group():
    result = explain.ShapResult(
        values=np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), base_value=0.0,
        feature_names=["x", "group"], data=pd.DataFrame(), output="prediction",
        model_output=np.zeros(3),
    )  # fmt: skip
    table = explain.shap_by_group(result, ["a", "a", "b"])
    assert list(table.index) == ["x", "group"]
    assert table.loc["group", "a"] == 3.0 and table.loc["x", "b"] == 5.0
