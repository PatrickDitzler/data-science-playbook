from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.utils.class_weight import compute_class_weight

from dskit.deep import backprop, images


@pytest.fixture
def keras_tabular():
    pytest.importorskip("keras")
    from dskit.deep import keras_tabular

    return keras_tabular


@pytest.fixture
def training():
    pytest.importorskip("keras")
    from dskit.deep import training

    return training


def _image_arrays():
    # Row numbers in every pixel let us check which split and label each image came from.
    labels = np.repeat([0, 1], 30)
    pixels = np.broadcast_to(np.arange(60)[:, None, None, None], (60, 2, 2, 3))
    return {"x_train": pixels, "y_train": labels[:, None], "x_test": pixels + 60, "y_test": labels}


def test_image_caps_keep_pairs_and_original_splits(tmp_path):
    path = tmp_path / "images.npz"
    np.savez(path, **_image_arrays())
    options = {"max_train": 40, "max_test": 12}
    first = images.image_splits(path, ["cat", "dog"], **options)
    again = images.image_splits(path, ["cat", "dog"], **options)
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
    x_train, y_train, x_test, y_test = first
    assert len(x_train) == 40 and len(x_test) == 12
    assert x_train.max() < 60 <= x_test.min()
    np.testing.assert_array_equal(y_train, x_train[:, 0, 0, 0] // 30)
    np.testing.assert_array_equal(y_test, (x_test[:, 0, 0, 0] - 60) // 30)
    assert set(y_test) == {0, 1}


def test_image_demo_keeps_existing_order(monkeypatch):
    arrays = _image_arrays()
    monkeypatch.setattr(images, "load_dataset", lambda name: arrays)
    _, _, x_test, y_test = images.image_splits("cifar10", ["cat", "dog"], max_test=10)
    np.testing.assert_array_equal(x_test, arrays["x_test"][:10])
    np.testing.assert_array_equal(y_test, arrays["y_test"][:10])


def test_image_splits_reject_unusable_labels(monkeypatch):
    arrays = _image_arrays()
    monkeypatch.setattr(images, "load_dataset", lambda name: arrays)
    with pytest.raises(ValueError, match="MAX_TEST"):
        images.image_splits("cifar10", ["cat", "dog"], max_test=0)
    with pytest.raises(ValueError, match="No training images"):
        images.image_splits("cifar10", ["cat", "dog", "bird"])
    arrays["y_test"] = np.full(60, 0.5)
    with pytest.raises(ValueError, match="integer label"):
        images.image_splits("cifar10", ["cat", "dog"])


def test_image_file_needs_all_four_arrays_and_valid_pixels(tmp_path):
    path = tmp_path / "images.npz"
    arrays = _image_arrays()
    arrays["x_test"] = arrays["x_test"].astype(float)
    arrays["x_test"][0, 0, 0, 0] = np.nan
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="color value"):
        images.image_splits(path, ["cat", "dog"])
    del arrays["y_test"]
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="y_test"):
        images.image_splits(path, ["cat", "dog"])


@pytest.fixture
def xy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 4)).astype("float32")
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


# Keras tabular models


def test_to_dense_handles_sparse(keras_tabular):
    from scipy import sparse

    out = keras_tabular.to_dense(sparse.csr_matrix(np.eye(3)))
    assert out.dtype == np.float32 and np.allclose(out, np.eye(3))


def test_build_binary_and_multiclass(keras_tabular):
    binary = keras_tabular.build_dense_classifier(4, hidden=(8, 4))
    assert binary.output_shape == (None, 1)
    assert binary.count_params() == sum(keras_tabular.count_parameters(4, (8, 4), 1))
    multi = keras_tabular.build_dense_classifier(4, hidden=(8,), n_classes=3, dropout=0.2)
    assert multi.output_shape == (None, 3)
    assert any(layer.__class__.__name__ == "Dropout" for layer in multi.layers)
    with pytest.raises(ValueError):
        keras_tabular.build_dense_classifier(4, n_classes=1)


def test_count_parameters_formula(keras_tabular):
    # 116 inputs -> 128 hidden -> 1 output
    assert keras_tabular.count_parameters(116, (128,)) == [116 * 128 + 128, 128 + 1]


def test_summary_frame(keras_tabular):
    model = keras_tabular.build_dense_classifier(5, hidden=(4,), dropout=0.1)
    table = keras_tabular.summary_frame(model)
    assert list(table["type"]) == ["Dense", "Dropout", "Dense"]
    assert table["parameters"].sum() == model.count_params()


def test_predict_proba_and_save_reload(xy, tmp_path, training, keras_tabular):
    X, y = xy
    training.set_seed(42)
    model = keras_tabular.build_dense_classifier(4, hidden=(8,))
    model.fit(X, y, epochs=2, batch_size=16, verbose=0)
    proba = keras_tabular.predict_proba(model, X)
    assert proba.shape == (64,) and ((proba >= 0) & (proba <= 1)).all()

    _, gap = keras_tabular.save_and_reload(model, X, tmp_path / "m.keras")
    assert gap < 1e-6 and (tmp_path / "m.keras").exists()
    _, temp_file_gap = keras_tabular.save_and_reload(model, X)
    assert temp_file_gap < 1e-6
    with pytest.raises(ValueError):
        keras_tabular.save_and_reload(model, X, tmp_path / "m.h5")


# Training


def test_balanced_class_weights_matches_sklearn(training):
    y = np.array([0] * 90 + [1] * 10)
    weights = training.balanced_class_weights(y)
    expected = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    assert np.allclose([weights[0], weights[1]], expected)
    assert set(weights) == {0, 1} and all(isinstance(label, int) for label in weights)


def test_set_seed_repeats(training):
    training.set_seed(7, deterministic=True)
    first = np.random.rand(3)
    training.set_seed(7)
    assert np.allclose(first, np.random.rand(3))


def test_early_stopping_defaults(training):
    stop = training.early_stopping("val_accuracy", patience=2)
    assert stop.monitor == "val_accuracy" and stop.patience == 2 and stop.restore_best_weights
    assert not training.early_stopping(restore_best_weights=False).restore_best_weights


def test_timed_fit_history_and_plot(xy, training, keras_tabular):
    X, y = xy
    model = keras_tabular.build_dense_classifier(4, hidden=(4,))
    history, seconds = training.timed_fit(
        model, X, y, epochs=2, batch_size=32, validation_split=0.25, verbose=0
    )
    assert seconds > 0 and training.epochs_run(history) == 2
    ax = training.plot_history(history, "accuracy")
    assert len(ax.lines) == 2
    with pytest.raises(KeyError):
        training.plot_history(history.history, "auc")
    plt.close("all")


# Backprop

INIT = dict(
    zip(
        backprop.PARAM_NAMES,
        [0.2, -0.1, -0.3, 0.4, 0.1, 0.3, 0, 0, 0.5, -0.4, 0],
        strict=True,
    )
)


def target(X):
    """The function the tiny network learns."""
    X = np.atleast_2d(X)
    return np.tanh(X[:, 0] - X[:, 1]) + 0.5 * X[:, 2]


def test_gradients_match_finite_differences():
    for point in [(0.8, -0.6, 1.2), (-0.7, 1.2, 0.1), (0.3, -0.4, -2.0)]:
        y = float(target(np.array(point))[0])
        analytic = backprop.chain_rule_gradients(INIT, *point, y)
        numeric = backprop.finite_difference_gradients(INIT, *point, y)
        analytic_list = [analytic[name] for name in backprop.PARAM_NAMES]
        numeric_list = [numeric[name] for name in backprop.PARAM_NAMES]
        assert np.allclose(analytic_list, numeric_list, atol=1e-5)


def test_whole_number_start_values_become_decimal_arrays():
    whole = dict.fromkeys(backprop.PARAM_NAMES, 1)
    arrays = backprop.to_arrays(whole)
    assert {arrays[name].dtype for name in ("V", "c", "u")} == {np.dtype(float)}


def test_array_version_matches_named_version():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 3))
    y = target(X)
    named_params, named_losses = backprop.sgd_by_name(X, y, 5, INIT, lr=0.02)
    array_params, array_losses = backprop.sgd_with_arrays(X, y, 5, INIT, lr=0.02)
    assert np.allclose(
        [named_params[name] for name in backprop.PARAM_NAMES],
        [array_params[name] for name in backprop.PARAM_NAMES],
    )
    assert np.allclose(named_losses, array_losses)
    assert named_losses[-1] < named_losses[0]  # training reduces the loss


def test_array_round_trip_and_predict():
    arrays = backprop.to_arrays(INIT)
    assert backprop.from_arrays(arrays) == {name: float(value) for name, value in INIT.items()}

    X = np.array([[1.0, 0.5, -0.2], [-0.7, 1.2, 0.4]])
    named = [backprop.predict_one(INIT, *row)["out"] for row in X]
    assert np.allclose(backprop.predict(arrays, X), named)

    first_target = float(target(X[0])[0])
    grads = backprop.array_gradients(arrays, X[0], first_target)
    by_name = backprop.chain_rule_gradients(INIT, *X[0], first_target)
    assert np.allclose(backprop.from_arrays(grads)["v22"], by_name["v22"])


def test_tanh_slope():
    assert backprop.tanh_slope(0.0) == 1.0
    assert backprop.tanh_slope(10.0) < 1e-6
