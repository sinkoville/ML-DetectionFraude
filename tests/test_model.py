import joblib
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

MODEL_PATH = Path("models/logistic_regression.joblib")

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def load_model():
    return joblib.load(MODEL_PATH)


def create_test_data():
    return pd.DataFrame(
        np.zeros((100, 30)),
        columns=FEATURES
    )


def test_model_exists():
    assert MODEL_PATH.exists()


def test_model_loads():
    model = load_model()
    assert model is not None


def test_model_has_expected_features():
    model = load_model()
    assert model.n_features_in_ == 30


def test_synthetic_data_has_expected_structure():
    X = create_test_data()
    assert X.shape == (100, 30)
    assert list(X.columns) == FEATURES


def test_predictions_are_valid():
    model = load_model()
    X = create_test_data()

    probabilities = model.predict_proba(X)[:, 1]

    assert len(probabilities) == len(X)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_predictions_are_reproducible():
    model = load_model()
    X = create_test_data()

    first = model.predict_proba(X)
    second = model.predict_proba(X)

    assert np.allclose(first, second)


def test_model_predicts_binary_classes():
    model = load_model()
    X = create_test_data()

    predictions = model.predict(X)

    assert set(np.unique(predictions)).issubset({0, 1})


def test_prediction_output_has_expected_shape():
    model = load_model()
    X = create_test_data()

    predictions = model.predict(X)

    assert predictions.shape == (100,)


def test_model_rejects_wrong_number_of_features():
    model = load_model()
    wrong_features = FEATURES[:-1]
    X = pd.DataFrame(
        np.zeros((10, 29)),
        columns=wrong_features
    )

    with pytest.raises(ValueError):
        model.predict(X)


def test_saved_model_predictions_match_after_reload():
    model = load_model()
    X = create_test_data()

    predictions_before = model.predict_proba(X)

    reloaded_model = joblib.load(MODEL_PATH)
    predictions_after = reloaded_model.predict_proba(X)

    assert np.allclose(predictions_before, predictions_after)


def test_build_models_returns_expected_models():
    from src.train_models import build_models
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeClassifier

    models = build_models()

    assert "logistic_regression" in models
    assert "decision_tree" in models
    assert isinstance(models["logistic_regression"], Pipeline)
    assert isinstance(models["decision_tree"], DecisionTreeClassifier)


def test_evaluate_model_returns_valid_metrics():
    from src.train_models import evaluate_model
    from sklearn.linear_model import LogisticRegression

    X = pd.DataFrame(
        np.array([[0], [1], [2], [3], [4], [5]]),
        columns=["feature"]
    )
    y = np.array([0, 0, 0, 1, 1, 1])

    model = LogisticRegression(random_state=42)
    model.fit(X, y)

    metrics = evaluate_model(model, X, y)

    expected_metrics = {
        "average_precision", "roc_auc",
        "precision", "recall", "f1"
    }

    assert set(metrics.keys()) == expected_metrics
    assert all(np.isfinite(value) for value in metrics.values())
    assert all(0 <= value <= 1 for value in metrics.values())


def test_train_models_saves_both_models(tmp_path):
    from src.train_models import train_models

    X_train = pd.DataFrame(
        np.vstack([
            np.zeros((20, 30)),
            np.ones((20, 30))
        ]),
        columns=FEATURES
    )
    y_train = np.array([0] * 20 + [1] * 20)

    X_val = X_train.copy()
    y_val = y_train.copy()

    results = train_models(
        X_train,
        y_train,
        X_val,
        y_val,
        output_dir=tmp_path
    )

    assert "logistic_regression" in results
    assert "decision_tree" in results
    assert (tmp_path / "logistic_regression.joblib").exists()
    assert (tmp_path / "decision_tree.joblib").exists()


def test_robustness_checks_pass_on_valid_data():
    from src.robustesse import check_robustness

    results = check_robustness(load_model(), create_test_data())

    assert results["features_valid"]
    assert results["missing_values_absent"]
    assert results["infinite_values_absent"]
    assert results["probabilities_valid"]
    assert results["reproducible"]
    assert results["perturbation_accepted"]


def test_robustness_rejects_missing_values():
    from src.robustesse import check_robustness

    X = create_test_data()
    X.loc[0, "Amount"] = np.nan

    with pytest.raises(ValueError, match="valeurs manquantes"):
        check_robustness(load_model(), X)


def test_robustness_rejects_infinite_values():
    from src.robustesse import check_robustness

    X = create_test_data()
    X.loc[0, "Amount"] = np.inf

    with pytest.raises(ValueError, match="valeurs infinies"):
        check_robustness(load_model(), X)
