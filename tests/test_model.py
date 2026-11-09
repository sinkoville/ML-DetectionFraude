import joblib
import numpy as np
import pandas as pd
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
