import joblib
import numpy as np
import pandas as pd
from pathlib import Path

MODEL_PATH = Path("models/logistic_regression.joblib")
DATA_PATH = Path("data/splits/test.csv")


def load_model():
    return joblib.load(MODEL_PATH)


def test_model_exists():
    assert MODEL_PATH.exists()


def test_model_loads():
    model = load_model()
    assert model is not None


def test_model_has_expected_features():
    model = load_model()
    assert model.n_features_in_ == 30


def test_test_data_exists():
    assert DATA_PATH.exists()


def test_predictions_are_valid():
    model = load_model()
    data = pd.read_csv(DATA_PATH).head(100)
    X = data.drop(columns=["Class"])

    probabilities = model.predict_proba(X)[:, 1]

    assert len(probabilities) == len(X)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_predictions_are_reproducible():
    model = load_model()
    data = pd.read_csv(DATA_PATH).head(100)
    X = data.drop(columns=["Class"])

    first = model.predict_proba(X)
    second = model.predict_proba(X)

    assert np.allclose(first, second)
