import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)


def load_data(train_path, validation_path):
    """Charge les données d'apprentissage et de validation."""
    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)

    X_train = train.drop(columns=["Class"])
    y_train = train["Class"]

    X_val = validation.drop(columns=["Class"])
    y_val = validation["Class"]

    return X_train, y_train, X_val, y_val


def build_models():
    """Construit les modèles de classification."""
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "decision_tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42
        )
    }


def evaluate_model(model, X_val, y_val, threshold=0.5):
    """Calcule les principales métriques de classification."""
    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return {
        "average_precision": average_precision_score(
            y_val, probabilities
        ),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_val, predictions, zero_division=0
        )
    }


def train_models(X_train, y_train, X_val, y_val, output_dir="models"):
    """Entraîne, évalue et sauvegarde les modèles."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    models = build_models()
    results = {}

    for name, model in models.items():
        print(f"\n===== {name.upper()} =====")

        model.fit(X_train, y_train)

        metrics = evaluate_model(model, X_val, y_val)
        results[name] = metrics

        for metric_name, value in metrics.items():
            print(f"{metric_name}: {value:.4f}")

        model_path = output_path / f"{name}.joblib"
        joblib.dump(model, model_path)

        print(f"Modèle sauvegardé : {model_path}")

    return results


def main():
    X_train, y_train, X_val, y_val = load_data(
        "data/splits/train.csv",
        "data/splits/validation.csv"
    )

    print("===== ENTRAÎNEMENT DES MODÈLES =====")

    train_models(
        X_train, y_train, X_val, y_val
    )

    print("\n===== ENTRAÎNEMENT TERMINÉ =====")


if __name__ == "__main__":
    main()
