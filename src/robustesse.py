import numpy as np
import pandas as pd
import joblib


def check_robustness(model, X):
    """Effectue les contrôles techniques de robustesse du modèle."""

    if X.shape[1] != model.n_features_in_:
        raise ValueError("Nombre de variables incorrect.")

    if X.isnull().any().any():
        raise ValueError("Les données contiennent des valeurs manquantes.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Les données contiennent des valeurs infinies.")

    probabilities = model.predict_proba(X)[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError("Les probabilités contiennent des valeurs invalides.")

    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Les probabilités sont hors de l'intervalle [0, 1].")

    repeated_probabilities = model.predict_proba(X)[:, 1]

    if not np.allclose(probabilities, repeated_probabilities):
        raise AssertionError("Les prédictions ne sont pas reproductibles.")

    if "Amount" in X.columns:
        perturbed_X = X.copy()
        perturbed_X["Amount"] *= 1.01

        perturbed_probabilities = model.predict_proba(perturbed_X)[:, 1]

        if not np.isfinite(perturbed_probabilities).all():
            raise ValueError("La perturbation produit des probabilités invalides.")

    return {
        "features_valid": True,
        "missing_values_absent": True,
        "infinite_values_absent": True,
        "probabilities_valid": True,
        "reproducible": True,
        "perturbation_accepted": "Amount" in X.columns
    }


def main():
    model = joblib.load("models/logistic_regression.joblib")
    data = pd.read_csv("data/splits/test.csv")
    X = data.drop(columns=["Class"]).head(100)

    results = check_robustness(model, X)

    print("===== TESTS DE ROBUSTESSE =====")

    for name, result in results.items():
        print(f"[OK] {name}: {result}")

    print("\nTous les contrôles techniques sont réussis.")


if __name__ == "__main__":
    main()
