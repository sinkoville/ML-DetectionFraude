import joblib
import numpy as np
import pandas as pd

print("===== TESTS DE ROBUSTESSE =====")

# Chargement du modèle
model = joblib.load("models/logistic_regression.joblib")

# Chargement d'un échantillon de test
data = pd.read_csv("data/splits/test.csv")
X = data.drop(columns=["Class"]).head(100)

# Test 1 : structure des données
assert X.shape[1] == model.n_features_in_
print("[OK] Nombre de variables conforme")

# Test 2 : absence de valeurs manquantes
assert not X.isnull().any().any()
print("[OK] Aucune valeur manquante")

# Test 3 : absence de valeurs infinies
assert np.isfinite(X.to_numpy()).all()
print("[OK] Aucune valeur infinie")

# Test 4 : validité des probabilités
proba = model.predict_proba(X)[:, 1]
assert np.isfinite(proba).all()
assert ((proba >= 0) & (proba <= 1)).all()
print("[OK] Probabilités comprises entre 0 et 1")

# Test 5 : reproductibilité des prédictions
proba2 = model.predict_proba(X)[:, 1]
assert np.allclose(proba, proba2)
print("[OK] Prédictions reproductibles")

# Test 6 : perturbation légère
X_perturbe = X.copy()
X_perturbe["Amount"] = X_perturbe["Amount"] * 1.01

proba_perturbe = model.predict_proba(X_perturbe)[:, 1]
assert np.isfinite(proba_perturbe).all()
assert len(proba_perturbe) == len(proba)

print("[OK] Le modèle accepte des données légèrement perturbées")

print("\nTous les tests de robustesse technique sont réussis.")
