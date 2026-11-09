import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    fbeta_score
)

# Chargement du modèle et des données de validation
model = joblib.load("models/logistic_regression.joblib")
validation = pd.read_csv("data/splits/validation.csv")

X_val = validation.drop(columns=["Class"])
y_val = validation["Class"]

# Calcul des probabilités
probabilities = model.predict_proba(X_val)[:, 1]

# Calcul précision/rappel selon les seuils
precisions, recalls, thresholds = precision_recall_curve(
    y_val, probabilities
)

# Calcul du F2 pour chaque seuil
f2_scores = (
    5 * precisions[:-1] * recalls[:-1]
    / (4 * precisions[:-1] + recalls[:-1] + 1e-12)
)

# Sélection du seuil maximisant le F2
best_index = f2_scores.argmax()
best_threshold = float(thresholds[best_index])

# Évaluation au seuil retenu
predictions = (probabilities >= best_threshold).astype(int)

best_precision = precision_score(y_val, predictions, zero_division=0)
best_recall = recall_score(y_val, predictions, zero_division=0)
best_f2 = fbeta_score(y_val, predictions, beta=2, zero_division=0)

print("\n===== OPTIMISATION DU SEUIL =====")
print(f"Seuil retenu : {best_threshold:.6f}")
print(f"Precision    : {best_precision:.4f}")
print(f"Recall       : {best_recall:.4f}")
print(f"F2-score     : {best_f2:.4f}")

# Comparaison avec le seuil initial de 0.5
predictions_05 = (probabilities >= 0.5).astype(int)

print("\n===== COMPARAISON AVEC LE SEUIL 0.5 =====")
print(
    "Precision :",
    round(precision_score(y_val, predictions_05, zero_division=0), 4)
)
print(
    "Recall :",
    round(recall_score(y_val, predictions_05, zero_division=0), 4)
)
print(
    "F2-score :",
    round(fbeta_score(y_val, predictions_05, beta=2, zero_division=0), 4)
)

# Sauvegarde du seuil
Path("reports").mkdir(exist_ok=True)

with open("reports/best_threshold.json", "w") as f:
    json.dump({
        "model": "logistic_regression",
        "threshold": best_threshold,
        "precision": float(best_precision),
        "recall": float(best_recall),
        "f2_score": float(best_f2)
    }, f, indent=4)

print("\nSeuil sauvegardé dans reports/best_threshold.json")
