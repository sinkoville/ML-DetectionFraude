import json
import joblib
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    average_precision_score,
    roc_auc_score,
    fbeta_score
)

# Chargement du modèle
model = joblib.load("models/logistic_regression.joblib")

# Chargement des données de test
data = pd.read_csv("data/splits/test.csv")
X_test = data.drop(columns=["Class"])
y_test = data["Class"]

# Chargement du seuil retenu
with open("reports/best_threshold.json") as f:
    config = json.load(f)

threshold = config["threshold"]

# Prédictions
proba = model.predict_proba(X_test)[:, 1]
y_pred = (proba >= threshold).astype(int)

# Matrice de confusion
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

print("\n===== EVALUATION FINALE =====")
print(f"Seuil utilisé : {threshold:.6f}")
print(f"Transactions testées : {len(y_test)}")

print("\n===== MATRICE DE CONFUSION =====")
print(f"TN : {tn}")
print(f"FP : {fp}")
print(f"FN : {fn}")
print(f"TP : {tp}")

print("\n===== INDICATEURS =====")
print(f"Précision : {tp / (tp + fp):.4f}")
print(f"Rappel : {tp / (tp + fn):.4f}")
print(f"F2-score : {fbeta_score(y_test, y_pred, beta=2):.4f}")
print(f"Average Precision : {average_precision_score(y_test, proba):.4f}")
print(f"ROC-AUC : {roc_auc_score(y_test, proba):.4f}")

print("\n===== RAPPORT DE CLASSIFICATION =====")
print(classification_report(y_test, y_pred, digits=4))
