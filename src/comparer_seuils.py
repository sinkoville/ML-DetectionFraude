import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score, fbeta_score, confusion_matrix

data = pd.read_csv("data/splits/validation.csv")
X = data.drop(columns=["Class"])
y = data["Class"]

model = joblib.load("models/logistic_regression.joblib")
proba = model.predict_proba(X)[:, 1]

seuils = [0.5, 0.90, 0.95, 0.99, 0.999, 0.9999, 0.999993]

print("\n===== COMPARAISON DES SEUILS =====")
print(f"{'Seuil':<12}{'Précision':<12}{'Rappel':<12}{'F2':<12}{'FP':<8}{'FN':<8}")

for seuil in seuils:
    pred = (proba >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()

    precision = precision_score(y, pred, zero_division=0)
    recall = recall_score(y, pred, zero_division=0)
    f2 = fbeta_score(y, pred, beta=2, zero_division=0)

    print(
        f"{seuil:<12.6f}{precision:<12.4f}"
        f"{recall:<12.4f}{f2:<12.4f}{fp:<8}{fn:<8}"
    )
