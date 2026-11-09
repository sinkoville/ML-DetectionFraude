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

# Chargement des données
train = pd.read_csv("data/splits/train.csv")
validation = pd.read_csv("data/splits/validation.csv")

X_train = train.drop(columns=["Class"])
y_train = train["Class"]

X_val = validation.drop(columns=["Class"])
y_val = validation["Class"]

# Définition des modèles
models = {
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

# Création du dossier des modèles
Path("models").mkdir(exist_ok=True)

print("===== ENTRAÎNEMENT DES MODÈLES =====")

for name, model in models.items():

    print(f"\n===== {name.upper()} =====")

    # Entraînement
    model.fit(X_train, y_train)

    # Prédictions sur validation
    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    # Évaluation
    ap = average_precision_score(y_val, probabilities)
    auc = roc_auc_score(y_val, probabilities)
    precision = precision_score(y_val, predictions, zero_division=0)
    recall = recall_score(y_val, predictions, zero_division=0)
    f1 = f1_score(y_val, predictions, zero_division=0)

    print(f"Average Precision : {ap:.4f}")
    print(f"ROC-AUC            : {auc:.4f}")
    print(f"Precision          : {precision:.4f}")
    print(f"Recall             : {recall:.4f}")
    print(f"F1-score           : {f1:.4f}")

    # Sauvegarde du modèle
    joblib.dump(model, f"models/{name}.joblib")

    print(f"Modèle sauvegardé : models/{name}.joblib")

print("\n===== ENTRAÎNEMENT TERMINÉ =====")
