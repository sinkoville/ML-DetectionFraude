import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Chargement des données nettoyées
df = pd.read_csv("data/processed/creditcard_clean.csv")

# Séparation des variables explicatives et de la cible
X = df.drop(columns=["Class"])
y = df["Class"]

# Première séparation : 70 % entraînement, 30 % temporaire
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

# Deuxième séparation : 15 % validation, 15 % test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)

# Création du dossier de destination
output_dir = Path("data/splits")
output_dir.mkdir(parents=True, exist_ok=True)

# Enregistrement des ensembles
for name, features, target in [
    ("train", X_train, y_train),
    ("validation", X_val, y_val),
    ("test", X_test, y_test)
]:
    dataset = features.copy()
    dataset["Class"] = target
    dataset.to_csv(output_dir / f"{name}.csv", index=False)

    print(f"\n===== {name.upper()} =====")
    print("Dimensions :", dataset.shape)
    print("Transactions normales :", int((target == 0).sum()))
    print("Transactions frauduleuses :", int((target == 1).sum()))
    print("Taux de fraude :", round(target.mean() * 100, 5), "%")

print("\nSéparation terminée avec succès.")
