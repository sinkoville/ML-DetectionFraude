import pandas as pd
from pathlib import Path

# Définition des chemins
INPUT_FILE = Path("data/raw/creditcard.csv")
OUTPUT_FILE = Path("data/processed/creditcard_clean.csv")

def nettoyer_donnees():
    print("Chargement du dataset original...")
    df = pd.read_csv(INPUT_FILE)

    print("Dimensions initiales :", df.shape)

    # Vérification des valeurs manquantes
    missing = df.isnull().sum().sum()
    print("Valeurs manquantes :", missing)

    # Suppression des doublons exacts
    df_clean = df.drop_duplicates().copy()

    # Vérification de la variable cible
    if not set(df_clean["Class"].unique()).issubset({0, 1}):
        raise ValueError("La colonne Class contient des valeurs inattendues.")

    # Création du dossier de destination
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Enregistrement des données nettoyées
    df_clean.to_csv(OUTPUT_FILE, index=False)

    print("\n===== BILAN DU NETTOYAGE =====")
    print("Lignes initiales :", len(df))
    print("Lignes après nettoyage :", len(df_clean))
    print("Lignes supprimées :", len(df) - len(df_clean))
    print("Doublons restants :", df_clean.duplicated().sum())
    print("\nRépartition des classes :")
    print(df_clean["Class"].value_counts())
    print("\nTaux de fraude :", round(df_clean["Class"].mean() * 100, 5), "%")
    print("\nFichier enregistré :", OUTPUT_FILE)

if __name__ == "__main__":
    nettoyer_donnees()
