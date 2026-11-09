import pandas as pd

# Chargement du dataset
df = pd.read_csv("data/raw/creditcard.csv")

print("\n========== DIMENSIONS DU DATASET ==========")
print(df.shape)

print("\n========== APERÇU DES DONNÉES ==========")
print(df.head())

print("\n========== TYPES DES COLONNES ==========")
print(df.dtypes)

print("\n========== VALEURS MANQUANTES ==========")
print(df.isnull().sum().sum())

print("\n========== DOUBLONS ==========")
print(df.duplicated().sum())

print("\n========== RÉPARTITION DES TRANSACTIONS ==========")
print(df["Class"].value_counts())

print("\n========== POURCENTAGE DES CLASSES ==========")
print(df["Class"].value_counts(normalize=True) * 100)

print("\n========== STATISTIQUES DESCRIPTIVES ==========")
print(df.describe())
