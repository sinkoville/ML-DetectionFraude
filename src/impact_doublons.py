import pandas as pd

# Chargement du fichier original
df = pd.read_csv("data/raw/creditcard.csv")

# Statistiques avant nettoyage
print("\n===== AVANT NETTOYAGE =====")
print("Nombre de lignes :", len(df))
print("\nRépartition des classes :")
print(df["Class"].value_counts())

# Suppression des doublons exacts dans une copie
df_clean = df.drop_duplicates().copy()

# Statistiques après nettoyage
print("\n===== APRÈS NETTOYAGE =====")
print("Nombre de lignes :", len(df_clean))
print("\nRépartition des classes :")
print(df_clean["Class"].value_counts())

# Impact du nettoyage
print("\n===== IMPACT =====")
print("Lignes supprimées :", len(df) - len(df_clean))
print(
    "Fraudes supprimées :",
    int(df["Class"].sum() - df_clean["Class"].sum())
)
print(
    "Taux de fraude avant :",
    round(df["Class"].mean() * 100, 5), "%"
)
print(
    "Taux de fraude après :",
    round(df_clean["Class"].mean() * 100, 5), "%"
)

print("\n===== VÉRIFICATION =====")
print("Doublons restants :", df_clean.duplicated().sum())
