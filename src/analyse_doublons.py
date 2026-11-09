import pandas as pd

df = pd.read_csv("data/raw/creditcard.csv")

# Identifier les lignes dupliquées
doublons = df[df.duplicated(keep="first")]

print("\n===== ANALYSE DES DOUBLONS =====")
print("Nombre total de doublons :", len(doublons))

print("\n===== RÉPARTITION DES DOUBLONS PAR CLASSE =====")
print(doublons["Class"].value_counts())

print("\n===== DOUBLONS PAR RAPPORT AUX CLASSES =====")
print(doublons["Class"].value_counts(normalize=True) * 100)

# Vérifier les mêmes caractéristiques avec des classes différentes
features = df.drop(columns=["Class"])
classes_par_transaction = pd.concat(
    [features, df["Class"]], axis=1
).groupby(list(features.columns))["Class"].nunique()

conflits = classes_par_transaction[classes_par_transaction > 1]

print("\n===== TRANSACTIONS AUX ÉTIQUETTES CONTRADICTOIRES =====")
print("Nombre de groupes concernés :", len(conflits))

print("\n===== FIN DE L'ANALYSE =====")
