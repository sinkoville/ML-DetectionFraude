import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuration
sns.set_theme(style="whitegrid")
Path("reports/figures").mkdir(parents=True, exist_ok=True)

# Chargement des données nettoyées
df = pd.read_csv("data/processed/creditcard_clean.csv")

# Traduction des classes
df["Type"] = df["Class"].map({
    0: "Transaction normale",
    1: "Transaction frauduleuse"
})

# 1. Répartition des classes
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Type")
plt.title("Répartition des transactions")
plt.xlabel("Type de transaction")
plt.ylabel("Nombre de transactions")
plt.xticks(rotation=10)
plt.tight_layout()
plt.savefig("reports/figures/repartition_classes.png")
plt.close()

# 2. Distribution des montants
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="Type", y="Amount")
plt.title("Distribution des montants par classe")
plt.xlabel("Type de transaction")
plt.ylabel("Montant")
plt.tight_layout()
plt.savefig("reports/figures/montants_classes.png")
plt.close()

# 3. Distribution temporelle
plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="Time",
    hue="Type",
    bins=50,
    element="step",
    stat="density",
    common_norm=False
)
plt.title("Distribution temporelle des transactions")
plt.xlabel("Temps (secondes depuis le début de la période)")
plt.tight_layout()
plt.savefig("reports/figures/distribution_temporelle.png")
plt.close()

# 4. Corrélations
plt.figure(figsize=(14, 10))
correlation = df.drop(columns=["Type"]).corr()
sns.heatmap(correlation, cmap="coolwarm", center=0)
plt.title("Matrice de corrélation")
plt.tight_layout()
plt.savefig("reports/figures/matrice_correlation.png")
plt.close()

print("===== ANALYSE EXPLORATOIRE TERMINÉE =====")
print("Nombre de transactions :", len(df))
print("\nMontants moyens par classe :")
print(df.groupby("Type")["Amount"].mean())
print("\nMontants médians par classe :")
print(df.groupby("Type")["Amount"].median())
print("\nGraphiques enregistrés dans reports/figures/")
