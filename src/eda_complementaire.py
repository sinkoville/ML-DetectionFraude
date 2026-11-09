import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

df = pd.read_csv("data/processed/creditcard_clean.csv")

# 1. Répartition des classes en pourcentage
plt.figure(figsize=(8, 5))
counts = df["Class"].value_counts().sort_index()
labels = ["Normales", "Frauduleuses"]

plt.bar(labels, counts.values / counts.sum() * 100)
plt.title("Répartition des transactions en pourcentage")
plt.ylabel("Pourcentage (%)")

for i, value in enumerate(counts.values / counts.sum() * 100):
    plt.text(i, value, f"{value:.3f}%", ha="center", va="bottom")

plt.tight_layout()
plt.savefig("reports/figures/repartition_pourcentage.png")
plt.close()

# 2. Distribution logarithmique des montants
df["LogAmount"] = np.log1p(df["Amount"])

plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="Class", y="LogAmount", showfliers=False)
plt.title("Montants des transactions après transformation logarithmique")
plt.xlabel("Classe (0 = normale, 1 = fraude)")
plt.ylabel("log(1 + montant)")
plt.tight_layout()
plt.savefig("reports/figures/montants_logarithmiques.png")
plt.close()

# 3. Corrélation des variables avec la cible
correlations = (
    df.drop(columns=["LogAmount"])
    .corr()["Class"]
    .drop("Class")
    .sort_values()
)

plt.figure(figsize=(10, 8))
correlations.plot(kind="barh")
plt.title("Corrélation des variables avec la classe cible")
plt.xlabel("Coefficient de corrélation")
plt.tight_layout()
plt.savefig("reports/figures/correlation_cible.png")
plt.close()

# Statistiques complémentaires
print("\n===== STATISTIQUES DES MONTANTS =====")
print(df.groupby("Class")["Amount"].agg(["mean", "median", "min", "max"]))

print("\n===== CORRÉLATIONS AVEC CLASS =====")
print(correlations.sort_values(key=abs, ascending=False).head(10))

print("\nTrois nouveaux graphiques enregistrés.")
