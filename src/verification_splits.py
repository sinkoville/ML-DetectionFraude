import pandas as pd

# Chargement des trois ensembles
train = pd.read_csv("data/splits/train.csv")
validation = pd.read_csv("data/splits/validation.csv")
test = pd.read_csv("data/splits/test.csv")

# Vérification des dimensions
print("===== DIMENSIONS =====")
print("Train :", train.shape)
print("Validation :", validation.shape)
print("Test :", test.shape)

# Vérification des valeurs manquantes
print("\n===== VALEURS MANQUANTES =====")
print("Train :", train.isnull().sum().sum())
print("Validation :", validation.isnull().sum().sum())
print("Test :", test.isnull().sum().sum())

# Vérification des doublons internes
print("\n===== DOUBLONS INTERNES =====")
print("Train :", train.duplicated().sum())
print("Validation :", validation.duplicated().sum())
print("Test :", test.duplicated().sum())

# Vérification des chevauchements entre ensembles
features = [c for c in train.columns if c != "Class"]

train_keys = set(map(tuple, train[features].to_numpy()))
val_keys = set(map(tuple, validation[features].to_numpy()))
test_keys = set(map(tuple, test[features].to_numpy()))

print("\n===== CHEVAUCHEMENTS =====")
print("Train / Validation :", len(train_keys & val_keys))
print("Train / Test :", len(train_keys & test_keys))
print("Validation / Test :", len(val_keys & test_keys))

print("\n===== FIN DE LA VÉRIFICATION =====")
