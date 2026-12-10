import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

# Chemins relatifs au script : fonctionne quel que soit le dossier de lancement
BASE = os.path.dirname(os.path.abspath(__file__))
DOSSIER = os.path.join(BASE, "Uses_Cases", "Spam")
F_TRAIN = os.path.join(DOSSIER, "Spam detection - For model creation.csv")
F_TEST = os.path.join(DOSSIER, "Spam detection - For prediction.csv")

keras.utils.set_random_seed(42)

# Données
train = pd.read_csv(F_TRAIN, sep=";")
test = pd.read_csv(F_TEST, sep=",")

X = train.drop(columns=["GOAL-Spam"]).astype("float32")
y = (train["GOAL-Spam"] == "Yes").astype("float32").values   # Yes=1, No=0
X_test = test.drop(columns=["Spam"])[X.columns].astype("float32")  # même ordre
y_test = test["Spam"].astype("float32").values
print("Train :", X.shape, "| Test :", X_test.shape)

X_tr, X_val, y_tr, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_tr)
X_tr, X_val, X_te = (scaler.transform(a) for a in (X_tr, X_val, X_test))
n = X_tr.shape[1]


def build(couche_cachee):
    modele = keras.Sequential([layers.Input(shape=(n,))])
    if couche_cachee:
        modele.add(layers.Dense(16, activation="relu"))
    modele.add(layers.Dense(1, activation="sigmoid"))
    modele.compile(optimizer="adam", loss="binary_crossentropy",
                   metrics=["accuracy"])
    return modele


def train_and_evaluate(modele, nom):
    modele.fit(X_tr, y_tr, epochs=50, batch_size=32,
               validation_data=(X_val, y_val), verbose=0)
    _, acc = modele.evaluate(X_te, y_test, verbose=0)
    pred = (modele.predict(X_te, verbose=0) > 0.5).astype(int).ravel()
    print(f"\n===== {nom} : précision sur la base de test = {acc:.4f} =====")
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=["Non-spam", "Spam"],
                                digits=4))


M1 = build(couche_cachee=False)
train_and_evaluate(M1, "M1 (sans couche cachée)")

M2 = build(couche_cachee=True)
train_and_evaluate(M2, "M2 (une couche cachée)")
