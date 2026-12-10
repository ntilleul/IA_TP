import os
import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

BASE = os.path.dirname(os.path.abspath(__file__))
DOSSIER = os.path.join(BASE, "Uses_Cases", "Cardiovasculaire")
F_TRAIN = os.path.join(DOSSIER, "Cardiovascular Disease Prediction - For model creation.csv")
F_TEST = os.path.join(DOSSIER, "Cardiovascular Disease Prediction - For prediction.csv")
CIBLE = "GOAL-Heart Disease"

keras.utils.set_random_seed(42)

train = pd.read_csv(F_TRAIN, sep=";")
test = pd.read_csv(F_TEST, sep=",")

discretes = [c for c in train.columns if c != CIBLE and
             (not pd.api.types.is_numeric_dtype(train[c]) or
              (pd.api.types.is_integer_dtype(train[c]) and train[c].nunique() <= 10))]
print("Colonnes discrètes conservées :", discretes)

X_tr, X_te = train[discretes], test[discretes]
y_tr = (train[CIBLE] == "Yes").astype(int).values
y_te = (test[CIBLE] == "Yes").astype(int).values
print("Train :", X_tr.shape, "| Test :", X_te.shape)

# M3 : Bayes naïf
ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
Xo_tr = ordinal.fit_transform(X_tr).astype(int)
Xo_te = np.clip(ordinal.transform(X_te).astype(int), 0, None)
M3 = CategoricalNB(min_categories=Xo_tr.max(axis=0) + 1)
M3.fit(Xo_tr, y_tr)
p3 = M3.predict(Xo_te)

# M4 : réseau de neurones
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
Xh_tr = ohe.fit_transform(X_tr).astype("float32")
Xh_te = ohe.transform(X_te).astype("float32")

M4 = keras.Sequential([
    layers.Input(shape=(Xh_tr.shape[1],)),
    layers.Dense(16, activation="relu"),
    layers.Dense(8, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])
M4.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
M4.fit(Xh_tr, y_tr, epochs=100, batch_size=16, validation_split=0.2, verbose=0)
p4 = (M4.predict(Xh_te, verbose=0) > 0.5).astype(int).ravel()

# ---------------------------------------------------------------- évaluation (base de test)
for nom, pred in (("M3 (Bayes naïf)", p3), ("M4 (réseau de neurones)", p4)):
    print(f"\n===== {nom} : précision sur la base de test = {accuracy_score(y_te, pred):.4f} =====")
    print(confusion_matrix(y_te, pred))
    print(classification_report(y_te, pred, target_names=["No", "Yes"], digits=4))
