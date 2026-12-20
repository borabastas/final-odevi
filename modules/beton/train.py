
# -*- coding: utf-8 -*-
import sys
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor
)
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

MODUL = "beton"

# ==========================================================
# PARAMETRELER
# ==========================================================

PARAMETRELER = {
    "Lineer regresyon": {
        "model": "linear"
    },
    "Ridge regresyon": {
        "model": "ridge",
        "alpha": 1.0
    },
    "Rastgele orman": {
        "model": "rf",
        "n_estimators": 500,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": 1.0,
        "random_state": 42
    },
    "Gradient Boosting": {
        "model": "gb",
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 0.9,
        "min_samples_leaf": 2,
        "random_state": 42
    },
    "Gradient Boosting derin": {
        "model": "gb",
        "n_estimators": 500,
        "learning_rate": 0.03,
        "max_depth": 4,
        "subsample": 0.9,
        "min_samples_leaf": 2,
        "random_state": 42
    },
    "Extra Trees": {
        "model": "extra",
        "n_estimators": 500,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": 1.0,
        "random_state": 42
    },
    "Destek vektor regresyonu": {
        "model": "svr",
        "C": 10.0,
        "epsilon": 0.05,
        "kernel": "rbf",
        "gamma": "scale"
    },
    "Yapay sinir agi 32-16": {
        "model": "mlp",
        "hidden_layer_sizes": (32, 16),
        "activation": "relu",
        "alpha": 0.001,
        "learning_rate_init": 0.001,
        "max_iter": 3000,
        "early_stopping": False,
        "random_state": 42
    },
    "Yapay sinir agi 64-32": {
        "model": "mlp",
        "hidden_layer_sizes": (64, 32),
        "activation": "relu",
        "alpha": 0.001,
        "learning_rate_init": 0.001,
        "max_iter": 3000,
        "early_stopping": False,
        "random_state": 42
    },
    "Yapay sinir agi 64-32-16": {
        "model": "mlp",
        "hidden_layer_sizes": (64, 32, 16),
        "activation": "relu",
        "alpha": 0.01,
        "learning_rate_init": 0.001,
        "max_iter": 3000,
        "early_stopping": False,
        "random_state": 42
    }
}

# ==========================================================
# 1. VERI YUKLEME
# ==========================================================

GIRDI_SIRASI = [
    "cimento_kg",
    "curuf_kg",
    "kul_kg",
    "su_kg",
    "superakiskan_kg",
    "iri_agrega_kg",
    "ince_agrega_kg",
    "yas_gun"
]

X, y, gruplar = veri_yukle(MODUL)

if list(X.columns) != GIRDI_SIRASI:
    raise ValueError("Girdi sutunlari sozlesmeye uymuyor.")

print("Veri sayisi:", len(X))
print("Girdi sayisi:", X.shape[1])
print("Minimum dayanim:", y.min())
print("Maksimum dayanim:", y.max())

# ==========================================================
# 2. PIPELINE VE MODEL OLUSTURMA
# ==========================================================

def model_olustur(ayarlar):
    ayar = ayarlar.copy()
    tur = ayar.pop("model")

    if tur == "linear":
        regresor = LinearRegression(**ayar)

    elif tur == "ridge":
        regresor = Ridge(**ayar)

    elif tur == "rf":
        regresor = RandomForestRegressor(**ayar)

    elif tur == "gb":
        regresor = GradientBoostingRegressor(**ayar)

    elif tur == "extra":
        regresor = ExtraTreesRegressor(**ayar)

    elif tur == "svr":
        regresor = SVR(**ayar)

    elif tur == "mlp":
        regresor = MLPRegressor(**ayar)

    else:
        raise ValueError("Bilinmeyen model turu.")

    # Sinir agi ve SVR icin hedef olceklendirme.
    # Hedefin logaritmasi alinmaz.
    if tur in ("mlp", "svr"):
        regresor = TransformedTargetRegressor(
            regressor=regresor,
            transformer=StandardScaler()
        )

    return Pipeline([
        ("olcekleme", StandardScaler()),
        ("model", regresor)
    ])

# ==========================================================
# 3. TABAN MODEL
# ==========================================================

print("\n--- Taban model ---")

taban = taban_olc(MODUL, X, y, gruplar)

# ==========================================================
# 4. CAPRAZ DOGRULAMA
# ==========================================================

sonuclar = []

for ad, ayarlar in PARAMETRELER.items():

    print("\n---", ad, "---")

    model = model_olustur(ayarlar)

    cv = cv_olc(MODUL, model, X, y, gruplar)

    sonuclar.append({
        "ad": ad,
        "model": model,
        "cv": cv,
        "parametreler": ayarlar
    })

# ==========================================================
# 5. MODEL KARSILASTIRMASI
# ==========================================================

sonuclar.sort(
    key=lambda s: s["cv"]["r2"],
    reverse=True
)

print("\n--- MODEL KARSILASTIRMASI ---")

for sonuc in sonuclar:
    print(
        f"{sonuc['ad']:35s} | "
        f"R2: {sonuc['cv']['r2']:.4f} | "
        f"MAE: {sonuc['cv']['mae']:.4f} | "
        f"RMSE: {sonuc['cv']['rmse']:.4f}"
    )

# ==========================================================
# 6. EN IYI MODELIN SECILMESI
# ==========================================================

en_iyi = sonuclar[0]

print("\nSecilen model:", en_iyi["ad"])
print("R2:", round(en_iyi["cv"]["r2"], 4))
print("MAE (MPa):", round(en_iyi["cv"]["mae"], 4))
print("RMSE (MPa):", round(en_iyi["cv"]["rmse"], 4))

# ==========================================================
# 7. TUM VERIYLE EGITIM
# ==========================================================

en_iyi["model"].fit(X, y)

print(
    "Egitim verisindeki minimum tahmin:",
    en_iyi["model"].predict(X).min()
)

# ==========================================================
# 8. MODEL SINIRLARI
# ==========================================================

sinirlar = [
    "Model, egitim verisindeki karisim oranlari ve beton yasi araliklari disinda guvenilir tahmin uretemeyebilir.",

    "Kur kosullari, ortam sicakligi, agrega kalitesi ve cimento tipi gibi etkenler dogrudan girdi olarak kullanilmamistir.",

    "Model, laboratuvar basinc dayanimi deneylerinin ve muhendislik kalite kontrollerinin yerine kullanilmamalidir."
]

# ==========================================================
# 9. MODEL KAYDETME
# ==========================================================

model_kaydet(
    modul=MODUL,
    model=en_iyi["model"],
    X=X,
    y=y,
    cv=en_iyi["cv"],
    taban=taban,
    algoritma=en_iyi["ad"],
    parametreler=en_iyi["parametreler"],
    sinirlar=sinirlar
)
