
# -*- coding: utf-8 -*-
import sys
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

MODUL = "maliyet"

# Degistirilebilir model ayarlari
PARAMETRELER = {
    "Lineer regresyon": {
        "model": "linear",
        "log_hedef": False
    },
    "Ridge regresyon": {
        "model": "ridge",
        "alpha": 1.0,
        "log_hedef": False
    },
    "Rastgele orman": {
        "model": "rf",
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 2,
        "max_features": 1.0,
        "random_state": 42,
        "log_hedef": False
    },
    "Gradient Boosting": {
        "model": "gb",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 0.9,
        "min_samples_leaf": 2,
        "random_state": 42,
        "log_hedef": False
    },
    "Lineer regresyon + log hedef": {
        "model": "linear",
        "log_hedef": True
    },
    "Ridge + log hedef": {
        "model": "ridge",
        "alpha": 1.0,
        "log_hedef": True
    },
    "Gradient Boosting + log hedef": {
        "model": "gb",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 0.9,
        "min_samples_leaf": 2,
        "random_state": 42,
        "log_hedef": True
    }
}

SAYISAL = [
    "alan_m2",
    "kat_sayisi",
    "insaat_yili"
]

KATEGORIK = [
    "zemin_sinifi",
    "sehir"
]

X, y, gruplar = veri_yukle(MODUL)

if list(X.columns) != SAYISAL + KATEGORIK:
    raise ValueError("Girdi sutunlari sozlesmeye uymuyor.")

print("Veri sayisi:", len(X))
print("Girdi sayisi:", X.shape[1])

def model_olustur(ayarlar):
    ayar = ayarlar.copy()
    tur = ayar.pop("model")
    log_hedef = ayar.pop("log_hedef")

    on_isleme = ColumnTransformer([
        ("sayisal", StandardScaler(), SAYISAL),
        ("kategorik",
         OneHotEncoder(handle_unknown="ignore",
                       sparse_output=False),
         KATEGORIK)
    ])

    if tur == "linear":
        regresor = LinearRegression(**ayar)
    elif tur == "ridge":
        regresor = Ridge(**ayar)
    elif tur == "rf":
        regresor = RandomForestRegressor(**ayar)
    elif tur == "gb":
        regresor = GradientBoostingRegressor(**ayar)
    else:
        raise ValueError("Bilinmeyen model turu.")

    if log_hedef:
        regresor = TransformedTargetRegressor(
            regressor=regresor,
            func=np.log1p,
            inverse_func=np.expm1
        )

    return Pipeline([
        ("on_isleme", on_isleme),
        ("model", regresor)
    ])

print("\n--- Taban model ---")
taban = taban_olc(MODUL, X, y, gruplar)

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

sonuclar.sort(
    key=lambda s: s["cv"]["r2"],
    reverse=True
)

print("\n--- MODEL KARSILASTIRMASI ---")

for sonuc in sonuclar:
    print(
        f"{sonuc['ad']:38s} | "
        f"R2: {sonuc['cv']['r2']:.4f} | "
        f"MAE: {sonuc['cv']['mae']:.2f} | "
        f"RMSE: {sonuc['cv']['rmse']:.2f}"
    )

en_iyi = sonuclar[0]

print("\nSecilen model:", en_iyi["ad"])
print("R2:", round(en_iyi["cv"]["r2"], 4))

# Secilen modeli tum egitim verisiyle egit
en_iyi["model"].fit(X, y)

sinirlar = [
    "Model, egitim verisindeki alan ve kat sayisi araliklarinin disinda hatali maliyet tahminleri uretebilir.",
    "Ani enflasyon, malzeme fiyatlarindaki degisimler ve iscilik maliyetleri tahminlerin gercek maliyetten sapmasina neden olabilir.",
    "Model, ayrintili metraj ve kesif hesaplarinin yerine kullanilmamalidir."
]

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
