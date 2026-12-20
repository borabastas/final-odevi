
# -*- coding: utf-8 -*-
import sys
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier
)
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

MODUL = "hasar"

# ==========================================================
# PARAMETRELER
# ==========================================================

PARAMETRELER = {
    "Lojistik regresyon": {
        "model": "logistic",
        "C": 1.0,
        "max_iter": 3000
    },
    "Lojistik regresyon C10": {
        "model": "logistic",
        "C": 10.0,
        "max_iter": 3000
    },
    "Dengeli lojistik regresyon": {
        "model": "logistic",
        "C": 10.0,
        "class_weight": "balanced",
        "max_iter": 3000
    },
    "Rastgele orman": {
        "model": "rf",
        "n_estimators": 400,
        "max_depth": None,
        "min_samples_leaf": 2,
        "max_features": 1.0,
        "random_state": 42
    },
    "Gradient Boosting": {
        "model": "gb",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 0.9,
        "min_samples_leaf": 2,
        "random_state": 42
    },
    "Extra Trees": {
        "model": "extra",
        "n_estimators": 400,
        "max_depth": None,
        "min_samples_leaf": 2,
        "max_features": 1.0,
        "random_state": 42
    },
    "Destek vektor makineleri": {
        "model": "svc",
        "C": 10.0,
        "kernel": "rbf",
        "gamma": "scale",
        "probability": True,
        "random_state": 42
    }
}

# ==========================================================
# 1. VERI YUKLEME
# ==========================================================

GIRDI_SIRASI = [
    "yapi_turu",
    "kat_sayisi",
    "insaat_yili",
    "deprem_bolgesi",
    "pga_g",
    "catl_yogunluk",
    "deformasyon_yuzde",
    "doseme_hasari",
    "kolon_hasari"
]

KATEGORIK = [
    "yapi_turu",
    "deprem_bolgesi"
]

SAYISAL = [
    "kat_sayisi",
    "insaat_yili",
    "pga_g",
    "catl_yogunluk",
    "deformasyon_yuzde",
    "doseme_hasari",
    "kolon_hasari"
]

X, y, gruplar = veri_yukle(MODUL)

if list(X.columns) != GIRDI_SIRASI:
    raise ValueError("Girdi sutunlari sozlesmeye uymuyor.")

if set(y.unique()) != {0, 1, 2, 3, 4}:
    raise ValueError("Hasar siniflari sozlesmeye uymuyor.")

print("Veri sayisi:", len(X))
print("Girdi sayisi:", X.shape[1])

print("\nSinif dagilimi:")
print(y.value_counts().sort_index())

# ==========================================================
# 2. PIPELINE VE MODEL OLUSTURMA
# ==========================================================

def model_olustur(ayarlar):
    ayar = ayarlar.copy()
    tur = ayar.pop("model")

    on_isleme = ColumnTransformer([
        ("sayisal", StandardScaler(), SAYISAL),
        ("kategorik",
         OneHotEncoder(
             handle_unknown="ignore",
             sparse_output=False
         ),
         KATEGORIK)
    ])

    if tur == "logistic":
        siniflandirici = LogisticRegression(**ayar)

    elif tur == "rf":
        siniflandirici = RandomForestClassifier(**ayar)

    elif tur == "gb":
        siniflandirici = GradientBoostingClassifier(**ayar)

    elif tur == "extra":
        siniflandirici = ExtraTreesClassifier(**ayar)

    elif tur == "svc":
        siniflandirici = SVC(**ayar)

    else:
        raise ValueError("Bilinmeyen model turu.")

    return Pipeline([
        ("on_isleme", on_isleme),
        ("model", siniflandirici)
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
    key=lambda s: (
        s["cv"]["accuracy"],
        s["cv"]["bir_sinif_dogrulugu"]
    ),
    reverse=True
)

print("\n--- MODEL KARSILASTIRMASI ---")

for sonuc in sonuclar:
    print(
        f"{sonuc['ad']:35s} | "
        f"Accuracy: {sonuc['cv']['accuracy']:.4f} | "
        f"Bir sinif dogrulugu: "
        f"{sonuc['cv']['bir_sinif_dogrulugu']:.4f}"
    )

# ==========================================================
# 6. EN IYI MODELIN SECILMESI
# ==========================================================

en_iyi = sonuclar[0]

print("\nSecilen model:", en_iyi["ad"])
print("Accuracy:", round(en_iyi["cv"]["accuracy"], 4))
print(
    "Bir sinif dogrulugu:",
    round(en_iyi["cv"]["bir_sinif_dogrulugu"], 4)
)

# ==========================================================
# 7. TUM VERIYLE EGITIM
# ==========================================================

en_iyi["model"].fit(X, y)

# ==========================================================
# 8. MODEL SINIRLARI
# ==========================================================

sinirlar = [
    "Model, egitim verisindeki yapi turleri ve deprem kosullari disinda hatali siniflandirma yapabilir.",

    "Catlak yogunlugu ve deformasyon olcumlerindeki hatalar, tahmin edilen hasar seviyesini degistirebilir.",

    "Malzeme dayanimi, donati detaylari, zemin etkileri ve gizli yapisal hasarlar dogrudan degerlendirilmemektedir.",

    "Model, resmi hasar tespiti ve uzman insaat muhendisi incelemesinin yerine kullanilmamalidir."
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
