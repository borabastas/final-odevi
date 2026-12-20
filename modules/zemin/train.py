# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle


# ==========================================================
# PARAMETRELER
# ==========================================================

PARAMETRELER = {
    "lojistik": {
        "C": 1.0,  # Duzenlilestirme
        "class_weight": None,
        "max_iter": 2000
    },

    "lojistik_dengeli": {
        "C": 10.0,
        "class_weight": "balanced",
        "max_iter": 2000
    },

    "rastgele_orman": {
        "n_estimators": 300,  # Agac sayisi
        "max_depth": None,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": None,
        "random_state": 42
    },

    "rastgele_orman_dengeli": {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 2,
        "max_features": 1.0,
        "class_weight": "balanced",
        "random_state": 42
    },

    "gradient_boosting": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 0.9,
        "random_state": 42
    }
}


# ==========================================================
# 1. VERI YUKLEME
# ==========================================================

MODUL = "zemin"

X, y, gruplar = veri_yukle(MODUL)

GIRDILER = [
    "PGA_g",
    "derinlik_m",
    "gwt_m",
    "N1_60",
    "ince_dane_yuzde",
    "sigma_v_eff_kPa"
]

if list(X.columns) != GIRDILER:
    raise ValueError("Girdi sutunlari sozlesmeye uygun degil.")

if gruplar is None:
    raise ValueError("Sondaj gruplari bulunamadi.")

print(f"Veri sayisi: {len(X)}")
print(f"Girdi sayisi: {len(X.columns)}")
print("\nSinif dagilimi:")
print(y.value_counts())


# ==========================================================
# 2. ON ISLEME
# ==========================================================

def pipeline_olustur(model):
    return Pipeline([
        ("olcekleme", StandardScaler()),
        ("model", model)
    ])


# ==========================================================
# 3. TABAN MODEL
# ==========================================================

print("\n--- Taban model ---")

taban = taban_olc(MODUL, X, y, gruplar)


# ==========================================================
# 4. ADAY MODELLER
# ==========================================================

adaylar = {
    "Lojistik regresyon": pipeline_olustur(
        LogisticRegression(
            **PARAMETRELER["lojistik"]
        )
    ),

    "Lojistik regresyon dengeli": pipeline_olustur(
        LogisticRegression(
            **PARAMETRELER["lojistik_dengeli"]
        )
    ),

    "Rastgele orman": pipeline_olustur(
        RandomForestClassifier(
            **PARAMETRELER["rastgele_orman"]
        )
    ),

    "Rastgele orman dengeli": pipeline_olustur(
        RandomForestClassifier(
            **PARAMETRELER["rastgele_orman_dengeli"]
        )
    ),

    "Gradient Boosting": pipeline_olustur(
        GradientBoostingClassifier(
            **PARAMETRELER["gradient_boosting"]
        )
    )
}

aday_parametreleri = {
    "Lojistik regresyon":
        PARAMETRELER["lojistik"],

    "Lojistik regresyon dengeli":
        PARAMETRELER["lojistik_dengeli"],

    "Rastgele orman":
        PARAMETRELER["rastgele_orman"],

    "Rastgele orman dengeli":
        PARAMETRELER["rastgele_orman_dengeli"],

    "Gradient Boosting":
        PARAMETRELER["gradient_boosting"]
}


# ==========================================================
# 5. CAPRAZ DOGRULAMA
# ==========================================================

sonuclar = {}

for ad, model in adaylar.items():

    print(f"\n--- {ad} ---")

    sonuclar[ad] = cv_olc(
        MODUL,
        model,
        X,
        y,
        gruplar
    )


# ==========================================================
# 6. MODEL KARSILASTIRMASI
# ==========================================================

print("\n--- MODEL KARSILASTIRMASI ---")

for ad, sonuc in sorted(
    sonuclar.items(),
    key=lambda eleman: eleman[1]["accuracy"],
    reverse=True
):
    print(
        f"{ad:30s} | "
        f"Accuracy: {sonuc['accuracy']:.4f} | "
        f"Recall: {sonuc['recall_pozitif']:.4f}"
    )


# ==========================================================
# 7. EN IYI MODELIN SECILMESI
# ==========================================================

# Once ek puan hedeflerini saglayan modeller aranir.
# Ardindan gecme hedeflerini saglayan modeller aranir.
# Hicbiri saglamazsa iki metrigin dengesi kullanilir.

def secim_puani(ad):

    accuracy = sonuclar[ad]["accuracy"]
    recall = sonuclar[ad]["recall_pozitif"]

    if accuracy >= 0.86 and recall >= 0.80:
        seviye = 2

    elif accuracy >= 0.80 and recall >= 0.65:
        seviye = 1

    else:
        seviye = 0

    toplam = accuracy + recall

    return seviye, toplam, recall


secilen = max(
    sonuclar,
    key=secim_puani
)

print(f"\nSecilen model: {secilen}")
print(f"Accuracy: {sonuclar[secilen]['accuracy']:.4f}")
print(f"Recall: {sonuclar[secilen]['recall_pozitif']:.4f}")


# ==========================================================
# 8. TUM VERIYLE EGITIM
# ==========================================================

model = adaylar[secilen]

model.fit(X, y)


# ==========================================================
# 9. MODELIN KAYDEDILMESI
# ==========================================================

model_kaydet(
    MODUL,
    model,
    X,
    y,

    cv=sonuclar[secilen],
    taban=taban,
    algoritma=secilen,

    parametreler={
        "on_isleme": "StandardScaler",
        "cv": "GroupKFold(5)",
        "gruplama": "sondaj_no",
        "secim": "Accuracy ve recall dengesi",
        **aday_parametreleri[secilen]
    },

    sinirlar=[
        "Model sinirli sayida egitim verisiyle egitildigi "
        "icin farkli zemin kosullarinda hatali tahmin yapabilir.",

        "Egitim verisinin disinda kalan deprem ivmesi ve "
        "zemin ozelliklerinde tahmin guvenilirligi azalabilir.",

        "Deprem buyuklugu ve yukleme suresi gibi modele "
        "verilmeyen degiskenler sonucu etkileyebilir.",

        "Bu model gercek geoteknik tasarimlarda ve muhendislik "
        "kararlarinda tek basina kullanilmamalidir."
    ]
)
