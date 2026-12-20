# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle


# ==========================================================
# PARAMETRELER
# ==========================================================

PARAMETRELER = {
    "lineer": {
        "aktif": True
    },

    "ridge": {
        "aktif": True,
        "alpha": 1.0  # Düzenlileştirme katsayısı
    },

    "rastgele_orman": {
        "aktif": True,
        "n_estimators": 300,     # Ağaç sayısı
        "max_depth": None,       # Maksimum ağaç derinliği
        "min_samples_leaf": 2,   # Yaprak başına minimum örnek
        "max_features": 1.0,    # Kullanılacak özellik oranı
        "random_state": 42
    },

    "gradient_boosting": {
        "aktif": True,
        "n_estimators": 200,     # Ağaç sayısı
        "learning_rate": 0.05,   # Öğrenme hızı
        "max_depth": 3,          # Ağaç derinliği
        "subsample": 0.9,        # Kullanılacak veri oranı
        "min_samples_leaf": 2,
        "random_state": 42
    },

    "lineer_log_hedef": True
}


# ==========================================================
# 1. VERİ YÜKLEME
# ==========================================================

MODUL = "enerji"

X, y, gruplar = veri_yukle(MODUL)

GIRDILER = [
    "bina_tipi",
    "iklim_bolgesi",
    "cephe_yonu",
    "kat_sayisi",
    "bina_yasi",
    "brut_alan_m2",
    "pencere_orani",
    "hava_sizintisi_ACH",
    "yalitim_turu",
    "yalitim_kalinlik_cm",
    "isitma_sistemi"
]

if list(X.columns) != GIRDILER:
    raise ValueError("Girdi sütunları sözleşmeye uygun değil.")

print(f"Veri sayısı: {len(X)}")
print(f"Girdi sayısı: {len(X.columns)}")


# ==========================================================
# 2. ÖN İŞLEME
# ==========================================================

kategori = [
    "bina_tipi",
    "iklim_bolgesi",
    "cephe_yonu",
    "yalitim_turu",
    "isitma_sistemi"
]

sayi = [
    "kat_sayisi",
    "bina_yasi",
    "brut_alan_m2",
    "pencere_orani",
    "hava_sizintisi_ACH",
    "yalitim_kalinlik_cm"
]


def pipeline_olustur(model):

    on_isleme = ColumnTransformer([
        (
            "kategori",
            OneHotEncoder(handle_unknown="ignore"),
            kategori
        ),
        (
            "sayi",
            StandardScaler(),
            sayi
        )
    ])

    return Pipeline([
        ("on", on_isleme),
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

adaylar = {}
aday_parametreleri = {}


# Lineer regresyon

if PARAMETRELER["lineer"]["aktif"]:

    adaylar["Lineer"] = pipeline_olustur(
        LinearRegression()
    )

    aday_parametreleri["Lineer"] = {
        "model": "LinearRegression",
        "hedef_donusumu": "yok"
    }


# Ridge regresyon

if PARAMETRELER["ridge"]["aktif"]:

    ayarlar = {
        k: v for k, v in PARAMETRELER["ridge"].items()
        if k != "aktif"
    }

    adaylar["Ridge"] = pipeline_olustur(
        Ridge(**ayarlar)
    )

    aday_parametreleri["Ridge"] = {
        "model": "Ridge",
        "hedef_donusumu": "yok",
        **ayarlar
    }


# Rastgele orman

if PARAMETRELER["rastgele_orman"]["aktif"]:

    ayarlar = {
        k: v for k, v in PARAMETRELER["rastgele_orman"].items()
        if k != "aktif"
    }

    adaylar["Rastgele orman"] = pipeline_olustur(
        RandomForestRegressor(**ayarlar)
    )

    aday_parametreleri["Rastgele orman"] = {
        "model": "RandomForestRegressor",
        "hedef_donusumu": "yok",
        **ayarlar
    }


# Gradient Boosting

if PARAMETRELER["gradient_boosting"]["aktif"]:

    ayarlar = {
        k: v for k, v in PARAMETRELER["gradient_boosting"].items()
        if k != "aktif"
    }

    adaylar["Gradient Boosting"] = pipeline_olustur(
        GradientBoostingRegressor(**ayarlar)
    )

    aday_parametreleri["Gradient Boosting"] = {
        "model": "GradientBoostingRegressor",
        "hedef_donusumu": "yok",
        **ayarlar
    }


# Lineer regresyon + logaritmik hedef

if PARAMETRELER["lineer_log_hedef"]:

    if (y <= 0).any():
        raise ValueError(
            "Logaritmik hedef için hedef değerleri pozitif olmalıdır."
        )

    adaylar["Lineer + log hedef"] = pipeline_olustur(
        TransformedTargetRegressor(
            regressor=LinearRegression(),
            func=np.log,
            inverse_func=np.exp
        )
    )

    aday_parametreleri["Lineer + log hedef"] = {
        "model": "LinearRegression",
        "hedef_donusumu": "log"
    }


# ==========================================================
# 5. ÇAPRAZ DOĞRULAMA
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
# 6. MODEL KARŞILAŞTIRMASI
# ==========================================================

print("\n--- MODEL KARŞILAŞTIRMASI ---")

for ad, sonuc in sorted(
    sonuclar.items(),
    key=lambda eleman: eleman[1]["r2"],
    reverse=True
):

    print(
        f"{ad:25s} "
        f"R2: {sonuc['r2']:.4f} | "
        f"MAE: {sonuc['mae']:.4f} | "
        f"RMSE: {sonuc['rmse']:.4f}"
    )


# ==========================================================
# 7. EN İYİ MODELİN SEÇİLMESİ
# ==========================================================

secilen = max(
    sonuclar,
    key=lambda ad: sonuclar[ad]["r2"]
)

print(f"\nSeçilen model: {secilen}")
print(f"En iyi CV R2: {sonuclar[secilen]['r2']:.4f}")

if sonuclar[secilen]["r2"] <= taban["r2"]:
    print("UYARI: Seçilen model taban modeli geçemedi.")


# ==========================================================
# 8. TÜM VERİYLE EĞİTİM
# ==========================================================

model = adaylar[secilen]

model.fit(X, y)


# ==========================================================
# 9. MODELİN KAYDEDİLMESİ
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
        "on_isleme": "OneHotEncoder + StandardScaler",
        "cv": "KFold(5, shuffle=True, random_state=42)",
        **aday_parametreleri[secilen]
    },

    sinirlar=[
        "Model yalnızca 160 yapay bina verisiyle eğitildiği "
        "için gerçek binalarda farklı sonuçlar verebilir.",

        "Eğitim verisinin dışında kalan bina özelliklerinde "
        "tahminlerin güvenilirliği azalabilir.",

        "Kullanıcı davranışları, bakım durumu ve gerçek "
        "işletme koşulları model tarafından değerlendirilmez.",

        "Bu model gerçek mühendislik kararlarında tek başına "
        "kullanılmamalıdır."
    ]
)
