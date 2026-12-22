"""Ortak değerlendirme protokolü.

Üç ekip üyesi de aynı zamana göre bölmeyi, aynı çapraz doğrulama (ÇD) katlarını
ve aynı ölçütleri kullanır; böylece sonuçlar birbiriyle karşılaştırılabilir.
Veriden öğrenilen her adım (doldurma, ölçekleme, kodlama, öznitelik seçimi,
yeniden örnekleme) boru hattının içindedir ve yalnızca eğitim katında öğrenilir.

Sınıf dengesizliği kat içinde, eğitim satırlarına uygulanan rastgele alt
örneklemeyle ele alınır; doğrulama ve test satırları hiçbir zaman örneklenmez.
Ardışık saatler birbirine çok benzediği için negatif satırların seyreltilmesi
bilgi kaybını sınırlı tutar, eğitim süresini ise belirgin biçimde düşürür.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_validate
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.veri_hazirlama import (
    HEDEF,
    IKILI_OZNITELIKLER,
    KATEGORIK_OZNITELIKLER,
    KOK,
    SAYISAL_OZNITELIKLER,
    TUM_OZNITELIKLER,
)

SEED = 42
TEST_BASLANGIC = pd.Timestamp("2015-10-01")
BOSLUK_SAAT = 24
KAT_SAYISI = 5
ORNEKLEME_ORANI = 0.2  # azınlık / çoğunluk
OLCUTLER = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "duyarlilik": "recall",
    "f1": "f1",
}
BIRINCIL_OLCUT = "pr_auc"
SONUC_KLASORU = KOK / "sonuclar"


def X_y(tablo):
    """Tablodan öznitelik matrisini ve hedef vektörünü ayırır."""
    return tablo[TUM_OZNITELIKLER], tablo[HEDEF]


def egitim_test_bol(tablo):
    """Zamana göre böler; etiketi teste taşan son 24 saatlik eğitim satırları atılır."""
    bosluk = pd.Timedelta(hours=BOSLUK_SAAT)
    test = tablo[tablo["datetime"] >= TEST_BASLANGIC]
    egitim = tablo[tablo["datetime"] < TEST_BASLANGIC - bosluk]
    sirala = ["datetime", "machineID"]
    egitim = egitim.sort_values(sirala).reset_index(drop=True)
    test = test.sort_values(sirala).reset_index(drop=True)
    return egitim, test


def _blok_sinirlari(egitim, kat_sayisi):
    """Eğitim dönemini kat_sayisi + 1 eşit süreli bloğa böler; sınırları döndürür."""
    bas, son = egitim["datetime"].min(), egitim["datetime"].max()
    return [bas + (son - bas) * i / (kat_sayisi + 1) for i in range(kat_sayisi + 2)]


def cd_katlari(egitim, kat_sayisi=KAT_SAYISI):
    """Genişleyen pencereli zaman katları; [(egitim_idx, dogrulama_idx), ...] döndürür.

    k. katta 0...k blokları eğitim, k+1. blok doğrulamadır; eğitim tarafının
    doğrulamadan önceki son 24 saati atılır. Rastgelelik yoktur.
    """
    zaman = egitim["datetime"].to_numpy()
    sinirlar = np.array(_blok_sinirlari(egitim, kat_sayisi), dtype="datetime64[ns]")
    bosluk = np.timedelta64(BOSLUK_SAAT, "h")
    katlar = []
    for k in range(kat_sayisi):
        dogrulama_bas, dogrulama_son = sinirlar[k + 1], sinirlar[k + 2]
        dogrulama = zaman >= dogrulama_bas
        if k == kat_sayisi - 1:
            dogrulama &= zaman <= dogrulama_son
        else:
            dogrulama &= zaman < dogrulama_son
        egitim_maske = zaman < dogrulama_bas - bosluk
        katlar.append((np.flatnonzero(egitim_maske), np.flatnonzero(dogrulama)))
    return katlar


def kat_ozeti(egitim, katlar):
    """Her katın eğitim ve doğrulama tarih aralığını, satır ve pozitif sayısını verir."""
    satirlar = []
    for k, (e_idx, d_idx) in enumerate(katlar, start=1):
        e, d = egitim.iloc[e_idx], egitim.iloc[d_idx]
        satirlar.append(
            {
                "kat": k,
                "egitim_baslangic": e["datetime"].min(),
                "egitim_bitis": e["datetime"].max(),
                "dogrulama_baslangic": d["datetime"].min(),
                "dogrulama_bitis": d["datetime"].max(),
                "egitim_satir": len(e),
                "egitim_pozitif": int(e[HEDEF].sum()),
                "dogrulama_satir": len(d),
                "dogrulama_pozitif": int(d[HEDEF].sum()),
            }
        )
    return pd.DataFrame(satirlar)


def on_isleme():
    """Sayısal: medyan doldurma + ölçekleme; ikili: olduğu gibi; kategorik: one-hot."""
    sayisal = Pipeline(
        [("doldur", SimpleImputer(strategy="median")), ("olcekle", StandardScaler())]
    )
    kodlayici = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    on = ColumnTransformer(
        [
            ("sayisal", sayisal, SAYISAL_OZNITELIKLER),
            ("ikili", "passthrough", IKILI_OZNITELIKLER),
            ("kategorik", kodlayici, KATEGORIK_OZNITELIKLER),
        ],
        verbose_feature_names_out=False,
    )
    return on.set_output(transform="pandas")


def boru_hatti(model, secim=None, ornekleme=True):
    """ornekleme -> on_isleme -> secim -> model adımlarından oluşan boru hattı."""
    ornekleyici = (
        RandomUnderSampler(sampling_strategy=ORNEKLEME_ORANI, random_state=SEED)
        if ornekleme
        else "passthrough"
    )
    return Pipeline(
        [
            ("ornekleme", ornekleyici),
            ("on", on_isleme()),
            ("secim", secim if secim is not None else "passthrough"),
            ("model", model),
        ]
    )


def kukla_model():
    """Hep çoğunluk sınıfını söyleyen taban model (örneklemesiz boru hattıyla kullanılır)."""
    return DummyClassifier(strategy="most_frequent")


def cd_degerlendir(boru, X, y, katlar, egitim_skoru=True):
    """Aynı katlarla ÇD yapar; ölçüt başına ortalama ve ss, eğitim PR-AUC'si ve süre döndürür."""
    sonuc = cross_validate(
        boru,
        X,
        y,
        cv=katlar,
        scoring=OLCUTLER,
        return_train_score=egitim_skoru,
        error_score="raise",
    )
    ozet = {}
    for ad in OLCUTLER:
        ozet[f"{ad}_ort"] = float(np.mean(sonuc[f"test_{ad}"]))
        ozet[f"{ad}_ss"] = float(np.std(sonuc[f"test_{ad}"], ddof=1))
    if egitim_skoru:
        ozet[f"egitim_{BIRINCIL_OLCUT}_ort"] = float(np.mean(sonuc[f"train_{BIRINCIL_OLCUT}"]))
    ozet["egitim_suresi_sn"] = float(np.mean(sonuc["fit_time"]))
    return ozet


def ayarla(boru, izgara, X, y, katlar, rastgele_n=None):
    """Hiperparametre arar (yalnızca eğitim verisinde); (en iyi kestirici, en iyi parametreler) döndürür."""
    ortak = dict(scoring="average_precision", cv=katlar, refit=True, n_jobs=-1)
    if rastgele_n is None:
        arama = GridSearchCV(boru, izgara, **ortak)
    else:
        arama = RandomizedSearchCV(
            boru, izgara, n_iter=rastgele_n, random_state=SEED, **ortak
        )
    arama.fit(X, y)
    return arama.best_estimator_, arama.best_params_


def kat_disi_olasiliklar(boru, X, y, katlar):
    """Doğrulama satırlarının pozitif sınıf olasılıklarını ve indekslerini döndürür.

    Genişleyen pencere tam bölümleme olmadığından cross_val_predict kullanılamaz;
    her katta boru hattı klonlanıp yeniden eğitilir.
    """
    indeksler, olasiliklar = [], []
    for e_idx, d_idx in katlar:
        model = clone(boru).fit(X.iloc[e_idx], y.iloc[e_idx])
        olasiliklar.append(model.predict_proba(X.iloc[d_idx])[:, 1])
        indeksler.append(d_idx)
    return np.concatenate(olasiliklar), np.concatenate(indeksler)


def esik_sec(y_gercek, olasilik):
    """Kat dışı tahminlerde F1'i en yüksek yapan karar eşiğini döndürür."""
    kesinlik, duyarlilik, esikler = precision_recall_curve(y_gercek, olasilik)
    kesinlik, duyarlilik = kesinlik[:-1], duyarlilik[:-1]
    payda = kesinlik + duyarlilik
    f1 = np.divide(2 * kesinlik * duyarlilik, payda, out=np.zeros_like(payda), where=payda > 0)
    return float(esikler[np.argmax(f1)])


def test_degerlendir(boru, X_egitim, y_egitim, X_test, y_test, esik=0.5):
    """Tüm eğitim verisiyle eğitip test kümesinde ölçer.

    Test kümesi en sonda kullanılır: her defterde yalnızca seçilen son
    model(ler) için bir kez çağrılmalıdır.
    """
    model = clone(boru).fit(X_egitim, y_egitim)
    olasilik = model.predict_proba(X_test)[:, 1]
    tahmin = (olasilik >= esik).astype(int)
    return {
        "test_pr_auc": float(average_precision_score(y_test, olasilik)),
        "test_roc_auc": float(roc_auc_score(y_test, olasilik)),
        "test_duyarlilik": float(recall_score(y_test, tahmin, zero_division=0)),
        "test_f1": float(f1_score(y_test, tahmin, zero_division=0)),
        "test_kesinlik": float(precision_score(y_test, tahmin, zero_division=0)),
        "esik": float(esik),
        "karisiklik_matrisi": confusion_matrix(y_test, tahmin, labels=[0, 1]),
        "model_nesnesi": model,
    }


def secilen_oznitelikler(boru):
    """Seçim adımından sonra modele giren öznitelik adlarını döndürür."""
    adlar = np.asarray(boru.named_steps["on"].get_feature_names_out())
    secim = boru.named_steps["secim"]
    if isinstance(secim, str) or secim is None:
        return list(adlar)
    if hasattr(secim, "get_support"):
        return list(adlar[secim.get_support()])
    if hasattr(secim, "n_components_"):
        return [f"pca{i}" for i in range(secim.n_components_)]
    return list(secim.get_feature_names_out())


def karsilastirma_tablosu(satirlar):
    """Satır sözlüklerinden tablo kurar; varsa eğitim-ÇD PR-AUC farkını ekler."""
    tablo = pd.DataFrame(satirlar)
    egitim_sutunu = f"egitim_{BIRINCIL_OLCUT}_ort"
    if egitim_sutunu in tablo.columns:
        tablo[f"{BIRINCIL_OLCUT}_fark"] = tablo[egitim_sutunu] - tablo[f"{BIRINCIL_OLCUT}_ort"]
    return tablo


def tablo_bicimle(tablo):
    """Ölçütleri "ort ± ss" olarak gösterir; her ölçütte en iyi ÇD ortalamasını kalın yapar."""
    goster = tablo.copy()
    kalin = pd.DataFrame("", index=tablo.index, columns=tablo.columns)
    for ad in OLCUTLER:
        ort, ss = tablo[f"{ad}_ort"], tablo[f"{ad}_ss"]
        goster[f"{ad}_ort"] = [f"{o:.3f} ± {s:.3f}" for o, s in zip(ort, ss)]
        kalin.loc[ort.idxmax(), f"{ad}_ort"] = "font-weight: bold"
    goster = goster.drop(columns=[f"{ad}_ss" for ad in OLCUTLER])
    goster = goster.rename(columns={f"{ad}_ort": f"{ad} (ÇD)" for ad in OLCUTLER})
    kalin = kalin.drop(columns=[f"{ad}_ss" for ad in OLCUTLER])
    kalin.columns = goster.columns
    sayisal = goster.select_dtypes("number").columns
    bicim = {s: "{:.3f}" for s in sayisal if s != "oznitelik_sayisi"}
    if "egitim_suresi_sn" in bicim:
        bicim["egitim_suresi_sn"] = "{:.1f}"
    return goster.style.apply(lambda _: kalin, axis=None).format(bicim, na_rep="-")


def sonuc_kaydet(tablo, ad):
    """Tabloyu ham sayılarla sonuclar/<ad>.csv olarak yazar; yolu döndürür."""
    SONUC_KLASORU.mkdir(parents=True, exist_ok=True)
    yol = SONUC_KLASORU / f"{ad}.csv"
    tablo.drop(columns=["karisiklik_matrisi", "model_nesnesi"], errors="ignore").to_csv(
        yol, index=False
    )
    return yol
