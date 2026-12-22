import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression

from src import protokol as pr
from src import veri_hazirlama as vh

BOSLUK = pd.Timedelta(hours=24)


class SatirSayar(DummyClassifier):
    """Kendisine kaç satır verildiğini kaydeden kukla model."""

    def fit(self, X, y, sample_weight=None):
        self.satir_ = len(X)
        return super().fit(X, y, sample_weight)


def sentetik_tablo():
    """4 makine, 2015 boyunca her 6 saatte bir satır; NaN ve model sütunu içerir."""
    rng = np.random.default_rng(0)
    zamanlar = pd.date_range("2015-01-01 06:00", "2015-12-30 06:00", freq="6h")
    parcalar = []
    for mid in range(1, 5):
        n = len(zamanlar)
        veri = {"machineID": mid, "datetime": zamanlar}
        for ad in vh.SAYISAL_OZNITELIKLER:
            veri[ad] = rng.normal(size=n)
        for ad in vh.IKILI_OZNITELIKLER:
            veri[ad] = rng.integers(0, 2, n)
        veri["model"] = f"model{mid % 3 + 1}"
        veri[vh.HEDEF] = (rng.random(n) < 0.1).astype(int)
        parcalar.append(pd.DataFrame(veri))
    tablo = pd.concat(parcalar, ignore_index=True)
    tablo.loc[rng.random(len(tablo)) < 0.05, "volt"] = np.nan
    tablo.loc[rng.random(len(tablo)) < 0.05, "comp1_gun"] = np.nan
    return tablo


@pytest.fixture(scope="module")
def veri():
    egitim, test = pr.egitim_test_bol(sentetik_tablo())
    return egitim, test, pr.cd_katlari(egitim)


def test_egitim_test_bolme(veri):
    egitim, test, _ = veri
    assert egitim["datetime"].max() < pr.TEST_BASLANGIC - BOSLUK
    assert test["datetime"].min() >= pr.TEST_BASLANGIC
    assert len(egitim) > 0 and len(test) > 0
    ortak = set(zip(egitim["machineID"], egitim["datetime"])) & set(
        zip(test["machineID"], test["datetime"])
    )
    assert not ortak


def test_cd_katlari(veri):
    egitim, _, katlar = veri
    assert len(katlar) == pr.KAT_SAYISI
    zaman = egitim["datetime"]
    onceki_boyut, onceki_dogrulama_son = 0, None
    for e_idx, d_idx in katlar:
        assert zaman.iloc[e_idx].max() <= zaman.iloc[d_idx].min() - BOSLUK
        assert len(e_idx) > onceki_boyut
        onceki_boyut = len(e_idx)
        if onceki_dogrulama_son is not None:
            assert zaman.iloc[d_idx].min() > onceki_dogrulama_son
        onceki_dogrulama_son = zaman.iloc[d_idx].max()
        assert egitim[vh.HEDEF].iloc[d_idx].nunique() == 2
    ozet = pr.kat_ozeti(egitim, katlar)
    assert len(ozet) == pr.KAT_SAYISI
    assert (ozet["dogrulama_pozitif"] > 0).all()


def test_katlar_tekrarlanabilir(veri):
    egitim, _, katlar = veri
    ikinci = pr.cd_katlari(egitim)
    for (a1, b1), (a2, b2) in zip(katlar, ikinci):
        assert np.array_equal(a1, a2) and np.array_equal(b1, b2)


def test_boru_hatti_ornekleme(veri):
    egitim, test, _ = veri
    X, y = pr.X_y(egitim)
    boru = pr.boru_hatti(LogisticRegression(max_iter=200))
    boru.fit(X, y)
    X_test, _ = pr.X_y(test)
    assert boru.predict_proba(X_test).shape == (len(X_test), 2)
    assert len(boru.predict(X_test)) == len(X_test)
    # modele giden satır sayısı örneklemeyle azalır
    sayac = SatirSayar()
    pr.boru_hatti(sayac).fit(X, y)
    assert sayac.satir_ < len(y)
    _, y_ornek = boru.named_steps["ornekleme"].fit_resample(X, y)
    assert sayac.satir_ == len(y_ornek)
    assert y_ornek.sum() / (len(y_ornek) - y_ornek.sum()) == pytest.approx(
        pr.ORNEKLEME_ORANI, abs=0.01
    )


def test_cd_degerlendir_kukla(veri):
    egitim, _, katlar = veri
    X, y = pr.X_y(egitim)
    sonuc = pr.cd_degerlendir(pr.boru_hatti(pr.kukla_model(), ornekleme=False), X, y, katlar)
    for ad in pr.OLCUTLER:
        assert f"{ad}_ort" in sonuc and f"{ad}_ss" in sonuc
    assert "egitim_pr_auc_ort" in sonuc and "egitim_suresi_sn" in sonuc
    assert sonuc["duyarlilik_ort"] == 0
    oranlar = [y.iloc[d].mean() for _, d in katlar]
    assert sonuc["pr_auc_ort"] == pytest.approx(np.mean(oranlar), abs=1e-6)


def test_kat_disi_olasiliklar_ve_esik(veri):
    egitim, _, katlar = veri
    X, y = pr.X_y(egitim)
    boru = pr.boru_hatti(LogisticRegression(max_iter=200))
    olasilik, idx = pr.kat_disi_olasiliklar(boru, X, y, katlar)
    dogrulama = np.concatenate([d for _, d in katlar])
    assert np.array_equal(np.sort(idx), np.sort(dogrulama))
    assert len(olasilik) == len(idx)
    esik = pr.esik_sec(y.iloc[idx], olasilik)
    assert 0 < esik < 1


def test_secilen_oznitelikler(veri):
    egitim, _, _ = veri
    X, y = pr.X_y(egitim)
    boru = pr.boru_hatti(LogisticRegression(max_iter=200), SelectKBest(f_classif, k=7))
    assert len(pr.secilen_oznitelikler(boru.fit(X, y))) == 7
    boru = pr.boru_hatti(LogisticRegression(max_iter=200), PCA(n_components=4))
    assert pr.secilen_oznitelikler(boru.fit(X, y)) == ["pca0", "pca1", "pca2", "pca3"]
    boru = pr.boru_hatti(LogisticRegression(max_iter=200)).fit(X, y)
    assert len(pr.secilen_oznitelikler(boru)) >= len(vh.TUM_OZNITELIKLER)


def test_tablo_bicimle(veri, tmp_path, monkeypatch):
    egitim, test, katlar = veri
    X, y = pr.X_y(egitim)
    X_test, y_test = pr.X_y(test)
    boru = pr.boru_hatti(LogisticRegression(max_iter=200))
    satir = {"model": "lojistik", "oznitelik_kumesi": "hepsi", "oznitelik_sayisi": 35}
    satir.update(pr.cd_degerlendir(boru, X, y, katlar))
    satir.update(pr.test_degerlendir(boru, X, y, X_test, y_test, esik=0.3))
    satir.pop("model_nesnesi")
    kukla = {"model": "kukla", "oznitelik_kumesi": "-", "oznitelik_sayisi": 0}
    kukla.update(pr.cd_degerlendir(pr.boru_hatti(pr.kukla_model(), ornekleme=False), X, y, katlar))
    tablo = pr.karsilastirma_tablosu([satir, kukla])
    assert "pr_auc_fark" in tablo.columns
    assert "<table" in pr.tablo_bicimle(tablo).to_html()
    monkeypatch.setattr(pr, "SONUC_KLASORU", tmp_path / "sonuclar")
    assert pr.sonuc_kaydet(tablo, "deneme").exists()
