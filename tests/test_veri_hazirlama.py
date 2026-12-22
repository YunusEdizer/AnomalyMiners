import numpy as np
import pandas as pd
import pytest

from src import veri_hazirlama as vh

BASLANGIC = pd.Timestamp("2015-01-01 00:00:00")
SAAT_SAYISI = 120  # 5 gün


def sentetik_veri(telemetri_degistir=None):
    """2 makine, 5 gün saatlik; arıza/hata/bakım elle konmuş küçük veri."""
    zamanlar = pd.date_range(BASLANGIC, periods=SAAT_SAYISI, freq="h")
    parcalar = []
    for mid in (1, 2):
        rng = np.random.default_rng(mid)
        parcalar.append(
            pd.DataFrame(
                {
                    "datetime": zamanlar,
                    "machineID": mid,
                    "volt": rng.normal(170, 15, SAAT_SAYISI),
                    "rotate": rng.normal(450, 50, SAAT_SAYISI),
                    "pressure": rng.normal(100, 10, SAAT_SAYISI),
                    "vibration": rng.normal(40, 5, SAAT_SAYISI),
                }
            )
        )
    telemetri = pd.concat(parcalar, ignore_index=True)
    if telemetri_degistir is not None:
        telemetri = telemetri_degistir(telemetri)

    hatalar = pd.DataFrame(
        {
            "datetime": [BASLANGIC + pd.Timedelta(hours=30)],
            "machineID": [1],
            "errorID": ["error3"],
        }
    )
    bakim = pd.DataFrame(
        {
            "datetime": [
                BASLANGIC - pd.Timedelta(days=2),
                BASLANGIC + pd.Timedelta(hours=48),
            ],
            "machineID": [1, 1],
            "comp": ["comp1", "comp1"],
        }
    )
    arizalar = pd.DataFrame(
        {
            "datetime": [BASLANGIC + pd.Timedelta(hours=60)],
            "machineID": [1],
            "failure": ["comp2"],
        }
    )
    makineler = pd.DataFrame(
        {"machineID": [1, 2], "model": ["model1", "model3"], "age": [10, 5]}
    )
    return telemetri, hatalar, bakim, arizalar, makineler


@pytest.fixture(scope="module")
def tablo():
    return vh.makine_saat_tablosu(*sentetik_veri())


def satir_sec(tablo, mid, saat_ofseti):
    zaman = BASLANGIC + pd.Timedelta(hours=saat_ofseti)
    return tablo[(tablo["machineID"] == mid) & (tablo["datetime"] == zaman)].iloc[0]


def test_hedef_yalnizca_ileriye_bakar(tablo):
    t = 60
    for ofset in range(t - 24, t):
        assert satir_sec(tablo, 1, ofset)[vh.HEDEF] == 1
    assert satir_sec(tablo, 1, t)[vh.HEDEF] == 0
    assert satir_sec(tablo, 1, t + 1)[vh.HEDEF] == 0
    assert satir_sec(tablo, 1, t - 25)[vh.HEDEF] == 0
    # arızası olmayan makine hep 0
    assert tablo.loc[tablo["machineID"] == 2, vh.HEDEF].sum() == 0


def test_pencere_ortalamasi_elle_hesapla_eslesir():
    telemetri, *diger = sentetik_veri()
    tablo = vh.makine_saat_tablosu(telemetri, *diger)
    m1 = telemetri[telemetri["machineID"] == 1].sort_values("datetime").reset_index(drop=True)
    t = 40
    beklenen3 = m1["volt"].iloc[t - 2 : t + 1].mean()
    beklenen24 = m1["pressure"].iloc[t - 23 : t + 1].mean()
    beklenen_ss = m1["rotate"].iloc[t - 2 : t + 1].std()
    satir = satir_sec(tablo, 1, t)
    assert satir["volt_ort_3s"] == pytest.approx(beklenen3)
    assert satir["pressure_ort_24s"] == pytest.approx(beklenen24)
    assert satir["rotate_ss_3s"] == pytest.approx(beklenen_ss)
    # pencere dolmayan ilk satırlar NaN
    assert np.isnan(satir_sec(tablo, 1, 1)["volt_ort_3s"])
    assert np.isnan(satir_sec(tablo, 1, 10)["volt_ort_24s"])


def test_gelecekteki_degisiklik_gecmis_ozniteliklerini_degistirmez():
    telemetri, *diger = sentetik_veri()
    ilk = vh.makine_saat_tablosu(telemetri, *diger)

    T = 50

    def bozucu(df):
        df = df.copy()
        maske = (df["machineID"] == 1) & (df["datetime"] == BASLANGIC + pd.Timedelta(hours=T))
        df.loc[maske, ["volt", "rotate", "pressure", "vibration"]] += 1000
        return df

    telemetri2, *diger2 = sentetik_veri(bozucu)
    ikinci = vh.makine_saat_tablosu(telemetri2, *diger2)

    gecmis = (ilk["machineID"] == 1) & (ilk["datetime"] < BASLANGIC + pd.Timedelta(hours=T))
    sutunlar = vh.SAYISAL_OZNITELIKLER + vh.IKILI_OZNITELIKLER
    pd.testing.assert_frame_equal(
        ilk.loc[gecmis, sutunlar].reset_index(drop=True),
        ikinci.loc[gecmis, sutunlar].reset_index(drop=True),
    )
    # T anındaki satır ise değişmiş olmalı
    sira = (ilk["machineID"] == 1) & (ilk["datetime"] == BASLANGIC + pd.Timedelta(hours=T))
    assert ilk.loc[sira, "volt"].iloc[0] != ikinci.loc[sira, "volt"].iloc[0]


def test_hata_bayragi_hatadan_sonraki_24_saat_boyunca_bir(tablo):
    h = 30
    assert satir_sec(tablo, 1, h - 1)["error3_24s"] == 0
    for ofset in range(h, h + 24):
        assert satir_sec(tablo, 1, ofset)["error3_24s"] == 1
    assert satir_sec(tablo, 1, h + 24)["error3_24s"] == 0
    # diğer hata türleri ve diğer makine etkilenmez
    assert tablo["error1_24s"].sum() == 0
    assert tablo.loc[tablo["machineID"] == 2, "error3_24s"].sum() == 0


def test_bileşen_gun_degisimde_sifirlanir_ve_artar(tablo):
    # ilk kayıt 2 gün önce
    assert satir_sec(tablo, 1, 0)["comp1_gun"] == pytest.approx(2.0)
    assert satir_sec(tablo, 1, 12)["comp1_gun"] == pytest.approx(2.5)
    # 48. saatte yeni değişim
    assert satir_sec(tablo, 1, 47)["comp1_gun"] == pytest.approx(4 - 1 / 24)
    assert satir_sec(tablo, 1, 48)["comp1_gun"] == pytest.approx(0.0)
    assert satir_sec(tablo, 1, 72)["comp1_gun"] == pytest.approx(1.0)
    # kaydı olmayan bileşen ve makine NaN
    assert tablo["comp2_gun"].isna().all()
    assert tablo.loc[tablo["machineID"] == 2, "comp1_gun"].isna().all()


def test_oznitelik_listesi_ve_sutunlar(tablo):
    assert len(vh.TUM_OZNITELIKLER) == 33
    assert len(set(vh.TUM_OZNITELIKLER)) == 33
    for sutun in vh.TUM_OZNITELIKLER + vh.KIMLIK_SUTUNLARI + [vh.HEDEF]:
        assert sutun in tablo.columns
    assert tablo.loc[tablo["machineID"] == 1, "model"].iloc[0] == "model1"
    assert tablo.loc[tablo["machineID"] == 2, "age"].iloc[0] == 5
    assert satir_sec(tablo, 1, 25)["saat"] == 1
    assert satir_sec(tablo, 1, 25)["haftanin_gunu"] == (BASLANGIC.dayofweek + 1) % 7


def test_son_24_saat_atilir(tablo):
    assert len(tablo) == 2 * (SAAT_SAYISI - 24)
    son_zaman = BASLANGIC + pd.Timedelta(hours=SAAT_SAYISI - 25)
    assert tablo["datetime"].max() == son_zaman


def test_eksik_dosya_anlasilir_hata_verir(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        vh.ham_veriyi_yukle(tmp_path)
