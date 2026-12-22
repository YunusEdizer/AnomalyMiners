"""Ortak veri hazırlama katmanı.

Beş ham CSV dosyasından makine-saat düzeyinde tek bir tablo üretir.
Tablo, "makine önümüzdeki 24 saat içinde arıza yapacak mı?" sorusu için
öznitelikleri ve hedef sütununu içerir.

Çalıştırmak için:  python -m src.veri_hazirlama
"""

from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
VERI_KLASORU = KOK / "data"
ISLENMIS_DOSYA = VERI_KLASORU / "islenmis" / "makine_saat.parquet"

SENSORLER = ["volt", "rotate", "pressure", "vibration"]
PENCERELER = [3, 24]
HATALAR = [f"error{i}" for i in range(1, 6)]
BILESENLER = [f"comp{i}" for i in range(1, 5)]
UFUK_SAAT = 24

PENCERE_OZNITELIKLERI = [
    f"{s}_{istatistik}_{p}s"
    for s in SENSORLER
    for p in PENCERELER
    for istatistik in ("ort", "ss")
]

KIMLIK_SUTUNLARI = ["machineID", "datetime"]
SAYISAL_OZNITELIKLER = (
    SENSORLER
    + PENCERE_OZNITELIKLERI
    + [f"{c}_gun" for c in BILESENLER]
    + ["age", "saat", "haftanin_gunu"]
)
IKILI_OZNITELIKLER = [f"{e}_24s" for e in HATALAR]
KATEGORIK_OZNITELIKLER = ["model"]
TUM_OZNITELIKLER = SAYISAL_OZNITELIKLER + IKILI_OZNITELIKLER + KATEGORIK_OZNITELIKLER
HEDEF = "failure_24h"

DOSYALAR = {
    "telemetri": "PdM_telemetry.csv",
    "hatalar": "PdM_errors.csv",
    "bakim": "PdM_maint.csv",
    "arizalar": "PdM_failures.csv",
    "makineler": "PdM_machines.csv",
}


def ham_veriyi_yukle(veri_klasoru=VERI_KLASORU):
    """Beş CSV dosyasını okur; (telemetri, hatalar, bakim, arizalar, makineler) döndürür."""
    veri_klasoru = Path(veri_klasoru)
    eksik = [ad for ad in DOSYALAR.values() if not (veri_klasoru / ad).exists()]
    if eksik:
        raise FileNotFoundError(
            f"{veri_klasoru} klasöründe şu dosya(lar) bulunamadı: {', '.join(eksik)}. "
            "Verinin nasıl indirileceği için README.md dosyasına bakın."
        )

    def oku(anahtar, tarihli=True):
        yol = veri_klasoru / DOSYALAR[anahtar]
        return pd.read_csv(yol, parse_dates=["datetime"] if tarihli else None)

    return (
        oku("telemetri"),
        oku("hatalar"),
        oku("bakim"),
        oku("arizalar"),
        oku("makineler", tarihli=False),
    )


def _saatlik_sayim(olaylar, kolon, deger_listesi=None):
    """Olay tablosunu (makine, saat) x kategori sayım tablosuna çevirir.

    Saat dışına düşen zamanlar yukarı yuvarlanır; böylece olay, gerçekleştiği
    andan önceki bir satırda görünmez.
    """
    t = olaylar[["machineID", "datetime"]].copy()
    t["datetime"] = t["datetime"].dt.ceil("h")
    t[kolon] = olaylar[kolon].values
    sayim = t.groupby(["machineID", "datetime", kolon]).size().unstack(fill_value=0)
    if deger_listesi is not None:
        sayim = sayim.reindex(columns=deger_listesi, fill_value=0)
    return sayim.reset_index()


def makine_saat_tablosu(telemetri, hatalar, bakim, arizalar, makineler):
    """Makine-saat düzeyinde öznitelik ve hedef tablosunu üretir.

    Telemetri saatlik ve makine başına kesintisiz kabul edilir (satır = bir saat).
    Öznitelikler yalnızca t anı ve öncesindeki bilgiyi kullanır; arıza tablosu
    yalnızca (t, t+24 saat] aralığındaki hedefi üretmek için kullanılır.
    """
    tablo = telemetri.sort_values(["machineID", "datetime"]).reset_index(drop=True)
    tablo = tablo[KIMLIK_SUTUNLARI + SENSORLER].copy()
    grup = tablo.groupby("machineID", sort=False)

    # Geriye bakan pencere ortalaması ve standart sapması (t dahil).
    # Pencere dolmayan ilk satırlar NaN kalır.
    for p in PENCERELER:
        roll = grup[SENSORLER].rolling(p, min_periods=p)
        ort = roll.mean().reset_index(level=0, drop=True)
        ss = roll.std().reset_index(level=0, drop=True)
        for s in SENSORLER:
            tablo[f"{s}_ort_{p}s"] = ort[s]
            tablo[f"{s}_ss_{p}s"] = ss[s]

    # Hata bayrakları: son 24 saatte (t dahil) ilgili hata görüldü mü
    hata_sayim = _saatlik_sayim(hatalar, "errorID", HATALAR)
    tablo = tablo.merge(hata_sayim, on=["machineID", "datetime"], how="left")
    tablo[HATALAR] = tablo[HATALAR].fillna(0)
    hata_pencere = (
        tablo.groupby("machineID", sort=False)[HATALAR]
        .rolling(UFUK_SAAT, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
    for e in HATALAR:
        tablo[f"{e}_24s"] = (hata_pencere[e] > 0).astype("int8")
    tablo = tablo.drop(columns=HATALAR)

    # Bakım: her bileşen için son değişimden bu yana geçen gün (datetime <= t)
    sirali = tablo[KIMLIK_SUTUNLARI].copy()
    sirali["_sira"] = np.arange(len(sirali))
    sirali = sirali.sort_values("datetime")
    for c in BILESENLER:
        kayit = bakim.loc[bakim["comp"] == c, ["machineID", "datetime"]].copy()
        kayit["son_degisim"] = kayit["datetime"]
        kayit = kayit.sort_values("datetime")
        birlesik = pd.merge_asof(
            sirali, kayit, on="datetime", by="machineID", direction="backward"
        ).sort_values("_sira")
        fark = birlesik["datetime"] - birlesik["son_degisim"]
        tablo[f"{c}_gun"] = (fark / pd.Timedelta(days=1)).values

    # Makine bilgisi ve zaman öznitelikleri
    tablo = tablo.merge(makineler[["machineID", "model", "age"]], on="machineID", how="left")
    tablo["saat"] = tablo["datetime"].dt.hour
    tablo["haftanin_gunu"] = tablo["datetime"].dt.dayofweek

    # Hedef: (t, t+24 saat] aralığında en az bir arıza var mı.
    # Arıza sayısının kümülatif toplamından ileriye bakılır; t anındaki arıza
    # kendi satırını pozitif yapmaz.
    ariza_sayim = _saatlik_sayim(arizalar, "failure")
    ariza_sayim["ariza"] = ariza_sayim.drop(columns=["machineID", "datetime"]).sum(axis=1)
    ariza_sayim = ariza_sayim[["machineID", "datetime", "ariza"]]
    ariza = tablo[KIMLIK_SUTUNLARI].merge(ariza_sayim, on=KIMLIK_SUTUNLARI, how="left")
    ariza["ariza"] = ariza["ariza"].fillna(0)
    kum = ariza.groupby("machineID", sort=False)["ariza"].cumsum()
    kum_ileri = kum.groupby(tablo["machineID"], sort=False).shift(-UFUK_SAAT)
    tablo[HEDEF] = np.where(kum_ileri.isna(), np.nan, (kum_ileri - kum) > 0)

    # Her makinenin son 24 saati atılır: etiketin tamamı gözlenemiyor
    tablo = tablo[tablo[HEDEF].notna()].copy()
    tablo[HEDEF] = tablo[HEDEF].astype("int8")

    sutunlar = KIMLIK_SUTUNLARI + TUM_OZNITELIKLER + [HEDEF]
    return tablo[sutunlar].reset_index(drop=True)


def veriyi_hazirla(veri_klasoru=VERI_KLASORU, cikti=ISLENMIS_DOSYA):
    """Ham dosyaları okuyup tabloyu üretir ve parquet olarak yazar."""
    tablo = makine_saat_tablosu(*ham_veriyi_yukle(veri_klasoru))
    cikti = Path(cikti)
    cikti.parent.mkdir(parents=True, exist_ok=True)
    tablo.to_parquet(cikti, index=False)
    return tablo


def islenmis_veriyi_yukle(yol=ISLENMIS_DOSYA):
    """İşlenmiş tabloyu yükler; dosya yoksa önce üretir."""
    yol = Path(yol)
    if not yol.exists():
        veriyi_hazirla(cikti=yol)
    return pd.read_parquet(yol)


def ozet_yazdir(tablo):
    pozitif = int(tablo[HEDEF].sum())
    print(f"Satır sayısı: {len(tablo):,}  Sütun sayısı: {tablo.shape[1]}")
    print(f"Pozitif sınıf: {pozitif:,} (oran: %{100 * pozitif / len(tablo):.2f})")
    eksik = tablo.isna().mean()
    eksik = eksik[eksik > 0]
    if len(eksik):
        print("Eksik değer oranları:")
        for ad, oran in eksik.items():
            print(f"  {ad}: %{100 * oran:.2f}")


if __name__ == "__main__":
    sonuc = veriyi_hazirla()
    print(f"Yazıldı: {ISLENMIS_DOSYA.relative_to(KOK)}")
    ozet_yazdir(sonuc)
