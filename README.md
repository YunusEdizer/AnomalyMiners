# AnomalyMiners

Veri Madenciliği (FET445) final projesi: makine arızası tahmini.

## Araştırma sorusu

Hangi makineler önümüzdeki 24 saat içinde arıza yapacak? Sorunu, her makine-saat için "sonraki 24 saatte en az bir arıza olacak mı?" sorusunu yanıtlayan ikili bir sınıflandırma problemi olarak ele alıyoruz. Öznitelikler yalnızca o ana kadarki sensör, hata ve bakım bilgisinden üretilir; gelecekteki bilgi kullanılmaz.

## Ekip

- Yunus Emre Edizer - 23040301042
- Hamza Hakverir - 23040301096
- Neslihan Usta - 23040301048

## Sunum videosu

YouTube: https://youtu.be/Ml_0wx2SjPY (aynı video depo kökünde `YunusEmreEdizer_23040301042_AnomalyMiners_FET445_Presentation.mp4` adıyla bulunur). Slaytlar: `YunusEmreEdizer_23040301042_AnomalyMiners_FET445_Presentation.pptx`.

## Veri seti

Microsoft Azure Predictive Maintenance, Kaggle: https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance

Veri seti sentetiktir (gerçek makinelerden toplanmamıştır). Kaggle sayfasında lisans "Unknown" olarak görünür. Kullanılan beş ham CSV dosyası depodaki `data/` klasöründedir; ayrıca indirmek gerekmez.

Veriyi kaynağından almak isterseniz:

1. Yukarıdaki Kaggle sayfasından veri setini indirin.
2. Aşağıdaki beş dosyayı depodaki `data/` klasörünün içine koyun (var olanların üzerine):
   - `PdM_telemetry.csv`
   - `PdM_errors.csv`
   - `PdM_maint.csv`
   - `PdM_failures.csv`
   - `PdM_machines.csv`

## Kurulum

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Komutlar Windows içindir; Linux/macOS'ta etkinleştirme komutu `source .venv/bin/activate` olur.

## Çalıştırma sırası

1. Ortak veri hazırlama:

   ```
   python -m src.veri_hazirlama
   ```

   `data/` içindeki CSV dosyalarını okur, makine-saat düzeyinde tek bir tablo üretir ve `data/islenmis/makine_saat.parquet` olarak yazar. Ardından satır ve sütun sayısını, pozitif sınıf sayısını ve oranını, eksik değer içeren sütunları yazdırır.

   Tabloda her satır bir makinenin bir saatine karşılık gelir. 33 öznitelik vardır: ham sensörler (volt, rotate, pressure, vibration), her sensör için 3 ve 24 saatlik geriye bakan ortalama ve standart sapma, son 24 saatteki hata bayrakları, bileşenlerin son bakımından beri geçen gün, makine modeli ve yaşı, saat ve haftanın günü. Hedef sütun `failure_24h`'dır. Her makinenin son 24 saati, etiketi tam gözlenemediği için tablodan çıkarılır. Pencere dolmadan önceki satırlar ve bakım kaydı olmayan bileşenler eksik (NaN) bırakılır; doldurma bu katmanda yapılmaz.

   Not defterlerinden `src.veri_hazirlama.islenmis_veriyi_yukle()` ile tablo yüklenebilir; parquet dosyası yoksa önce üretilir.

2. Not defterleri. Hepsi depo kökünden çalışır (`jupyter notebook` komutunu depo kökünde verin). İlk üçü veriyi tanıtır, sonraki üçü modelleri kurar; modelleme defterleri birbirinden bağımsızdır ve herhangi bir sırayla çalıştırılabilir. 7. satırdaki ek deney defteri, 4. defterin `sonuclar/` altına yazdığı parametreleri ve tabloyu okuduğu için ondan sonra çalıştırılır. Son satırdaki denetimsiz analiz defteri de 4. ve 7. defterlerin tablolarını okur; ikisinden sonra çalıştırılır.

   | Sıra | Not defteri | İçerik |
   |---|---|---|
   | 1 | `YunusEmreEdizer_23040301042_AnomalyMiners_FET445_1.ipynb` | Veri setinin tanıtımı, veri sözlüğü, tabloların birleştirilmesi, ortak bölme |
   | 2 | `HamzaHakverir_23040301096_AnomalyMiners_FET445_1.ipynb` | Öznitelik türetme ve sızıntı kontrolleri |
   | 3 | `NeslihanUsta_23040301048_AnomalyMiners_FET445_1.ipynb` | Keşifsel veri analizi (yalnızca eğitim dönemi) |
   | 4 | `YunusEmreEdizer_23040301042_AnomalyMiners_FET445_2.ipynb` | Gömülü seçim (L1); lojistik regresyon, karar ağacı, rastgele orman, gradyan artırma |
   | 5 | `HamzaHakverir_23040301096_AnomalyMiners_FET445_2.ipynb` | Filtre seçimi (karşılıklı bilgi); karar ağacı, naive Bayes, extra trees, AdaBoost |
   | 6 | `NeslihanUsta_23040301048_AnomalyMiners_FET445_2.ipynb` | PCA; k-NN, lojistik regresyon, bagging, voting |
   | 7 | `YunusEmreEdizer_23040301042_AnomalyMiners_FET445_3.ipynb` | Ek deney: skorun kaynağı (ham kayıtların zamanlaması, veri başlangıcının etkisi, öznitelik grubu çıkarma); 4. defterden sonra çalışır, onun çıktısını okur |
   | 8 | `YunusEmreEdizer_23040301042_AnomalyMiners_FET445_4.ipynb` | Ek denetimsiz analizler: k-means ile makine grupları, Apriori ile hata → arıza kuralları, Isolation Forest ve LOF ile etiketsiz anomali tespiti; 4. ve 7. defterlerden sonra çalışır, onların çıktısını okur |

   Defterler tabloları ve şekilleri `sonuclar/` klasörüne yazar (karşılaştırma tabloları CSV, şekiller `sonuclar/sekiller/` altında PNG).

Testleri çalıştırmak için (gerçek veri gerekmez):

```
python -m pytest
```

## Ortak değerlendirme protokolü

Üç ekip üyesi de aynı protokolü `src/protokol.py` üzerinden kullanır. Veri zamana göre bölünür: 1 Ekim 2015 ve sonrası test, öncesi eğitim kümesidir; etiket 24 saat ileriye baktığı için eğitimin son 24 saati (test sınırından önceki) atılır. Eğitim içinde 5 katlı genişleyen pencereli çapraz doğrulama kullanılır: eğitim dönemi 6 eşit süreli bloğa bölünür, her katta önceki bloklar eğitim, sonraki blok doğrulama olur ve doğrulamadan önceki son 24 saat eğitimden çıkarılır. Ölçütler PR-AUC (birincil ölçüt), ROC-AUC, duyarlılık ve F1'dir; sonuçlar ÇD ortalaması ± standart sapma olarak verilir. Doldurma, ölçekleme, kodlama, öznitelik seçimi ve alt örnekleme (azınlık/çoğunluk oranı 0,2) boru hattının içinde ve yalnızca eğitim katında öğrenilir. Rastgelelik gerektiren her yerde tohum 42'dir; test kümesi en sonda yalnızca seçilen modeller için bir kez kullanılır.

## Klasör yapısı

```
AnomalyMiners/
  data/                      beş ham CSV dosyası; islenmis/ çıktısı çalıştırınca üretilir (depoda yok)
  src/
    veri_hazirlama.py        veri yükleme ve makine-saat tablosu
    protokol.py              ortak bölme, ÇD katları, boru hattı ve değerlendirme
  tests/
    test_veri_hazirlama.py   veri hazırlama testleri
    test_protokol.py         değerlendirme protokolü testleri
  <AdSoyad>_<No>_AnomalyMiners_FET445_<N>.ipynb   not defterleri (üye başına iki tane)
  YunusEmreEdizer_23040301042_AnomalyMiners_FET445_3.ipynb   ek deney defteri (skorun kaynağı)
  YunusEmreEdizer_23040301042_AnomalyMiners_FET445_4.ipynb   ek denetimsiz analiz defteri (kümeleme, birliktelik kuralları, anomali tespiti)
  sonuclar/                  defterlerin yazdığı tablolar ve şekiller
  rapor/
    AnomalyMiners_FET445_ProjectReport.docx       raporun Word kaynağı
  YunusEmreEdizer_23040301042_AnomalyMiners_FET445_ProjectReport.pdf   proje raporu
  YunusEmreEdizer_23040301042_AnomalyMiners_FET445_Presentation.mp4    sunum videosu
  YunusEmreEdizer_23040301042_AnomalyMiners_FET445_Presentation.pptx   sunum slaytları
  AnomalyMiners_FET445_ProjectOutline.pdf         proje önerisi
  requirements.txt
  README.md
```
