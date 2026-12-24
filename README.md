# BMT426 Görüntü İşleme – Proje 1b

**Çoklu Görüntü Dönüşümü ve Adaptif Özellik Füzyonu ile Ağ Saldırılarının Tespit Edilmesi**
(CICIDS2017 + ResNet18; RGB / GAF / RP görüntüleri; Concatenation, Equal Weight ve Adaptive füzyon; LightGBM ve CatBoost ile karşılaştırma)

Hazırlayan: Serdar Kafalı (23181616773)

## Veri
CICIDS2017 *GeneratedLabelledFlows* (Timestamp içeren sürüm, 8 CSV): https://www.unb.ca/cic/datasets/ids-2017.html
CSV dosyalarını Google Drive'da `BMT426/CICIDS2017/TrafficLabelling_` klasörüne koyun. Veri bu depoda yoktur.

## Depo yapısı

| Klasör | İçerik |
|---|---|
| `defterler/` | Google Colab defterleri, **çalıştırıldıkları çıktılarla birlikte** |
| `python/` | Aynı kodların düz Python (.py) hali, defterlerden birebir çıkarıldı |
| `cikti_tam_taslak/` | **Ana koşu** (taslağa tam uyumlu): 35 deney sonucu, rapor tabloları, şekiller |
| `cikti_tam_taslak_C1/` | GAF/RP tek özellikli (C=1) karşılaştırma |
| `cikti_kanit/` | 3 model tohumuyla tekrar (42, 7, 123), sızıntı ve pencere süresi analizleri |
| `cikti_ek_agirlikli/` | Sınıf ağırlıklı kayıp denemesi |
| `cikti_sizinti_analizi/` | Flow ID grupları ve ortak akışların zaman farkı |
| `cikti_botnet_teshis/` | Botnet neden yakalanamıyor (LightGBM teşhisi) |

Her çıktı klasöründe:
- `sonuclar/*.json`: deney başına tüm metrikler (Accuracy, Precision, Recall, F1, Macro F1, FPR), karışıklık matrisi, epoch geçmişi, süreler, füzyon ağırlıkları
- `tablolar/`: rapor tabloları (CSV), `T5_ortam.json` (donanım/yazılım sürümleri), `T6_ayarlar.json` (o koşunun tüm ayarları)
- `sekiller/`: karışıklık matrisleri (`cm__*.png`, JSON'daki `cm` alanından çizildi) ve ana koşunun rapor şekilleri

Rapor ekleri için:
- **Veri bölme listesi ve pencere etiketleri:** `cikti_tam_taslak/tablolar/pencere_listesi.csv` (22.479 pencere; wid, dosya, etiket, başlangıç zamanı, sınıf, küme)
- **Gerçek görüntüler:** `cikti_tam_taslak/sekiller/S10_ornek_goruntuler.png`
- **Eğitim ayarları:** `cikti_*/tablolar/T6_ayarlar.json`
- **Tüm rapor tabloları tek dosyada:** `cikti_tam_taslak/tablolar/rapor_tablolari.xlsx`

## Defterler (Google Colab, T4 GPU)
Her defter ayrı bir çıktı klasörüne yazar, sonuçlar birbirine karışmaz. Bitmiş deneyler tekrar çalıştırılınca atlanır. Her defter, pencere ve bölme listesinin ana koşuyla birebir aynı olduğunu kendisi doğrular.

| Defter | Ne yapar | Toplam model eğitim süresi (T4) |
|---|---|---|
| `BMT426_Proje1b_Tam_Taslak.ipynb` | Ana koşu: ikili + çok sınıflı, ResNet18 + basit CNN, LightGBM/CatBoost (+ RF/XGBoost), kol çıkarma, füzyon ağırlıkları, süreler | 180 dk |
| `BMT426_Proje1b_Tam_Taslak_C1.ipynb` | GAF/RP yalnızca Flow IAT Mean (C=1) | 148 dk |
| `BMT426_Proje1b_Kanit.ipynb` | Model tohumu 7 ve 123 ile tekrar; sızıntı dilimleri, pencere süreleri | 109 dk |
| `BMT426_Proje1b_Ek_Agirlikli.ipynb` | Sınıf ağırlıklı kayıp (tohum 42 ve 7) | 71 dk |
| `BMT426_Proje1b_Sizinti_Analizi.ipynb` | Flow ID grupları, ortak akış zaman farkı (eğitim yok) | sinir ağı eğitimi yok |
| `BMT426_Proje1b_Botnet_Teshis.ipynb` | Botnet teşhisi: 12 / 70 özellik, pencere / akış düzeyi | sinir ağı eğitimi yok |

Süreye veri okuma ve görüntü üretimi dahil değildir. Önerilen sıra: Tam_Taslak → C1 → Kanit → Ek_Agirlikli → Sizinti_Analizi → Botnet_Teshis.
Veri bölme tohumu 42 sabit tutulmalıdır (aynı pencereler ve bölümler için).

## Kısa sonuç
Ana koşuda adaptif füzyon çok sınıflı Macro F1 = 0,9847 verdi. Ancak bu yalnızca 9 Botnet test penceresinin bulunmasından geldi ve 3 tohumda tekrarlanmadı (0,849 ± 0,127; RGB 0,844 ± 0,004; LightGBM 0,846). 44 çok sınıflı koşunun yalnızca 3'ünde Botnet bulundu. İkili görevde RP dışındaki ResNet18 modelleri ve LightGBM/CatBoost Macro F1 ≥ 0,992. Ayrıntılar ve sınırlılıklar proje raporundadır.
