# BMT426 Görüntü İşleme – Proje 1b

**Çoklu Görüntü Dönüşümü ve Adaptif Özellik Füzyonu ile Ağ Saldırılarının Tespit Edilmesi**
(CICIDS2017 + ResNet18; RGB / GAF / RP görüntüleri; Concatenation, Equal Weight ve Adaptive füzyon; LightGBM ve CatBoost ile karşılaştırma)

Hazırlayan: Serdar Kafalı (23181616773)

## Veri
CICIDS2017 *GeneratedLabelledFlows* (8 CSV): https://www.unb.ca/cic/datasets/ids-2017.html
CSV dosyalarını Google Drive'da `BMT426/CICIDS2017/TrafficLabelling_` klasörüne koyun. Veri bu depoda yoktur.

## Defterler (Google Colab, T4 GPU)
Her defter ayrı bir çıktı klasörüne yazar, sonuçlar birbirine karışmaz. Bitmiş deneyler tekrar çalıştırılınca atlanır.

| Defter | Ne yapar | Çıktı klasörü |
|---|---|---|
| `defterler/BMT426_Proje1b_Tam_Taslak.ipynb` | **Ana koşu**: taslağa tam uyumlu tüm deneyler (ikili + çok sınıflı, ResNet18 + basit CNN, LightGBM/CatBoost, kol çıkarma, füzyon ağırlıkları, süreler) | `cikti_tam_taslak` |
| `defterler/BMT426_Proje1b_Tam_Taslak_C1.ipynb` | GAF/RP için tek özellikli (C=1) karşılaştırma | `cikti_tam_taslak_C1` |
| `defterler/BMT426_Proje1b_Kanit.ipynb` | 3 model tohumuyla tekrar (42, 7, 123) ve sızıntı/zaman analizleri | `cikti_kanit` |
| `defterler/BMT426_Proje1b_Ek_Agirlikli.ipynb` | Sınıf ağırlıklı kayıp denemesi | `cikti_ek_agirlikli` |
| `defterler/BMT426_Proje1b_Sizinti_Analizi.ipynb` | Flow ID grupları ve ortak akışların zaman farkı (eğitim yok) | `cikti_sizinti_analizi` |
| `defterler/BMT426_Proje1b_Botnet_Teshis.ipynb` | Botnet neden yakalanamıyor (LightGBM teşhisi, eğitim yok) | `cikti_botnet_teshis` |

Önerilen sıra: Tam_Taslak → C1 → Kanit → Ek_Agirlikli → Sizinti_Analizi → Botnet_Teshis.
Veri bölme tohumu 42 sabit tutulmalıdır (aynı pencereler ve bölümler için).

## Ekler (rapordaki ek listeler)
- `sonuclar/pencere_listesi.csv`: her pencerenin kimliği (wid), sınıfı, dosyası, başlangıç zamanı ve kümesi (eğitim/doğrulama/test)
- `sonuclar/rapor_tablolari.xlsx`: ana koşunun tüm rapor tabloları
- `sekiller/`: gerçek örnek görüntüler, füzyon ağırlıkları, eğitim eğrisi, karışıklık matrisleri
- Eğitim ayarları: her defterin başındaki `AYAR` sözlüğü

## Kısa sonuç
Ana koşuda adaptif füzyon çok sınıflı Macro F1 = 0,9847 verdi, fakat bu yalnızca 9 Botnet test penceresinin bulunmasından geldi ve 3 tohumda tekrarlanmadı (0,849 ± 0,127; RGB 0,844 ± 0,004; LightGBM 0,846). Ayrıntılar proje raporundadır.
