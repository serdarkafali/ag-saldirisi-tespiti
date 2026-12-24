# Çoklu Görüntü Dönüşümü ve Adaptif Füzyon ile Ağ Saldırısı Tespiti

**Network Intrusion Detection Using Multi-Representation Image Transformation and Adaptive Feature Fusion**

BMT426 Görüntü İşleme dersi dönem sonu projesi (Proje 1b) · Gazi Üniversitesi Teknoloji Fakültesi, Bilgisayar Mühendisliği · 2026-2027 Güz

Hazırlayan: **Serdar Kafalı**

📄 **Proje raporu:** [rapor/BMT426_Proje1b_Rapor.pdf](rapor/BMT426_Proje1b_Rapor.pdf) (Word hali: [rapor/BMT426_Proje1b_Rapor.docx](rapor/BMT426_Proje1b_Rapor.docx))

---

## Proje ne yapıyor?

Ağ trafiği akışları (CICIDS2017) 32 akışlık zaman sıralı pencerelere bölünür. Her pencere üç farklı **32×32 görüntüye** dönüştürülür:

| Temsil | Ne gösterir |
|---|---|
| **RGB** | Satırlar akışlar; kırmızı kanal paket boyutu/hacim, yeşil kanal zamansal, mavi kanal protokol/bağlantı özellikleri |
| **GAF** (Gramian Angular Field) | Zaman serisindeki değerlerin birbirleriyle açısal ilişkisi |
| **RP** (Recurrence Plot) | Pencere içinde benzer değerlerin tekrar ettiği anlar |

Her görüntü türü için ayrı bir **ResNet18** kolu eğitilir ve kolların çıktıları üç yöntemle birleştirilir: **Concatenation**, **Equal Weight** ve önerilen **Adaptive Fusion** (her trafik örneği için kol ağırlıklarını küçük bir sinir ağı öğrenir). Sonuçlar **LightGBM** ve **CatBoost** ile, aynı pencereler ve aynı veri bölümleri üzerinde karşılaştırılır. Görevler: ikili (Normal / Saldırı) ve 7 sınıflı (Normal, Botnet, Brute Force, DDoS, DoS, PortScan, Web Attack).

![İş akışı](gorseller/is_akisi.png)

<details>
<summary>Gerçek pencerelerden örnek görüntüler (her sınıftan bir pencere)</summary>

![Örnek görüntüler](gorseller/ornek_goruntuler.png)

</details>

## Sonuçlar

Test kümesi: 3.370 pencere. Ana koşu, model tohumu 42.

| Yöntem | Çok sınıflı Accuracy | Çok sınıflı Macro F1 | İkili Macro F1 |
|---|---|---|---|
| LightGBM | 0,9905 | 0,8456 | 0,9929 |
| CatBoost | 0,9908 | 0,8450 | 0,9932 |
| RGB + ResNet18 | 0,9955 | 0,8428 | 0,9987 |
| GAF + ResNet18 | 0,9947 | 0,8472 | 0,9981 |
| RP + ResNet18 | 0,9353 | 0,7980 | 0,9600 |
| Concatenation Fusion | 0,9958 | 0,8467 | 0,9968 |
| Equal Weight Fusion | 0,9908 | 0,7996 | 1,0000 |
| **Adaptive Fusion** | **0,9979** | **0,9847** | 0,9977 |

**Sonuçlar üç farklı model tohumuyla (42, 7, 123) tekrarlandı.** Çok sınıflı Macro F1, ortalama ± standart sapma:

| RGB | Concatenation | Equal Weight | Adaptive | LightGBM | CatBoost |
|---|---|---|---|---|---|
| 0,844 ± 0,004 | 0,844 ± 0,013 | 0,833 ± 0,029 | 0,849 ± 0,127 | 0,846 ± 0,000 | 0,847 ± 0,004 |

### Bulgular

- Adaptive Fusion'ın ana koşudaki 0,9847'lik değeri, testteki **9 Botnet penceresinin tamamını bulmasından** geliyor ve diğer tohumlarda tekrarlanmadı. Çoklu görüntü füzyonunun tek görüntüye ve klasik yöntemlere göre **tutarlı** bir Macro F1 kazancı gösterilemedi.
- Görüntü tabanlı modeller Accuracy'de küçük bir avantaj sağladı (%99,55'e karşı %99,05; hata oranı yaklaşık yarıya iniyor).
- DDoS, DoS, Brute Force ve PortScan neredeyse hatasız ayrılıyor. **Botnet** 44 çok sınıflı koşunun yalnızca 3'ünde bulundu. Sınıf ağırlıklı kayıp, 70 özelliğin tamamı ve akış düzeyi model de denendi; Botnet hiçbiriyle güvenilir biçimde yakalanamadı.
- Üç dönüşüm ve üç kol, işlem maliyetini yaklaşık 3 kat (eğitim ve tahmin) artırıyor.
- Veri bölme yapısı ve olası bilgi sızıntısı ayrıca analiz edildi; sınırlılıklar raporun 3.8 ve 5. bölümlerinde sayılarla verildi.

![Füzyon ağırlıkları](gorseller/fuzyon_agirliklari.png)

## Depo yapısı

```
├── rapor/                     Proje raporu (PDF ve Word)
├── defterler/                 Google Colab defterleri, çalıştırıldıkları çıktılarla birlikte
├── python/                    Aynı kodların düz Python (.py) hali
├── cikti_tam_taslak/          Ana koşu: 35 deney
├── cikti_tam_taslak_C1/       GAF/RP tek özellik (C=1) karşılaştırması
├── cikti_kanit/               3 model tohumuyla tekrar, sızıntı ve pencere süresi analizleri
├── cikti_ek_agirlikli/        Sınıf ağırlıklı kayıp denemesi
├── cikti_sizinti_analizi/     Flow ID grupları, ortak akışların zaman farkı
├── cikti_botnet_teshis/       Botnet teşhisi (LightGBM)
├── gorseller/                 README görselleri
└── requirements.txt
```

Her `cikti_*` klasöründe:
- `sonuclar/*.json`: deney başına tüm metrikler (Accuracy, Precision, Recall, F1, Macro F1, FPR), karışıklık matrisi, epoch geçmişi, süreler, füzyon ağırlıkları
- `tablolar/`: rapor tabloları (CSV), `T5_ortam.json` (donanım ve yazılım sürümleri), `T6_ayarlar.json` (o koşunun tüm ayarları)
- `sekiller/`: karışıklık matrisleri ve rapor şekilleri

Pencere listesi (22.479 pencere; kimlik, dosya, etiket, zaman, sınıf, eğitim/doğrulama/test kümesi): [`cikti_tam_taslak/tablolar/pencere_listesi.csv`](cikti_tam_taslak/tablolar/pencere_listesi.csv)

## Nasıl çalıştırılır?

1. **Veri:** [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) sayfasından *GeneratedLabelledFlows* (zaman damgalı) 8 CSV dosyasını indirip Google Drive'da `BMT426/CICIDS2017/TrafficLabelling_` klasörüne koyun. Veri bu depoda yoktur.
2. **Ortam:** Google Colab, GPU olarak T4 seçin. Eksik paketleri defter kendisi kurar (sürümler `requirements.txt` dosyasında).
3. **Sıra:** `defterler/` içindeki defterleri bu sırayla çalıştırın. Her defter kendi `cikti_*` klasörüne yazar ve bitmiş deneyleri tekrar çalıştırmaz.

| Defter | Ne yapar | Model eğitim süresi (T4) |
|---|---|---|
| `BMT426_Proje1b_Tam_Taslak.ipynb` | Ana koşu: tüm yöntemler, ikili ve çok sınıflı | 180 dk |
| `BMT426_Proje1b_Tam_Taslak_C1.ipynb` | GAF/RP yalnızca Flow IAT Mean (C=1) | 148 dk |
| `BMT426_Proje1b_Kanit.ipynb` | Model tohumu 7 ve 123 ile tekrar | 109 dk |
| `BMT426_Proje1b_Ek_Agirlikli.ipynb` | Sınıf ağırlıklı kayıp | 71 dk |
| `BMT426_Proje1b_Sizinti_Analizi.ipynb` | Sızıntı yapısı analizi | eğitim yok |
| `BMT426_Proje1b_Botnet_Teshis.ipynb` | Botnet teşhisi | eğitim yok |

Veri bölme tohumu 42 sabit tutulmalıdır; her defter pencere ve bölme listesinin ana koşuyla birebir aynı olduğunu kendisi doğrular.

## Kullanılan teknolojiler

Python 3.13 · PyTorch 2.14 / torchvision · scikit-learn · LightGBM · CatBoost · XGBoost · NumPy · pandas · Matplotlib · Google Colab (NVIDIA T4)
