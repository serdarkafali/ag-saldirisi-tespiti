# %% [markdown]
# # BMT426 – Proje 1b: **Kanıt koşusu (tohum tekrarı + sızıntı + pencere süresi analizi)**
# Bu defter ana koşuyu (`cikti_tam_taslak`) **değiştirmez**; raporun "Sınırlılıklar" bölümündeki üç iddiayı sayılarla desteklemek içindir. Sonuçlar `BMT426/cikti_kanit` klasörüne yazılır.
#
# **Ne yapar:**
# 1. **Tohum tekrarı:** Çok sınıflı görevde ResNet18 için RGB, Concatenation, Equal Weight, Adaptive ve LightGBM, CatBoost modellerini **tohum 7 ve 123** ile tekrar eğitir. Tohum 42 sonuçları ana koşudan okunur. Böylece her yöntem için 3 koşu → ortalama ± standart sapma. Amaç: Adaptive'in Botnet'i yakalaması şansa mı bağlı?
# 2. **Sızıntı analizi:** Her test penceresinin akışlarının yüzde kaçı eğitimde de görülmüş? Başarı bu orana göre nasıl değişiyor (K3, K4)?
# 3. **Pencere süresi:** `sinif_ici` pencereler gerçekte kaç dakikalık trafik kapsıyor (K5)?
#
# **Değişmeyenler:** Pencereler, bölme, özellikler ve eğitim ayarları ana koşuyla aynıdır (defter bunu `pencere_listesi.csv` ile doğrular). Sadece **model tohumu** değişir.
# **Süre:** T4 ile yaklaşık 2 saat. Kesilirse tekrar çalıştırın, biten deneyler atlanır. Son hücre sonuçları tablolara dökmek için en sonda çalışır.
#
# ---
# # BMT426 Görüntü İşleme – Proje 1b
# ## Çoklu Görüntü Dönüşümü ve Adaptif Özellik Füzyonu ile Ağ Saldırılarının Tespiti
# **Veri seti:** CICIDS2017 (GeneratedLabelledFlows)  ·  **Ana model:** ResNet18  ·  **Ek karşılaştırma:** Basit CNN (taslak 1a)
#
# Bu notebook baştan sona şunları yapar:
# 1. CSV dosyalarını okur, temizler (eksik/sonsuz değer, tekrar eden satır, gereksiz sütun).
# 2. Akışları zaman sırasına dizer ve **32 akışlık pencerelere** böler.
# 3. Pencereleri **%70 eğitim / %15 doğrulama / %15 test** olarak böler (komşu kayıtlar farklı kümelere sızmasın diye zamana göre).
# 4. Her pencereden **RGB, GAF ve RP** resmi üretir (32×32).
# 5. Basit CNN ve ResNet18 ile **tekli modelleri** ve **3 füzyon yöntemini** (Concatenation, Equal Weight, Adaptive) eğitir.
# 6. LightGBM ve CatBoost (taslak 1b) ile karşılaştırır; ek olarak Random Forest ve XGBoost da çalıştırılabilir. **Kol çıkarma (ablation)** deneyini yapar.
# 7. Rapordaki tabloları ve şekilleri `cikti/` klasörüne kaydeder.
#
# **Çalıştırmadan önce:** Colab'da `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU` seçin.
#
# **Kaldığı yerden devam:** Her deneyin sonucu Drive'a kaydedilir. Colab bağlantısı koparsa notebook'u baştan çalıştırın, biten deneyler atlanır.

# %% [markdown]
# ## 0. Kurulum ve ayarlar
# `AYAR` sözlüğü projedeki tüm ayarları tek yerde tutuyor. Değiştirmeniz gereken tek zorunlu satır **`VERI_KLASORU`**: CICIDS2017 CSV dosyalarının bulunduğu klasör.

# %%
import os, sys, json, time, glob, math, random, warnings
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

def paketi_getir(pip_adi, modul):
    """Bu fonksiyon bir paketi içe aktarır; kurulu değilse pip ile kurup tekrar dener (örn. Colab'da catboost)."""
    import importlib, subprocess
    try:
        return importlib.import_module(modul)
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pip_adi], check=False)
        try:
            return importlib.import_module(modul)
        except ImportError:
            return None
lightgbm = paketi_getir('lightgbm', 'lightgbm')
catboost = paketi_getir('catboost', 'catboost')
warnings.filterwarnings('ignore')

COLAB = 'google.colab' in sys.modules
if COLAB:
    from google.colab import drive
    drive.mount('/content/drive')

AYAR = dict(
    VERI_KLASORU='/content/drive/MyDrive/BMT426/CICIDS2017/TrafficLabelling_',  # CSV'lerin olduğu klasör
    CIKTI_KLASORU='/content/drive/MyDrive/BMT426/cikti_kanit',                       # sonuçların yazılacağı klasör
    PENCERE=32,                     # bir penceredeki akış sayısı (taslak: 32)
    PENCERE_MODU='sinif_ici',        # 'ham_akis' veya 'sinif_ici' (aşağıda açıklandı)
    SINIF_BASINA_MAKS_PENCERE=8000, # Colab süresine sığmak için her sınıftan en fazla bu kadar pencere
    MIN_PENCERE=30,                 # bundan az penceresi olan sınıf çok sınıflı deneyde 'Diğer'e katılır
    ORAN=(0.70, 0.15, 0.15),        # eğitim / doğrulama / test
    # TAM TASLAK: RGB, GAF, RP ve LightGBM/CatBoost AYNI 12 özelliği kullanır (taslak: "ortak özellik kümesi esas alınmalıdır")
    ORTAK_OZELLIKLER={
        'R': ['Total Length of Fwd Packets', 'Total Length of Bwd Packets', 'Packet Length Mean', 'Average Packet Size'],   # paket boyutu ve trafik hacmi
        'G': ['Flow Duration', 'Flow IAT Mean', 'Flow IAT Std', 'Flow Packets/s'],                                         # zamansal özellikler
        'B': ['Destination Port', 'SYN Flag Count', 'ACK Flag Count', 'Init_Win_bytes_forward'],                           # protokol ve bağlantı
    },
    RP_EPS_ADAYLARI=[0.05, 0.10, 0.20, 0.30],  # RP eşiği doğrulama kümesinde bunlar arasından seçilir
    RP_EPS=0.05,                    # elle vermek isterseniz örn. 0.1 yazın (o zaman arama yapılmaz)
    GAF_RP_OZELLIKLERI=None,        # None → GAF/RP ortak 12 özelliğin hepsini kullanır (C=12). ['Flow IAT Mean'] gibi tek özellik verilirse C=1 olur
    BATCH=32, EPOCH=30, LR=1e-3, SABIR=None,   # taslak 2.2: batch 32, 30 epoch, Adam, lr 0,001. SABIR=None → erken durdurma YOK, 30 epoch'un hepsi eğitilir
    SINIF_AGIRLIKLI_KAYIP=False,    # taslak: sade Cross-Entropy (sınıf ağırlığı yok)
    OMURGALAR=['resnet18'],  # 'cnn' = taslak 1a, 'resnet18' = taslak 1b
    GOREVLER=['coklu'],    # ikili: Normal/Saldırı, coklu: saldırı türleri
    SADECE=['coklu__resnet18__RGB', 'coklu__resnet18__Concatenation', 'coklu__resnet18__Equal', 'coklu__resnet18__Adaptive_Fusion', 'coklu__klasik__LightGBM', 'coklu__klasik__CatBoost'],                    # grup içinde iş bölmek için örn. ['ikili__cnn'] → sadece adında bu geçen deneyler
    REFERANS_PENCERE_LISTESI='/content/drive/MyDrive/BMT426/cikti_sinif_ici/tablolar/pencere_listesi.csv',  # ana koşunun pencere_listesi.csv yolu: verilirse bölmenin birebir aynı olduğu doğrulanır
    TOHUM=42,                       # veri örnekleme/bölme tohumu: DEĞİŞTİRMEYİN (pencereler ana koşuyla aynı kalsın)
    MODEL_TOHUMLARI=[7, 123],       # KANIT KOŞUSU: modeller bu tohumlarla tekrar eğitilir (ana koşu tohum 42'ydi)
    MODEL_TOHUMU=None,              # (döngü içinde otomatik atanır)
    ANA_SONUC_KLASORU='/content/drive/MyDrive/BMT426/cikti_tam_taslak/sonuclar',  # tohum 42 sonuçlarının olduğu klasör (sadece okunur)
)
AYAR.update(json.loads(os.environ.get('BMT_AYAR', '{}')))  # (test için dışarıdan ayar verme)

def tohum_ayarla(t):
    """Bu fonksiyon rastgeleliği sabitler; aynı kodu tekrar çalıştırınca aynı sonucu almanızı sağlar."""
    random.seed(t); np.random.seed(t); torch.manual_seed(t); torch.cuda.manual_seed_all(t)
tohum_ayarla(AYAR['TOHUM'])

CIHAZ = 'cuda' if torch.cuda.is_available() else 'cpu'
CIKTI = AYAR['CIKTI_KLASORU']
for alt in ['', 'sonuclar', 'sekiller', 'tablolar', 'onbellek']:
    os.makedirs(os.path.join(CIKTI, alt), exist_ok=True)
print('Cihaz:', CIHAZ, '| PyTorch', torch.__version__, '| pandas', pd.__version__)

# Raporun 2.1 bölümü için donanım/yazılım bilgisi ve 2.2 için eğitim ayarları dosyaya kaydedilir
import platform, importlib.metadata as _md
def _surum(p):
    try: return _md.version(p)
    except Exception: return 'kurulu değil'
try:
    import psutil; _ram = round(psutil.virtual_memory().total / 1e9, 1)
except Exception:
    _ram = None
ORTAM = {'Python': platform.python_version(), 'İşletim sistemi': platform.platform(), 'CPU çekirdek sayısı': os.cpu_count(), 'RAM (GB)': _ram,
         'GPU': torch.cuda.get_device_name(0) if CIHAZ == 'cuda' else 'yok',
         'GPU belleği (GB)': round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if CIHAZ == 'cuda' else None,
         'CUDA (PyTorch)': torch.version.cuda, **{p: _surum(p) for p in ['torch', 'torchvision', 'numpy', 'pandas', 'scikit-learn', 'xgboost', 'lightgbm', 'catboost', 'matplotlib']}}
json.dump(ORTAM, open(f'{CIKTI}/tablolar/T5_ortam.json', 'w'), ensure_ascii=False, indent=1)
json.dump(AYAR, open(f'{CIKTI}/tablolar/T6_ayarlar.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(ORTAM, ensure_ascii=False))
if CIHAZ == 'cpu':
    print('UYARI: GPU yok. ResNet18 deneyleri çok yavaş olur. Colab\'da T4 GPU seçin.')

# %% [markdown]
# ## 1. Veriyi okuma
# **Veri nereden indirilir?** https://www.unb.ca/cic/datasets/ids-2017.html adresinden form doldurup **`GeneratedLabelledFlows.zip`** dosyasını indirin. Zip'i açınca çıkan `TrafficLabelling` klasörünü (8 adet `...pcap_ISCX.csv`) Drive'ınıza yükleyin.
#
# Bu sürüm taslağın istediği gibi **Timestamp, IP ve Flow ID** sütunlarını içeriyor. `MachineLearningCSV` sürümünde bu sütunlar yok, onu kullanmayın.
#
# **RAM'e dikkat:** Veri ~2,8 milyon satır. Hepsini birden okuyup sonra temizlemek Colab'ın 12 GB RAM'ini dolduruyor. Bu yüzden **her CSV ayrı ayrı okunup hemen temizleniyor**, sonra küçülmüş hâlleri birleştiriliyor.

# %% [markdown]
# ## 2. Veri okuma + ön işleme
# Taslağın 1.2 bölümündeki adımlar her dosyaya ayrı ayrı uygulanıyor:
# - **Etiket düzeltme:** CICIDS'te "Web Attack – Brute Force" gibi etiketlerde bozuk karakter var, düzeltiliyor. Ayrıntılı etiketler (DoS Hulk, DoS slowloris…) ana kategorilere toplanıyor.
# - **Zaman damgası:** Bazı dosyalarda saat 12'lik formatta ve AM/PM yok (öğleden sonra 1:30 → "1:30"). Veri 08:00–18:00 arasında toplandığı için saati 8'den küçük olanlara 12 saat ekleniyor.
# - **Sonsuz (inf) ve eksik (NaN) değerler:** Bu satırlar siliniyor.
# - **Tekrarlı kayıtlar:** Aynı dosyada, aynı zamanda, bütün özellikleri ve etiketi aynı olan satırlar siliniyor.
# - **Gereksiz özellikler:** Kimlik sütunları (Flow ID, IP, kaynak port) modele **girmiyor**. Pencereleme ve bölme dosya + zamana göre yapıldığı için okunmuyorlar bile, bu da RAM kazandırıyor. Zaman damgası sadece sıralama için kullanılıyor. Her yerde aynı değeri alan (sabit) sütunlar ve kopya sütun (`Fwd Header Length.1`) atılıyor.
# - Sayılar `float32` (yarı boyut) olarak tutuluyor.

# %%
OKUNMAYACAK = {'Source Port'}                       # sadece bu sütun hiç okunmaz
KIMLIK_KOLONLARI = ['AkisID', 'KaynakIP', 'HedefIP']   # Flow ID / IP'ler: gruplama ve sızıntı denetimi için saklanır, modele GİRMEZ
SEMA_KAYITLARI = []

def kategori_bul(etiket):
    """Bu fonksiyon ayrıntılı etiketi (örn. 'DoS Hulk') ana saldırı kategorisine (örn. 'DoS') çevirir."""
    e = etiket.upper()
    if e == 'BENIGN': return 'Normal'
    if e.startswith('DDOS'): return 'DDoS'
    if e.startswith('DOS'): return 'DoS'
    if 'PORTSCAN' in e: return 'PortScan'
    if e.startswith('BOT'): return 'Botnet'
    if 'PATATOR' in e: return 'Brute Force'
    if e.startswith('WEB ATTACK'): return 'Web Attack'
    return 'Diğer'   # Infiltration, Heartbleed

def zaman_cevir(seri):
    """Bu fonksiyon 'Timestamp' yazısını tarih-saate çevirir ve AM/PM eksikliğini düzeltir."""
    s = seri.astype(str).str.strip()
    try:
        z = pd.to_datetime(s, dayfirst=True, errors='coerce', format='mixed')
    except (TypeError, ValueError):
        z = pd.to_datetime(s, dayfirst=True, errors='coerce')
    return z.where(~(z.dt.hour < 8), z + pd.Timedelta(hours=12))

def dosya_oku_temizle(yol, rapor):
    """Bu fonksiyon tek bir CSV'yi okur, temizler ve küçük (float32) bir tablo olarak döndürür."""
    baslik = [str(c).strip() for c in pd.read_csv(yol, encoding='latin-1', nrows=0).columns]   # şema doğrulama (taslak 1.2)
    eksik = {'Flow ID', 'Source IP', 'Destination IP', 'Timestamp', 'Label'} - set(baslik)
    assert not eksik, f'{os.path.basename(yol)} dosyasında beklenen sütunlar yok: {eksik}. GeneratedLabelledFlows sürümünü kullandığınızdan emin olun.'
    SEMA_KAYITLARI.append({'Dosya': os.path.basename(yol), 'Sütun sayısı': len(baslik), 'Timestamp var': 'Timestamp' in baslik,
                           'Flow ID var': 'Flow ID' in baslik, 'Source IP var': 'Source IP' in baslik, 'Label var': 'Label' in baslik, 'Sütunlar': '|'.join(baslik)})
    df = pd.read_csv(yol, encoding='latin-1', low_memory=False,
                     usecols=lambda c: str(c).strip() not in OKUNMAYACAK)
    df.columns = [str(c).strip() for c in df.columns]
    for eski, yeni in [('Flow ID', 'AkisID'), ('Source IP', 'KaynakIP'), ('Destination IP', 'HedefIP')]:
        df[yeni] = pd.util.hash_array(df.pop(eski).astype(str).to_numpy())   # metin yerine 8 baytlık sayısal parmak izi (RAM tasarrufu)
    rapor['Ham satır'] += len(df); ham_n = len(df)
    df['SatirNo'] = np.arange(len(df), dtype=np.int32)

    df['Label'] = (df['Label'].astype(str).str.strip()
                   .str.replace(r'[^\x00-\x7F]+', '-', regex=True).str.replace(r'\s+', ' ', regex=True))
    n = len(df); df = df[~df['Label'].isin(['', 'nan'])]; rapor['Etiketi boş satır silindi'] += n - len(df)
    df['Zaman'] = zaman_cevir(df.pop('Timestamp'))
    n = len(df); df = df.dropna(subset=['Zaman']); rapor['Zamanı okunamayan satır silindi'] += n - len(df)

    ozellikler = [c for c in df.columns if c not in ['Label', 'Zaman', 'SatirNo'] + KIMLIK_KOLONLARI]
    for c in ozellikler:                                   # sütun sütun çevir (RAM dostu)
        df[c] = pd.to_numeric(df[c], errors='coerce').astype(np.float32)
    A = df[ozellikler].to_numpy()
    sonsuz = np.isinf(A).any(axis=1); bozuk = ~np.isfinite(A).all(axis=1); del A
    rapor['Sonsuz (inf) değer içeren satır'] += int(sonsuz.sum())
    rapor['Eksik/sonsuz değerli satır silindi'] += int(bozuk.sum())
    df = df[~bozuk]
    n = len(df); df = df.drop_duplicates(subset=ozellikler + ['Label', 'Zaman'])
    rapor['Tekrarlı satır silindi'] += n - len(df)

    df['Dosya'] = os.path.basename(yol)
    df['Dosya'] = df['Dosya'].astype('category'); df['Label'] = df['Label'].astype('category')
    print(f'{os.path.basename(yol):60s} {ham_n:>9,} → {len(df):>9,} satır')
    return df

def veriyi_hazirla(klasor):
    """Bu fonksiyon bütün CSV'leri tek tek okuyup temizler, birleştirir, sabit sütunları atar ve zamana göre sıralar."""
    yollar = sorted(glob.glob(os.path.join(klasor, '*.csv')))
    assert yollar, f'{klasor} içinde CSV bulunamadı. VERI_KLASORU ayarını kontrol edin.'
    anahtarlar = ['Ham satır', 'Etiketi boş satır silindi', 'Zamanı okunamayan satır silindi',
                  'Sonsuz (inf) değer içeren satır', 'Eksik/sonsuz değerli satır silindi', 'Tekrarlı satır silindi']
    rapor = {k: 0 for k in anahtarlar}
    parcalar = []
    for yol in yollar:
        parcalar.append(dosya_oku_temizle(yol, rapor)); gc.collect()
    df = pd.concat(parcalar, ignore_index=True); del parcalar; gc.collect()
    sema = pd.DataFrame(SEMA_KAYITLARI)                       # şema doğrulama sonucu (rapora eklenebilir)
    assert sema['Sütunlar'].nunique() == 1, 'Dosyaların sütun listeleri birbirinden farklı! Aynı sürümün 8 dosyasını kullandığınızdan emin olun.'
    sema.drop(columns='Sütunlar').to_csv(f'{CIKTI}/tablolar/T7_dosya_semasi.csv', index=False)
    rapor['Şema doğrulaması'] = f"{len(sema)} dosya, hepsinde {sema['Sütun sayısı'].iloc[0]} sütun; Timestamp, Flow ID, Source IP, Label mevcut"
    df['Dosya'] = df['Dosya'].astype(str).astype('category'); df['Label'] = df['Label'].astype(str)
    df['Kategori'] = df['Label'].map(kategori_bul)

    ozellikler = [c for c in df.columns if c not in ['Label', 'Kategori', 'Zaman', 'Dosya', 'SatirNo'] + KIMLIK_KOLONLARI]
    atilan = [c for c in ozellikler if c.endswith('.1')]                            # kopya sütun
    atilan += [c for c in ozellikler if c not in atilan and df[c].nunique() <= 1]    # sabit sütunlar
    df = df.drop(columns=atilan)
    ozellikler = [c for c in ozellikler if c not in atilan]
    rapor['Atılan sütunlar'] = ', '.join(atilan)
    rapor['Kalan özellik sayısı'] = len(ozellikler)
    rapor['Temiz satır'] = len(df)
    df = df.sort_values(['Dosya', 'Zaman', 'SatirNo'], kind='stable').reset_index(drop=True)
    return df, ozellikler, rapor

import gc
veri, OZELLIKLER, temizlik_raporu = veriyi_hazirla(AYAR['VERI_KLASORU'])
gc.collect()
for k, v in temizlik_raporu.items():
    print(f'{k:40s}: {v}')
print(f'Bellekteki tablo: {veri.memory_usage(deep=True).sum() / 1e9:.2f} GB')

etiket_tablosu = (veri.groupby(['Kategori', 'Label']).size().rename('Akış sayısı').reset_index()
                  .sort_values(['Kategori', 'Akış sayısı'], ascending=[True, False]))
etiket_tablosu.to_csv(f'{CIKTI}/tablolar/T1_etiket_dagilimi.csv', index=False)
pd.Series(temizlik_raporu).to_csv(f'{CIKTI}/tablolar/T0_temizlik_raporu.csv', header=['Değer'])
etiket_tablosu

# %% [markdown]
# ## 3. Trafik pencerelerinin oluşturulması (taslak 1.3)
# Zaman sırasına dizilmiş akışları **32'şerli, üst üste binmeyen** gruplara bölüyoruz. Her pencereye bir **kimlik (wid)** veriyoruz. Aynı pencereden üretilen RGB, GAF ve RP resimleri ile etiket bu kimlikle eşleşiyor.
#
# - `PENCERE_MODU='ham_akis'`: Her dosyadaki akış sırası olduğu gibi bölünür. İçinde **birden fazla etiket** bulunan pencereler atılır (taslağın kuralı). Taslağa en uygun yöntem bu.
# - `PENCERE_MODU='sinif_ici'`: Akışlar önce etikete göre ayrılır, sonra her etiketin kendi zaman sırası içinde pencere yapılır. Botnet gibi normal trafiğin arasına dağılmış saldırılarda 'ham_akis' çok az pencere bırakırsa bunu kullanın ve raporda belirtin.
#
# Normal trafik çok büyük olduğu için her sınıftan en fazla `SINIF_BASINA_MAKS_PENCERE` pencere alınıyor.

# %%
def pencereleri_olustur(df, W, mod):
    """Bu fonksiyon akışları 32'lik pencerelere böler. Her pencerenin hangi satırlardan oluştuğunu ve etiketini döndürür."""
    satirlar, bilgiler, karisik = [], [], 0
    for dosya, g in df.groupby('Dosya', sort=False, observed=True):
        gruplar = [g] if mod == 'ham_akis' else [gg for _, gg in g.groupby('Label', sort=False)]
        for p in gruplar:
            n = len(p) // W
            if n == 0: continue
            idx = p.index.to_numpy()[:n * W].reshape(n, W)
            lab = p['Label'].to_numpy()[:n * W].reshape(n, W)
            saf = (lab == lab[:, :1]).all(axis=1)
            karisik += int((~saf).sum())
            for r in np.where(saf)[0]:
                satirlar.append(idx[r])
                bilgiler.append((dosya, lab[r, 0], df.at[idx[r, 0], 'Zaman']))
    meta = pd.DataFrame(bilgiler, columns=['Dosya', 'Label', 'Baslangic'])
    meta['Kategori'] = meta['Label'].map(kategori_bul)
    return np.stack(satirlar), meta, karisik

W = AYAR['PENCERE']
SATIRLAR, meta, karisik = pencereleri_olustur(veri, W, AYAR['PENCERE_MODU'])
print(f'Oluşan saf pencere: {len(meta):,} | Birden fazla etiket içerdiği için atılan: {karisik:,}')
print(meta['Kategori'].value_counts().to_string())

# Her sınıftan en fazla MAKS pencere (rastgele ama sabit tohumla)
rng = np.random.default_rng(AYAR['TOHUM'])
secilen = []
for kat, g in meta.groupby('Kategori'):
    i = g.index.to_numpy()
    if len(i) > AYAR['SINIF_BASINA_MAKS_PENCERE']:
        i = rng.choice(i, AYAR['SINIF_BASINA_MAKS_PENCERE'], replace=False)
    secilen.append(np.sort(i))
secilen = np.concatenate(secilen)
SATIRLAR, meta = SATIRLAR[secilen], meta.loc[secilen].reset_index(drop=True)
meta.insert(0, 'wid', np.arange(len(meta)))

# Çok sınıflı görev için sınıf listesi: az pencereli sınıflar 'Diğer'e katılır
sayim = meta['Kategori'].value_counts()
meta['CokluSinif'] = meta['Kategori'].where(meta['Kategori'].map(sayim) >= AYAR['MIN_PENCERE'], 'Diğer')
if (meta['CokluSinif'] == 'Diğer').sum() < AYAR['MIN_PENCERE']:
    meta.loc[meta['CokluSinif'] == 'Diğer', 'CokluSinif'] = None  # yine azsa çok sınıflıdan çıkar (ikilide kalır)
COKLU_SINIFLAR = ['Normal'] + sorted(c for c in meta['CokluSinif'].dropna().unique() if c != 'Normal')
IKILI_SINIFLAR = ['Normal', 'Saldırı']
print('Çok sınıflı görevin sınıfları:', COKLU_SINIFLAR)

# %% [markdown]
# ## 4. Eğitim / doğrulama / test bölmesi
# Pencereleri rastgele karıştırıp bölersek, zaman olarak yan yana olan (neredeyse aynı) iki pencere biri eğitimde biri testte olabilir. Bu durumda model "ezberleyerek" yüksek puan alır. Buna **veri sızıntısı (data leakage)** denir.
#
# Bunu önlemek için her **(sınıf, dosya/gün)** grubundaki pencereleri zamana göre sıralıyoruz: İlk %70 eğitime, sonraki %15 doğrulamaya, son %15 teste gidiyor. Böylece her sınıf üç kümede de var, ama birbirine yakın kayıtlar aynı kümede kalıyor. Oranlar bu yüzden tam %70/15/15 çıkmayabilir. Taslak da "grup bütünlüğü önceliklidir" diyor.

# %%
def zamana_gore_bol(meta, oran):
    """Bu fonksiyon her (sınıf, dosya) grubunu zaman sırasına göre eğitim/doğrulama/test olarak böler."""
    bolum = np.empty(len(meta), dtype=object)
    for _, g in meta.groupby(['Label', 'Dosya']):
        g = g.sort_values(['Baslangic', 'wid'])
        n = len(g); n_tr = int(round(n * oran[0])); n_va = int(round(n * oran[1]))
        if n >= 3: n_tr = min(max(n_tr, 1), n - 2); n_va = max(n_va, 1)
        bolum[g.index[:n_tr]] = 'egitim'
        bolum[g.index[n_tr:n_tr + n_va]] = 'dogrulama'
        bolum[g.index[n_tr + n_va:]] = 'test'
    return bolum

meta['Bolum'] = zamana_gore_bol(meta, AYAR['ORAN'])
IDX = {b: np.where(meta['Bolum'].to_numpy() == b)[0] for b in ['egitim', 'dogrulama', 'test']}

# --- Ana koşuyla aynı bölme mi? (ek deneyleri ana sonuçlarla karıştırmamak için) ---
REF = AYAR.get('REFERANS_PENCERE_LISTESI')
if REF:
    if os.path.exists(REF):
        ref = pd.read_csv(REF)
        ayni = (len(ref) == len(meta)) and all((ref[k].astype(str).to_numpy() == meta[k].astype(str).to_numpy()).all() for k in ['wid', 'Label', 'Bolum'])
        assert ayni, 'DURUN: Bu koşunun pencere/bölme listesi ana koşuyla AYNI DEĞİL. Sonuçları ana sonuçlarla karıştırmayın. Ayarları (PENCERE_MODU, TOHUM, veri klasörü) kontrol edin.'
        print(f'✓ Pencere ve bölme listesi ana koşuyla birebir aynı ({len(meta):,} pencere). Sonuçlar doğrudan karşılaştırılabilir.')
    else:
        print('UYARI: REFERANS_PENCERE_LISTESI dosyası bulunamadı, karşılaştırma yapılamadı:', REF)

# --- Gruplama bilgisi ve veri sızıntısı denetimi (taslak 1.2): IP ve Flow ID modele girmez, sadece denetim için kullanılır ---
AKIS = veri['AkisID'].to_numpy()[SATIRLAR]; KIP = veri['KaynakIP'].to_numpy()[SATIRLAR]; HIP = veri['HedefIP'].to_numpy()[SATIRLAR]
meta['FarkliKaynakIP'] = [len(np.unique(r)) for r in KIP]; meta['FarkliHedefIP'] = [len(np.unique(r)) for r in HIP]
bolum_akis = {b: np.unique(AKIS[IDX[b]].ravel()) for b in IDX}
sizinti = []
for kaynak, hedef in [('egitim', 'dogrulama'), ('egitim', 'test'), ('dogrulama', 'test')]:
    ortak = np.intersect1d(bolum_akis[kaynak], bolum_akis[hedef])
    sizinti.append({'Küme çifti': f'{kaynak} ↔ {hedef}', 'Ortak Flow ID sayısı': len(ortak),
                    'Hedef kümedeki akışlardan kaynak kümede de bulunanlar (%)': round(100 * np.isin(AKIS[IDX[hedef]].ravel(), ortak).mean(), 2)})
sizinti = pd.DataFrame(sizinti); sizinti.to_csv(f'{CIKTI}/tablolar/T8_sizinti_denetimi.csv', index=False)
# Her pencerenin akışlarının kaçı eğitim kümesinde de bulunuyor? (eğitim pencereleri için anlamsız, 1.0 çıkar)
meta['SizintiOrani'] = np.isin(AKIS, bolum_akis['egitim']).mean(1)
_Z = veri['Zaman'].to_numpy()[SATIRLAR]
meta['SureDk'] = (_Z.max(1) - _Z.min(1)) / np.timedelta64(1, 'm')   # penceredeki ilk ve son akış arasındaki gerçek süre (dakika)
del AKIS, KIP, HIP
print(sizinti.to_string(index=False))

pencere_tablosu = pd.crosstab(meta['Kategori'], meta['Bolum']).reindex(columns=['egitim', 'dogrulama', 'test'])
pencere_tablosu['Toplam'] = pencere_tablosu.sum(axis=1)
pencere_tablosu.loc['Toplam'] = pencere_tablosu.sum()
pencere_tablosu.to_csv(f'{CIKTI}/tablolar/T2_pencere_dagilimi.csv')
meta.to_csv(f'{CIKTI}/tablolar/pencere_listesi.csv', index=False)  # raporda istenen pencere kimlikleri/etiketleri
print({b: len(i) for b, i in IDX.items()})
pencere_tablosu

# %% [markdown]
# ## 5. Normalizasyon
# Ağ trafiği özellikleri çok farklı büyüklükte: Paket boyutu yüzlerce, akış süresi milyonlarca olabilir. Ayrıca çok çarpık dağılıyorlar. İki adım uyguluyoruz:
# 1. **İşaretli log dönüşümü:** `sign(x)·log(1+|x|)`. Çok büyük sayıları sıkıştırır, negatif değerleri de bozmaz.
# 2. **Min-max ölçekleme:** Değerleri [0, 1] aralığına getirir. Min ve max **sadece eğitim penceresindeki akışlardan** hesaplanıyor (taslağın kuralı). Doğrulama/test değerleri bu aralığın dışına taşarsa 0–1'e kırpılıyor.

# %%
# RAM için: sadece pencerelerde kullanılan akışlar alınıyor, işlemler aynı dizi üzerinde (yerinde) yapılıyor
PEN = veri[OZELLIKLER].to_numpy(np.float32)[SATIRLAR]   # (pencere sayısı, 32, özellik sayısı)
del veri; gc.collect()                                   # büyük tablo artık gerekmiyor
np.multiply(np.sign(PEN), np.log1p(np.abs(PEN)), out=PEN)
egitim_akislari = PEN[IDX['egitim']].reshape(-1, PEN.shape[2])
MIN = egitim_akislari.min(axis=0); MAKS = egitim_akislari.max(axis=0); del egitim_akislari
PEN -= MIN; PEN /= np.where(MAKS - MIN > 0, MAKS - MIN, 1); np.clip(PEN, 0, 1, out=PEN)
print('Pencere tensörü:', PEN.shape)

# %% [markdown]
# ## 6. Ağ trafiğinin görüntüye dönüştürülmesi (taslak 1.4)
# ### 6.1 RGB görüntü
# Özellikleri anlamlarına göre üç kanala ayırıyoruz (taslaktaki tablo):
# - **Kırmızı (R):** Paket boyutu ve trafik hacmi (uzunluklar, paket/bayt sayıları).
# - **Yeşil (G):** Zamansal özellikler (süre, IAT = paketler arası süre, active/idle, saniyedeki paket/bayt).
# - **Mavi (B):** Protokol ve bağlantı özellikleri (bayraklar/flag, protokol, port, pencere boyutu, başlık uzunluğu).
#
# Resimde **her satır bir akış (32 satır)**, her sütun o kanalın bir özelliği. Kanalda 32'den az özellik varsa kalan sütunlar 0 ile dolduruluyor. Değerler [0,1] aralığında; 255 ile çarpınca piksel değeri olur (örn. 0,2 → 51).
#
# ### 6.2 GAF (Gramian Angular Field)
# Bir özelliğin pencere boyunca aldığı 32 değer bir **zaman serisi**. Her değer bir açıya çevriliyor: `φᵢ = arccos(2xᵢ − 1)`. Ardından `Gᵢⱼ = cos(φᵢ + φⱼ)` ile 32×32 bir matris oluşuyor. Bu matris "i. an ile j. an birbirine ne kadar benziyor" bilgisini resim olarak taşıyor. pyts kütüphanesi her pencereyi kendi içinde ölçeklediği için GAF'ı elle hesaplıyoruz. Böylece ölçekleme sadece eğitim verisinden öğrenilmiş oluyor.
#
# ### 6.3 RP (Recurrence Plot)
# Aynı zaman serisinde `|xᵢ − xⱼ| ≤ ε` ise piksel 1, değilse 0. Yani "j. anda, i. andaki davranış tekrar etti mi?" sorusunu resme çeviriyor. Köşegen her zaman 1. **ε eşiği doğrulama kümesinde seçiliyor** (bölüm 8).
#
# **Ortak özellik kümesi (taslak):** RGB, GAF, RP ve LightGBM/CatBoost aynı 12 özelliği kullanıyor (kanal başına 4). RGB'de her kanal kendi 4 özelliğini sütunlara yerleştirir (kalan sütunlar 0). GAF/RP'de her özellik ayrı bir kanaldır, yani resimler 32×32×12 boyutundadır.

# %%
_tum = [c for g in 'RGB' for c in AYAR['ORTAK_OZELLIKLER'][g]]
_eksik = [c for c in _tum if c not in OZELLIKLER]
assert not _eksik, f'Ortak özellik kümesindeki şu sütunlar veride yok (veya sabit olduğu için atıldı): {_eksik}'
KANALLAR = {k: [OZELLIKLER.index(c) for c in AYAR['ORTAK_OZELLIKLER'][k]] for k in 'RGB'}
kanal_tablosu = pd.DataFrame([(k, OZELLIKLER[i]) for k in 'RGB' for i in KANALLAR[k]], columns=['Kanal', 'Özellik'])
kanal_tablosu.to_csv(f'{CIKTI}/tablolar/T3_rgb_kanal_ozellikleri.csv', index=False)
print({k: len(v) for k, v in KANALLAR.items()}, '(kanal başına özellik sayısı)')

ZS_TUM = [i for k in 'RGB' for i in KANALLAR[k]]    # ortak 12 özellik (RGB ve LightGBM/CatBoost her zaman bunları kullanır)
if AYAR['GAF_RP_OZELLIKLERI']:
    assert all(c in OZELLIKLER for c in AYAR['GAF_RP_OZELLIKLERI']), 'GAF_RP_OZELLIKLERI veride yok'
    assert all(c in _tum for c in AYAR['GAF_RP_OZELLIKLERI']), 'GAF/RP özelliği ortak özellik kümesinin içinden seçilmeli'
    ZS = [OZELLIKLER.index(c) for c in AYAR['GAF_RP_OZELLIKLERI']]   # tek özellik → C=1
else:
    ZS = ZS_TUM                                                      # GAF/RP de aynı 12 özelliği kullanır (her özellik bir kanal → C=12)
ZS_ADLARI = [OZELLIKLER[i] for i in ZS]
print('GAF/RP özellikleri:', ZS_ADLARI, f'→ C={len(ZS)}')

def rgb_uret(pen):
    """Bu fonksiyon pencereleri 3 kanallı 32×32 RGB resme çevirir (satır = akış, sütun = özellik)."""
    out = np.zeros((len(pen), 3, W, 32), np.float32)
    for c, k in enumerate('RGB'):
        out[:, c, :, :len(KANALLAR[k])] = pen[:, :, KANALLAR[k]]
    return out

def gaf_uret(pen):
    """Bu fonksiyon her zaman serisini açıya çevirip Gramian Angular (toplam) alanı hesaplar → değerler [-1, 1]."""
    x = pen[:, :, ZS].transpose(0, 2, 1)                       # (N, K, 32)
    phi = np.arccos(np.clip(2 * x - 1, -1, 1))
    return np.cos(phi[..., :, None] + phi[..., None, :]).astype(np.float32)   # (N, K, 32, 32)

def rp_uret(pen, eps):
    """Bu fonksiyon iki an arasındaki fark eşikten küçükse 1, değilse 0 yazarak tekrar grafiğini (RP) üretir."""
    x = pen[:, :, ZS].transpose(0, 2, 1)
    return (np.abs(x[..., :, None] - x[..., None, :]) <= eps).astype(np.uint8)

def parca_parca(fonk, pen, *arg, parca=8192):
    """Bu fonksiyon dönüşümü küçük parçalar hâlinde yapar (RAM taşmasın diye) ve pencere başına süreyi ölçer."""
    t = time.perf_counter()
    sonuc = np.concatenate([fonk(pen[i:i + parca], *arg) for i in range(0, len(pen), parca)])
    return sonuc, (time.perf_counter() - t) / len(pen) * 1000   # ms / pencere

RGB_IMG, sure_rgb = parca_parca(rgb_uret, PEN)
GAF_IMG, sure_gaf = parca_parca(gaf_uret, PEN)
DONUSUM_SURESI = {'RGB': sure_rgb, 'GAF': sure_gaf}
print('RGB:', RGB_IMG.shape, f'{sure_rgb:.4f} ms/pencere | GAF:', GAF_IMG.shape, f'{sure_gaf:.4f} ms/pencere')

# %% [markdown]
# ## 7. Modeller (taslak 1.5 – 1.7)
# **`kol_olustur`**: Bir resim türü için özellik çıkarıcı ("kol") üretir. Her kol, resmi 32 sayılık bir özellik vektörüne çevirir.
# - `cnn` (taslak 1a): Conv → ReLU → MaxPool → Conv → ReLU → MaxPool → Global Average Pooling → FC(32).
# - `resnet18` (taslak 1b): torchvision ResNet18. 32×32 girişe uyması için ilk katman 3×3/stride 1 yapıldı, ilk MaxPool kaldırıldı, sona 512→32 katmanı eklendi.
#
# **`FuzyonModeli`**: Bir veya birden fazla kolu birleştirir.
# - `tek`: Tek kol (RGB+CNN gibi tekli modeller).
# - `concat`: Kolların vektörleri uç uca eklenir (3×32 = 96 sayı).
# - `equal`: Vektörlerin ortalaması alınır (her kolun ağırlığı 1/3, sabit).
# - `adaptive` (**önerilen yöntem**): Küçük bir sinir ağı (kapı/gate) üç vektöre bakıp **her örnek için** üç ağırlık üretir. Softmax sayesinde ağırlıkların toplamı 1 olur. Sonuç = w_RGB·v_RGB + w_GAF·v_GAF + w_RP·v_RP. **Equal'dan farkı:** Ağırlıklar sabit değil. Örneğin model DDoS'ta GAF'a, PortScan'de RGB'ye daha çok güvenebilir.

# %%
class BasitCNN(nn.Module):
    """Taslak 1a'daki basit CNN: iki evrişim bloğu + global ortalama havuzlama + 32 boyutlu çıktı."""
    def __init__(self, c_in, cikis=32):
        super().__init__()
        self.ozellik = nn.Sequential(
            nn.Conv2d(c_in, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32×32 → 16×16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 16×16 → 8×8
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(64, cikis)
    def forward(self, x):
        return self.fc(self.ozellik(x))

def resnet18_kol(c_in, cikis=32):
    """Bu fonksiyon ResNet18'i 32×32 resimlere uyarlar: 3×3 ilk evrişim, MaxPool yok, 512→32 son katman."""
    m = torchvision.models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(c_in, 64, 3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(512, cikis)
    return m

def kol_olustur(omurga, c_in):
    """Bu fonksiyon istenen omurgaya (cnn veya resnet18) göre bir özellik çıkarıcı kol döndürür."""
    return BasitCNN(c_in) if omurga == 'cnn' else resnet18_kol(c_in)

class FuzyonModeli(nn.Module):
    """Kollardan gelen 32'lik vektörleri seçilen yöntemle (tek/concat/equal/adaptive) birleştirip sınıflandırır."""
    def __init__(self, kanal_sayilari, omurga, yontem, n_sinif):
        super().__init__()
        self.anahtarlar, self.yontem = list(kanal_sayilari), yontem
        self.kollar = nn.ModuleDict({k: kol_olustur(omurga, c) for k, c in kanal_sayilari.items()})
        M = len(self.anahtarlar)
        self.gate = nn.Sequential(nn.Linear(32 * M, 64), nn.ReLU(), nn.Linear(64, M)) if yontem == 'adaptive' else None
        self.siniflandirici = nn.Sequential(nn.ReLU(), nn.Dropout(0.2), nn.Linear(32 * M if yontem == 'concat' else 32, n_sinif))
    def forward(self, girdi):
        V = torch.stack([self.kollar[k](girdi[k]) for k in self.anahtarlar], dim=1)   # (B, M, 32)
        if self.yontem == 'concat':
            z, w = V.flatten(1), None
        elif self.yontem == 'adaptive':
            w = torch.softmax(self.gate(V.flatten(1)), dim=-1)                       # (B, M), toplam = 1
            z = (w.unsqueeze(-1) * V).sum(1)
        else:  # 'tek' veya 'equal'
            w = torch.full(V.shape[:2], 1.0 / V.shape[1], device=V.device)
            z = V.mean(1)
        return self.siniflandirici(z), w

for om in ['cnn', 'resnet18']:
    m = FuzyonModeli({'rgb': 3, 'gaf': 3, 'rp': 3}, om, 'adaptive', 8)
    print(f'{om:9s} adaptif füzyon parametre sayısı: {sum(p.numel() for p in m.parameters()):,}')

# %% [markdown]
# ### Eğitim ve değerlendirme fonksiyonları
# - **`egit`**: Modeli Adam optimizer ve Cross-Entropy kayıpla eğitir. Her epoch sonunda doğrulama kümesinde **macro F1** ölçer, en iyi modeli saklar. `SABIR` epoch boyunca iyileşme olmazsa durur (**erken durdurma**). Resimler hız için doğrudan GPU belleğinde tutuluyor.
# - **`tahmin_et`**: Modelin tahminlerini ve adaptif füzyon ağırlıklarını döndürür, pencere başına tahmin süresini ölçer.
# - **`metrikleri_hesapla`**: Accuracy, Precision, Recall, F1, Macro F1 ve Yanlış Pozitif Oranı (FPR) hesaplar. İkili görevde P/R/F1 "Saldırı" sınıfı için; çok sınıflıda sınıf büyüklüğüne göre ağırlıklı ortalama. **FPR** = normal trafiğin yanlışlıkla saldırı denme oranı. **Macro F1** = her sınıfın F1 değerinin düz ortalaması (az örnekli sınıfları da eşit önemser).

# %%
def etiketler(gorev):
    """Bu fonksiyon göreve göre her pencerenin sınıf numarasını ve hangi pencerelerin kullanılacağını verir."""
    if gorev == 'ikili':
        return (meta['Kategori'] != 'Normal').astype(int).to_numpy(), np.ones(len(meta), bool), IKILI_SINIFLAR
    y = meta['CokluSinif'].map({c: i for i, c in enumerate(COKLU_SINIFLAR)})
    return y.fillna(-1).astype(int).to_numpy(), y.notna().to_numpy(), COKLU_SINIFLAR

def gpu_tensor(dizi):
    """Bu fonksiyon numpy resim dizisini GPU belleğine (yarım hassasiyetle, yer kazanmak için) taşır."""
    return torch.from_numpy(dizi).to(CIHAZ, torch.float16 if CIHAZ == 'cuda' else torch.float32)

def gruplar_halinde(idx, batch, karistir):
    """Bu fonksiyon indeksleri batch'lere (küçük gruplara) böler; eğitimde sırayı karıştırır."""
    idx = np.random.permutation(idx) if karistir else idx
    for i in range(0, len(idx), batch):
        yield torch.as_tensor(idx[i:i + batch], device=CIHAZ)

def tahmin_et(model, resimler, idx, batch=512):
    """Bu fonksiyon verilen pencereler için sınıf tahminlerini ve füzyon ağırlıklarını döndürür."""
    model.eval(); tahminler, agirliklar = [], []
    if CIHAZ == 'cuda': torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.no_grad(), torch.autocast(CIHAZ, enabled=CIHAZ == 'cuda'):
        for b in gruplar_halinde(idx, batch, False):
            cikti, w = model({k: resimler[k][b].float() for k in model.anahtarlar})
            tahminler.append(cikti.argmax(1).cpu()); agirliklar.append(None if w is None else w.float().cpu())
    if CIHAZ == 'cuda': torch.cuda.synchronize()
    sure = (time.perf_counter() - t) / max(len(idx), 1) * 1000
    w = None if agirliklar[0] is None else torch.cat(agirliklar).numpy()
    return torch.cat(tahminler).numpy(), w, sure

def egit(model, resimler, y, idx_tr, idx_va, n_sinif, epoch=None, sessiz=False):
    """Bu fonksiyon modeli eğitir, doğrulama macro F1'e göre en iyi hâlini saklar ve erken durdurur."""
    epoch = epoch or AYAR['EPOCH']
    model.to(CIHAZ)
    opt = torch.optim.Adam(model.parameters(), lr=AYAR['LR'])
    agirlik = None
    if AYAR['SINIF_AGIRLIKLI_KAYIP']:
        say = np.bincount(y[idx_tr], minlength=n_sinif).astype(np.float32)
        agirlik = torch.tensor(len(idx_tr) / (n_sinif * np.maximum(say, 1)), device=CIHAZ)
    kayip_f = nn.CrossEntropyLoss(weight=agirlik)
    olcek = torch.amp.GradScaler(enabled=CIHAZ == 'cuda')
    y_t = torch.as_tensor(y, device=CIHAZ)
    en_iyi, en_iyi_durum, sabir, gecmis = -1, None, 0, []
    t0 = time.perf_counter()
    for ep in range(1, epoch + 1):
        model.train(); toplam = 0.0
        for b in gruplar_halinde(idx_tr, AYAR['BATCH'], True):
            with torch.autocast(CIHAZ, enabled=CIHAZ == 'cuda'):
                cikti, _ = model({k: resimler[k][b].float() for k in model.anahtarlar})
                kayip = kayip_f(cikti.float(), y_t[b])
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward(); olcek.step(opt); olcek.update()
            toplam += kayip.item() * len(b)
        p, _, _ = tahmin_et(model, resimler, idx_va)
        f1 = f1_score(y[idx_va], p, average='macro')
        gecmis.append({'epoch': ep, 'kayip': toplam / len(idx_tr), 'dogrulama_macro_f1': f1})
        if not sessiz:
            print(f'  epoch {ep:2d}  kayıp {toplam / len(idx_tr):.4f}  doğrulama macro F1 {f1:.4f}')
        if f1 > en_iyi:
            en_iyi, sabir = f1, 0
            en_iyi_durum = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            sabir += 1
            if AYAR['SABIR'] and sabir >= AYAR['SABIR']:
                if not sessiz: print(f'  erken durdurma (epoch {ep})')
                break
    model.load_state_dict(en_iyi_durum)
    return gecmis, time.perf_counter() - t0

def metrikleri_hesapla(y_true, y_pred, n_sinif):
    """Bu fonksiyon taslakta istenen başarı ölçütlerini hesaplar."""
    if n_sinif == 2:
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', pos_label=1, zero_division=0)
    else:
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    normal = y_true == 0
    return {'Accuracy': accuracy_score(y_true, y_pred), 'Precision': p, 'Recall': r, 'F1': f,
            'Macro F1': f1_score(y_true, y_pred, average='macro', labels=list(range(n_sinif)), zero_division=0),
            'FPR': float((y_pred[normal] != 0).mean()) if normal.any() else float('nan')}

def karisiklik_ciz(cm, siniflar, baslik, yol):
    """Bu fonksiyon karışıklık matrisini (confusion matrix) satır yüzdeleriyle çizip PNG olarak kaydeder."""
    cm = np.asarray(cm); oran = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    boy = max(4, 0.7 * len(siniflar) + 2)
    fig, ax = plt.subplots(figsize=(boy, boy * 0.85))
    ax.imshow(oran, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(siniflar)):
        for j in range(len(siniflar)):
            ax.text(j, i, f'{cm[i, j]}', ha='center', va='center', fontsize=8,
                    color='white' if oran[i, j] > 0.5 else 'black')
    ax.set_xticks(range(len(siniflar)), siniflar, rotation=45, ha='right'); ax.set_yticks(range(len(siniflar)), siniflar)
    ax.set_xlabel('Tahmin'); ax.set_ylabel('Gerçek'); ax.set_title(baslik, fontsize=10)
    fig.tight_layout(); fig.savefig(yol, dpi=150); plt.close(fig)

# %% [markdown]
# ## 8. RP eşiğinin (ε) doğrulama kümesinde seçilmesi
# Her ε adayı için RP resimleri üretilir ve kısa süre (4 epoch) basit bir CNN eğitilir. **Doğrulama** macro F1'i en yüksek olan ε seçilir. Test kümesi bu seçimde hiç kullanılmaz.

# %%
if AYAR['RP_EPS'] is None:
    y_c, maske_c, _ = etiketler('coklu')
    tr, va = IDX['egitim'][maske_c[IDX['egitim']]], IDX['dogrulama'][maske_c[IDX['dogrulama']]]
    eps_sonuc = {}
    for eps in AYAR['RP_EPS_ADAYLARI']:
        tohum_ayarla(AYAR['TOHUM'])
        rp_gecici = {'rp': gpu_tensor(rp_uret(PEN, eps))}
        m = FuzyonModeli({'rp': len(ZS)}, 'cnn', 'tek', len(COKLU_SINIFLAR))
        gecmis, _ = egit(m, rp_gecici, y_c, tr, va, len(COKLU_SINIFLAR), epoch=4, sessiz=True)
        eps_sonuc[eps] = max(g['dogrulama_macro_f1'] for g in gecmis)
        print(f'ε = {eps:.2f}  doğrulama macro F1 = {eps_sonuc[eps]:.4f}')
        del rp_gecici, m
    RP_EPS = max(eps_sonuc, key=eps_sonuc.get)
    pd.Series(eps_sonuc, name='Doğrulama Macro F1').rename_axis('ε').to_csv(f'{CIKTI}/tablolar/T4_rp_esik_secimi.csv')
else:
    RP_EPS = AYAR['RP_EPS']
print('Seçilen RP eşiği ε =', RP_EPS)

RP_IMG, sure_rp = parca_parca(rp_uret, PEN, RP_EPS)
DONUSUM_SURESI['RP'] = sure_rp
RESIMLER = {'rgb': gpu_tensor(RGB_IMG), 'gaf': gpu_tensor(GAF_IMG), 'rp': gpu_tensor(RP_IMG)}
KANAL = {'rgb': 3, 'gaf': len(ZS), 'rp': len(ZS)}
print('RP:', RP_IMG.shape, f'{sure_rp:.4f} ms/pencere')

# %% [markdown]
# ## 9. Görüntülerin karşılaştırılması (taslak 1.4.4 ve 3.1, Şekil 10)
# Her sınıftan bir **test** penceresinin üç resmi yan yana çiziliyor. Başlıkta pencere kimliği (wid) yazıyor, raporda bunu belirtin. GAF ve RP'de ilk zaman serisi özelliği gösteriliyor.

# %%
def ornek_resimleri_ciz(yol):
    """Bu fonksiyon her sınıftan bir pencere seçip RGB, GAF ve RP resimlerini tek şekilde gösterir."""
    siniflar = [c for c in ['Normal', 'DDoS', 'DoS', 'PortScan', 'Botnet', 'Brute Force', 'Web Attack', 'Diğer']
                if (meta['Kategori'] == c).any()]
    fig, axs = plt.subplots(len(siniflar), 3, figsize=(7, 2.3 * len(siniflar)))
    axs = np.atleast_2d(axs)
    for r, c in enumerate(siniflar):
        aday = meta.index[(meta['Kategori'] == c) & (meta['Bolum'] == 'test')]
        i = (aday if len(aday) else meta.index[meta['Kategori'] == c])[0]
        axs[r, 0].imshow(RGB_IMG[i].transpose(1, 2, 0)); axs[r, 0].set_ylabel(f'{c}\nwid={meta.wid[i]}', fontsize=9)
        axs[r, 1].imshow(GAF_IMG[i, 0], cmap='rainbow', vmin=-1, vmax=1)
        axs[r, 2].imshow(RP_IMG[i, 0], cmap='binary', vmin=0, vmax=1)
        for j, b in enumerate(['RGB', f'GAF ({ZS_ADLARI[0]})', f'RP ({ZS_ADLARI[0]}, ε={RP_EPS})']):
            axs[r, j].set_xticks([]); axs[r, j].set_yticks([])
            if r == 0: axs[r, j].set_title(b, fontsize=8)
    fig.tight_layout(); fig.savefig(yol, dpi=150); plt.show()

ornek_resimleri_ciz(f'{CIKTI}/sekiller/S10_ornek_goruntuler.png')

# %% [markdown]
# ## 10. Deneyler
# `DENEYLER` listesi taslaktaki bütün karşılaştırmaları içeriyor:
# - Her görev (ikili, çok sınıflı) ve her omurga (CNN, ResNet18) için: RGB, GAF, RP tekli modeller + Concatenation, Equal Weight, Adaptive füzyon.
# - Ana omurgada (ResNet18) çok sınıflı görev için **kol çıkarma**: RGB+GAF, RGB+RP, GAF+RP adaptif füzyon.
#
# Her deneyin sonucu `cikti/sonuclar/` klasörüne JSON olarak yazılır. **Bağlantı koparsa bu hücreyi tekrar çalıştırın, biten deneyler atlanır.** Grupta iş bölmek için `AYAR['SADECE']` kullanın: Örneğin bir kişi `['ikili__']`, diğeri `['coklu__']` çalıştırır. Ortak Drive klasörü kullanırsanız sonuçlar aynı yerde birikir.
#
# **Tahmini süre (T4 GPU):** CNN deneyleri birkaç dakika, ResNet18 tekli ~5 dk, ResNet18 füzyon ~15 dk. Toplam ~3 saat.

# %%
ANA_OMURGA = 'resnet18' if 'resnet18' in AYAR['OMURGALAR'] else AYAR['OMURGALAR'][0]
DENEYLER = []
for gorev in AYAR['GOREVLER']:
    for om in AYAR['OMURGALAR']:
        DENEYLER += [(gorev, om, 'RGB', ['rgb'], 'tek'), (gorev, om, 'GAF', ['gaf'], 'tek'), (gorev, om, 'RP', ['rp'], 'tek'),
                     (gorev, om, 'Concatenation Fusion', ['rgb', 'gaf', 'rp'], 'concat'),
                     (gorev, om, 'Equal Weight Fusion', ['rgb', 'gaf', 'rp'], 'equal'),
                     (gorev, om, 'Adaptive Fusion', ['rgb', 'gaf', 'rp'], 'adaptive')]
if 'coklu' in AYAR['GOREVLER']:
    for kollar in [['rgb', 'gaf'], ['rgb', 'rp'], ['gaf', 'rp']]:
        DENEYLER.append(('coklu', ANA_OMURGA, 'Adaptive ' + '+'.join(k.upper() for k in kollar), kollar, 'adaptive'))

def deney_adi(gorev, om, ad):
    """Bu fonksiyon deney için dosya adında kullanılacak kısa bir isim üretir."""
    son = f"__s{AYAR['MODEL_TOHUMU']}" if AYAR.get('MODEL_TOHUMU') else ''
    return f"{gorev}__{om}__{ad.replace(' ', '_').replace('+', '-')}{son}"

def deney_calistir(gorev, om, ad, kollar, yontem):
    """Bu fonksiyon tek bir deneyi eğitir, test eder ve sonucu kaydeder. Sonuç zaten varsa tekrar eğitmez."""
    isim = deney_adi(gorev, om, ad); yol = f'{CIKTI}/sonuclar/{isim}.json'
    if os.path.exists(yol):
        print(f'✓ {isim} (önceden tamamlanmış)'); return json.load(open(yol))
    print(f'▶ {isim}')
    tohum_ayarla(AYAR['MODEL_TOHUMU'] or AYAR['TOHUM'])
    y, maske, siniflar = etiketler(gorev)
    tr, va, te = (IDX[b][maske[IDX[b]]] for b in ['egitim', 'dogrulama', 'test'])
    model = FuzyonModeli({k: KANAL[k] for k in kollar}, om, yontem, len(siniflar))
    gecmis, egitim_suresi = egit(model, RESIMLER, y, tr, va, len(siniflar))
    tahmin, w, tahmin_suresi = tahmin_et(model, RESIMLER, te)
    sonuc = {'gorev': gorev, 'omurga': om, 'ad': ad, 'kollar': kollar, 'yontem': yontem,
             **metrikleri_hesapla(y[te], tahmin, len(siniflar)),
             'cm': confusion_matrix(y[te], tahmin, labels=list(range(len(siniflar)))).tolist(), 'siniflar': siniflar,
             'egitim_suresi_s': egitim_suresi, 'tahmin_suresi_ms': tahmin_suresi,
             'donusum_suresi_ms': sum(DONUSUM_SURESI[k.upper()] for k in kollar),
             'test_wid': meta['wid'].to_numpy()[te].tolist(), 'tahmin': tahmin.tolist(), 'y_gercek': y[te].tolist(),
             'epoch': len(gecmis), 'gecmis': gecmis,
             'parametre': sum(p.numel() for p in model.parameters())}
    if yontem == 'adaptive':   # sınıf başına ortalama füzyon ağırlıkları (taslak 3.6)
        sonuc['agirliklar'] = {siniflar[c]: dict(zip([k.upper() for k in kollar], w[y[te] == c].mean(0).round(4).tolist()))
                               for c in range(len(siniflar)) if (y[te] == c).any()}
    karisiklik_ciz(sonuc['cm'], siniflar, f'{ad} ({om}, {gorev})', f'{CIKTI}/sekiller/cm__{isim}.png')
    json.dump(sonuc, open(yol, 'w'), ensure_ascii=False, indent=1)
    print(f"  → Accuracy {sonuc['Accuracy']:.4f} | Macro F1 {sonuc['Macro F1']:.4f} | FPR {sonuc['FPR']:.4f} | {egitim_suresi / 60:.1f} dk")
    del model
    if CIHAZ == 'cuda': torch.cuda.empty_cache()
    return sonuc

for ms in AYAR['MODEL_TOHUMLARI']:
    AYAR['MODEL_TOHUMU'] = ms
    for d in DENEYLER:
        if AYAR['SADECE'] and not any(s in deney_adi(*d[:3]) for s in AYAR['SADECE']):
            continue
        deney_calistir(*d)
AYAR['MODEL_TOHUMU'] = None

# %% [markdown]
# ## 11. Geleneksel yöntemler: LightGBM ve CatBoost (taslak 1b, bölüm 2.3) + ek: Random Forest, XGBoost
# Bu modellere resim değil, **aynı pencerelerden çıkarılan sayısal özellikler** veriliyor: Her özelliğin pencere içindeki ortalaması, standart sapması, minimumu ve maksimumu. Aynı eğitim/test bölmesi kullanılıyor.

# %%
def pencere_istatistikleri(pen):
    """Bu fonksiyon her pencere için özelliklerin ortalama, std, min ve max değerlerini tek bir satırda toplar."""
    return np.concatenate([pen.mean(1), pen.std(1), pen.min(1), pen.max(1)], axis=1)

t = time.perf_counter(); TABLO = pencere_istatistikleri(PEN[:, :, ZS_TUM]); sure_ist = (time.perf_counter() - t) / len(PEN) * 1000

def klasik_calistir(gorev, ad):
    """Bu fonksiyon geleneksel bir modeli (LightGBM, CatBoost, Random Forest veya XGBoost) eğitip test eder ve sonucu kaydeder."""
    isim = deney_adi(gorev, 'klasik', ad); yol = f'{CIKTI}/sonuclar/{isim}.json'
    if os.path.exists(yol):
        print(f'✓ {isim} (önceden tamamlanmış)'); return
    y, maske, siniflar = etiketler(gorev)
    tr, te = IDX['egitim'][maske[IDX['egitim']]], IDX['test'][maske[IDX['test']]]
    if ad == 'Random Forest':
        m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=(AYAR['MODEL_TOHUMU'] or AYAR['TOHUM']), class_weight='balanced')
    elif ad == 'LightGBM':
        if lightgbm is None:
            print('lightgbm kurulu değil, atlanıyor'); return
        m = lightgbm.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, class_weight='balanced',
                                    random_state=(AYAR['MODEL_TOHUMU'] or AYAR['TOHUM']), n_jobs=-1, verbose=-1)
    elif ad == 'CatBoost':
        if catboost is None:
            print('catboost kurulu değil, atlanıyor'); return
        m = catboost.CatBoostClassifier(iterations=300, depth=8, learning_rate=0.1, auto_class_weights='Balanced',
                                        random_seed=(AYAR['MODEL_TOHUMU'] or AYAR['TOHUM']), verbose=0, thread_count=-1, allow_writing_files=False)
    else:
        if XGBClassifier is None:
            print('xgboost kurulu değil, atlanıyor'); return
        m = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method='hist',
                          device='cuda' if CIHAZ == 'cuda' else 'cpu', random_state=(AYAR['MODEL_TOHUMU'] or AYAR['TOHUM']))
    t = time.perf_counter(); m.fit(TABLO[tr], y[tr]); egitim_suresi = time.perf_counter() - t
    t = time.perf_counter(); tahmin = np.asarray(m.predict(TABLO[te])).astype(int).ravel(); tahmin_suresi = (time.perf_counter() - t) / len(te) * 1000
    sonuc = {'gorev': gorev, 'omurga': 'klasik', 'ad': ad, **metrikleri_hesapla(y[te], tahmin, len(siniflar)),
             'cm': confusion_matrix(y[te], tahmin, labels=list(range(len(siniflar)))).tolist(), 'siniflar': siniflar,
             'egitim_suresi_s': egitim_suresi, 'tahmin_suresi_ms': tahmin_suresi, 'donusum_suresi_ms': sure_ist,
             'test_wid': meta['wid'].to_numpy()[te].tolist(), 'tahmin': tahmin.tolist(), 'y_gercek': y[te].tolist()}
    karisiklik_ciz(sonuc['cm'], siniflar, f'{ad} ({gorev})', f'{CIKTI}/sekiller/cm__{isim}.png')
    json.dump(sonuc, open(yol, 'w'), ensure_ascii=False, indent=1)
    print(f"{isim}: Accuracy {sonuc['Accuracy']:.4f} | Macro F1 {sonuc['Macro F1']:.4f} | FPR {sonuc['FPR']:.4f}")

for ms in AYAR['MODEL_TOHUMLARI']:
    AYAR['MODEL_TOHUMU'] = ms
    for gorev in AYAR['GOREVLER']:
        for ad in ['LightGBM', 'CatBoost', 'Random Forest', 'XGBoost']:
            if AYAR['SADECE'] and not any(s in deney_adi(gorev, 'klasik', ad) for s in AYAR['SADECE']):
                continue   # SADECE ayarı doluysa yalnızca adı eşleşen deneyler çalışır
            klasik_calistir(gorev, ad)
AYAR['MODEL_TOHUMU'] = None

# %% [markdown]
# ## 13. Kanıt analizleri (raporun "Sınırlılıklar" bölümü için)
# Bu bölüm ana koşudaki üç zayıf noktayı **sayılarla** gösterir:
# 1. **Tek tohum:** Aynı model farklı tohumlarla 3 kez eğitilir (42, 7, 123). Ortalama ± standart sapma verilir.
# 2. **Veri sızıntısı:** Test pencerelerinin akışlarının ne kadarı eğitimde de görülmüş? Başarı bu orana göre nasıl değişiyor?
# 3. **Pencere zaman aralığı:** `sinif_ici` pencereler gerçekte kaç dakikalık trafikten oluşuyor?
# Sonuç dosyaları `tablolar/K1…K5` olarak kaydedilir.

# %%
YONTEMLER = [('resnet18', 'RGB'), ('resnet18', 'Concatenation Fusion'), ('resnet18', 'Equal Weight Fusion'),
             ('resnet18', 'Adaptive Fusion'), ('klasik', 'LightGBM'), ('klasik', 'CatBoost')]
TOHUMLAR = [42] + list(AYAR['MODEL_TOHUMLARI'])
SINIFLAR = COKLU_SINIFLAR

def sonuc_oku(om, ad, tohum):
    """Bu fonksiyon bir yöntemin belirli tohumdaki sonuç dosyasını okur (42 → ana koşu klasöründen)."""
    AYAR['MODEL_TOHUMU'] = None if tohum == 42 else tohum
    isim = deney_adi('coklu', om, ad); AYAR['MODEL_TOHUMU'] = None
    yol = os.path.join(AYAR['ANA_SONUC_KLASORU'] if tohum == 42 else f'{CIKTI}/sonuclar', isim + '.json')
    return json.load(open(yol)) if os.path.exists(yol) else None

def sinif_duyarliligi(r, sinif):
    """Bu fonksiyon bir sınıfın doğru bulunan test penceresi sayısını ve toplamını verir (confusion matrix'ten)."""
    if sinif not in r['siniflar']: return 0, 0
    c = np.array(r['cm']); i = r['siniflar'].index(sinif)
    return int(c[i, i]), int(c[i].sum())

# --- K1: tohum karşılaştırması ---
satirlar = []
for om, ad in YONTEMLER:
    for t in TOHUMLAR:
        r = sonuc_oku(om, ad, t)
        if r is None: continue
        bd, bn = sinif_duyarliligi(r, 'Botnet'); wd, wn = sinif_duyarliligi(r, 'Web Attack')
        satirlar.append({'Yöntem': ad if om == 'klasik' else f'{ad} (ResNet18)', 'Tohum': t, 'Accuracy': r['Accuracy'], 'Macro F1': r['Macro F1'],
                         'Botnet doğru': f'{bd}/{bn}', 'Botnet_d': bd, 'WebAttack doğru': f'{wd}/{wn}', 'WebAttack_d': wd})
K1 = pd.DataFrame(satirlar); K1.drop(columns=['Botnet_d', 'WebAttack_d']).to_csv(f'{CIKTI}/tablolar/K1_tohum_tum_kosular.csv', index=False)
ozet = K1.groupby('Yöntem', sort=False).agg(Kosu=('Tohum', 'count'), Acc_ort=('Accuracy', 'mean'), Acc_std=('Accuracy', 'std'),
                                            MacroF1_ort=('Macro F1', 'mean'), MacroF1_std=('Macro F1', 'std'),
                                            MacroF1_min=('Macro F1', 'min'), MacroF1_max=('Macro F1', 'max'),
                                            Botnet_ort=('Botnet_d', 'mean'), WebAttack_ort=('WebAttack_d', 'mean')).round(4)
ozet.to_csv(f'{CIKTI}/tablolar/K2_tohum_ozeti.csv')
print('\n=== K1: her koşu ==='); print(K1.drop(columns=['Botnet_d', 'WebAttack_d']).round(4).to_string(index=False))
print('\n=== K2: tohum özeti (ortalama ± std; Botnet/Web Attack = ortalama doğru bulunan pencere, toplam 9 ve 10) ==='); print(ozet.to_string())

# --- K3: sızıntı oranına göre başarı ---
SZ = meta.set_index('wid')[['Kategori', 'Bolum', 'SizintiOrani', 'SureDk']]
SINIRLAR = [-0.001, 0.0, 0.25, 0.50, 1.0]; ETIKET = ['0 (hiç ortak akış yok)', '0–%25', '%25–%50', '%50 üstü']
satirlar = []; botnet_satir = []
for om, ad in YONTEMLER:
    for t in AYAR['MODEL_TOHUMLARI']:      # sadece yeni koşularda pencere bazlı tahmin kayıtlı
        r = sonuc_oku(om, ad, t)
        if r is None: continue
        d = pd.DataFrame({'wid': r['test_wid'], 'y': r['y_gercek'], 'p': r['tahmin']}).join(SZ, on='wid')
        d['dogru'] = d['y'] == d['p']; d['dilim'] = pd.cut(d['SizintiOrani'], SINIRLAR, labels=ETIKET)
        for dl, g in d.groupby('dilim', observed=True):
            satirlar.append({'Yöntem': ad if om == 'klasik' else f'{ad} (ResNet18)', 'Tohum': t, 'Dilim': dl, 'Pencere': len(g), 'Accuracy': g['dogru'].mean()})
        for _, g in d[d['Kategori'] == 'Botnet'].iterrows():
            botnet_satir.append({'Yöntem': ad if om == 'klasik' else f'{ad} (ResNet18)', 'Tohum': t, 'wid': int(g['wid']), 'SizintiOrani': round(g['SizintiOrani'], 3), 'Dogru': bool(g['dogru'])})
K3 = pd.DataFrame(satirlar)
if len(K3):
    K3o = K3.groupby(['Yöntem', 'Dilim'], observed=True, sort=False).agg(Pencere=('Pencere', 'first'), Accuracy=('Accuracy', 'mean')).round(4)
    K3o.to_csv(f'{CIKTI}/tablolar/K3_sizinti_dilimleri.csv'); print('\n=== K3: test penceresinin eğitimde de görülen akış oranına göre Accuracy ==='); print(K3o.to_string())
if botnet_satir:
    K3b = pd.DataFrame(botnet_satir); K3b.to_csv(f'{CIKTI}/tablolar/K3b_botnet_pencereleri.csv', index=False)
    print('\n=== K3b: Botnet test pencereleri (sızıntı oranı ve doğru bulundu mu) ==='); print(K3b.to_string(index=False))

# --- K4: sınıf bazında ortalama sızıntı oranı (test pencereleri) ---
K4 = (SZ[SZ['Bolum'] == 'test'].groupby('Kategori')['SizintiOrani'].agg(['count', 'mean', 'median']).round(3)
      .rename(columns={'count': 'Test penceresi', 'mean': 'Ortalama oran', 'median': 'Medyan oran'}))
K4.to_csv(f'{CIKTI}/tablolar/K4_sinif_sizinti_orani.csv'); print('\n=== K4: sınıf bazında test pencerelerindeki sızıntı oranı ==='); print(K4.to_string())

# --- K5: pencerelerin gerçek zaman aralığı ---
K5 = SZ.groupby('Kategori')['SureDk'].agg(['count', 'median', lambda x: x.quantile(0.9), 'max']).round(2)
K5.columns = ['Pencere', 'Medyan süre (dk)', '%90 süre (dk)', 'En uzun (dk)']
K5.to_csv(f'{CIKTI}/tablolar/K5_pencere_zaman_araligi.csv'); print('\n=== K5: bir pencerenin kapsadığı gerçek süre (dakika) ==='); print(K5.to_string())
