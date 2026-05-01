# Spam E-posta Tespiti — Kapsamlı Proje Dokümantasyonu

Klasik makine öğrenmesi modelleri ile DistilBERT'i karşılaştıran, çok veri setli, ezber önleme odaklı bir spam sınıflandırma çalışması.

---

## İçindekiler

1. [Projenin Amacı](#1-projenin-amacı)
2. [Mimari Yaklaşım](#2-mimari-yaklaşım)
3. [Kullanılan Veri Setleri](#3-kullanılan-veri-setleri)
4. [Kurulum](#4-kurulum)
5. [Adım Adım Çalıştırma](#5-adım-adım-çalıştırma)
6. [Sonuçlar](#6-sonuçlar)
7. [Cascade Sınıflandırıcı](#7-cascade-sınıflandırıcı)
8. [Proje Yapısı](#8-proje-yapısı)

---

## 1. Projenin Amacı

Bu proje yalnızca "iyi doğruluk oranı elde etmek" değil, **modelin gerçekten öğrenip öğrenmediğini** kanıtlamayı hedefler.

Temel soru şudur: Bir model eğitildiği veri setinde %99 başarı gösteriyorsa bu gerçek bir başarı mı, yoksa ezber mi?

Bunu kanıtlamak için üç ayrı, hiç görülmemiş e-posta veri seti üzerinde test yapılmıştır.

---

## 2. Mimari Yaklaşım

### Özellik Mühendisliği

Modeller yalnızca kelime frekansına (TF-IDF) dayanmaz. Her e-posta için aşağıdaki **davranışsal özellikler** de hesaplanır:

| Özellik | Açıklama |
|---------|----------|
| `upper_ratio` | Büyük harf oranı |
| `digit_ratio` | Rakam yoğunluğu |
| `url_count` | URL sayısı |
| `html_ratio` | HTML etiketi yoğunluğu |
| `allcaps_count` | Tamamen büyük yazılmış kelime sayısı |
| `money_count` | Para birimi ifadesi sayısı |
| `unsub_flag` | "Unsubscribe / opt-out" ifadesi içeriyor mu |
| `urgent_count` | "Urgent, act now, limited time" gibi ifadeler |
| `unique_ratio` | Sözcük çeşitliliği (lexical diversity) |
| `free_count` | "Free" kelimesi geçme sayısı |
| `win_count` | "Win / winner / prize" ifadeleri |

Bu özellikler TF-IDF ile birleştirilir (`FeatureUnion`). Böylece model belirli kelimeleri ezberlemek yerine davranışsal kalıpları öğrenir.

### Cascade Sınıflandırıcı

```
E-posta → XGBoost → Emin mi?
                 ├── EVET (güven > eşik) → XGBoost kararı
                 └── HAYIR (belirsiz)   → BERT devreye girer
```

---

## 3. Kullanılan Veri Setleri

| Rol | Veri Seti | Boyut | Kaynak |
|-----|-----------|-------|--------|
| Eğitim (yarı) | Enron-Spam | ~15K e-posta | [AUEB](https://www2.aueb.gr/users/ion/data/enron-spam/) |
| Eğitim (tam) | SpamAssassin 2003 | ~4.3K e-posta | [Apache](https://spamassassin.apache.org/old/publiccorpus/) |
| Bağımsız Test 1 | Ling-Spam | ~2.9K e-posta | [AUEB](http://www.aueb.gr/users/ion/data/lingspam_public.tar.gz) |
| Bağımsız Test 2 | SpamAssassin 2002 | ~3.3K e-posta | [Apache](https://spamassassin.apache.org/old/publiccorpus/) |
| Bağımsız Test 3 | Enron 2. Yarı | ~15K e-posta | Eğitimde kullanılmayan yarı |

> **Önemli:** Test setlerindeki hiçbir e-posta eğitim verisinde bulunmamaktadır.

---

## 4. Kurulum

### Gereksinimler

- Python 3.10+
- CUDA destekli GPU (BERT için önerilir, CPU ile de çalışır)

### Paket kurulumu

```bash
cd spam_email_detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Arayüzü Başlat

Projeye bir `Streamlit` arayüzü eklendi. Eğitim akışını butonlarla çalıştırmak, sonuçları görselleştirmek ve tekil e-posta analizi yapmak için:

```bash
cd spam_email_detection
source .venv/bin/activate
streamlit run app.py
```

Arayüz şu bölümleri içerir:
- `Dashboard`: metrikler, split özeti, leakage raporu, confusion matrix / ROC / PR görselleri
- `Training`: klasik modelleri veya BERT eğitimini UI üzerinden başlatma
- `Email Analyzer`: hazır modeli seçip tek bir e-posta metnini anlık sınıflandırma
- `Presentation`: sunum sırasında izlenebilecek kısa anlatım akışı

---

## 5. Adım Adım Çalıştırma

### Adım 1 — Veri Setlerini İndir

**Enron-Spam** (eğitim verisi — zaten varsa atla):
```bash
# Enron klasörünü indirip çıkardıktan sonra:
python3 prepare_enron_csv.py /path/to/enron1
```

**SpamAssassin 2003** (eğitim verisi):
```bash
python3 prepare_spamassassin_csv.py
# data/raw/spamassassin.csv oluşturur (~4.3K e-posta)
```

**Ling-Spam** (bağımsız test seti 1):
```bash
python3 prepare_lingspam_csv.py
# data/raw/lingspam.csv oluşturur (~2.9K e-posta)
```

**SpamAssassin 2002** (bağımsız test seti 2 — farklı yıl):
```bash
# Otomatik indirilir:
mkdir -p data/sa2002_raw
for f in 20021010_easy_ham.tar.bz2 20021010_hard_ham.tar.bz2 20021010_spam.tar.bz2; do
  curl -L --insecure -o data/sa2002_raw/$f \
    "https://spamassassin.apache.org/old/publiccorpus/$f"
done
# Ardından:
python3 -c "
import tarfile, email, email.policy, csv
from pathlib import Path
# (prepare_spamassassin_csv.py ile aynı mantık, 2002 arsivleri icin)
"
```

### Adım 2 — Eğitim Verisini Hazırla

Enron'u yarıya indir (oranları koru):
```bash
python3 prepare_enron_half_csv.py
# data/raw/enron_half.csv oluşturur (~15K e-posta)
```

İki kaynağı birleştir ve deduplicate et:
```bash
python3 prepare_merged_csv.py
# data/raw/train_combined.csv oluşturur (~19K e-posta)
```

### Adım 3 — Klasik Modelleri Eğit

```bash
# train_combined.csv'yi ana veri seti olarak kullan:
cp data/raw/train_combined.csv data/raw/spam.csv
python3 run.py
```

Bu komut şu 5 modeli eğitir ve karşılaştırır:
- Multinomial Naive Bayes
- Logistic Regression
- Linear SVC
- Random Forest
- XGBoost

Çıktılar `results/` klasörüne kaydedilir.

### Adım 4 — BERT'i Eğit (GPU)

Tek eğitim:
```bash
python3 run.py --bert --epochs 3 --batch-size 16
```

Hiperparametre araması (3 farklı config dener, en iyisini seçer):
```bash
python3 bert_search.py
# A: düşük lr + güçlü regularizasyon
# B: orta lr + hafif regularizasyon  ← kazanan
# C: uzun bağlam (256 token)
```

### Adım 5 — Cross-Dataset Testi

Tek bir veri setinde eğitip diğerinde test et:
```bash
python3 cross_eval.py \
  --train data/raw/train_combined.csv \
  --external data/raw/lingspam.csv \
  --bert --reuse-bert \
  --out-dir results/cross_eval_lingspam
```

Her iki bağımsız test setinde aynı anda çalıştır:
```bash
python3 cross_eval.py --train data/raw/train_combined.csv \
  --external data/raw/lingspam.csv --bert --reuse-bert \
  --out-dir results/test_lingspam &

python3 cross_eval.py --train data/raw/train_combined.csv \
  --external data/raw/spamassassin_2002.csv --bert --reuse-bert \
  --out-dir results/test_sa2002 &
wait
```

### Adım 6 — Cascade Sınıflandırıcı

XGBoost + BERT cascade:
```bash
python3 cascade_eval.py --first-model XGBoost --thresholds 0.5 0.6 0.7 0.8 0.9
```

LinearSVC + BERT cascade:
```bash
python3 cascade_eval.py --first-model LinearSVC --thresholds 0.5 0.6 0.7 0.8 0.9
```

---

## 6. Sonuçlar

### 6.1 Ezber Testi — Enron-only Eğitim

| Model | İç Test F1 | SpamAssassin F1 | Düşüş |
|-------|-----------|-----------------|-------|
| LinearSVC | 0.991 | 0.633 | −0.358 |
| BERT | 0.991 | 0.673 | −0.318 |
| MultinomialNB | 0.987 | 0.679 | −0.308 |

> Tek veri setiyle eğitilen modeller %99 görünür başarı gösterir, ancak farklı bir veri setinde %63'e düşer. **Bu ezberdir.**

### 6.2 Combined Eğitim — Bağımsız Test Setleri

**Ling-Spam (hiç görülmemiş, 2.9K e-posta):**

| Model | F1 | ROC-AUC |
|-------|----|---------|
| XGBoost | **0.863** | 0.978 |
| MultinomialNB | 0.831 | 0.984 |
| LogisticRegression | 0.769 | 0.986 |
| BERT | 0.726 | 0.955 |
| LinearSVC | 0.724 | 0.973 |

**SpamAssassin 2002 (hiç görülmemiş, farklı yıl, 3.3K e-posta):**

| Model | F1 | ROC-AUC |
|-------|----|---------|
| BERT | **0.855** | 0.983 |
| MultinomialNB | 0.843 | 0.961 |
| LinearSVC | 0.839 | 0.984 |
| LogisticRegression | 0.831 | 0.971 |
| XGBoost | 0.826 | 0.980 |

### 6.3 BERT Hiperparametre Araması

| Config | Açıklama | Val F1 |
|--------|----------|--------|
| **B_standard** ← kazanan | lr=3e-5, wd=0.01, len=128 | **0.9865** |
| C_long_context | lr=2e-5, wd=0.05, len=256 | 0.9843 |
| A_regularized | lr=2e-5, wd=0.10, len=128 | 0.9798 |

En iyi BERT (B_standard) sonuçları:
- Enron 2. Yarı (hiç görülmemiş): **F1 = 0.988**
- Ling-Spam (hiç görülmemiş): **F1 = 0.726**

---

## 7. Cascade Sınıflandırıcı

### Fikir

BERT her e-posta için çalıştırılmak yerine yalnızca XGBoost'un belirsiz kaldığı e-postalar için devreye girer. Bu hem hızı korur hem doğruluğu artırır.

### Ling-Spam Sonuçları

| Yöntem | BERT'e Giden | F1 |
|--------|-------------|-----|
| XGBoost only | %0 | 0.863 |
| **XGBoost + BERT (eşik=0.5)** | **%16** | **0.876** |
| BERT only | %100 | 0.726 |

**Sadece belirsiz %16'lık dilimi BERT'e göndermek F1'i 0.863 → 0.876'ya yükseltti.**

### SpamAssassin 2002 Sonuçları

| Yöntem | BERT'e Giden | F1 |
|--------|-------------|-----|
| XGBoost only | %0 | 0.826 |
| XGBoost + BERT (eşik=0.9) | %30 | 0.856 |
| **BERT only** | **%100** | **0.855** |

**%30 BERT kullanımıyla BERT-only ile aynı performans elde edildi.**

### Neden LinearSVC Cascade Çalışmıyor?

LinearSVC, eşik=0.5'te bile e-postaların %88'ini belirsiz sayar — model karar sınırını çok geniş tutar, neredeyse her şeyi BERT'e devretmek zorunda kalır. Bu, LinearSVC'nin cross-dataset'te zaten zayıf olduğunun işaretidir.

---

## 8. Proje Yapısı

```
spam_email_detection/
│
├── run.py                        # Ana eğitim: klasik modeller
├── bert_search.py                # BERT hiperparametre araması (3 config)
├── cross_eval.py                 # Cross-dataset değerlendirme
├── cascade_eval.py               # XGBoost + BERT cascade test
│
├── prepare_enron_csv.py          # Enron ham klasörlerini CSV'ye çevirir
├── prepare_enron_half_csv.py     # Enron'u %50 örnekler (oranı korur)
├── prepare_spamassassin_csv.py   # SpamAssassin 2003 indirir ve CSV yapar
├── prepare_lingspam_csv.py       # Ling-Spam indirir ve CSV yapar
├── prepare_merged_csv.py         # Enron_half + SpamAssassin birleştirir
│
├── src/
│   ├── data_utils.py             # Veri yükleme, temizleme, normalizasyon
│   ├── modeling.py               # Model tanımları, FeatureUnion, eğitim
│   ├── bert_model.py             # DistilBERT eğitim ve tahmin
│   └── evaluation.py            # Metrik hesaplama, split oluşturma
│
├── data/
│   └── raw/
│       ├── spam.csv              # Aktif eğitim verisi (train_combined kopyası)
│       ├── train_combined.csv    # Enron_half + SpamAssassin 2003 (~19K)
│       ├── enron_half.csv        # Enron'un %50'si (~15K)
│       ├── enron_second_half.csv # Enron'un hiç kullanılmayan %50'si
│       ├── spamassassin.csv      # SpamAssassin 2003 (~4.3K)
│       ├── spamassassin_2002.csv # SpamAssassin 2002 — bağımsız test
│       └── lingspam.csv          # Ling-Spam — bağımsız test
│
├── models/
│   ├── bert/best/                # En iyi BERT modeli (B_standard config)
│   └── *.joblib                  # En iyi klasik model (joblib formatı)
│
└── results/
    ├── MASTER_EMAIL_RESULTS.csv  # Tüm deneylerin özet tablosu
    ├── metrics.csv               # Combined iç test sonuçları
    ├── metrics_with_bert.csv     # BERT dahil tüm model karşılaştırması
    ├── cascade/                  # Cascade deneyleri
    ├── bert_search/              # BERT hiperparametre araması
    ├── cross_eval_*/             # Cross-dataset deneyleri
    └── *.png                     # Confusion matrix ve ROC grafikleri
```

---

## Temel Çıkarımlar

1. **Tek veri setiyle eğitim ezber yaratır.** Enron-only modeller iç testte %99, bağımsız testte %63 gösterdi.

2. **Çok kaynaklı eğitim ezberi kırar.** Enron_half + SpamAssassin ile eğitilen modeller bağımsız e-posta setlerinde %83-88 F1 elde etti.

3. **Davranışsal özellikler genellemeyi artırır.** TF-IDF + URL/HTML/büyük harf oranları gibi özellikler domain değişimine daha dayanıklıdır.

4. **Cascade mimari en verimli çözümdür.** XGBoost belirsiz %16'yı BERT'e devrederek hem hız hem doğruluk kazandı.

5. **LinearSVC iç testte 1. ama cross-dataset'te zayıf.** Karar sınırını çok keskin çiziyor, yeni dağılımlara adapte olmuyor.

6. **BERT her zaman en iyisi değildir.** Küçük, çok kaynaklı veri setlerinde XGBoost + davranışsal özellikler BERT'i geçebilir. BERT'in gerçek gücü cascade'de, belirsiz e-postalarda ortaya çıkıyor.
