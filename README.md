# Yapay Zeka Destekli Kişiselleştirilmiş Cilt Bakımı ve İçerik Analizi

Bu repo; **AI Skincare Personalization** veri setini kullanarak:

- Ürün içeriklerini temizleyip vektörleştirir (TF-IDF / opsiyonel Word2Vec / opsiyonel Sentence-BERT)
- **LightFM** ile hibrit öneri sistemi kurar (user + item özellikleri); LightFM kurulu değilse
  otomatik olarak **content-based cosine similarity** fallback'ine geçer
- Kullanıcı **severity** hedeflerini (Acne/Dryness/Pigmentation/Aging/Sensitivity) **MultiOutputRegressor** ile tahmin eder
- **Streamlit** arayüzünde önerileri, değerlendirme metriklerini, açıklamaları ve bias raporlarını gösterir
- **Precision@K / Recall@K / NDCG@K / MAP@K** ile öneri kalitesini popülerlik ve rastgele
  baseline'lara karşı ölçer
- **SHAP** ile severity tahminlerini, **içerik örtüşmesi (ingredient overlap)** ile ürün
  önerilerini açıklar
- Model hata dengesi (MAE) **ve** öneri maruziyeti (exposure/fiyat/çeşitlilik) açısından
  **iki ayrı** bias/fairness raporu üretir
- `pytest` ile birim testleri içerir

> Not: Kodlar sütun isimlerini otomatik bulacak şekilde yazılmıştır (bkz. `src/skincare/data.py`).
> Dataset farklı sürümse bile çoğu durumda çalışır.

---

## 1) Kurulum

### Windows (PowerShell)
```bash
cd skincare_ai_project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### macOS / Linux
```bash
cd skincare_ai_project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2) Tek Komutla Çalıştırma

Streamlit arayüzünü başlatır:

```bash
python run.py
```

Eğer istersen:
```bash
streamlit run src/app.py
```

İlk çalıştırmada modeller eğitilip `artifacts/` klasörüne cache'lenir; sonraki
çalıştırmalar bu cache'i kullanır (hızlıdır). Cache'i temizlemek için
`artifacts/` klasöründeki `.joblib` dosyalarını silmen yeterli.

### Komut satırından değerlendirme (Streamlit açmadan)

Bitirme projesi raporunda kullanılabilecek metrik tablosunu doğrudan üretmek için:

```bash
python scripts/run_evaluation.py --k 10 --sample-users 500 --embedding tfidf
```

Bu, `artifacts/evaluation_report.csv` dosyasını üretir: model, popülerlik baseline
ve rastgele baseline'ın Precision@K / Recall@K / NDCG@K / MAP@K / Coverage /
Diversity metriklerini karşılaştırmalı olarak içerir.

### Testleri çalıştırma

```bash
pytest tests/ -v
```

---

## 3) Uygulamada Neler Var?

Arayüz 5 sekmeden oluşur:

### 🎯 Öneriler
- **Cold-start**: Kullanıcı bilgileri (Skin Type / Skin Tone / Climate / Diet) ile öneri üretilir.
  - LightFM kuruluysa: yeni kullanıcının özniteliklerinden **doğrudan feature-tabanlı** tahmin
    yapılır (gerçek cold-start; "en yakın tek kullanıcıyı kopyala" yaması değil).
  - LightFM yoksa: en yakın 5 komşu kullanıcının ortalama etkileşim profili kullanılır.
- **Mevcut kullanıcı**: Dataset içinden bir kullanıcı ID seçip öneri alınabilir.
- **"Neden bu ürün önerildi?"**: önerilen ürünün, referans kullanıcının beğendiği ürünlerle
  ortak bileşenlerini (ingredient overlap) gösterir.
- **Severity tahmini + SHAP açıklaması**: hangi özniteliğin (ör. Skin_Type_Oily) tahmine ne
  kadar katkı yaptığı gösterilir.

### 📈 Değerlendirme
- Kullanıcı bazlı **train/test ayrımı** (leave-N-out) ile model SADECE train verisiyle
  yeniden eğitilir, test setindeki gizli etkileşimler tahmin edilmeye çalışılır.
- **Precision@K, Recall@K, NDCG@K, MAP@K** hesaplanır.
- **Popülerlik** ve **rastgele** baseline'larla karşılaştırmalı bar grafik gösterilir.
- **Coverage** (kataloğun ne kadarı önerilebiliyor) ve **Diversity** (öneri listesi içi çeşitlilik)
  raporlanır.

### 🧬 Görselleştirme
- Skin tone dağılımı (Plotly histogram)
- Ürün embedding görselleştirme: t-SNE (veya UMAP varsa UMAP) ile 2D

### ⚖️ Bias / Fairness
- **Model hata dengesi**: seçilen grup koluna (Skin Tone, Budget Level, Diet, Climate) göre
  severity regresyon modelinin MAE'si karşılaştırılır.
- **Öneri maruziyeti (exposure)**: farklı gruplara önerilen ürünlerin ortalama fiyatı, marka
  çeşitliliği ve benzersiz ürün sayısı karşılaştırılır — bir modelin hata dengesinde iyi olması,
  önerilerinin de dengeli olduğu anlamına gelmez; bu ikisi ayrı ayrı ölçülür.
- Otomatik metinsel özet (`fairness_summary`).

### 🔐 Etik
- Kısa etik/gizlilik notu ve sistemin sınırlamaları.

---

## 4) Proje Yapısı

```
skincare_ai_project/
  data/
    users.csv
    products.csv
    interactions.csv
  artifacts/                    # eğitim çıktıları + loglar burada cache'lenir
  scripts/
    run_evaluation.py           # Streamlit'siz, komut satırından değerlendirme
  src/
    app.py                      # Streamlit uygulaması (5 sekme)
    skincare/
      data.py                   # veri okuma + kolon tespiti
      preprocess.py              # ingredient temizleme
      features.py                # TF-IDF / Word2Vec / SBERT embedding
      recommender.py             # LightFM hibrit + content-based fallback + gerçek cold-start
      concern.py                  # severity tahmini
      bias.py                     # hata dengesi (MAE) + öneri maruziyeti (exposure) fairness
      evaluation.py                # Precision@K/Recall@K/NDCG@K/MAP@K + baseline'lar + coverage/diversity
      explainability.py            # SHAP (severity) + ingredient-overlap (öneri) açıklamaları
      viz.py                        # t-SNE/UMAP + plotly yardımcıları
      utils/
        io.py                       # joblib cache yardımcıları
        logging_config.py           # merkezi loglama (artifacts/app.log)
  tests/
    test_data.py
    test_preprocess.py
    test_evaluation.py
    test_concern.py
    test_bias.py
  run.py                          # tek komutla çalıştırma
```

---

## 5) Mimari Özet

```
users.csv, products.csv, interactions.csv
            │
            ▼
   data.py (kolon tespiti) ──► preprocess.py (ingredient temizleme)
            │                              │
            ▼                              ▼
   features.build_user_features   features.build_item_features
   (OHE: skin type/tone/climate/diet)   (TF-IDF / Word2Vec / SBERT)
            │                              │
            └──────────────┬───────────────┘
                            ▼
                  recommender.build_recommender
             (LightFM hibrit  |  content-based fallback)
                            │
        ┌───────────────────┼────────────────────┐
        ▼                   ▼                     ▼
  recommend_for_       cold_start_recommend   evaluation.py
  existing_user()      (gerçek feature-tabanlı  (Precision/Recall/
                         LightFM cold-start)      NDCG/MAP + baseline'lar)
        │                   │
        └─────────┬─────────┘
                   ▼
        explainability.py (ingredient overlap)

users.csv ──► concern.train_severity_regressor ──► predict_severity()
                                │                          │
                                ▼                          ▼
                          bias.py (MAE/exposure)   explainability.explain_severity_prediction (SHAP)
```

---

## 6) Değerlendirme Metodolojisi (Neden Önemli?)

Önceki sürümde model hiç train/test ayrımı yapılmadan tüm veriyle eğitiliyor ve
değerlendirilmiyordu — yani "öneriler iyi mi?" sorusunun cevabı yoktu. Bu sürümde:

1. Her kullanıcının etkileşimlerinin bir kısmı (%40) **test**'e ayrılır
   (kullanıcı bazlı leave-N-out; az etkileşimi olan kullanıcılar tamamen train'de kalır).
   Test kümesinde 3.0 ve üzeri puanlar "olumlu" (ilgili) kabul edilir.
2. Model SADECE train verisiyle yeniden eğitilir.
3. Test'teki gizlenmiş etkileşimler, modelin ürettiği Top-K öneriler arasında bulunuyor mu diye
   ölçülür (Precision@K, Recall@K, NDCG@K, MAP@K).
4. Aynı ölçüm popülerlik ve rastgele baseline'lar için de yapılır; modelin bu basit
   baseline'lardan gerçekten daha iyi olup olmadığı görülür.

Bu metodoloji `src/skincare/evaluation.py` içinde saf pandas/numpy ile, LightFM'e bağımlı
olmayacak şekilde yazılmıştır; bu yüzden hem LightFM hem content-based fallback modunda çalışır.

---

## 7) Etik / Gizlilik Notu

- Kişisel kimlik bilgisi yok; sadece kategorik özellikler + sayısal skorlar kullanılıyor.
- İki ayrı bias kontrolü: (1) model hatası, (2) öneri maruziyeti — farklı skin tone / bütçe
  gruplarında performans ve öneri kalitesi farkı raporlanıyor.
- Model çıktıları öneri amaçlıdır; tıbbi teşhis/tedavi yerine geçmez.
- Severity tahminleri SHAP ile, ürün önerileri ingredient-overlap ile açıklanır; sistem
  "kara kutu" değildir.

---

## 8) Bilinen Sınırlamalar

- LightFM kurulu olmadığında content-based fallback, kullanıcı-ürün etkileşim geçmişine ve
  TF-IDF içerik benzerliğine dayanır; kolektif filtreleme (collaborative filtering) gücü
  LightFM moduna göre daha zayıftır.
- SBERT / Word2Vec embedding yöntemleri opsiyonel kütüphaneler gerektirir; kurulu değilse
  uygulama açık bir hata mesajıyla bunu bildirir.
- Değerlendirme metrikleri sentetik veri setinin etkileşim yoğunluğuna bağlıdır; gerçek
  kullanıcı verisiyle sonuçlar farklılık gösterebilir.
