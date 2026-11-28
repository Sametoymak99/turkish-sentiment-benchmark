# Türkçe Ürün Yorumlarında Duygu Analizi: Transformer Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sametoymak99/turkish-sentiment-benchmark/blob/main/notebooks/duygu_analizi_model_karsilastirma.ipynb)

Türkçe e-ticaret ürün yorumlarında ikili duygu sınıflandırması (`olumlu` / `olumsuz`) için Türkçe odaklı, damıtılmış ve çok dilli önceden eğitilmiş transformer encoder modellerini (**BERTurk**, **DistilBERTurk**, **XLM-RoBERTa**) veri sızıntısından arındırılmış ortak bir deney düzeneğinde karşılaştıran açık kaynaklı çalışma.

## Öne Çıkanlar

- **Veri sızıntısı (leakage) kontrolü:** Kaynak veri bölümleri (`train`, `validation`, `test`) korunarak bölüm içi ve bölümler arası birebir metin tekrarları temizlenmiştir.
- **Adil model karşılaştırması:** Üç model aynı sınıf dengeli alt örneklem, aynı rastgelelik tohumu (`seed=42`) ve ortak hiperparametrelerle ince ayarlanmıştır (`fine-tuning`).
- **Tekrarlanabilir akış:** Hem yerel Python ortamında (`scripts/run_experiment.py`) hem de Google Colab üzerinde (`notebooks/duygu_analizi_model_karsilastirma.ipynb`) uçtan uca çalıştırılabilir.

## Deney Sonuçları

Deney kurulumu: `2.000` eğitim, `400` doğrulama ve `400` test yorumu (sınıf başına eşit dağılım), `1 epoch`, `batch_size=8`, `max_length=128`, `learning_rate=2e-5`, `seed=42` (CPU).

| Model | Hugging Face Kimliği | Parametre | Accuracy | Macro Precision | Macro Recall | Macro F1 | Eğitim Süresi |
|---|---|---:|---:|---:|---:|---:|---:|
| **BERTurk** | `dbmdz/bert-base-turkish-cased` | 110.6M | **0.8525** | **0.8525** | **0.8525** | **0.8525** | 10.7 dk |
| **XLM-RoBERTa** | `FacebookAI/xlm-roberta-base` | 278.0M | 0.8325 | 0.8332 | 0.8325 | 0.8324 | 17.8 dk |
| **DistilBERTurk** | `dbmdz/distilbert-base-turkish-cased` | 68.1M | 0.7650 | 0.7703 | 0.7650 | 0.7638 | **5.5 dk** |

![Macro F1 Karşılaştırması](outputs/macro_f1_comparison.png)

![Confusion Matrix Karşılaştırması](outputs/confusion_matrices.png)

> **Not:** Bu metrikler sınıf dengeli alt örneklem üzerindeki tek epoch ve tek seed sonuçlarıdır. Kaynak platformun doğal sınıf dağılımına doğrudan genellenmemelidir; GPU ortamında örneklem ve epoch sayısı artırılarak deney genişletilebilir.

## Proje Yapısı

```text
├── data/
│   └── experiment_sample.csv                     # Deneyde kullanılan 2.800 satırlık dengeli örneklem
├── notebooks/
│   └── duygu_analizi_model_karsilastirma.ipynb   # Google Colab uyumlu uçtan uca deney defteri
├── outputs/
│   ├── confusion_matrices.png                    # Test kümesi hata matrisleri
│   ├── experiment_config.json                    # Deney hiperparametreleri ve ortam bilgisi
│   ├── macro_f1_comparison.png                   # Model karşılaştırma grafiği
│   ├── model_metrics.csv                         # Ölçülen test metrikleri
│   └── test_predictions.csv                      # Tüm modellerin test kümesi tahminleri
├── scripts/
│   └── run_experiment.py                         # Tekrarlanabilir yerel eğitim ve değerlendirme betiği
└── requirements.txt                              # Python bağımlılıkları
```

## Kurulum ve Çalıştırma

### 1. Yerel Ortamda Çalıştırma

```bash
pip install -r requirements.txt
python scripts/run_experiment.py
```

### 2. Google Colab Üzerinde Çalıştırma

1. `notebooks/duygu_analizi_model_karsilastirma.ipynb` dosyasını Google Colab'da açın.
2. Çalışma zamanı ayarlarından GPU (ör. T4) seçin.
3. Hücreleri sırasıyla çalıştırın; veri seti ve ön eğitimli modeller Hugging Face üzerinden otomatik indirilir ve tüm çıktılar `outputs/` klasörüne kaydedilir.

## Veri Seti ve Lisans

Çalışmada BOUN TabiLab tarafından paylaşılan [Turkish Product Reviews](https://huggingface.co/datasets/boun-tabilab/Turkish-Product-Reviews) veri seti (`CC-BY-SA 4.0`) kullanılmıştır. Tekilleştirme ve bölümler arası çakışma temizliği sonrasında kaynak veri setinde `163.716` train, `34.945` validation ve `34.846` test kaydı yer almaktadır.
