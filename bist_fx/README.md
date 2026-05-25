# BIST-FX Modüler Paketi

Bu klasör (`bist_fx`), BIST-FX projesinin modüler ve temiz mimariye sahip çekirdek kod tabanıdır. Daha önceki monolitik (tek parça) script dosyaları, sorumluluklarına göre katmanlara ayrılmıştır.

## Bağımlılık (Dependency) Kuralı
Modüller arası bağımlılık tek yönlüdür ve şu sırayı takip eder:
`core ← data ← models ← training ← evaluation ← api`

Yani `core` hiçbir yeri import etmezken, `api` diğer tüm modülleri kullanabilir.

## Klasör Yapısı Özeti
- **`core/`**: Proje genelindeki sabitler, semboller ve feature (özellik) yapılandırmaları.
- **`data/`**: Veri indirme, teknik indikatör hesaplama ve veriyi train/valid/test olarak bölme işleri.
- **`models/`**: PyTorch tabanlı derin öğrenme mimarileri (LSTM, Attention vb.).
- **`training/`**: Modellerin eğitim döngüleri (training loop).
- **`evaluation/`**: Performans ölçümleri, baseline algoritmalar ve görselleştirmeler.
- **`api/`**: FastAPI sunucusu ve dış dünyaya (örneğin Flutter uygulamasına) açılan endpoint'ler.
