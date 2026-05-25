# Data (Veri) Katmanı

Bu klasör, ham finansal verinin indirilmesi, işlenmesi ve modellerin anlayacağı formata getirilmesinden sorumludur.

Yalnızca `core` katmanına bağımlıdır.

## İçerik
- **`downloader.py`**: Yahoo Finance üzerinden günlük fiyat verilerinin (`yfinance` kütüphanesi ile) çekilmesi.
- **`features.py`**: Teknik indikatörlerin (Hareketli Ortalamalar, RSI, MACD, Volatilite vb.) hesaplanarak ham veriye eklenmesi.
- **`splitter.py`**: Veri setinin tarih bazlı olarak eğitim (train), doğrulama (valid) ve test setlerine bölünmesi.
- **`pipeline.py`**: Tüm veri indirme ve işleme sürecini baştan sona çalıştıran ve dosyaları (`.csv`) kaydeden yönetici modül (`DatasetBuilder`).
