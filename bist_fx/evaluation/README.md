# Evaluation (Değerlendirme) Katmanı

Eğitilmiş modellerin performansının ölçüldüğü, diğer basit algoritmalarla karşılaştırıldığı ve gelecek tahminlerinin yapıldığı katmandır.

## İçerik
- **`metrics.py`**: MAE, RMSE, Doğruluk (Accuracy), F1 skoru gibi tüm matematiksel ölçüm fonksiyonlarını tek bir çatı altında toplar.
- **`baselines.py`**: LSTM'in başarısını kıyaslamak için Naive (dünkü fiyat), Hareketli Ortalama (MA-5), Random Forest, Prophet ve ARIMA gibi standart modellerin kodlarını içerir.
- **`evaluator.py`**: Modelin test seti üzerindeki genel başarımını çıkarır ve sonuçları karşılaştırmalı bir tablo olarak json/csv formatında kaydeder.
- **`forecaster.py`**: Çoklu zaman diliminde (Multi-step / Multi-horizon) yürüyüşlü ileri (walk-forward) ve otoregresif yöntemlerle tahmin üretimini gerçekleştirir.
- **`plotter.py`**: `matplotlib` kullanarak fiyat karşılaştırma grafikleri, eğitim geçmişi (loss curve) ve tahmin başarım grafiklerini çizer.
