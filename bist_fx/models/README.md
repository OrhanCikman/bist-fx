# Models (Model) Katmanı

Bu klasör, yapay zeka modellerinin mimarilerini barındırır. Modeller, PyTorch (`torch.nn.Module`) kullanılarak inşa edilmiştir.

`core` ve (bazı yardımcı fonksiyonlar için) `data` katmanlarına bağımlıdır.

## İçerik
- **`attention.py`**: LSTM çıktılarının üzerine uygulanan özel Attention (dikkat) mekanizması.
- **`losses.py`**: Yön tahmini için dengesiz veri sınıflarında başarımı artıran `FocalLoss` hata fonksiyonu.
- **`lstm.py`**: Temel model olan çoklu görevli (`MultiTaskLSTM`) mimari. Hem fiyatı hem yönü aynı anda tahmin eder. Ayrıca veriyi modele besleyen PyTorch Dataset sınıflarını içerir.
- **`direction.py`**: Sadece BIST100 yönüne odaklanan, özel veri artırma (noise augmentation) teknikleri kullanan alternatif LSTM mimarisi (`DirectionLSTM`).
