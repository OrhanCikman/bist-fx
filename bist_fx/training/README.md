# Training (Eğitim) Katmanı

Bu klasör, `models` klasöründe tanımlanan yapay zeka modellerini veri ile eğitmekten sorumludur.

## İçerik
- **`trainer.py`**: `MultiTaskLSTM` modeli için eğitim döngüsünü (training loop) yönetir. Erken durdurma (early stopping), en iyi modeli kaydetme (checkpointing) ve validasyon setindeki başarıya göre model seçimi işlemlerini yapar.
- **`direction_trainer.py`**: `DirectionLSTM` modeli için eğitim döngüsünü yönetir. Bu eğitici ayrıca sınıflandırma eşiğini (threshold tuning) optimum F1 skorunu verecek şekilde ayarlar.
