# Core (Çekirdek) Katmanı

Bu klasör, projenin **en alt katmanıdır** ve başka hiçbir `bist_fx` modülüne bağımlı değildir.

Amacı, projede sıklıkla kullanılan sabit değerleri, dosya yollarını ve tanımlamaları tek bir merkezden yönetmektir.

## İçerik
- **`config.py`**: Model eğitim parametreleri (batch size, epoch vb.) ve projedeki standart dosya/klasör yolları (örneğin veri ve model klasörleri).
- **`assets.py`**: İşlem gören enstrümanların (BIST100, Döviz, Altın ve Hisseler) Yahoo Finance sembolleri ve etiketleri.
- **`features.py`**: Modellerin girdisi olacak olan özelliklerin (feature) tam listesi ve hedef (target) kolonlarının tanımları. Sıralama çok önemlidir çünkü veriyi ölçeklendirme (scaler) bu sıraya güvenir.
