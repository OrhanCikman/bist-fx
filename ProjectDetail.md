# BIST + FX Direction Project

This project builds a merged daily dataset for BIST 100 (`XU100.IS`), USD/TRY (`USDTRY=X`), and EUR/TRY (`EURTRY=X`) and trains deep learning models to predict the next day's market direction.

**Important Note:** The project has been recently refactored into a clean, modular architecture. All core logic now resides inside the `bist_fx/` package.

## Project Structure (`bist_fx/`)

- **`core/`**: Centralized configuration, constants, and feature lists.
- **`data/`**: Data downloading, processing pipelines, and dataset building.
- **`models/`**: PyTorch neural network architectures (e.g., `DirectionLSTM`).
- **`training/`**: Training loops, loss functions (including `FocalLoss`), and evaluation logic.
- **`evaluation/`**: Baseline comparisons and forecasting tools.
- **`api/`**: FastAPI server for providing predictions to the Flutter frontend.

## How to Run (New Commands)

The old root scripts (like `build_dataset.py`, `train_lstm.py`) have been deprecated in favor of running modules from the `bist_fx` package.

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Build the Dataset:**
   ```bash
   python -m bist_fx.data.pipeline
   ```

3. **Train the Directional Model (Classification):**
   ```bash
   python -m bist_fx.training.direction_trainer
   ```

4. **Start the API Server:**
   ```bash
   uvicorn bist_fx.api.main:app --reload --port 8000
   ```

## Output Data

The data pipeline writes processed datasets and models to the `data/` directory at the project root:
- `data/raw/`: Raw downloaded CSV files
- `data/processed/`: Merged datasets ready for training
- `data/models/`: Saved `.pth` model weights
- `data/plots/`: Visualizations of training loss and predictions

## Diagnostic Test Suite (Yeni — 2026-05-24)

Modellerin gerçekten öğrenip öğrenmediğini ölçen pytest tabanlı bir tanı paketi
eklendi. Mevcut tüm modelleri (perasset_lstm, perasset_rnn, multihorizon_lstm,
forecaster_direct, forecaster_ar) **return uzayında** test eder.

### Ne yapar?
7 farklı diagnostik testi 14 asset × 5 model üzerinde koşturur (toplam 490 test):

- `test_return_correlation`     — corr(pred_ret, actual_ret) ≥ 0.05
- `test_return_variance`        — std(pred_ret)/std(actual_ret) ≥ 0.05 (MSE tembelliği)
- `test_beats_naive_baseline`   — MAE_model < MAE_naive
- `test_direction_accuracy`     — yön doğruluğu ≥ %52
- `test_residual_autocorrelation` — |ACF lag-1| < 0.40
- `test_mincer_zarnowitz`       — β anlamlı pozitif (akademik skill testi)
- `test_shift_lag_signature`    — "1 gün gecikmeli kopya" tespiti

### Nasıl çalıştırılır?

```bash
# 1) (Gerekirse) checkpoint'lerden series JSON'larını üret:
python -m scripts.build_series

# 2) Tüm tanı testlerini koştur:
pytest tests/ -v

# Tek bir asset için:
pytest tests/ -v --asset xu100

# Tek bir model için:
pytest tests/ -v --model forecaster_direct
```

### Çıktılar
- **`test_log.txt`** — Model × test PASS matrisi (özet).
- **`test_rapor.txt`** — Detaylı yorum, 6 maddelik kök sebep analizi (ihtimaller A–F),
  öncelikli eylemler listesi.

### Mevcut Durum (özet)
- **490 test → 234 PASS / 256 FAIL** (başlangıç).
- En iyi model: **forecaster_ar** (64/98).
- En kötü model: **multihorizon_lstm** (32/98).
- Hiçbir modelde "1 gün geç kopya" sendromu yok (shift testi 14/14 PASS her modelde).
- Hocanın gördüğü "lagging" görüntüsü aslında **MSE tembelliği** sonucu (varyans ~0).

### Deney 1 — MSE Ağırlığı = 0 (uygulandı, 2026-05-24)
- `_add_common_args` default'ları artık `--mse-weight 0.0  --dir-weight 1.0`
  (`bist_fx/training/multihorizon_trainer.py:201-204`).
- perasset_lstm yeniden eğitildi (CUDA, GTX 1650 Ti, ~3 dk).
- Sonuç: **34/98 → 38/98 (+4)**. İyileşme var ama köklü değil.
- Hâlâ baskın problemler: residual otokorelasyon (D), feature zayıflığı (B).

Detaylar için `test_rapor.txt`'yi oku (Bölüm 6 + 7).

## Changelog — 2026-05-24 (Diagnostic & Cleanup Session)

Bu oturumda yapılan tüm değişiklikler. Arkadaşa yol göstermek için kronolojik:

### 1. Eski Wrapper Dosyaları Silindi
Ana dizindeki şu wrapper dosyaları kaldırıldı (`windsurf.md` GÖREV 5):
- `build_dataset.py`, `train_lstm.py`, `train_direction.py`
- `evaluate_models.py`, `baseline_models.py`, `forecast_multistep.py`
- Eski `api/` klasörü (sadece `bist_fx/api/` kullanılıyor)

### 2. Pytest Tanı Paketi Eklendi
- `tests/test_model_diagnostics.py` — 7 diagnostic test (return uzayında).
- `tests/conftest.py` — çoklu model adaptörü, otomatik series JSON keşfi.
- `pytest` + `statsmodels` venv'e eklendi.

### 3. Series Üretici Script
- `scripts/build_series.py` — checkpoint'lerden inference koşturup
  `perasset_lstm_series.json`, `perasset_rnn_series.json`,
  `multihorizon_lstm_series.json` üretir. Yeniden eğitim YAPMAZ.
- Eski/yeni checkpoint anahtar adı uyumsuzluğu için otomatik remap içerir
  (`attention.` → `attn.`, `layer_norm.` → `norm.`).

### 4. Test Çıktıları
- `test_log.txt` — model × test PASS matrisi (özet).
- `test_rapor.txt` — detaylı analiz + 6 maddelik kök sebep ihtimal listesi.

### 5. MSE Tembelliği Düzeltmesi (Deney 1)
**Kod değişikliği**: `bist_fx/training/multihorizon_trainer.py:201-204`
```python
parser.add_argument("--mse-weight", type=float, default=0.0)  # eski: 0.5
parser.add_argument("--dir-weight", type=float, default=1.0)  # eski: 0.5
```
Bu default `_add_common_args` üzerinden hem `multihorizon_trainer` hem
`perasset_trainer` için geçerli.

**Sonuç**: perasset_lstm 34/98 → 38/98 (+4). Hipotez kısmen doğru ama
köklü çözüm değil.

### 6. Yapılması Gerekenler (öncelikli)
`test_rapor.txt` Bölüm 7'de tam liste var, kısaca:
1. **Residual otokorelasyon düzeltme** (D) — `bist_fx/models/multihorizon.py`
   içinde `ret_mean / ret_std` unscale audit'i.
2. **Makro feature ekleme** (B) — FED faizi, DXY, VIX, brent, M2 vb.
3. **Hedefi 5 günlük ortalama yön'e çevirme** (C).
4. Walk-forward k-fold validasyon (E).
5. `multihorizon_lstm` ve `perasset_rnn`'i yeni default'larla yeniden
   eğitme (sadece perasset_lstm yenilendi).

### 7. Hızlı Doğrulama (CI olarak kullanılabilir)
```bash
source venv/bin/activate
python -m scripts.build_series           # yeni series üret
pytest tests/ -v                          # tüm modelleri test et
cat test_log.txt                          # özet tablo
```

### 8. Prophet & ARIMA Multi-Horizon Entegrasyonu ve Arayüz Temizliği (akşam oturumu)

**a) Prophet & ARIMA Modelleri Geleceğe Yönelik Tahmin Bölümüne Taşındı:**
- Prophet ve ARIMA artık `multihorizon` (Model Seç) altyapısının birinci sınıf vatandaşıdır.
- `/api/multihorizon/test/{asset}` endpoint'i güncellenerek Prophet/ARIMA gibi makine öğrenmesi/istatistiksel modeller için diskteki pre-computed serileri okuyan fallback mekanizması kuruldu.
- Önceden var olan ve uyuşmazlığa yol açan `sklearn` modeli hem backend hem de Flutter seçim çiplerinden kaldırıldı.

**b) Eski "Forecast Comparison" Bölümü Kaldırıldı:**
- `detail_screen.dart` üzerindeki Forecast Comparison grafiği, butonları ve çipleri arayüzden tamamen temizlenerek tüm modeller tek bir tahmin ekranında konsolide edildi.
- Buna bağlı olarak gereksiz duruma düşen `/api/forecast` endpoint'i ve arayüzdeki referansları temizlendi.

**c) Dinamik Model Performansı ve Büyük/Küçük Harf Normalizasyonu:**
- En alttaki "Model Performansı" kartı, seçilen modelin test dönemi verisindeki genel metrikleri (`overallMetrics`) okuyacak şekilde dinamik hale getirildi. Model seçimi değiştikçe metrik kartı da otomatik güncellenir.
- Prophet/ARIMA modellerinin sonuç dosyalarındaki büyük harfli metrik anahtarları (`MAE`, `RMSE`, `Accuracy`) API katmanında standardize edilerek Flutter tarafındaki `HorizonMetric` modelinin bu verileri doğru okuması ve tablonun (`—` yerine) dolması sağlandı.

**d) Tanı Paketi Otomatik Keşif (Dynamic Discovery) Desteği:**
- `tests/conftest.py` güncellenerek `perasset_*_series.json` dosyalarını dinamik tarayacak şekilde ayarlandı. Artık GRU, Prophet ve ARIMA modelleri de hiçbir kod değişikliği gerektirmeden otomatik olarak pytest tanı testleri kapsamına dahil edilmektedir (örn: `pytest tests/ --model perasset_arima -v`).

## Agent Kılavuzu — Tanı Paketini Anlama ve Kullanma

Bu bölüm bir AI agent'ın (veya yeni gelen geliştiricinin) **test paketini
yorumlaması** için referans niteliğindedir.

### Dosya Yapısı
```
tests/
├── conftest.py                  # Model adaptörleri + pytest parametrize
├── test_model_diagnostics.py    # 7 diagnostic test
└── __init__.py

scripts/
└── build_series.py              # Checkpoint → series JSON üretici
```

### `conftest.py` Ne Yapar?
- `data/processed/` altındaki **series JSON dosyalarını otomatik keşfeder**.
  Şu modeller destekleniyor:
  - `perasset_lstm_series.json`
  - `perasset_rnn_series.json`
  - `multihorizon_{lstm,rnn,gru}_series.json`
  - `forecast_predictions.json` (direct + autoregressive olarak 2 model)
- Her testin `(model, asset)` çifti üzerinden parametrize olmasını sağlar.
- Yeni bir model eklemek istersen sadece JSON üret; **kod değişikliği gerekmez**.
- Komut satırı filtreleri:
  ```bash
  pytest tests/ -v --asset xu100             # tek asset
  pytest tests/ -v --model perasset_lstm     # tek model
  pytest tests/ -v --model forecaster_direct --asset eurtry
  ```

### `test_model_diagnostics.py` — 7 Test Detayı

Tüm testler **log-return uzayında** çalışır:
```
pred_ret   = log(pred_price   / current_price)
actual_ret = log(actual_price / current_price)
```

| Test | Eşik | FAIL ⇒ Ne Demek |
|---|---|---|
| `test_return_correlation` | corr ≥ 0.05 | Tahmin getirisi gerçekle ilişkisiz, model gürültü üretiyor |
| `test_return_variance` | std oranı ≥ 0.05 | **MSE tembelliği**: model "yarın getiri = 0" diyor |
| `test_beats_naive_baseline` | MAE oranı < 1.0 | Naive baseline'ı bile yenemiyor → model eğitimden kazanç yok |
| `test_direction_accuracy` | accuracy ≥ 0.52 | Yön bilgisi yazı-tura seviyesinde |
| `test_residual_autocorrelation` | \|ACF lag-1\| < 0.40 | Hatalar sistematik korele → ölçeklendirme/bias problemi |
| `test_mincer_zarnowitz` | β ≥ 0.10 ve p ≤ 0.10 | İstatistiksel olarak anlamlı skill yok |
| `test_shift_lag_signature` | corr_shift_-1 - corr_raw ≤ 0.05 | "1 gün gecikmeli kopya" sendromu var |

### Sonuçları Nasıl Yorumlamalı?

`test_log.txt` özet matrisini şu desenlerle oku:

**A) Sağlıklı model profili**
```
ret_corr     12/14   ret_var      10/14    beat_naive   12/14
dir_acc       8/14   res_acf      14/14    MZ           10/14
shift        14/14
```
→ Korelasyon yüksek, varyans gerçekçi, naive'i yeniyor, residual bağımsız,
istatistiksel skill mevcut. Hedef bu.

**B) MSE Tembelliği (klasik) — Deney 1 öncesi durum**
```
ret_corr      1/14   ret_var       9/14    beat_naive    2/14
MZ            1/14
```
→ `ret_var` düşük (varyans ~0), `beat_naive` zayıf, `MZ` anlamsız.
**Çözüm**: `--mse-weight 0` ile yeniden eğit.

**C) Ölçek/Scale Hatası**
```
res_acf       0/14   (diğer testler PASS olsa bile)
```
→ Residual'lar her lag-1'de >0.7 korele → unscale adımında bias var.
**Çözüm**: `ret_mean/ret_std` audit'i, output activation veya layer-norm gözden geçir.

**D) "1 Gün Geç Kopya" (random walk)**
```
shift          0/14
```
→ `pred_return.shift(-1)` `actual_return` ile daha iyi koreliyor.
**Çözüm**: Look-ahead bias kontrolü, target tanımını gözden geçir.

**E) Veri/Feature Zayıflığı**
```
Tüm testler orta seviye geçiyor (~6-9/14) ama hiçbiri 12+/14 değil.
MZ R² hep < 0.05.
```
→ Feature seti yetersiz. Makro veri (faiz, VIX, DXY) eklemek gerek.

### Yeni Model Test Etmek İçin Akış

1. Modeli eğit: `python -m bist_fx.training.<trainer> ...`
2. Series üret: `python -m scripts.build_series` (otomatik tüm modelleri tarar)
3. Test et: `pytest tests/ -v --model <model_adı>`
4. Karşılaştır: `test_log.txt` PASS adetleri eski sonuçtan iyi mi?

### Threshold Felsefesi
- Eşikler **gevşek tutuldu** (örn. `dir_acc ≥ 0.52`) çünkü borsa SNR'si düşük.
- `RETURN_STD_MIN_RATIO = 0.05` özellikle düşük: MSE-optimal mükemmel model
  bile ~0.10-0.20 verebilir. 0.05 altı net tembellik göstergesidir.
- Sıkılaştırmak istersen `tests/test_model_diagnostics.py` başındaki sabitleri
  güncelle.

### Şu Anki Bilinen Limitasyonlar
- 1y horizonu sadece n=9 örnek → otomatik SKIP.
- 256 günlük test seti tek bir dönem; walk-forward yok.
- Direction-only model (`best_direction.pt`) fiyat üretmediği için test paketine
  dahil değil.
- Sklearn baseline'ları için series üretici eklenmedi.

## Note for AI Agents
Please refer to `windsurf.md` and `refactor_instructor.md` for detailed instructions on architectural decisions, the history of the codebase, and specific ongoing tasks (such as solving the lagging prediction problem by switching to Focal Loss and Directional Classification).

**Yeni eklenen tanı paketini de incele:** `tests/test_model_diagnostics.py`,
`tests/conftest.py`, `scripts/build_series.py`. Modeli yeniden eğittikten sonra
aynı pytest paketini koşturarak iyileşmeyi sayısal olarak doğrulayabilirsin.
**Yorum şablonları yukarıdaki "Agent Kılavuzu → Sonuçları Nasıl Yorumlamalı"
bölümündedir** — yeni bir sonuç gördüğünde önce o profil tablosuyla eşleştir,
sonra `test_rapor.txt`'deki ihtimal (A-F) listesine bak.
