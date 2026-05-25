# BIST-FX: Deep Learning Framework for Turkish Financial Market Forecasting

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?logo=fastapi)
![Flutter](https://img.shields.io/badge/Flutter-3.x-02569B?logo=flutter)
![License](https://img.shields.io/badge/License-MIT-green)

> ⚠️ **Disclaimer:** This project is for research and educational purposes only. Predictions generated are **not investment advice**.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [Supported Assets](#3-supported-assets)
4. [Dataset & Feature Engineering](#4-dataset--feature-engineering)
5. [Models](#5-models)
6. [Training Configuration](#6-training-configuration)
7. [Installation & Usage](#7-installation--usage)
8. [API Reference](#8-api-reference)
9. [Results & Analysis](#9-results--analysis)
10. [Diagnostic Test Suite](#10-diagnostic-test-suite)
11. [Flutter Application](#11-flutter-application)
12. [Project Structure](#12-project-structure)
13. [Known Limitations & Future Work](#13-known-limitations--future-work)

---

## 1. Overview

BIST-FX is a deep learning research project that forecasts **next-day closing prices** and **price direction** (up/down) for 14 Turkish financial assets — BIST-100, USD/TRY, EUR/TRY, Gold, and 10 BIST stocks.

**Key contributions:**

- **Per-asset modeling:** Independent LSTM, GRU, and RNN models trained per asset deliver competitive performance over single-model approaches.
- **Multi-horizon forecasting:** Forward-looking prediction chains for 5-day, 1-month, 3-month, and 1-year horizons.
- **FocalLoss-based direction classification:** `DirectionLSTM` architecture handling class imbalance.
- **Statistical diagnostic suite:** Automated pytest framework measuring model quality across 7 tests in log-return space.
- **End-to-end system:** Data download → processing → model training → FastAPI backend → Flutter mobile/web app.

**Data period:** 2016–2025 (~9 years of daily closing data)  
**Test period:** 2024-01-01 – 2025-03-01 (256 trading days)

---

## 2. Architecture

The project follows a six-layer modular pipeline with unidirectional dependencies:

```
core  ←  data  ←  models  ←  training  ←  evaluation  ←  api
```

```
Yahoo Finance (yfinance)
        │
        ▼
  downloader.py ──── Raw OHLCV data (daily close)
        │
        ▼
  features.py ─────── 277 technical indicators (RSI, MACD, Bollinger, MA, etc.)
        │
        ▼
  splitter.py ─────── Date-based train / valid / test split
        │
        ▼
  pipeline.py ─────── CSV → data/processed/
        │
        ▼
  trainer.py ──────── Early stopping + checkpointing
        │
        ▼
  api/server.py ────── Live yfinance data + prediction serving
        │
        ▼
  Flutter App ─────── Mobile / Web UI
```

---

## 3. Supported Assets

| # | Symbol   | Label            | Type     | Yahoo Finance Ticker |
|---|----------|------------------|----------|----------------------|
| 1 | `xu100`  | BIST-100         | Index    | `XU100.IS`           |
| 2 | `usdtry` | USD/TRY          | FX       | `USDTRY=X`           |
| 3 | `eurtry` | EUR/TRY          | FX       | `EURTRY=X`           |
| 4 | `gold`   | Gold (XAU/USD)   | Commodity| `GC=F`               |
| 5 | `thyao`  | Turkish Airlines | Stock    | `THYAO.IS`           |
| 6 | `garan`  | Garanti BBVA     | Stock    | `GARAN.IS`           |
| 7 | `akbnk`  | Akbank           | Stock    | `AKBNK.IS`           |
| 8 | `eregl`  | Eregli Steel     | Stock    | `EREGL.IS`           |
| 9 | `sise`   | Sisecam          | Stock    | `SISE.IS`            |
|10 | `kchol`  | Koc Holding      | Stock    | `KCHOL.IS`           |
|11 | `tuprs`  | Tupras           | Stock    | `TUPRS.IS`           |
|12 | `sahol`  | Sabanci Holding  | Stock    | `SAHOL.IS`           |
|13 | `bimas`  | BIM              | Stock    | `BIMAS.IS`           |
|14 | `asels`  | ASELSAN          | Stock    | `ASELS.IS`           |

---

## 4. Dataset & Feature Engineering

### 4.1 Data Source & Time Range

Data is downloaded from Yahoo Finance via `yfinance` at daily frequency. All assets are aligned on a single merged DataFrame using the `date` column; missing trading days are forward-filled (`ffill`).

| Split      | Date Range                | Samples |
|------------|---------------------------|---------|
| Train      | ~2016-01-01 – 2023-01-01  | 1,959   |
| Validation | 2023-01-01 – 2024-01-01   | 185     |
| Test       | 2024-01-01 – 2025-03-01   | 256     |

### 4.2 Features (277 total)

Technical indicators computed per asset:

- **Price data:** Open, High, Low, Close, Volume
- **Moving averages:** SMA-5, SMA-10, SMA-20, SMA-50, EMA-12, EMA-26
- **Momentum:** RSI-14, MACD, MACD Signal, MACD Histogram
- **Volatility:** Bollinger Bands (upper/lower/mid), ATR-14, daily return std
- **Normalized:** Log-return, normalized close price, lagged features (lag 1–3)

### 4.3 Input Sequence

Every model input is shaped `(batch_size, seq_len=20, n_features=277)` — the model sees the last 20 trading days of features to forecast the next day.

---

## 5. Models

### 5.1 Per-Asset LSTM / GRU / RNN

An independent model trained per asset. Multi-task architecture with separate price (regression) and direction (classification) heads.

```
Input (B, 20, 277)
      │
   LSTM / GRU / RNN
 hidden=128, layers=2, dropout=0.2
      │
  Attention
      │
  ┌───┴────┐
Price    Direction
(MSE)  (FocalLoss)
```

| Model         | Parameters | Total (×14 assets) |
|---------------|------------|---------------------|
| PerAsset-LSTM | 134,341    | 1,880,774           |
| PerAsset-GRU  | 104,069    | 1,456,966           |

### 5.2 DirectionLSTM

Dedicated classifier for BIST-100 directional prediction. Uses Gaussian noise augmentation (`noise_std=0.05`) during training.

```
Input (B, 20, 277)
      │
   LSTM (hidden=64, layers=1, dropout=0.4)
      │
  Sigmoid → Direction [0/1]
```

### 5.3 MultiHorizon LSTM

Single model producing forecasts for 5-day, 1-month, 3-month, and 1-year horizons simultaneously across all 14 assets.

### 5.4 Forecaster (Direct & Autoregressive)

Two multi-step strategies:
- **Direct:** Separate model head trained per horizon.
- **Autoregressive (AR):** Previous prediction feeds into the next step as input.

### 5.5 Loss Functions

| Function        | Usage                   | Description                                                   |
|-----------------|-------------------------|---------------------------------------------------------------|
| MSE             | Price regression        | Standard mean squared error                                   |
| FocalLoss       | Direction classification| Focus loss with γ parameter for imbalanced classes (Lin et al., 2017) |
| DirectionalLoss | Combined loss           | `mse_weight × MSE + dir_weight × FocalLoss`                  |

> **Experiment 1 (2026-05-24):** Updated `mse_weight=0.5 → 0.0`, `dir_weight=0.5 → 1.0`. PerAsset-LSTM improved from 34/98 → 38/98 (+4 diagnostic tests passing).

---

## 6. Training Configuration

| Hyperparameter      | Value                         |
|---------------------|-------------------------------|
| `seq_len`           | 20 days                       |
| `batch_size`        | 64                            |
| `hidden_size`       | 128                           |
| `num_layers`        | 2                             |
| `dropout`           | 0.2                           |
| `learning_rate`     | 0.001 (Adam)                  |
| `lr_scheduler`      | ReduceLROnPlateau (factor=0.5)|
| `early_stopping`    | patience=15                   |
| `max_epochs`        | 150                           |
| `mse_weight`        | 0.0 (current)                 |
| `dir_weight`        | 1.0 (current)                 |

**Hardware:** CUDA (GTX 1650 Ti), avg. training time ~3 min (14 assets × ~22 epochs/asset with early stopping)

---

## 7. Installation & Usage

### 7.1 Requirements

- Python 3.10+
- CUDA-capable GPU (recommended; CPU works too)
- Flutter 3.x (for the mobile/web app)

### 7.2 Setup

```bash
git clone https://github.com/<your-username>/bist-fx.git
cd bist-fx

python -m venv venv
# Linux/macOS:
source venv/bin/activate
# Windows:
venv\Scripts\activate

pip install -r requirements.txt
```

### 7.3 Step-by-Step Run

**1. Build the dataset:**
```bash
python -m bist_fx.data.pipeline
```

**2. Train per-asset models:**
```bash
# LSTM
python -m bist_fx.training.perasset_trainer --model-type lstm --mse-weight 0 --dir-weight 1.0

# GRU
python -m bist_fx.training.perasset_trainer --model-type gru --mse-weight 0 --dir-weight 1.0

# RNN
python -m bist_fx.training.perasset_trainer --model-type rnn --mse-weight 0 --dir-weight 1.0
```

**3. Train the direction classifier (BIST-100):**
```bash
python -m bist_fx.training.direction_trainer
```

**4. Train the multi-horizon model:**
```bash
python -m bist_fx.training.multihorizon_trainer
```

**5. Generate series JSON files:**
```bash
python -m scripts.build_series
```

**6. Start the API server:**
```bash
uvicorn bist_fx.api.main:app --reload --port 8000
# Swagger UI: http://localhost:8000/docs
```

**7. Start the Flutter web UI (Windows shortcut):**
```powershell
powershell -ExecutionPolicy Bypass -File start.ps1
# API  → http://localhost:8000
# UI   → http://localhost:3000
```

---

## 8. API Reference

| Endpoint                     | Method | Description                                              |
|------------------------------|--------|----------------------------------------------------------|
| `/assets`                    | GET    | List of all tracked assets with labels                   |
| `/history/{asset}`           | GET    | Historical price series (live from yfinance)             |
| `/multihorizon/test/{asset}` | GET    | Multi-horizon test predictions for selected model        |
| `/metrics`                   | GET    | LSTM / GRU / RNN metrics + baseline comparison           |
| `/summary`                   | GET    | Project-wide training summary and training history       |

All endpoints return JSON. Detailed schema definitions are available as Pydantic models in `bist_fx/api/schemas.py`.  
Interactive docs: **`http://localhost:8000/docs`**

---

## 9. Results & Analysis

### 9.1 PerAsset-LSTM Test Results

| Asset    | 5d MAE  | 1m MAE  | 3m MAE   | 1y MAE   | Dir Acc       |
|----------|---------|---------|----------|----------|---------------|
| BIST-100 | 252.58  | 507.81  | 1031.29  | 1238.15  | 0.484         |
| USD/TRY  | 0.14    | 0.40    | 1.36     | 4.77     | **0.637**     |
| EUR/TRY  | 0.29    | 0.94    | 2.72     | 2.96     | 0.570         |
| Gold     | 41.45   | 82.87   | 150.99   | 817.96   | 0.453         |
| THYAO    | 9.55    | 20.38   | 46.88    | 21.21    | 0.492         |
| GARAN    | 4.34    | 9.77    | 16.40    | 55.83    | 0.496         |
| AKBNK    | 3.04    | 5.95    | 11.28    | 28.38    | 0.500         |
| EREGL    | 0.87    | 1.92    | 2.72     | 10.26    | 0.484         |
| SISE     | 1.36    | 3.78    | 8.20     | 31.39    | 0.523         |
| KCHOL    | 7.77    | 22.39   | 33.24    | 35.95    | 0.508         |
| TUPRS    | 5.20    | 11.24   | 24.34    | 74.38    | 0.504         |
| SAHOL    | 3.99    | 8.27    | 11.92    | 11.21    | 0.496         |
| BIMAS    | 21.77   | 40.05   | 88.40    | 27.76    | 0.508         |
| ASELS    | 2.50    | 4.18    | 8.17     | 18.04    | 0.512         |

### 9.2 PerAsset-GRU Test Results

| Asset    | 5d MAE  | 1m MAE  | 3m MAE   | 1y MAE   | Dir Acc |
|----------|---------|---------|----------|----------|---------|
| BIST-100 | 255.32  | 527.29  | 1340.58  | 800.07   | 0.481   |
| USD/TRY  | 0.16    | 0.62    | 2.08     | 6.99     | 0.363   |
| EUR/TRY  | 0.28    | 0.63    | 1.33     | 7.17     | 0.422   |
| Gold     | 42.82   | 96.19   | 184.82   | 751.95   | 0.422   |
| THYAO    | 8.82    | 17.21   | 32.18    | 136.45   | 0.461   |
| GARAN    | 4.43    | 10.39   | 16.86    | 52.45    | 0.535   |
| AKBNK    | 3.04    | 5.61    | 10.77    | 20.61    | 0.500   |
| EREGL    | 0.88    | 2.20    | 5.17     | 1.82     | 0.496   |
| SISE     | 1.43    | 3.50    | 6.24     | 38.42    | 0.523   |
| KCHOL    | 7.79    | 20.53   | 32.86    | 72.62    | 0.531   |
| TUPRS    | 5.56    | 13.30   | 31.07    | 81.03    | 0.551   |
| SAHOL    | 3.97    | 8.00    | 11.99    | 6.24     | 0.516   |
| BIMAS    | 21.70   | 40.22   | 92.64    | 55.07    | 0.508   |
| ASELS    | 2.56    | 4.63    | 8.37     | 17.84    | 0.523   |

### 9.3 DirectionLSTM (BIST-100 Direction Classification)

| Metric          | Value                                    |
|-----------------|------------------------------------------|
| Test Accuracy   | **0.5228**                               |
| Precision       | 0.5245                                   |
| Recall          | 0.9807                                   |
| F1 Score        | 0.6835                                   |
| Threshold       | 0.50 (optimized with val F1 = 0.7110)    |
| Early stop epoch| 28                                       |
| Up-ratio (train)| 0.55                                     |

> High Recall (0.98) with low Precision (0.52) indicates a strong positive bias toward upward signals, stemming from the 55% up-day ratio in the training set.

### 9.4 Training History

Validation loss curves for PerAsset-LSTM models. Most models converged via early stopping between epochs 21–28.

![Training History](docs/plots/training_history.png)

### 9.5 Model Comparison — Metrics Bar Chart

MAE, RMSE, and Accuracy across all models and baselines on the test set:

![Metrics Comparison](docs/plots/metrics_bar.png)

### 9.6 Price Comparison Chart

Visual comparison between model predictions and actual price series:

![Price Comparison](docs/plots/price_comparison.png)

### 9.7 BIST-100 Multi-Horizon Forecast

BIST-100 predictions for 5-day, 1-month, 3-month, and 1-year horizons vs. actual:

![BIST-100 Forecast](docs/plots/forecast_xu100.png)

### 9.8 Directional Accuracy by Horizon

How direction accuracy changes as the forecast horizon grows. Short-term (5d) performance is near coin-flip for most assets; some assets show meaningful improvement at 3-month horizon.

![Directional Accuracy by Horizon](docs/plots/directional_accuracy_horizons.png)

### 9.9 All Assets — 1-Month Forecast Comparison

![1-Month Forecast All Assets](docs/plots/forecast_all_1M.png)

### 9.10 Key Findings

1. **Forecaster models (direct & AR) achieved the highest overall performance** (64/98 diagnostic tests). Passing `res_acf` on all 14 assets indicates residuals are independently distributed with no systematic scaling error.

2. **No "lagged copy" syndrome detected in any model** (`shift` test: 14/14 PASS across all 5 models). This common structural error in the literature is absent from all models in this project.

3. **MSE laziness** (`ret_var ≈ 0`) is observed in per-asset LSTM/GRU/RNN and multihorizon_lstm. Setting `mse_weight=0` (Experiment 1) moved PerAsset-LSTM from 34/98 to 38/98 (+4), but shows the issue is not solely caused by MSE weight.

4. **Residual autocorrelation** (`res_acf` 0/14) in per-asset and multihorizon models points to a systematic unscale/bias error. Forecaster models do not have this problem.

5. **Highest directional accuracy on USD/TRY** (PerAsset-LSTM: 0.637), suggesting FX rates carry stronger technical indicator signals than equities.

---

## 10. Diagnostic Test Suite

Automated pytest framework measuring model quality across 7 statistical tests in log-return space.

### 10.1 Test Definitions

All tests apply this transformation:
```
pred_ret   = log(pred_price   / current_price)
actual_ret = log(actual_price / current_price)
```

| Test                            | Threshold                         | Description |
|---------------------------------|-----------------------------------|-------------|
| `test_return_correlation`       | corr ≥ 0.05                       | Predicted returns must be positively correlated with actual returns |
| `test_return_variance`          | std(pred)/std(actual) ≥ 0.05      | MSE laziness check: does the model predict ~0 return always? |
| `test_beats_naive_baseline`     | MAE_model / MAE_naive < 1.0       | Does the model beat "tomorrow = today"? |
| `test_direction_accuracy`       | accuracy ≥ 0.52                   | Is direction accuracy meaningfully above random? |
| `test_residual_autocorrelation` | \|ACF(lag-1)\| < 0.40             | Are residuals independent? Any systematic drift? |
| `test_mincer_zarnowitz`         | β ≥ 0.10 and p ≤ 0.10            | Does the model have statistical forecast skill? (academic standard) |
| `test_shift_lag_signature`      | corr_shift_-1 − corr_raw ≤ 0.05  | "Lagged copy" syndrome detection |

### 10.2 Results Matrix (2026-05-24)

Total: **490 tests** (5 models × 14 assets × 7 tests) → **234 PASS / 256 FAIL**

| Test           | perasset_lstm | perasset_rnn | multihorizon_lstm | forecaster_direct | forecaster_ar |
|----------------|:---:|:---:|:---:|:---:|:---:|
| `ret_corr`     | 1/14 | 5/14 | 3/14 | **12/14** | **12/14** |
| `ret_var`      | 9/14 | 7/14 | 3/14 | **10/14** | **10/14** |
| `beat_naive`   | 2/14 | 4/14 | 3/14 | 7/14 | 7/14 |
| `dir_acc`      | 7/14 | 7/14 | **8/14** | 5/14 | 5/14 |
| `res_acf`      | 0/14 ❌ | 0/14 ❌ | 0/14 ❌ | **14/14** ✅ | **14/14** ✅ |
| `MZ`           | 1/14 | 4/14 | 1/14 | 1/14 | 2/14 |
| `shift`        | **14/14** ✅ | **14/14** ✅ | **14/14** ✅ | **14/14** ✅ | **14/14** ✅ |
| **TOTAL**      | **34/98** | **41/98** | **32/98** | **63/98** | **64/98** |

### 10.3 Running Tests

```bash
# Generate series JSON files
python -m scripts.build_series

# Run all tests
pytest tests/ -v

# Single asset
pytest tests/ -v --asset xu100

# Single model
pytest tests/ -v --model forecaster_ar

# Model + asset combination
pytest tests/ -v --model forecaster_direct --asset eurtry
```

---

## 11. Flutter Application

The `flutter_app/` directory contains the cross-platform mobile/web application consuming the backend API.

**Supported platforms:** Android, iOS, Web, Linux, macOS, Windows

**Screens:**
- **Home** — All 14 assets with latest multi-horizon predictions (5d / 1m / 3m / 1y)
- **Detail** — Interactive price history chart, model selector (LSTM/GRU/RNN), test period predictions, per-day error breakdown, and model metrics
- **Model Metrics** — LSTM / GRU / RNN performance table across all assets + baseline comparison

```bash
cd flutter_app
flutter pub get
flutter run -d web-server --web-port 3000
```

> When testing on a physical device, replace `localhost:8000` with your machine's local network IP.

---

## 12. Project Structure

```
bist-fx/
├── bist_fx/                          # Main Python package
│   ├── core/
│   │   ├── config.py                 # SEQ_LEN, HIDDEN_SIZE, path constants
│   │   ├── assets.py                 # 14 asset definitions and Yahoo Finance tickers
│   │   └── features.py               # Ordered list of 277 features
│   ├── data/
│   │   ├── downloader.py             # OHLCV download via yfinance
│   │   ├── features.py               # Technical indicator computation
│   │   ├── splitter.py               # Date-based train/valid/test split
│   │   └── pipeline.py               # End-to-end data preparation (DatasetBuilder)
│   ├── models/
│   │   ├── attention.py              # Attention mechanism on top of LSTM
│   │   ├── losses.py                 # FocalLoss, DirectionalLoss
│   │   ├── direction.py              # DirectionLSTM (direction classifier)
│   │   ├── gru.py                    # Per-asset GRU
│   │   ├── multihorizon.py           # Multi-horizon LSTM
│   │   └── sklearn_horizon.py        # Scikit-learn horizon model
│   ├── training/
│   │   ├── perasset_trainer.py       # LSTM/GRU/RNN per-asset training loop
│   │   ├── direction_trainer.py      # DirectionLSTM training + threshold tuning
│   │   ├── multihorizon_trainer.py   # Multi-horizon training loop
│   │   └── sklearn_trainer.py        # Scikit-learn baseline training
│   ├── evaluation/
│   │   ├── metrics.py                # MAE, RMSE, Accuracy, F1, MCC
│   │   └── baselines.py              # Naive, MA-5, RF, Prophet, ARIMA
│   └── api/
│       ├── main.py                   # FastAPI app startup
│       ├── server.py                 # ModelServer (live data + predictions)
│       ├── schemas.py                # Pydantic request/response models
│       └── routes/
│           ├── assets.py             # /assets endpoint
│           ├── history.py            # /history/{asset}
│           ├── multihorizon.py       # /multihorizon/test/{asset}
│           ├── metrics.py            # /metrics
│           ├── forecast.py           # /forecast/{asset}
│           └── summary.py            # /summary
├── flutter_app/                      # Flutter mobile/web application
├── scripts/
│   ├── build_series.py               # Checkpoint → series JSON generator
│   ├── build_baseline_series.py      # Baseline series generator
│   └── generate_plots.py             # Plot generator
├── tests/
│   ├── conftest.py                   # Model adapters + pytest parametrize
│   └── test_model_diagnostics.py     # 7 diagnostic tests
├── docs/
│   └── plots/                        # Plots used in this README
├── data/
│   ├── models/                       # Trained model weights (.pt)
│   ├── processed/                    # Processed CSV and JSON files
│   ├── raw/                          # Raw OHLCV data
│   └── plots/                        # Training and forecast plots
├── start.ps1                         # Windows one-click startup script
├── requirements.txt
└── README.md
```

---

## 13. Known Limitations & Future Work

### Known Limitations

| # | Limitation | Status |
|---|-----------|--------|
| 1 | **Residual autocorrelation** in per-asset models (`res_acf` 0/14) — systematic bias in `ret_mean/ret_std` unscaling | Pending |
| 2 | **Insufficient feature set** — R² typically <0.05; macro data (Fed rate, VIX, DXY, Brent) missing | Pending |
| 3 | **Next-day target noise** — daily returns are highly stochastic; some assets show better signal at 3-month horizon | Pending |
| 4 | **Small test set** — 256-day single window weakens MZ p-values | Structural |
| 5 | `multihorizon_lstm` checkpoint key mismatch (`attention. → attn.`) required partial loading | Pending |
| 6 | **1-year horizon** automatically skipped (only n=9 test samples available) | Structural |

### Future Work

In priority order:

1. **Fix residual autocorrelation** — unscale audit and bias correction in `bist_fx/models/multihorizon.py`
2. **Macro feature integration** — CBRT interest decisions, VIX, DXY index, Brent crude, M2 money supply
3. **Target design revision** — replace next-day close with 5-day average direction or Sharpe-based direction
4. **Walk-forward cross-validation** — time-series-compatible k-fold to address single-window test set limitation
5. **Retrain multihorizon_lstm** — with current architecture and `--mse-weight 0`
6. **Explainable AI (XAI)** — SHAP-based feature importance analysis
7. **Risk-adjusted evaluation** — prediction accuracy ≠ trading profit; Sharpe ratio-based backtesting

---

> ⚠️ **Disclaimer:** This project is for academic research and educational purposes only. Predictions are **not investment advice**. Consult a licensed financial advisor before making any financial decisions.
