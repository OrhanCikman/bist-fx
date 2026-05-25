"""Prophet ve ARIMA baseline modellerini koşturup forecast_predictions.json
formatında series üretir.

Çıktılar (data/processed/):
  prophet_predictions.json
  arima_predictions.json

Çalıştırma:
    python -m scripts.build_baseline_series
    python -m scripts.build_baseline_series --only prophet
    python -m scripts.build_baseline_series --only arima
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from bist_fx.core.assets import ASSETS
from bist_fx.evaluation.metrics import Metrics

DATA_DIR = Path("data")
PROC = DATA_DIR / "processed"


def _load_train_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(PROC / "bist_fx_train.csv")
    test = pd.read_csv(PROC / "bist_fx_test.csv")
    return train, test


def _series_payload(dates, test_close, pred_returns, actual_returns):
    """forecast_predictions.json formatına uygun dict üret."""
    pred_returns = np.asarray(pred_returns, dtype=float)
    pred_price = test_close * np.exp(pred_returns)
    actual_dir = (np.asarray(actual_returns, dtype=float) > 0).astype(int)
    pred_dir = (pred_returns > 0).astype(int)
    return {
        "dates": [str(d) for d in dates],
        "actual_price": [round(float(v), 4) for v in test_close],
        "predicted_price": [round(float(v), 4) for v in pred_price],
        # Prophet/ARIMA için ayrı autoregressive yok → tek tahmin var
        "autoregressive_price": [round(float(v), 4) for v in pred_price],
        "actual_dir": actual_dir.tolist(),
        "predicted_dir": pred_dir.tolist(),
        "ar_predicted_dir": pred_dir.tolist(),
    }


def build_prophet(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    from prophet import Prophet
    import logging
    logging.getLogger("prophet").setLevel(logging.ERROR)
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

    print("\n[Prophet] başlıyor (asset başına ~5-10 sn)...")
    out = {}
    for i, asset in enumerate(ASSETS):
        c = Metrics.asset_cols(asset)
        close_train = train_df[c["close"]].values.astype(float)
        log_ret_train = np.log(close_train[1:] / close_train[:-1])
        dates_train = pd.to_datetime(train_df["date"].values[1:])

        df_train = pd.DataFrame({"ds": dates_train, "y": log_ret_train})
        m = Prophet(daily_seasonality=False, weekly_seasonality=True,
                    yearly_seasonality=True, changepoint_prior_scale=0.05)
        m.fit(df_train)
        future = pd.DataFrame({"ds": pd.to_datetime(test_df["date"])})
        pred_returns = m.predict(future)["yhat"].values

        test_close = test_df[c["close"]].values.astype(float)
        # actual_returns = log(test_close[i+1] / test_close[i])
        actual_close = test_df[c["price_target"]].values.astype(float)
        actual_returns = np.log(actual_close / test_close)
        out[asset] = _series_payload(test_df["date"].values, test_close,
                                      pred_returns, actual_returns)
        print(f"  [{i+1:2d}/14] {asset}")
    path = PROC / "prophet_predictions.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"  -> {path}")
    return out


def build_arima(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    from sktime.forecasting.arima import ARIMA
    warnings.filterwarnings("ignore")

    print("\n[ARIMA] başlıyor (asset başına ~10-15 sn)...")
    out = {}
    for i, asset in enumerate(ASSETS):
        c = Metrics.asset_cols(asset)
        close_train = train_df[c["close"]].values.astype(float)
        log_ret_train = np.log(close_train[1:] / close_train[:-1])
        y_train = pd.Series(log_ret_train, index=pd.RangeIndex(len(log_ret_train)))

        forecaster = ARIMA(order=(1, 0, 1), suppress_warnings=True)
        forecaster.fit(y_train)
        fh = np.arange(1, len(test_df) + 1)
        pred_returns = np.array(forecaster.predict(fh=fh))

        test_close = test_df[c["close"]].values.astype(float)
        actual_close = test_df[c["price_target"]].values.astype(float)
        actual_returns = np.log(actual_close / test_close)
        out[asset] = _series_payload(test_df["date"].values, test_close,
                                      pred_returns, actual_returns)
        print(f"  [{i+1:2d}/14] {asset}")
    path = PROC / "arima_predictions.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"  -> {path}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["prophet", "arima"], default=None)
    args = parser.parse_args()

    train_df, test_df = _load_train_test()
    print(f"Train: {len(train_df)}  Test: {len(test_df)}")

    if args.only in (None, "prophet"):
        build_prophet(train_df, test_df)
    if args.only in (None, "arima"):
        build_arima(train_df, test_df)


if __name__ == "__main__":
    main()
