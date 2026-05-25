"""Baseline models for multi-asset price and direction forecasting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from bist_fx.core.assets import ASSETS, ASSET_LABELS
from bist_fx.core.features import FEATURE_COLS
from bist_fx.evaluation.metrics import Metrics


class NaiveBaseline:
    """Predict next close = today's close; direction = always up."""

    def evaluate(self, test_df: pd.DataFrame) -> dict:
        results = {}
        for asset in ASSETS:
            c            = Metrics.asset_cols(asset)
            y_price_true = test_df[c["price_target"]].values
            y_price_pred = test_df[c["close"]].values
            y_dir_true   = test_df[c["dir_target"]].values
            y_dir_pred   = np.ones_like(y_dir_true)
            results[asset] = {
                "price":     Metrics.price(y_price_true, y_price_pred),
                "direction": Metrics.direction(y_dir_true, y_dir_pred),
            }
        return {"model": "Naive", "assets": results}


class MABaseline:
    """Predict next close = MA-5; direction from MA-5 vs close."""

    def evaluate(self, test_df: pd.DataFrame) -> dict:
        results = {}
        for asset in ASSETS:
            c            = Metrics.asset_cols(asset)
            y_price_true = test_df[c["price_target"]].values
            y_price_pred = test_df[c["ma5"]].values
            y_dir_true   = test_df[c["dir_target"]].values
            y_dir_pred   = (test_df[c["ma5"]] > test_df[c["close"]]).astype(int).values
            results[asset] = {
                "price":     Metrics.price(y_price_true, y_price_pred),
                "direction": Metrics.direction(y_dir_true, y_dir_pred),
            }
        return {"model": "MA-5", "assets": results}


class RandomForestBaseline:
    """Random Forest predicting log-returns per asset.

    Args:
        n_estimators: Number of trees.
        max_depth: Maximum tree depth.
        random_state: Random seed.
    """

    def __init__(self, n_estimators: int = 200, max_depth: int = 15, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth    = max_depth
        self.random_state = random_state

    def evaluate(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
        X_train = train_df[FEATURE_COLS].values
        X_test  = test_df[FEATURE_COLS].values
        results = {}
        for asset in ASSETS:
            c       = Metrics.asset_cols(asset)
            ret_col = f"{asset}_target_next_return"

            rf_reg = RandomForestRegressor(
                n_estimators=self.n_estimators, max_depth=self.max_depth,
                random_state=self.random_state, n_jobs=-1,
            )
            rf_reg.fit(X_train, train_df[ret_col].values)
            pred_returns = rf_reg.predict(X_test)

            test_close   = test_df[c["close"]].values.astype(float)
            y_price_pred = test_close * np.exp(pred_returns)
            y_price_true = test_df[c["price_target"]].values

            rf_clf = RandomForestClassifier(
                n_estimators=self.n_estimators, max_depth=self.max_depth,
                random_state=self.random_state, n_jobs=-1,
            )
            rf_clf.fit(X_train, train_df[c["dir_target"]].values)
            y_dir_pred = rf_clf.predict(X_test)

            results[asset] = {
                "price":     Metrics.price(y_price_true, y_price_pred),
                "direction": Metrics.direction(test_df[c["dir_target"]].values, y_dir_pred),
            }
        return {"model": "Random Forest", "assets": results}


class ProphetBaseline:
    """Facebook Prophet on log-returns per asset."""

    def evaluate(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
        from prophet import Prophet
        import logging
        logging.getLogger("prophet").setLevel(logging.WARNING)
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

        results = {}
        for asset in ASSETS:
            c             = Metrics.asset_cols(asset)
            close_train   = train_df[c["close"]].values.astype(float)
            log_ret_train = np.log(close_train[1:] / close_train[:-1])
            dates_train   = pd.to_datetime(train_df["date"].values[1:])

            train_prophet = pd.DataFrame({"ds": dates_train, "y": log_ret_train})
            m = Prophet(daily_seasonality=False, weekly_seasonality=True,
                        yearly_seasonality=True, changepoint_prior_scale=0.05)
            m.fit(train_prophet)

            future       = pd.DataFrame({"ds": pd.to_datetime(test_df["date"])})
            forecast     = m.predict(future)
            pred_returns = forecast["yhat"].values

            test_close   = test_df[c["close"]].values.astype(float)
            y_price_pred = test_close * np.exp(pred_returns)
            y_price_true = test_df[c["price_target"]].values
            y_dir_true   = test_df[c["dir_target"]].values
            y_dir_pred   = (pred_returns > 0).astype(int)

            results[asset] = {
                "price":     Metrics.price(y_price_true, y_price_pred),
                "direction": Metrics.direction(y_dir_true, y_dir_pred),
            }
        return {"model": "Prophet", "assets": results}


class ARIMABaseline:
    """ARIMA(1,0,1) on log-returns per asset via sktime."""

    def evaluate(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
        from sktime.forecasting.arima import ARIMA
        import warnings
        warnings.filterwarnings("ignore")

        results = {}
        for asset in ASSETS:
            c             = Metrics.asset_cols(asset)
            close_train   = train_df[c["close"]].values.astype(float)
            log_ret_train = np.log(close_train[1:] / close_train[:-1])
            y_train       = pd.Series(log_ret_train, index=pd.RangeIndex(len(log_ret_train)))

            forecaster = ARIMA(order=(1, 0, 1), suppress_warnings=True)
            forecaster.fit(y_train)

            fh           = np.arange(1, len(test_df) + 1)
            pred_returns = np.array(forecaster.predict(fh=fh))

            test_close   = test_df[c["close"]].values.astype(float)
            y_price_pred = test_close * np.exp(pred_returns)
            y_price_true = test_df[c["price_target"]].values
            y_dir_true   = test_df[c["dir_target"]].values
            y_dir_pred   = (pred_returns > 0).astype(int)

            results[asset] = {
                "price":     Metrics.price(y_price_true, y_price_pred),
                "direction": Metrics.direction(y_dir_true, y_dir_pred),
            }
        return {"model": "ARIMA(1,0,1)", "assets": results}


class BaselineRunner:
    """Orchestrates loading, running, printing, and saving baselines.

    Args:
        data_dir: Root data directory.
    """

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.train_df: pd.DataFrame | None = None
        self.valid_df: pd.DataFrame | None = None
        self.test_df:  pd.DataFrame | None = None

    def load_data(self) -> None:
        proc          = self.data_dir / "processed"
        self.train_df = pd.read_csv(proc / "bist_fx_train.csv")
        self.valid_df = pd.read_csv(proc / "bist_fx_valid.csv")
        self.test_df  = pd.read_csv(proc / "bist_fx_test.csv")

    def run(self, include_slow: bool = True) -> list[dict]:
        results = [
            NaiveBaseline().evaluate(self.test_df),
            MABaseline().evaluate(self.test_df),
            RandomForestBaseline().evaluate(self.train_df, self.test_df),
        ]
        if include_slow:
            print("  Running Prophet (this may take ~1-2 min) ...")
            results.append(ProphetBaseline().evaluate(self.train_df, self.test_df))
            print("  Running ARIMA/sktime (this may take ~2-3 min) ...")
            results.append(ARIMABaseline().evaluate(self.train_df, self.test_df))
        return results

    @staticmethod
    def print_results(results: list[dict]) -> None:
        print("\n" + "=" * 90)
        print("BASELINE RESULTS (Multi-Asset)")
        print("=" * 90)
        for r in results:
            print(f"\n--- {r['model']} ---")
            for asset in ASSETS:
                label = ASSET_LABELS[asset]
                a     = r["assets"][asset]
                print(f"  {label:10s} | MAE={a['price']['MAE']:.4f}  RMSE={a['price']['RMSE']:.4f} | "
                      f"Acc={a['direction']['Accuracy']:.4f}  F1={a['direction']['F1']:.4f}")
        print("\n" + "=" * 90)

    def save_results(self, results: list[dict]) -> None:
        rows = []
        for r in results:
            for asset in ASSETS:
                a   = r["assets"][asset]
                row = {"model": r["model"], "asset": ASSET_LABELS[asset]}
                row.update({f"price_{k}": v for k, v in a["price"].items()})
                row.update({f"dir_{k}": v for k, v in a["direction"].items()})
                rows.append(row)
        results_df = pd.DataFrame(rows)
        out_path   = self.data_dir / "processed" / "baseline_results.csv"
        results_df.to_csv(out_path, index=False)
        print(f"\nResults saved to {out_path}")


def main() -> None:
    """CLI entry point for baseline evaluation."""
    parser = argparse.ArgumentParser(description="Run baseline models")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--skip-slow", action="store_true")
    args = parser.parse_args()

    runner = BaselineRunner(args.data_dir)
    runner.load_data()
    print(f"Train: {runner.train_df.shape}  Valid: {runner.valid_df.shape}  Test: {runner.test_df.shape}")
    results = runner.run(include_slow=not args.skip_slow)
    runner.print_results(results)
    runner.save_results(results)
