"""ModelServer — live data fetching for history/current-price endpoints."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bist_fx.core.assets import (
    BIST_SYMBOL, USDTRY_SYMBOL, EURTRY_SYMBOL, GOLD_SYMBOL,
    STOCK_SYMBOLS, STOCK_ASSETS,
)
from bist_fx.core.config import DATA_DIR
from bist_fx.data.downloader import download_history, prefix_columns
from bist_fx.data.features import add_technical_features


class ModelServer:
    """Provides live market data for the API (no ML model here)."""

    def __init__(self, data_dir: Path):
        self.data_dir  = Path(data_dir)
        self.test_df   = None   # live window (last ~90 days)
        self.merged_df = None   # full history

    @staticmethod
    def _fetch_live_df() -> pd.DataFrame:
        """Download last 90 calendar days from yfinance and build features."""
        from datetime import datetime, timedelta
        end   = datetime.today().strftime("%Y-%m-%d")
        start = (datetime.today() - timedelta(days=90)).strftime("%Y-%m-%d")

        bist   = prefix_columns(download_history(BIST_SYMBOL,   start, end), "xu100")
        usdtry = prefix_columns(download_history(USDTRY_SYMBOL, start, end), "usdtry")
        eurtry = prefix_columns(download_history(EURTRY_SYMBOL, start, end), "eurtry")
        gold   = prefix_columns(download_history(GOLD_SYMBOL,   start, end), "gold")

        merged = bist.merge(usdtry, on="date", how="left")
        merged = merged.merge(eurtry, on="date", how="left")
        merged = merged.merge(gold,   on="date", how="left")

        fill_cols = [c for c in merged.columns if c.startswith(("usdtry_", "eurtry_", "gold_"))]
        merged[fill_cols] = merged[fill_cols].ffill()

        for prefix, symbol in STOCK_SYMBOLS.items():
            stk    = prefix_columns(download_history(symbol, start, end), prefix)
            merged = merged.merge(stk, on="date", how="left")

        stock_fill = [c for c in merged.columns
                      if any(c.startswith(f"{s}_") for s in STOCK_ASSETS)]
        merged[stock_fill] = merged[stock_fill].ffill()

        merged = add_technical_features(merged)
        merged = merged.dropna().reset_index(drop=True)
        return merged

    def load_data(self) -> None:
        """Fetch live data from yfinance; fall back to static CSV."""
        merged_csv     = self.data_dir / "processed" / "bist_fx_merged_dataset.csv"
        self.merged_df = pd.read_csv(merged_csv) if merged_csv.exists() else pd.DataFrame()

        try:
            print("Fetching live data from yfinance...")
            live_df      = self._fetch_live_df()
            self.test_df = live_df
            if not self.merged_df.empty:
                last_date = pd.to_datetime(self.merged_df["date"].iloc[-1])
                new_rows  = live_df[pd.to_datetime(live_df["date"]) > last_date]
                if not new_rows.empty:
                    self.merged_df = pd.concat([self.merged_df, new_rows], ignore_index=True)
                    print(f"  Appended {len(new_rows)} new live rows to merged_df")
            else:
                self.merged_df = live_df
            print(f"Live data loaded: {len(live_df)} rows, last date: {live_df['date'].iloc[-1]}")
        except Exception as exc:
            print(f"yfinance fetch failed ({exc}), falling back to static CSV.")
            self.test_df = pd.read_csv(self.data_dir / "processed" / "bist_fx_test.csv")


server = ModelServer(DATA_DIR)
