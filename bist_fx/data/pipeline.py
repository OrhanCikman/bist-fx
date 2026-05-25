"""DatasetBuilder — downloads, merges, engineers features, and saves splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bist_fx.core.assets import (
    BIST_SYMBOL, USDTRY_SYMBOL, EURTRY_SYMBOL, GOLD_SYMBOL,
    STOCK_SYMBOLS, STOCK_ASSETS, ASSETS,
)
from bist_fx.data.downloader import download_history, prefix_columns
from bist_fx.data.features import add_technical_features
from bist_fx.data.splitter import save_splits


class DatasetBuilder:
    """Downloads raw price data, engineers features, and saves train/valid/test splits.

    Args:
        start: Start date (YYYY-MM-DD).
        end: End date (YYYY-MM-DD).
        output_dir: Root output directory.
    """

    def __init__(self, start: str, end: str, output_dir: str | Path = "data"):
        self.start      = start
        self.end        = end
        self.output_dir = Path(output_dir)

    def build(self) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        """Download all assets and merge into a single dataframe."""
        bist   = prefix_columns(download_history(BIST_SYMBOL,   self.start, self.end), "xu100")
        usdtry = prefix_columns(download_history(USDTRY_SYMBOL, self.start, self.end), "usdtry")
        eurtry = prefix_columns(download_history(EURTRY_SYMBOL, self.start, self.end), "eurtry")
        gold   = prefix_columns(download_history(GOLD_SYMBOL,   self.start, self.end), "gold")

        merged = bist.merge(usdtry, on="date", how="left", suffixes=("", "_usdtry"))
        merged = merged.merge(eurtry, on="date", how="left", suffixes=("", "_eurtry"))
        merged = merged.merge(gold,   on="date", how="left", suffixes=("", "_gold"))

        fill_cols = [c for c in merged.columns if c.startswith(("usdtry_", "eurtry_", "gold_"))]
        merged[fill_cols] = merged[fill_cols].ffill()

        raw_frames = {
            "bist_raw":   bist,
            "usdtry_raw": usdtry,
            "eurtry_raw": eurtry,
            "gold_raw":   gold,
        }

        for prefix, symbol in STOCK_SYMBOLS.items():
            print(f"  Downloading {symbol} ...")
            stk = prefix_columns(download_history(symbol, self.start, self.end), prefix)
            merged = merged.merge(stk, on="date", how="left")
            raw_frames[f"{prefix}_raw"] = stk

        stock_fill = [c for c in merged.columns
                      if any(c.startswith(f"{s}_") for s in STOCK_ASSETS)]
        merged[stock_fill] = merged[stock_fill].ffill()

        merged = add_technical_features(merged)
        merged = merged.dropna().reset_index(drop=True)
        return merged, raw_frames

    def save(self, df: pd.DataFrame, raw_frames: dict[str, pd.DataFrame]) -> None:
        """Save raw CSVs, merged dataset, schema, and train/valid/test splits."""
        raw_dir       = self.output_dir / "raw"
        processed_dir = self.output_dir / "processed"
        raw_dir.mkdir(parents=True, exist_ok=True)
        processed_dir.mkdir(parents=True, exist_ok=True)

        for name, frame in raw_frames.items():
            frame.to_csv(raw_dir / f"{name}.csv", index=False)

        df.to_csv(processed_dir / "bist_fx_merged_dataset.csv", index=False)

        save_splits(df, self.output_dir)

        schema = pd.DataFrame({"column": df.columns, "dtype": [str(t) for t in df.dtypes]})
        schema.to_csv(processed_dir / "bist_fx_schema.csv", index=False)

    def run(self) -> None:
        """Execute the full build pipeline."""
        dataset, raw_frames = self.build()
        self.save(dataset, raw_frames)
        proc = self.output_dir / "processed"
        print(f"Saved merged dataset with shape {dataset.shape} to {proc / 'bist_fx_merged_dataset.csv'}")
        print(f"Saved schema to {proc / 'bist_fx_schema.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a merged BIST 100 + USD/TRY + EUR/TRY dataset")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--output-dir", default="data")
    args = parser.parse_args()
    end = args.end or pd.Timestamp.today().strftime("%Y-%m-%d")
    DatasetBuilder(args.start, end, args.output_dir).run()
