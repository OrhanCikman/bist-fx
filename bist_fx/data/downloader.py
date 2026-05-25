"""Yahoo Finance data downloading and column prefixing."""

from __future__ import annotations

from typing import Iterable

import pandas as pd
import yfinance as yf


def download_history(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Download daily OHLCV history from Yahoo Finance."""
    df = yf.download(symbol, start=start, end=end, interval="1d", auto_adjust=False, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for symbol: {symbol}")

    df = df.reset_index()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    else:
        df.columns = [str(c) for c in df.columns]

    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]

    date_col = next((c for c in df.columns if c.startswith("date")), df.columns[0])
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", utc=True).dt.tz_convert(None)
    df = df.rename(columns={date_col: "date"})

    keep_cols = [c for c in ["date", "open", "high", "low", "close", "adj_close", "volume"] if c in df.columns]
    df = df[keep_cols].copy()
    return df.sort_values("date").reset_index(drop=True)


def prefix_columns(
    df: pd.DataFrame,
    prefix: str,
    exclude: Iterable[str] = ("date",),
) -> pd.DataFrame:
    """Add prefix to all columns except excluded ones."""
    rename_map = {c: f"{prefix}_{c}" for c in df.columns if c not in exclude}
    return df.rename(columns=rename_map)
