"""Date-based train/valid/test splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bist_fx.core.config import TRAIN_END, VALID_END, TEST_END


def split_by_date(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataframe into train/valid/test by date boundaries."""
    dates    = pd.to_datetime(df["date"])
    train_df = df[dates <  TRAIN_END].copy()
    valid_df = df[(dates >= TRAIN_END) & (dates < VALID_END)].copy()
    test_df  = df[(dates >= VALID_END) & (dates < TEST_END)].copy()
    return train_df, valid_df, test_df


def save_splits(
    df: pd.DataFrame,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split and save train/valid/test CSVs."""
    processed_dir = Path(output_dir) / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_df, valid_df, test_df = split_by_date(df)

    train_df.to_csv(processed_dir / "bist_fx_train.csv", index=False)
    valid_df.to_csv(processed_dir / "bist_fx_valid.csv", index=False)
    test_df.to_csv(processed_dir  / "bist_fx_test.csv",  index=False)

    print(f"  Train : {train_df['date'].iloc[0]}  →  {train_df['date'].iloc[-1]}  ({len(train_df)} rows)")
    print(f"  Valid : {valid_df['date'].iloc[0]}  →  {valid_df['date'].iloc[-1]}  ({len(valid_df)} rows)")
    print(f"  Test  : {test_df['date'].iloc[0]}  →  {test_df['date'].iloc[-1]}  ({len(test_df)} rows)")

    return train_df, valid_df, test_df
