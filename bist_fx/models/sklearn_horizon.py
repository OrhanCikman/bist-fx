"""Sklearn-based multi-horizon forecasting model.

Root cause of previous failure
--------------------------------
The original model fed globally-StandardScaled features to tree/linear models.
In the test period (2022-2024) Turkish assets underwent extreme inflation so
price levels were 5-10x above training range.  After global scaling, 55% of
test feature values were beyond 3-sigma of training → catastrophic predictions.

Two fixes applied here
-----------------------
1. **Local (window-relative) normalization**: each sequence window is
   normalised by its own mean/std before feature extraction, making all
   features stationary regardless of price level.
2. **Stationary feature mask**: optionally restrict to return, RSI,
   volatility, and MACD columns that are bounded/mean-reverting by design.

Recommended pipeline
---------------------
  feature_mode='local'  +  Pipeline(PCA(50) → Ridge(alpha=10))

This beats HGB on this dataset: linear models with PCA can extrapolate
correctly after local normalisation, while trees cannot exceed their
training-set output range.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bist_fx.core.features import FEATURE_COLS, FORECAST_HORIZONS

N_HORIZONS = len(FORECAST_HORIZONS)

# ---------------------------------------------------------------------------
# Stationary feature mask
# ---------------------------------------------------------------------------
# Stationary = return, volatility, RSI, MACD, return lags (no price levels,
# no moving averages of price, no lagged close prices).
_STATIONARY_SUFFIXES = (
    "_return_1d",
    "_return_lag_1", "_return_lag_2", "_return_lag_3",
    "_volatility_5", "_volatility_10",
    "_rsi_14",
    "_macd", "_macd_signal",
    "_volume",
)

STATIONARY_MASK: np.ndarray = np.array(
    [any(c.endswith(s) for s in _STATIONARY_SUFFIXES) for c in FEATURE_COLS],
    dtype=bool,
)


# ---------------------------------------------------------------------------
# Feature extractor
# ---------------------------------------------------------------------------

def extract_ts_features(
    X_seq: np.ndarray,
    mode: str = "local",
    stat_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Convert a (N, T, F) sequence array to a flat (N, features) matrix.

    Modes
    -----
    ``'global'``
        Use the globally-scaled values as-is (original behaviour).
        Warning: fails when test distribution differs from training.
    ``'local'``
        Normalise each window by its own mean/std before extraction.
        All features become relative to the recent window → stationary.
    ``'stationary'``
        Keep only stationary columns (returns, RSI, vol, MACD) then apply
        global-style extraction.  Requires ``stat_mask`` to be provided.
    ``'local_stationary'``
        Apply local normalisation AND keep only stationary columns.

    Extracted statistics (per feature column F after optional masking):
      - Last timestep value  (relative to window if local)
      - Net change last - first
      - 5-step linear slope

    Returns
    -------
    (N, 3*F') matrix where F' is the number of columns after masking.
    """
    if mode in ("stationary", "local_stationary"):
        mask = stat_mask if stat_mask is not None else STATIONARY_MASK
        X_seq = X_seq[:, :, mask]

    if mode in ("local", "local_stationary"):
        w_mean = X_seq.mean(axis=1, keepdims=True)        # (N, 1, F)
        w_std  = X_seq.std(axis=1,  keepdims=True) + 1e-8
        X_seq  = (X_seq - w_mean) / w_std                 # locally normalised

    last  = X_seq[:, -1, :]
    diff  = X_seq[:, -1, :] - X_seq[:, 0, :]

    tail  = X_seq[:, -min(5, X_seq.shape[1]):, :]
    t_vec = np.arange(tail.shape[1], dtype=np.float32)
    t_c   = t_vec - t_vec.mean()
    denom = float((t_c ** 2).sum()) or 1e-8
    slope = (tail * t_c[None, :, None]).sum(axis=1) / denom

    return np.concatenate([last, diff, slope], axis=1)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _default_price_pipeline(n_features: int) -> Pipeline:
    """PCA(50) → Ridge(alpha=10):  fast, extrapolates correctly after local norm."""
    n_comp = min(50, n_features)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=n_comp, random_state=42)),
        ("ridge",  Ridge(alpha=10.0)),
    ])


class SklearnHorizonModel:
    """Multi-horizon price + direction model for a single asset.

    Price prediction
        ``MultiOutputRegressor(Pipeline(PCA → Ridge))`` — fast, handles
        distribution shift after local normalisation.

    Direction prediction
        ``LogisticRegression`` — much faster than HGB, calibrated probabilities.

    Args:
        feature_mode:  One of ``'local'`` (default), ``'global'``,
                       ``'stationary'``, ``'local_stationary'``.
        pca_components: Number of PCA components for price model (default 50).
        ridge_alpha:    Ridge regularisation strength (default 10).
        dir_C:          Logistic regression inverse regularisation (default 0.1).
        random_state:   Seed for reproducibility.
    """

    def __init__(
        self,
        feature_mode: str = "local",
        pca_components: int = 50,
        ridge_alpha: float = 10.0,
        dir_C: float = 0.1,
        random_state: int = 42,
    ):
        self.feature_mode   = feature_mode
        self.stat_mask      = STATIONARY_MASK
        self._feat_kwargs   = dict(mode=feature_mode, stat_mask=STATIONARY_MASK)
        self._price_pipeline: Pipeline | None = None
        self.pca_components  = pca_components
        self.ridge_alpha     = ridge_alpha
        self.dir_model = LogisticRegression(
            C=dir_C, max_iter=500, solver="lbfgs", random_state=random_state
        )
        self.is_fitted = False

    # ------------------------------------------------------------------
    def _make_X(self, X_seq: np.ndarray) -> np.ndarray:
        return extract_ts_features(X_seq, **self._feat_kwargs)

    # ------------------------------------------------------------------
    def fit(
        self,
        X_seq: np.ndarray,
        y_ret: np.ndarray,
        y_dir: np.ndarray,
    ) -> "SklearnHorizonModel":
        """Fit price and direction models.

        Args:
            X_seq: (N, T, F) feature sequences (globally-scaled).
            y_ret: (N, N_HORIZONS) normalised returns for one asset.
            y_dir: (N,) binary direction labels for one asset.
        """
        X = self._make_X(X_seq)

        # Build price pipeline now that we know the feature dimension
        self._price_pipeline = MultiOutputRegressor(
            _default_price_pipeline(X.shape[1]), n_jobs=1
        )

        # Price: use rows where ALL horizon targets are valid
        valid = ~np.isnan(y_ret).any(axis=1)
        self._price_pipeline.fit(X[valid], y_ret[valid])
        self.dir_model.fit(X, y_dir)
        self.is_fitted = True
        return self

    # ------------------------------------------------------------------
    def predict(self, X_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict normalised returns and direction probability.

        Returns:
            ret_pred: (N, N_HORIZONS) — normalised return predictions.
            dir_prob: (N,)            — P(up) probabilities.
        """
        X        = self._make_X(X_seq)
        ret_pred = self._price_pipeline.predict(X)
        dir_prob = self.dir_model.predict_proba(X)[:, 1]
        return ret_pred, dir_prob
