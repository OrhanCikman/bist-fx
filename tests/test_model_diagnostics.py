"""Model diagnostic tests — return uzayında.

Tüm modeller (perasset_lstm, forecaster_direct, forecaster_ar, ...) ve
tüm asset'ler için (model, asset) parametrizasyonu ile koşar.

Çalıştırma:
    pytest tests/ -v -s
    pytest tests/ -v -s --asset xu100
    pytest tests/ -v -s --model forecaster_direct
Çıktıyı dosyaya kaydet:
    pytest tests/ -v -s | tee test_log.txt
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf

# --- Eşik değerleri ---
RETURN_CORR_MIN = 0.05
MAE_RATIO_MAX = 1.00
DIR_ACC_MIN = 0.52
RESIDUAL_ACF_MAX = 0.40
RETURN_STD_MIN_RATIO = 0.05
MZ_BETA_MIN = 0.10
MZ_PVAL_MAX = 0.10


def _row(label: str, value: float, threshold: float, ok: bool) -> str:
    mark = "PASS" if ok else "FAIL"
    return f"  [{mark}] {label:<28} value={value:>8.4f}  threshold={threshold}"


def _returns(df: pd.DataFrame, h: str) -> tuple[pd.Series, pd.Series]:
    cur = df["current"].replace(0, np.nan)
    pr = np.log(df[f"pred_{h}"] / cur)
    ar = np.log(df[f"actual_{h}"] / cur)
    mask = pr.notna() & ar.notna() & np.isfinite(pr) & np.isfinite(ar)
    return pr[mask], ar[mask]


def _hdr(model: str, asset: str, title: str) -> None:
    print(f"\n=== [{model}] {asset.upper()} | {title} ===")


# ---------------------------------------------------------------------------
# 1) Return korelasyonu
# ---------------------------------------------------------------------------
def test_return_correlation(model, asset, asset_frame):
    df, horizons = asset_frame
    _hdr(model, asset, "Return Korelasyonu")
    failed = []
    for h in horizons:
        pr, ar = _returns(df, h)
        if len(pr) < 10:
            print(f"  [SKIP] corr_ret_{h:<4}  (n={len(pr)})")
            continue
        corr = float(pr.corr(ar))
        ok = corr >= RETURN_CORR_MIN
        print(_row(f"corr_ret_{h} (n={len(pr)})", corr, RETURN_CORR_MIN, ok))
        if not ok:
            failed.append((h, round(corr, 4)))
    assert not failed, f"{model}/{asset}: zayıf return korelasyonu -> {failed}"


# ---------------------------------------------------------------------------
# 2) Return varyans oranı
# ---------------------------------------------------------------------------
def test_return_variance(model, asset, asset_frame):
    df, horizons = asset_frame
    _hdr(model, asset, "Return Varyans Oranı")
    failed = []
    for h in horizons:
        pr, ar = _returns(df, h)
        if len(pr) < 10 or ar.std() == 0:
            print(f"  [SKIP] std_ratio_{h:<4}  (n={len(pr)})")
            continue
        ratio = float(pr.std() / ar.std())
        ok = ratio >= RETURN_STD_MIN_RATIO
        print(_row(f"std_ratio_{h}", ratio, RETURN_STD_MIN_RATIO, ok))
        if not ok:
            failed.append((h, round(ratio, 4)))
    assert not failed, f"{model}/{asset}: model varyansı çok düşük -> {failed}"


# ---------------------------------------------------------------------------
# 3) Naive baseline
# ---------------------------------------------------------------------------
def test_beats_naive_baseline(model, asset, asset_frame):
    df, horizons = asset_frame
    _hdr(model, asset, "Model vs Naive (yt+h = yt) MAE")
    failed = []
    for h in horizons:
        m = df[[f"pred_{h}", f"actual_{h}", "current"]].dropna()
        if len(m) < 10:
            print(f"  [SKIP] {h}  (n={len(m)})")
            continue
        mae_model = float((m[f"pred_{h}"] - m[f"actual_{h}"]).abs().mean())
        mae_naive = float((m["current"] - m[f"actual_{h}"]).abs().mean())
        ratio = mae_model / mae_naive if mae_naive > 0 else np.inf
        ok = ratio < MAE_RATIO_MAX
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {h:<4} MAE_model={mae_model:>9.3f}  "
              f"MAE_naive={mae_naive:>9.3f}  ratio={ratio:>5.3f}  threshold<{MAE_RATIO_MAX}")
        if not ok:
            failed.append((h, round(ratio, 4)))
    assert not failed, f"{model}/{asset}: model naive baseline'i geçemiyor -> {failed}"


# ---------------------------------------------------------------------------
# 4) Yön doğruluğu
# ---------------------------------------------------------------------------
def test_direction_accuracy(model, asset, asset_frame):
    df, horizons = asset_frame
    _hdr(model, asset, "Yön (Direction) Doğruluğu")
    failed = []
    for h in horizons:
        sp = np.sign(df[f"pred_{h}"] - df["current"])
        sr = np.sign(df[f"actual_{h}"] - df["current"])
        mask = (sp != 0) & (sr != 0) & df[f"actual_{h}"].notna() & df[f"pred_{h}"].notna() & df["current"].notna()
        if mask.sum() < 10:
            print(f"  [SKIP] dir_acc_{h:<4}  (n={int(mask.sum())})")
            continue
        acc = float((sp[mask] == sr[mask]).mean())
        ok = acc >= DIR_ACC_MIN
        print(_row(f"dir_acc_{h}", acc, DIR_ACC_MIN, ok))
        if not ok:
            failed.append((h, round(acc, 4)))
    assert not failed, f"{model}/{asset}: yön doğruluğu çok düşük -> {failed}"


# ---------------------------------------------------------------------------
# 5) Residual otokorelasyon
# ---------------------------------------------------------------------------
def test_residual_autocorrelation(model, asset, asset_frame):
    df, horizons = asset_frame
    _hdr(model, asset, "Residual ACF (lag-1)")
    failed = []
    for h in horizons:
        res = (df[f"actual_{h}"] - df[f"pred_{h}"]).dropna().values
        if len(res) < 10:
            print(f"  [SKIP] |ACF_1|_{h:<4}  (n={len(res)})")
            continue
        lag1 = float(abs(acf(res, nlags=1, fft=False)[1]))
        ok = lag1 < RESIDUAL_ACF_MAX
        print(_row(f"|ACF_1|_{h}", lag1, RESIDUAL_ACF_MAX, ok))
        if not ok:
            failed.append((h, round(lag1, 4)))
    assert not failed, f"{model}/{asset}: residual otokorelasyon yüksek -> {failed}"


# ---------------------------------------------------------------------------
# 6) Mincer-Zarnowitz
# ---------------------------------------------------------------------------
def test_mincer_zarnowitz(model, asset, asset_frame):
    df, horizons = asset_frame
    _hdr(model, asset, "Mincer-Zarnowitz Regresyonu")
    failed = []
    for h in horizons:
        pr, ar = _returns(df, h)
        if len(pr) < 20 or pr.std() == 0:
            print(f"  [SKIP] MZ_{h:<4}  (n={len(pr)}, std={pr.std():.2e})")
            continue
        X = sm.add_constant(pr.values)
        try:
            res = sm.OLS(ar.values, X).fit(cov_type="HC3")
        except Exception as exc:
            print(f"  [SKIP] MZ_{h:<4}  ({exc})")
            continue
        beta = float(res.params[1])
        pval = float(res.pvalues[1])
        r2 = float(res.rsquared)
        ok = (beta >= MZ_BETA_MIN) and (pval <= MZ_PVAL_MAX)
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] MZ_{h:<4}  beta={beta:>+6.3f}  p={pval:>5.3f}  "
              f"R2={r2:>5.3f}  (need beta>={MZ_BETA_MIN}, p<={MZ_PVAL_MAX})")
        if not ok:
            failed.append((h, round(beta, 4), round(pval, 4)))
    assert not failed, f"{model}/{asset}: MZ-beta anlamlı pozitif değil -> {failed}"


# ---------------------------------------------------------------------------
# 7) Shift-1 (return uzayı)
# ---------------------------------------------------------------------------
def test_shift_lag_signature(model, asset, asset_frame):
    df, horizons = asset_frame
    _hdr(model, asset, "Shift Test (return uzayı)")
    failed = []
    for h in horizons:
        pr, ar = _returns(df, h)
        if len(pr) < 20:
            print(f"  [SKIP] shift_{h:<4}  (n={len(pr)})")
            continue
        corr_raw = float(pr.corr(ar))
        corr_shift = float(pr.shift(-1).corr(ar))
        ok = (corr_shift - corr_raw) <= 0.05
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {h:<4} corr_raw={corr_raw:>+6.3f}  "
              f"corr_shift_-1={corr_shift:>+6.3f}  diff={corr_shift - corr_raw:+.3f}")
        if not ok:
            failed.append((h, round(corr_raw, 4), round(corr_shift, 4)))
    assert not failed, f"{model}/{asset}: shift sonrası korelasyon arttı (kayma sinyali) -> {failed}"
