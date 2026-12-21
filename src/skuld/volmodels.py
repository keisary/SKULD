"""Volatility models for SKULD module A: HAR-RV OLS design and GJR-GARCH(1,1)-t paths.

All predictors are strictly causal: features at row ``t`` use data <= ``t``; the forward variance
target ``fwd_var`` uses the h bars after ``t`` and is only used as a label.

- ``har_design(df)``: log-RV HAR-style covariates from the panel features (rv_1 proxy = |ret_1|,
  rv_5, rv_20, rv_60), signed leverage terms, and range-based volatility (Garman-Klass, Parkinson,
  ATR%).
- ``forward_variance(close, h)``: realised variance per day over t+1..t+h, ``mean(r_j^2)``.
- ``gjr_sigma_path(train_r, test_r)``: GJR-GARCH(1,1)-t fitted on train returns with one-step
  sigma filtered through the test window (same convention as ``models.baselines.garch_sigma_path``
  but with the asymmetric ``o=1`` term), returning (sigma, nu, omega, alpha, gamma, beta).
- ``gjr_horizon_sigma(sigma1, omega, alpha, gamma, beta, h)``: analytic h-day aggregated
  volatility (mean-reverting term structure, GJR persistence phi = alpha + gamma/2 + beta).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

__all__ = [
    "har_design",
    "forward_variance",
    "fit_ols",
    "gjr_sigma_path",
    "gjr_sigma_path_full",
    "gjr_horizon_sigma",
]

_EPS = 1e-12


def har_design(df: pd.DataFrame) -> pd.DataFrame:
    """HAR-RV + leverage design matrix from panel features (all causal at row t)."""
    eps = _EPS
    out = pd.DataFrame(index=df.index)
    out["log_rv1"] = np.log(np.abs(df["ret_1"].to_numpy("float64")) + eps)
    out["log_rv5"] = np.log(df["rv_5"].to_numpy("float64") + eps)
    out["log_rv20"] = np.log(df["rv_20"].to_numpy("float64") + eps)
    out["log_rv60"] = np.log(df["rv_60"].to_numpy("float64") + eps)
    r1 = df["ret_1"].to_numpy("float64")
    out["neg_ret1"] = np.minimum(r1, 0.0)
    out["log_gk"] = np.log(df["garman_klass_20"].to_numpy("float64") + eps)
    out["log_park"] = np.log(df["parkinson_20"].to_numpy("float64") + eps)
    out["log_atr"] = np.log(df["atr_14_pct"].to_numpy("float64") + eps)
    return out


def forward_variance(close: np.ndarray, h: int) -> np.ndarray:
    """Mean squared log-return over the next ``h`` bars: ``mean_{j=1..h} r_{t+j}^2`` (NaN if tail)."""
    close = np.asarray(close, dtype=np.float64)
    n = close.size
    lr = np.full(n, np.nan)
    if n > 1:
        lr[1:] = np.log(close[1:] / close[:-1])
    sq = lr**2
    acc = np.zeros(n)
    cnt = np.zeros(n)
    for j in range(1, int(h) + 1):
        if j >= n:
            break
        acc[: n - j] += sq[j:]
        cnt[: n - j] += 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        fwd = np.where(cnt >= h, acc / np.maximum(cnt, 1.0), np.nan)
    return fwd


def fit_ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS with intercept (returns coef = [intercept, slopes]; rows with NaN are dropped)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    Xa = np.column_stack([np.ones(ok.sum()), X[ok]])
    coef, *_ = np.linalg.lstsq(Xa, y[ok], rcond=None)
    return coef


def gjr_sigma_path_full(train_r: np.ndarray, test_r: np.ndarray):
    """Like ``gjr_sigma_path`` but also returns the in-sample filtered train sigma path.

    Returns ``(sigma_train, sigma_test, nu, omega, alpha, gamma, beta)`` or a 7-tuple of
    ``None`` on failure. ``sigma_train`` has one entry per finite observation of ``train_r``
    (the one-step conditional sigma at that bar, filtered over the train sample) and is
    aligned with the finite entries of ``train_r``; it is used to form train-window GJR
    forecasts for fold-local weight estimation.
    """
    train_r = np.asarray(train_r, dtype="float64")
    test_r = np.asarray(test_r, dtype="float64")
    train_r = train_r[np.isfinite(train_r)]
    if len(train_r) < 200:
        return None, None, None, None, None, None, None
    try:
        from arch import arch_model

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            am = arch_model(train_r * 100.0, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t")
            res = am.fit(disp="off", show_warning=False)
        p = res.params
        omega = float(p["omega"])
        alpha = float(p["alpha[1]"])
        gamma = float(p["gamma[1]"])
        beta = float(p["beta[1]"])
        nu = float(p["nu"])
        if not all(np.isfinite(x) for x in (omega, alpha, gamma, beta, nu)):
            raise ValueError("non-finite GJR params")
        nu = float(min(max(nu, 2.5), 60.0))
        cond = np.asarray(res.conditional_volatility, dtype="float64")
        if cond.size != len(train_r) or not np.all(np.isfinite(cond)):
            raise ValueError("bad in-sample sigma path")
        sig_train = cond / 100.0
        prev_var = float(cond[-1]) ** 2
        prev_r = float(train_r[-1]) * 100.0
        sig = np.empty(len(test_r), dtype="float64")
        for i, r in enumerate(test_r * 100.0):
            e2 = prev_r * prev_r
            var_i = omega + alpha * e2 + gamma * e2 * (prev_r < 0) + beta * prev_var
            sig[i] = np.sqrt(max(var_i, 1e-12)) / 100.0
            prev_var = var_i
            prev_r = r
        return sig_train, sig, nu, omega / 1e4, alpha, gamma, beta  # omega back to raw return units
    except Exception:
        return None, None, None, None, None, None, None


def gjr_sigma_path(train_r: np.ndarray, test_r: np.ndarray):
    """Fit GJR-GARCH(1,1)-t on ``train_r``; filter one-step sigma through ``test_r``.

    Returns ``(sigma_test, nu, omega, alpha, gamma, beta)`` or ``(None, None, ...)`` on failure.
    """
    _, sig, nu, omega, alpha, gamma, beta = gjr_sigma_path_full(train_r, test_r)
    return sig, nu, omega, alpha, gamma, beta


def gjr_horizon_sigma(sigma1: np.ndarray, omega: float, alpha: float, gamma: float, beta: float,
                      h: int) -> np.ndarray:
    """Analytic h-day aggregated volatility from the one-step GJR variance path.

    Uses the GARCH(1,1) term structure with effective persistence ``phi = alpha + gamma/2 + beta``
    and unconditional variance ``var_inf = omega / (1 - phi)``:
        sum_{j=1..h} E_t[var_{t+j}] = h*var_inf + (var_{t+1} - var_inf)*(1 - phi^h)/(1 - phi)
    and returns ``sqrt(sum)`` (in the same units as ``sigma1``, i.e. one-bar sigma).
    """
    s1 = np.asarray(sigma1, dtype="float64")
    v1 = s1**2
    phi = float(alpha + 0.5 * gamma + beta)
    phi = min(max(phi, 0.0), 0.999999)
    delta = 1.0 - phi
    if delta > 1e-4:
        geom = (1.0 - phi**h) / delta
        a_term = (h - geom) / delta
    else:
        geom = float(h)
        a_term = float(h) * (h - 1) / 2.0
    # sum_{j=1..h} E_t[var_{t+j}] = v1*geom + omega*(h - geom)/(1 - phi)   (stable form)
    total = v1 * geom + float(omega) * a_term
    return np.sqrt(np.maximum(total, 1e-18))
