"""SKULD v4 Phase C — pipeline : données scellées, folds, σ̂ (HAR/M3), modèles B0/B1/B2/M1/M2/M3/E."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "data" / "v4"
PC = V4 / "phase_c"
H_LIST = (5, 10, 20, 60)
TARGETS = ("r_raw", "eps_neut")
NU_T = 5.0
TAUS = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])


# --------------------------------------------------------------------------- data
def load_merged() -> tuple[pd.DataFrame, dict]:
    f = pd.read_parquet(V4 / "features_v4.parquet")
    lab = pd.read_parquet(V4 / "labels_v4.parquet")
    df = f.merge(lab, on=["ts", "code"], how="inner", validate="one_to_one")
    uni = json.loads((ROOT / "config" / "universe_v4.json").read_text(encoding="utf-8"))
    blocks = {c: m.get("block", "x") for c, m in uni["book_a"]["instruments"].items()}
    df["block"] = df["code"].map(blocks).fillna("x")
    df = df.sort_values(["ts", "code"]).reset_index(drop=True)
    return df, blocks


def groups(df: pd.DataFrame) -> dict:
    return {"ts": [c for c in df.columns if c.startswith("ts_")],
            "cs": [c for c in df.columns if c.startswith("cs_") or c.startswith("csb_")],
            "ctx": [c for c in df.columns if c.startswith("ctx_")]}


def date_factor(df: pd.DataFrame) -> np.ndarray:
    """Index de date (0..T-1) par ligne."""
    u = np.sort(df["ts"].unique())
    m = pd.Series(np.arange(len(u)), index=u)
    return df["ts"].map(m).to_numpy()


def folds_from_qc() -> list[dict]:
    qc = json.loads((ROOT / "reports" / "v4_qc.json").read_text(encoding="utf-8"))
    return qc["labels"]["splits"]


# --------------------------------------------------------------------------- σ̂ (HAR + smearing)
def har_predictors(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """Prédicteurs HAR causaux : log_rv_h(t−1−h), log_rv_5(t−6), log_rv_20(t−21), log_rv_60(t−61)."""
    piv = {hh: df.pivot_table(index="ts", columns="code", values=f"log_rv_{hh}") for hh in (5, 20, 60, h)}
    p = pd.DataFrame(index=piv[h].index)
    parts = {}
    parts["x_h"] = piv[h].shift(1 + h).stack(future_stack=True)
    parts["x_5"] = piv[5].shift(6).stack(future_stack=True)
    parts["x_20"] = piv[20].shift(21).stack(future_stack=True)
    parts["x_60"] = piv[60].shift(61).stack(future_stack=True)
    out = pd.DataFrame(parts).reset_index()
    out.columns = ["ts", "code", "x_h", "x_5", "x_20", "x_60"]
    return out


def fit_sigma_har(df: pd.DataFrame, h: int, fold: dict) -> np.ndarray:
    """σ̂ (bps) pour chaque ligne, OLS sur train ≤ train_end, correction de smearing de Duan."""
    pred = har_predictors(df, h)
    d0 = df[["ts", "code", f"log_rv_{h}", f"r_raw_bps_{h}"]].rename(columns={f"r_raw_bps_{h}": "r_raw"})
    d = df[["ts", "code", f"log_rv_{h}"]].merge(pred, on=["ts", "code"], how="left")
    d["r_raw"] = d0["r_raw"].to_numpy(float)
    di = date_factor(df)
    d = d.assign(di=di)
    tr = d["di"].to_numpy() <= fold["train_end"]
    X = d[["x_h", "x_5", "x_20", "x_60"]].to_numpy(float)
    y = d[f"log_rv_{h}"].to_numpy(float)
    ok = tr & np.isfinite(X).all(axis=1) & np.isfinite(y)
    Xa = np.column_stack([np.ones(len(X)), X])
    coef = np.linalg.lstsq(Xa[ok], y[ok], rcond=None)[0]
    mu = Xa @ coef
    resid = y[ok] - mu[ok]
    smear = float(np.mean(np.exp(resid)))
    rv = np.exp(np.where(np.isfinite(mu), mu, np.nan)) * smear
    sigma = np.sqrt(np.maximum(rv, 0.0)) * 1e4
    # calibration train : E[r^2 / sigma^2] = 1 (sur r_raw_bps_h)
    yr = d0["r_raw"].to_numpy(float) if "r_raw" in d0.columns else np.full(len(sigma), np.nan)
    m_ok = tr & np.isfinite(yr) & np.isfinite(sigma) & (sigma > 0)
    if m_ok.sum() > 500:
        c = float(np.sqrt(np.mean((yr[m_ok] / sigma[m_ok]) ** 2)))
        if np.isfinite(c) and c > 0:
            sigma = sigma * c
    return sigma


# --------------------------------------------------------------------------- modèles simples (ridge) — B1
def _prep_linear(df: pd.DataFrame, cols: list[str], di: np.ndarray, fold: dict):
    X = df[cols].to_numpy(float)
    tr = di <= fold["train_end"]
    m = np.nanmean(np.where(tr[:, None], X, np.nan), axis=0)
    s = np.nanstd(np.where(tr[:, None], X, np.nan), axis=0)
    s = np.where(np.isfinite(s) & (s > 0), s, 1.0)
    m = np.where(np.isfinite(m), m, 0.0)
    Z = (X - m) / s
    Z = np.where(np.isfinite(Z), Z, 0.0)
    return Z, tr


def cs_scale(mu, y, ts) -> float:
    """Facteur d'échelle cross-sectionnel optimal k = Σ_t cov_t(y,mu) / Σ_t var_t(mu)."""
    d = pd.DataFrame({"ts": np.asarray(ts), "mu": np.asarray(mu, float), "y": np.asarray(y, float)}).dropna()
    if len(d) < 200:
        return 1.0
    g = d.groupby("ts")
    num = g.apply(lambda g: float(np.cov(g["mu"], g["y"])[0, 1]) if len(g) > 4 else np.nan, include_groups=False)
    den = g["mu"].var()
    s = float(np.nansum(num) / (np.nansum(den) + 1e-12))
    return s if np.isfinite(s) and s > 0 else 0.0


def ridge_fit_predict(df, cols, target, h, fold, di, alpha_grid=(1.0, 10.0, 100.0, 1000.0)) -> np.ndarray:
    """Ridge avec pooling hiérarchique (one-hot bloc + code) et α choisi en validation interne chronologique."""
    from sklearn.linear_model import Ridge
    Z, tr = _prep_linear(df, cols, di, fold)
    # one-hot bloc + code (pooling hiérarchique)
    blk = pd.get_dummies(df["block"], prefix="b").to_numpy(float)
    cod = pd.get_dummies(df["code"], prefix="c").to_numpy(float)
    X = np.hstack([Z, blk, cod])
    y = df[target].to_numpy(float)
    ok = np.isfinite(y)
    tr_i = np.where(tr & ok)[0]
    # validation interne : derniers 20 % des dates de train (purge 60)
    t_end = fold["train_end"]
    v_start = int(t_end * 0.8)
    valid = np.where((di > v_start) & (di <= t_end) & ok)[0]
    fit_idx = np.where((di <= v_start - 60) & ok)[0]
    best = (alpha_grid[0], np.inf)
    k_cs = 0.0
    if len(valid) > 200:
        for a in alpha_grid:
            r = Ridge(alpha=a, fit_intercept=True, solver="lsqr", max_iter=200)
            r.fit(X[fit_idx], y[fit_idx])
            pv = r.predict(X[valid])
            e = np.nanmean((pv - y[valid]) ** 2)
            if e < best[1]:
                best = (a, e)
                k_cs = cs_scale(pv, y[valid], df["ts"].to_numpy()[valid])
    r = Ridge(alpha=best[0], fit_intercept=True, solver="lsqr", max_iter=200)
    r.fit(X[tr_i], y[tr_i])
    return (r.predict(X) * k_cs).astype(float)


# --------------------------------------------------------------------------- HMM B2 (forward-only)
def _lse(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def _logb(X, mu, var):
    return -0.5 * (((X[:, None, :] - mu[None, :, :]) ** 2) / var[None, :, :]).sum(-1) \
           - 0.5 * np.log(2 * np.pi * var).sum(-1)[None, :]


def _hmm_forward(X, pi, A, mu, var):
    T, d = X.shape
    K = len(pi)
    logb = _logb(X, mu, var)
    logA = np.log(A + 1e-300)
    alpha = np.zeros((T, K))
    alpha[0] = np.log(pi + 1e-300) + logb[0]
    alpha[0] -= _lse(alpha[0][None, :], 1)[0]
    ll = 0.0
    for t in range(1, T):
        new = _lse(alpha[t - 1][:, None] + logA, 0) + logb[t]
        c = _lse(new[None, :], 1)[0]
        alpha[t] = new - c
        ll += c
    return alpha, ll


def hmm_fit_filter(X: np.ndarray, K: int = 2, n_iter: int = 15, seed: int = 0):
    """Gaussian HMM diagonal (EM vectorisé) -> (post, info)."""
    rng = np.random.default_rng(seed)
    T, d = X.shape
    q = np.quantile(X, [0.25, 0.75], axis=0)
    mu = q + rng.normal(0, 0.01, q.shape)
    var = np.tile(np.var(X, axis=0) * 0.5, (K, 1)) + 1e-6
    pi = np.ones(K) / K
    A = np.full((K, K), 0.1 / (K - 1)) + np.eye(K) * 0.9
    ll = 0.0
    for _ in range(n_iter):
        logb = _logb(X, mu, var)
        logA = np.log(A + 1e-300)
        alpha = np.zeros((T, K)); alpha[0] = np.log(pi + 1e-300) + logb[0]
        alpha[0] -= _lse(alpha[0][None, :], 1)[0]
        for t in range(1, T):
            new = _lse(alpha[t - 1][:, None] + logA, 0) + logb[t]
            alpha[t] = new - _lse(new[None, :], 1)[0]
        beta = np.zeros((T, K))
        for t in range(T - 2, -1, -1):
            tmp = logA + (logb[t + 1] + beta[t + 1])[None, :]
            beta[t] = _lse(tmp, 1)
            beta[t] -= beta[t].max()
        lg = alpha + beta
        lg -= _lse(lg, 1)[:, None]
        g = np.exp(lg)
        tmp = alpha[:-1, :, None] + logA[None, :, :] + (logb[1:] + beta[1:])[:, None, :]
        tmp -= tmp.max(axis=(1, 2), keepdims=True)
        xi = np.exp(tmp); xi_sum = xi.sum(axis=0)
        pi = g[0] / g[0].sum()
        A = xi_sum / np.maximum(xi_sum.sum(1, keepdims=True), 1e-12)
        mu = (g[:, :, None] * X[:, None, :]).sum(0) / np.maximum(g.sum(0)[:, None], 1e-12)
        var = ((g[:, :, None] * (X[:, None, :] - mu[None]) ** 2).sum(0) / np.maximum(g.sum(0)[:, None], 1e-12)) + 1e-6
    alpha, ll = _hmm_forward(X, pi, A, mu, var)
    return np.exp(alpha), {"ll": ll, "A": A.tolist(), "mu": mu.tolist(), "pi": pi.tolist(), "var": var.tolist()}


def build_hmm_features(df: pd.DataFrame, train_window: int = 1200) -> pd.DataFrame:
    """Obs marché (vol agrégée, dispersion) ; HMM 2 états : paramètres estimés sur ≤ t (fenêtre passée), filtre forward."""
    g = df.groupby("ts")
    obs = pd.DataFrame({"vol": g["ts_rv_20"].mean(), "disp": g["ts_ret_20"].std()}).fillna(0.0)
    obs.index = pd.DatetimeIndex(obs.index)
    X = obs.to_numpy(float)
    T = len(X)
    P = np.full((T, 2), 0.5)
    years = obs.index.year.to_numpy()
    for y in np.unique(years):
        idx_y = np.where(years == y)[0]
        i0, i1 = int(idx_y[0]), int(idx_y[-1])
        if i0 < 400:
            continue
        a = max(0, i0 - train_window)
        post, info = hmm_fit_filter(X[a:i0], K=2, n_iter=12, seed=0)
        pi = np.array(info["pi"]); A = np.array(info["A"]); mu = np.array(info["mu"]); var = np.array(info["var"])
        # filtre : on démarre sur la fin du train (alpha à i0−1), puis on avance sur l'année
        alpha, _ = _hmm_forward(X[a:i1 + 1], pi, A, mu, var)
        P[i0:i1 + 1] = np.exp(alpha[i0 - a:])
    out = pd.DataFrame(P, index=obs.index, columns=["hmm_p0", "hmm_p1"])
    return out.reset_index().rename(columns={"index": "ts"})
