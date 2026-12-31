"""Cibles multi-horizons SKULD v4 — H={5,10,20,60}, entrée à t+1 (0 essai).

  r_raw_bps(i,t,h)   = (close[i,t+1+h] / close[i,t+1] − 1) × 1e4
  eps_neut_bps(i,t,h)= r_i,h − (β0_i,t + β_i,tᵀ · F_h)   avec β estimé strictement sur ≤ t (fenêtre 252 j)
  log_RV_h(i,t,h)    = log( Σ_{k=t+2..t+1+h} r_k² )  (cible auxiliaire)

Facteurs (3) : actions (`f_eq` = USA500), USD (`f_usd` = appréciation USD moyenne des 6 paires majeures),
commodités (`f_comm` = moyenne des 7 directs métaux/énergie). β̂ inclut une constante (α_i passé).
Purge = 60 séances (h_max), embargo = 312 séances (L_max + h_max) pour toute validation bilatérale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (5, 10, 20, 60)
WINDOW_BETA = 252
MIN_OBS_BETA = 200
PURGE = 60
EMBARGO = 312

USD_LONG = ["EUR-USD", "GBP-USD", "AUD-USD"]          # short USD : appréciation USD = −ret
USD_SHORT = ["USD-JPY", "USD-CAD", "USD-CHF"]         # long USD  : appréciation USD = +ret
COMMOD = ["XAU-USD", "XAG-USD", "XPT.CMD-USD", "COPPER.CMD-USD", "LIGHT.CMD-USD", "BRENT.CMD-USD", "GAS.CMD-USD"]
EQ_FACTOR = "USA500.IDX-USD"


# --------------------------------------------------------------------------- wide helpers
def close_wide(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.pivot_table(index="ts", columns="code", values="close", aggfunc="last").sort_index()


def factor_returns(lr: pd.DataFrame) -> pd.DataFrame:
    """3 facteurs journaliers (log-rendements)."""
    f = pd.DataFrame(index=lr.index)
    f["f_eq"] = lr[EQ_FACTOR] if EQ_FACTOR in lr.columns else np.nan
    usd_cols = [c for c in USD_LONG + USD_SHORT if c in lr.columns]
    sgn = {c: -1.0 for c in USD_LONG}
    sgn.update({c: 1.0 for c in USD_SHORT})
    if usd_cols:
        f["f_usd"] = np.mean([sgn[c] * lr[c].to_numpy(float) for c in usd_cols], axis=0)
    cm = [c for c in COMMOD if c in lr.columns]
    f["f_comm"] = lr[cm].mean(axis=1) if cm else np.nan
    return f[["f_eq", "f_usd", "f_comm"]]


def rolling_ols(y: np.ndarray, X: np.ndarray, window: int = WINDOW_BETA, min_obs: int = MIN_OBS_BETA) -> np.ndarray:
    """β̂ (T, k+1) : OLS [1, X] sur fenêtre glissante se terminant à t (inclus). NaN si < min_obs."""
    y = np.asarray(y, float); X = np.asarray(X, float)
    T = len(y); k = X.shape[1]
    Xa = np.column_stack([np.ones(T), X])
    valid = np.isfinite(y) & np.isfinite(Xa).all(axis=1)
    Xz = np.where(np.isfinite(Xa), Xa, 0.0)
    yz = np.where(np.isfinite(y), y, 0.0)

    def cs(a):
        c = np.zeros((T + 1,) + a.shape[1:], dtype=float)
        np.cumsum(a, axis=0, out=c[1:])
        return c

    Sxx = cs(Xz[:, :, None] * Xz[:, None, :])   # (T+1, k+1, k+1)
    Sxy = cs(Xz * yz[:, None])                  # (T+1, k+1)
    cnt = np.concatenate([[0], np.cumsum(valid.astype(float))])
    out = np.full((T, k + 1), np.nan)
    if T <= window:
        return out
    lo = np.arange(T - window + 1); hi = lo + window
    A = Sxx[hi] - Sxx[lo]
    b = Sxy[hi] - Sxy[lo]
    n_ok = cnt[hi] - cnt[lo]
    A = A + 1e-12 * np.eye(k + 1)[None, :, :]
    sol = np.linalg.solve(A, b[..., None])[..., 0]
    sol[n_ok < min_obs] = np.nan
    out[window - 1:] = sol
    return out


def build_labels_v4(panel: pd.DataFrame, horizons: tuple = HORIZONS) -> tuple[pd.DataFrame, dict]:
    """Retourne (labels long: ts, code + r_raw_bps_h, eps_neut_bps_h, log_rv_h, meta)."""
    cw = close_wide(panel)
    lr = np.log(cw).diff()
    lr_f = np.log(cw.ffill()).diff()          # grille complète (facteurs sans NaN)
    F = factor_returns(lr_f).fillna(0.0).to_numpy(float)
    codes = list(cw.columns)

    long_parts = []
    idx = cw.index
    for h in horizons:
        fwd = lr.rolling(h).sum().shift(-(1 + h))            # somme des h rendements t+2..t+1+h
        r_bps = (np.exp(fwd) - 1.0) * 1e4
        Fh = pd.DataFrame(F, index=idx).rolling(h).sum().shift(-(1 + h))
        beta = np.empty((len(idx), len(codes), 4))
        for j, c in enumerate(codes):
            beta[:, j, :] = rolling_ols(lr_f[c].to_numpy(float), F)
        Fh_arr = Fh.to_numpy(float)
        contrib = np.full((len(idx), len(codes)), np.nan)
        for j in range(len(codes)):
            b0 = beta[:, j, 0]
            bs = beta[:, j, 1:]
            contrib[:, j] = b0 + (Fh_arr * bs).sum(axis=1)
        eps = r_bps.to_numpy(float) - contrib * 1e4   # unité bps (le facteur F_h est en log-rendement)
        rv = (lr ** 2).rolling(h).sum().shift(-(1 + h))
        log_rv = np.log(rv.to_numpy(float))
        part = pd.DataFrame({"ts": np.repeat(idx.to_numpy(), len(codes)),
                             "code": np.tile(np.array(codes), len(idx)),
                             f"r_raw_bps_{h}": r_bps.to_numpy(float).ravel("C"),
                             f"eps_neut_bps_{h}": eps.ravel("C"),
                             f"log_rv_{h}": log_rv.ravel("C")})
        long_parts.append(part)

    lab = long_parts[0]
    for p in long_parts[1:]:
        lab = lab.merge(p, on=["ts", "code"], how="outer")
    # restrict aux couples (ts, code) réellement présents dans le panel
    lab = lab.merge(panel[["ts", "code"]].drop_duplicates(), on=["ts", "code"], how="inner")
    meta = {"schema_version": "v4.0.0", "horizons": list(horizons), "entry": "t+1 (close[t+1])",
            "exit": "t+1+h", "window_beta": WINDOW_BETA, "min_obs_beta": MIN_OBS_BETA,
            "factors": ["f_eq (USA500)", "f_usd (6 majors, sign-adjusted)", "f_comm (7 metals/energy)"],
            "beta_includes_intercept": True, "purge": PURGE, "embargo": EMBARGO,
            "n_rows": int(len(lab))}
    return lab, meta


def walk_forward_splits(dates, n_folds: int = 5, purge: int = PURGE, embargo: int = EMBARGO,
                        start_frac: float = 0.55) -> list[dict]:
    """Split walk-forward expansif : train [0..test_start−purge), test par blocs, embargo après chaque test."""
    d = pd.DatetimeIndex(dates)
    n = len(d)
    start = int(n * start_frac)
    blocks = np.array_split(np.arange(start, n), n_folds)
    out = []
    for k, b in enumerate(blocks):
        ts, te = int(b[0]), int(b[-1])
        train_end = max(0, ts - purge - 1)
        out.append({"fold": k, "train_start": 0, "train_end": train_end,
                    "test_start": ts, "test_end": te,
                    "embargo_start": min(n - 1, te + 1), "embargo_end": min(n - 1, te + embargo),
                    "dates_test_start": str(d[ts].date()), "dates_test_end": str(d[te].date())})
    return out
