"""SKULD v4 Phase C — modules d'évaluation : IC, t_DK, Newey-West, CRPS, PIT, β/R² sp500, LOYO."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

H_LIST = (5, 10, 20, 60)


# --------------------------------------------------------------------------- CRPS & distribution
def crps_from_quantiles(y: np.ndarray, qmat: np.ndarray) -> np.ndarray:
    """CRPS = 2 ∫₀¹ ρ_τ(y − q_τ) dτ approché sur une grille de quantiles (Q colonnes)."""
    q = qmat.shape[1]
    taus = (np.arange(q) + 0.5) / q
    u = y[:, None] - qmat
    pin = np.where(u >= 0, u * taus[None, :], u * (taus[None, :] - 1.0))
    return 2.0 * pin.mean(axis=1)


def t_quantiles(mu: np.ndarray, sigma: np.ndarray, nu: float = 5.0, nq: int = 41) -> tuple[np.ndarray, np.ndarray]:
    taus = (np.arange(nq) + 0.5) / nq
    z = stats.t.ppf(taus, nu)
    q = mu[:, None] + sigma[:, None] * z[None, :]
    return taus, q


def pit_values(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, nu: float = 5.0) -> np.ndarray:
    return stats.t.cdf((y - mu) / np.maximum(sigma, 1e-9), nu)


# --------------------------------------------------------------------------- IC
def _pearson(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return np.nan
    x = x[ok]; y = y[ok]
    sx = x.std(); sy = y.std()
    if sx == 0 or sy == 0:
        return np.nan
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))


def daily_ic(df: pd.DataFrame, pred: str, target: str) -> pd.Series:
    """IC transversal quotidien (Pearson) : série indexée par ts."""
    return df.groupby("ts")[ [pred, target] ].apply(lambda g: _pearson(g[pred], g[target]))


def ic_ts_time(df: pd.DataFrame, pred: str, target: str) -> float:
    """IC within-asset : corrélation temps (sur colonnes demeanées par code) moyenne pondérée."""
    out = []
    for c, g in df.groupby("code"):
        x = g[pred].to_numpy(float); y = g[target].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 30:
            continue
        x = x[ok] - np.nanmean(x[ok]); y = y[ok] - np.nanmean(y[ok])
        if x.std() == 0 or y.std() == 0:
            continue
        out.append((np.isfinite(ok).sum(), _pearson(x, y)))
    if not out:
        return float("nan")
    n = np.array([a for a, _ in out]); v = np.array([b for _, b in out])
    return float(np.nansum(v * n) / n.sum())


def ic_block(df: pd.DataFrame, pred: str, target: str, blocks: pd.Series) -> float:
    """IC intra-bloc : corrélation transversale à l'intérieur de chaque bloc, moyenne pondérée."""
    d = df.assign(_blk=df["code"].map(blocks))
    out = []
    for (ts, b), g in d.groupby(["ts", "_blk"]):
        if len(g) < 4:
            continue
        out.append(_pearson(g[pred], g[target]))
    return float(np.nanmean(out)) if out else float("nan")


# --------------------------------------------------------------------------- t-stats robustes
def nw_tstat(x: np.ndarray, lag: int) -> float:
    """t-stat de la moyenne avec erreur Newey-West (lag)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    mu = x.mean(); e = x - mu
    g0 = float(np.dot(e, e) / n)
    s = g0
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        gl = float(np.dot(e[l:], e[:-l]) / n)
        s += 2.0 * w * gl
    if s <= 0:
        return float("nan")
    return float(mu / np.sqrt(s / n))


def t_dk(df: pd.DataFrame, pred: str, target: str, lag: int = 19) -> float:
    """Driscoll-Kraay : pente de y ~ 1 + x en panel groupé par date (HAC date, lag)."""
    d = df[["ts", pred, target]].dropna()
    if len(d) < 200:
        return float("nan")
    x = d[pred].to_numpy(float); y = d[target].to_numpy(float)
    X = np.column_stack([np.ones(len(x)), x])
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    g = pd.DataFrame(X * e[:, None], columns=["g0", "g1"]).assign(ts=d["ts"].to_numpy())
    G = g.groupby("ts")[["g0", "g1"]].sum().to_numpy()   # (T, 2) scores par date
    T = len(G)
    S = G.T @ G
    for l in range(1, min(lag, T - 1) + 1):
        w = 1.0 - l / (lag + 1.0)
        Gl = G[l:].T @ G[:-l]
        S += w * (Gl + Gl.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(max(V[1, 1], 1e-30))
    return float(b[1] / se)


# --------------------------------------------------------------------------- portefeuille / sp500
def ls_portfolio_returns(df: pd.DataFrame, pred: str, target: str, q: float = 0.2) -> pd.Series:
    """Rendement d'un long-short top/bottom q (poids = z cross-sectionnel, normalisé à 1 en abs)."""
    d = df[["ts", "code", pred, target]].dropna()
    out = {}
    for ts, g in d.groupby("ts"):
        if len(g) < 8:
            continue
        x = g[pred].to_numpy(float)
        r = g[target].to_numpy(float)
        xr = pd.Series(x).rank(pct=True).to_numpy()
        hi = xr >= 1 - q; lo = xr <= q
        if hi.sum() == 0 or lo.sum() == 0:
            continue
        out[ts] = float(r[hi].mean() - r[lo].mean())
    return pd.Series(out).sort_index()


def beta_r2_sp500(df: pd.DataFrame, pred: str, target: str, h: int, sp500: pd.Series) -> dict:
    p = ls_portfolio_returns(df, pred, target)
    s = sp500.reindex(p.index)
    d = pd.concat([p.rename("p"), s.rename("m")], axis=1).dropna()
    if len(d) < 30:
        return {"beta": None, "r2": None}
    X = np.column_stack([np.ones(len(d)), d["m"].to_numpy()])
    b = np.linalg.lstsq(X, d["p"].to_numpy(), rcond=None)[0]
    e = d["p"].to_numpy() - X @ b
    r2 = 1 - (e ** 2).sum() / (((d["p"] - d["p"].mean()) ** 2).sum() + 1e-30)
    return {"beta": float(b[1]), "r2": float(r2)}


# --------------------------------------------------------------------------- bloc complet
def evaluate_predictions(df: pd.DataFrame, pred: str, target: str, h: int, blocks: pd.Series,
                         sp500: pd.Series, lag: int | None = None, crps_cols: tuple | None = None,
                         y_col: str | None = None) -> dict:
    """Évalue un vecteur de prédiction (location) : IC, t_DK, β/R², CRPS (si quantiles fournis)."""
    d = df[["ts", "code", pred, target]].dropna()
    lag = lag if lag is not None else max(h - 1, 1)
    ic_series = daily_ic(d, pred, target)
    out = {"n": int(len(d)), "n_dates": int(ic_series.notna().sum()),
           "ic_cs": float(ic_series.mean()),
           "t_ic_nw": nw_tstat(ic_series.to_numpy(float), lag),
           "t_dk": t_dk(d, pred, target, lag),
           "ic_ts": ic_ts_time(d, pred, target),
           "ic_block": ic_block(d, pred, target, blocks)}
    out.update(beta_r2_sp500(d, pred, target, h, sp500))
    if crps_cols is not None and y_col is not None:
        q = d[list(crps_cols)].to_numpy(float)
        y = d[y_col].to_numpy(float)
        c = crps_from_quantiles(y, q)
        out["crps"] = float(np.nanmean(c))
    return out


# --------------------------------------------------------------------------- LOYO
def loyo_ic(df: pd.DataFrame, pred: str, target: str, years: list[int], drop2020: bool = False) -> dict:
    d = df[["ts", "code", pred, target]].dropna().copy()
    d["year"] = pd.DatetimeIndex(d["ts"]).year
    out = {}
    for y in years:
        g = d[d["year"] == y]
        if len(g) < 500:
            continue
        ic = daily_ic(g, pred, target)
        out[str(y)] = float(ic.mean())
    if drop2020:
        g = d[d["year"] != 2020]
        out["_without_2020"] = float(daily_ic(g, pred, target).mean())
    if out:
        vals = [v for k, v in out.items() if not k.startswith("_")]
        out["_n_positive"] = int(np.sum(np.array(vals) > 0)); out["_n_years"] = len(vals)
    return out
