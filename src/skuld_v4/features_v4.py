"""Features SKULD v4 — 3 flux disjoints TS / CS / Contexte, as-of strict (0 essai).

- TS      : z-score causal glissant 252 j (min 60), clippé ±4, par instrument.
- CS      : rang percentile gaussien (univers ET intra-bloc), calculé sur les actifs disponibles à t,
            à partir des valeurs TS (jamais de rang de rang).
- Contexte: macro as-of (`available_at_utc < t`), régimes, calendrier dow/month **jamais mis en rang**.

Aucun swap courtier ici (réservé à l'Axe 2).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL_DIR = ROOT / "data" / "panel_v3" / "1d"
MACRO_DIR = ROOT / "data" / "v4" / "macro"

TS_FEATURES = ["ret_1", "ret_5", "ret_20", "ret_60", "rv_5", "rv_10", "rv_20", "rv_60", "parkinson_20",
               "garman_klass_20", "atr_14_pct", "vol_of_vol_20_60", "zscore_20", "zscore_50", "drawdown_20",
               "drawup_20", "sma_ratio_20_60", "hl_range", "body_frac", "upper_wick", "lower_wick", "gap",
               "skew_10", "skew_20", "kurt_20", "vol_regime"]
TS_WINDOW = 252
TS_MIN_PERIODS = 60
TS_CLIP = 4.0
MAX_STALENESS_CONTEXT_DAYS = 10.0   # au-delà : valeur macro masquée (NaN)


# --------------------------------------------------------------------------- utils
def _norm_ppf(p):
    """Quantile normal standard (vectorisé) — scipy si dispo, sinon approximation rationnelle."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p) & (p > 0) & (p < 1)
    if not ok.any():
        return out
    try:
        from scipy.stats import norm as _n  # type: ignore
        out[ok] = _n.ppf(p[ok])
    except Exception:  # Akima/Abramowitz-Stegun 26.2.23
        q = p[ok]
        t = np.sqrt(-2.0 * np.log(np.where(q < 0.5, q, 1 - q)))
        c0, c1, c2 = 2.515517, 0.802853, 0.010328
        d1, d2, d3 = 1.432788, 0.189269, 0.001308
        z = t - (c0 + c1 * t + c2 * t ** 2) / (1 + d1 * t + d2 * t ** 2 + d3 * t ** 3)
        out[ok] = np.where(q < 0.5, -z, z)
    return out


def gaussian_rank(s: pd.Series) -> pd.Series:
    """Rang percentile gaussien cross-sectionnel : Phi^{-1}((rang - 0.5)/n) sur les valeurs non-NaN."""
    n = int(s.notna().sum())
    if n < 3:
        return pd.Series(np.nan, index=s.index)
    r = s.rank(method="average")
    return pd.Series(_norm_ppf(((r.to_numpy() - 0.5) / n)), index=s.index)


# --------------------------------------------------------------------------- panel
def load_panel(panel_dir: Path | None = None) -> pd.DataFrame:
    d = Path(panel_dir or PANEL_DIR)
    base_cols = ["ts", "code", "cls", "close", "dow", "month"]
    frames = []
    for f in sorted(d.glob("*.parquet")):
        cols = pd.read_parquet(f).columns
        use = [c for c in base_cols + TS_FEATURES if c in cols]
        frames.append(pd.read_parquet(f, columns=use))
    p = pd.concat(frames, ignore_index=True)
    return p.sort_values(["code", "ts"]).reset_index(drop=True)


# --------------------------------------------------------------------------- TS
def build_ts(panel: pd.DataFrame, cols: list[str] | None = None, window: int = TS_WINDOW,
             min_periods: int = TS_MIN_PERIODS, clip: float = TS_CLIP) -> pd.DataFrame:
    cols = cols or TS_FEATURES
    out = panel[["ts", "code"]].copy()
    g = panel.groupby("code", sort=False)
    for c in cols:
        if c not in panel.columns:
            continue
        x = panel[c].astype(float)
        roll = g[c].rolling(window, min_periods=min_periods)
        mu = roll.transform("mean") if False else None  # placeholder (groupby rolling transform lourd)
        mu = g[c].transform(lambda s: s.rolling(window, min_periods=min_periods).mean())
        sd = g[c].transform(lambda s: s.rolling(window, min_periods=min_periods).std())
        z = ((x - mu) / sd.replace(0.0, np.nan)).clip(-clip, clip)
        out["ts_" + c] = z.to_numpy()
    return out


# --------------------------------------------------------------------------- CS
def build_cs(ts: pd.DataFrame, blocks: dict[str, str]) -> pd.DataFrame:
    """Rang gaussien univers (`cs_*`) et intra-bloc (`csb_*`) des colonnes ts_* — vectorisé."""
    ts = ts.reset_index(drop=True)
    out = ts[["ts", "code"]].copy()
    block_ser = ts["code"].map(blocks).fillna("unknown")
    out["block"] = block_ser
    for c in [c for c in ts.columns if c.startswith("ts_")]:
        g = ts.groupby("ts", sort=False)[c]
        r = g.rank(method="average").to_numpy(float)
        n = g.transform("count").to_numpy(float)
        out["cs_" + c[3:]] = _norm_ppf(np.where(n > 0, (r - 0.5) / np.where(n > 0, n, 1), np.nan))
        gb = ts.groupby([ts["ts"], block_ser], sort=False)[c]
        rb = gb.rank(method="average").to_numpy(float)
        nb = gb.transform("count").to_numpy(float)
        out["csb_" + c[3:]] = _norm_ppf(np.where(nb > 0, (rb - 0.5) / np.where(nb > 0, nb, 1), np.nan))
    return out.drop(columns=["block"])


# --------------------------------------------------------------------------- Contexte as-of
def asof_align(target_dates: pd.DatetimeIndex, obs_dates, avail_dates, values):
    """Valeurs as-of : dernière obs dont `available_at < t` (strict). Retourne (valeurs, staleness_jours)."""
    t = pd.DatetimeIndex(target_dates).to_numpy(dtype="datetime64[ns]")
    a = pd.to_datetime(pd.Series(avail_dates)).to_numpy(dtype="datetime64[ns]")
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v) & np.isfinite(a.astype("datetime64[ns]").astype("int64"))
    a, v = a[ok], v[ok]
    if len(a) == 0:
        return np.full(len(t), np.nan), np.full(len(t), np.nan)
    order = np.argsort(a, kind="stable")
    a, v = a[order], v[order]
    idx = np.searchsorted(a, t, side="left") - 1
    vals = np.full(len(t), np.nan); stal = np.full(len(t), np.nan)
    m = idx >= 0
    vals[m] = v[idx[m]]
    stal[m] = (t[m] - a[idx[m]]).astype("timedelta64[s]").astype(float) / 86400.0
    return vals, stal


def load_macro_raw(macro_dir: Path | None = None):
    d = Path(macro_dir or MACRO_DIR)
    daily = pd.read_parquet(d / "macro_daily.parquet")
    avail = pd.read_parquet(d / "macro_available_at.parquet")
    daily.index = pd.to_datetime(daily.index).normalize()
    avail.index = pd.to_datetime(avail.index).normalize()
    cftc = pd.read_parquet(d / "cftc_weekly.parquet")
    return daily, avail, cftc


def build_context(dates: pd.DatetimeIndex, blocks_by_cls: dict | None = None,
                  macro_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Contexte (dates × ctx_*), as-of strict. Retourne (df, meta)."""
    daily, avail, cftc = load_macro_raw(macro_dir)
    dates = pd.DatetimeIndex(dates).normalize()
    ctx = pd.DataFrame(index=dates)
    stale_all = {}

    def avail_for(col):
        """Série de disponibilité : colonne directe, sinon max des constituants, sinon obs+1j (conservateur)."""
        if col in avail.columns:
            return avail[col].reindex(daily.index)
        cons = {"slope_10y_2y": ["DGS10", "DGS2"], "vix_term_structure": ["VIXCLS", "VIX3M", "VIXCLS_CBOE"]}.get(col, [])
        cons = [c for c in cons if c in avail.columns]
        if cons:
            return avail[cons].max(axis=1).reindex(daily.index)
        return pd.Series(daily.index + pd.Timedelta(days=1), index=daily.index)

    def add_series(name: str, col: str, scale: float = 1.0):
        if col not in daily.columns:
            return
        obs = daily.index.to_numpy()
        av = avail_for(col).to_numpy()
        vals, stal = asof_align(dates, obs, av, daily[col].to_numpy(float) * scale)
        ctx[name] = vals
        stale_all[name] = stal

    # niveaux
    add_series("ctx_dgs2", "DGS2")
    add_series("ctx_dgs10", "DGS10")
    add_series("ctx_slope_10y_2y", "slope_10y_2y")
    add_series("ctx_dfii10", "DFII10")
    add_series("ctx_hy_spread", "BAMLH0A0HYM2")
    add_series("ctx_dtwex", "DTWEXBGS")
    add_series("ctx_vix", "VIXCLS_CBOE" if "VIXCLS_CBOE" in daily.columns else "VIXCLS")
    add_series("ctx_vix_term_structure", "vix_term_structure")

    # variations 5 j (calculées sur la série as-of, donc causales)
    for src, dst in (("ctx_vix", "ctx_vix_chg5"), ("ctx_dtwex", "ctx_dtwex_chg5"), ("ctx_hy_spread", "ctx_hy_chg5")):
        if src in ctx.columns:
            ctx[dst] = ctx[src].diff(5)

    # régime de volatilité : percentile glissant 3 ans (756 j) de VIX
    if "ctx_vix" in ctx.columns:
        ctx["ctx_vix_pctile_3y"] = ctx["ctx_vix"].rolling(756, min_periods=252).rank(pct=True)

    # CFTC (hebdo, mesuré mardi, dispo vendredi) : position nette / open interest, as-of strict
    if cftc is not None and len(cftc):
        cf = cftc.copy()
        cf["pos"] = pd.to_numeric(cf["noncomm_net"], errors="coerce") / pd.to_numeric(cf["open_interest_all"], errors="coerce")
        dub_slug = {"E-MINI S&P 500": "sp500", "USD INDEX": "usd_index", "EURO FX": "eur", "JAPANESE YEN": "jpy",
                    "BRITISH POUND": "gbp", "GOLD": "gold", "SILVER": "silver", "CRUDE OIL, LIGHT SWEET": "wti"}
        for market, g in cf.groupby("market"):
            slug = dub_slug.get(str(market), str(market).lower().replace(" ", "_")[:20])
            obs = pd.to_datetime(g["report_date"]).to_numpy()
            av = pd.to_datetime(g["available_at_utc"]).dt.tz_localize(None).dt.normalize().to_numpy()
            vals, stal = asof_align(dates, obs, av, g["pos"].to_numpy(float))
            ctx[f"ctx_cftc_{slug}"] = vals
            stale_all[f"ctx_cftc_{slug}"] = stal

    # staleness global (max sur les séries macro du bloc) + masque
    if stale_all:
        S = pd.DataFrame(stale_all, index=dates)
        ctx["ctx_staleness_days"] = S.max(axis=1)
        mask = ctx["ctx_staleness_days"] > MAX_STALENESS_CONTEXT_DAYS
        macro_cols = [c for c in ctx.columns if c != "ctx_staleness_days"]
        ctx.loc[mask, macro_cols] = np.nan
    else:
        ctx["ctx_staleness_days"] = np.nan

    # calendrier — JAMAIS mis en rang
    dow = dates.dayofweek.to_numpy()
    for k in range(5):
        ctx[f"ctx_dow_{k}"] = (dow == k).astype(float)
    ctx["ctx_month_sin"] = np.sin(2 * np.pi * dates.month.to_numpy() / 12.0)
    ctx["ctx_month_cos"] = np.cos(2 * np.pi * dates.month.to_numpy() / 12.0)

    meta = {"available_at_rule": "available_at_utc < t (strict)", "max_staleness_days": MAX_STALENESS_CONTEXT_DAYS,
            "n_context_cols": int(ctx.shape[1]), "cols": list(ctx.columns),
            "staleness_share_masked": float((ctx["ctx_staleness_days"] > MAX_STALENESS_CONTEXT_DAYS).mean())}
    return ctx, meta


# --------------------------------------------------------------------------- collinéarité
def collinearity_filter(df: pd.DataFrame, thr: float = 0.95, max_rows: int = 40000) -> tuple[list[str], list[dict]]:
    """Garde les colonnes dans l'ordre, retire toute colonne avec |ρ| ≥ thr contre une colonne déjà gardée."""
    num = df.select_dtypes(include=[float, int]).dropna(axis=1, how="all")
    if len(num) > max_rows:
        num = num.sample(max_rows, random_state=0)
    c = num.corr(method="pearson").abs().fillna(0.0)
    kept: list[str] = []
    dropped: list[dict] = []
    for col in c.columns:
        hit = None
        for k in kept:
            if c.at[k, col] >= thr:
                hit = (k, float(c.at[k, col])); break
        if hit:
            dropped.append({"col": col, "with": hit[0], "abs_corr": hit[1]})
        else:
            kept.append(col)
    return kept, dropped


# --------------------------------------------------------------------------- as-of snapshot per instrument
def snapshots(panel: pd.DataFrame) -> pd.DataFrame:
    """Colonnes as-of par instrument : available_at_utc, staleness_days (depuis la date précédente), stale flag."""
    p = panel.sort_values(["code", "ts"]).copy()
    prev = p.groupby("code", sort=False)["ts"].shift(1)
    p["available_at_utc"] = p["ts"]
    p["staleness_days"] = (p["ts"] - prev).dt.total_seconds() / 86400.0
    p["stale"] = p["staleness_days"] > 5.0   # trou > 5 jours = asynchronie / jour férié
    return p[["ts", "code", "available_at_utc", "staleness_days", "stale"]]


# --------------------------------------------------------------------------- assemble
def build_features_v4(panel: pd.DataFrame, universe: dict | None = None) -> tuple[pd.DataFrame, dict]:
    uni = universe or json.loads((ROOT / "config" / "universe_v4.json").read_text(encoding="utf-8"))
    inst = uni["book_a"]["instruments"]
    blocks = {c: m.get("block", "unknown") for c, m in inst.items()}

    ts = build_ts(panel)
    cs = build_cs(ts, blocks)
    dates = pd.DatetimeIndex(sorted(panel["ts"].unique()))
    ctx, ctx_meta = build_context(dates)

    feat = ts.merge(cs, on=["ts", "code"], how="left")
    ctx_long = ctx.reset_index().rename(columns={ctx.index.name or "index": "ts"})
    feat = feat.merge(ctx_long, on="ts", how="left")
    feat = feat.merge(snapshots(panel), on=["ts", "code"], how="left")

    meta = {"schema_version": "v4.0.0", "ts_window": TS_WINDOW, "ts_min_periods": TS_MIN_PERIODS,
            "ts_clip": TS_CLIP, "n_ts": int(sum(c.startswith("ts_") for c in ts.columns)),
            "n_cs": int(sum(c.startswith("cs_") for c in feat.columns)),
            "n_csb": int(sum(c.startswith("csb_") for c in feat.columns)),
            "context": ctx_meta, "feature_cols": [c for c in feat.columns
                                                  if c.startswith(("ts_", "cs_", "csb_", "ctx_"))],
            "n_rows": int(len(feat)), "n_dates": int(feat["ts"].nunique()), "n_codes": int(feat["code"].nunique())}
    return feat, meta
