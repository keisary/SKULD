"""Largeur effective (Σλ)² / Σλ² — SKULD v4 Phase B (0 essai).

Breadth = (Σ λ_i)² / Σ λ_i² sur la matrice de corrélation des rendements journaliers.
  - par année (Livre A, 31 séries)
  - apport marginal : +1 série macro (variation) ou +1 bloc agrégé.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL_DIR = ROOT / "data" / "panel_v3" / "1d"
MACRO_DIR = ROOT / "data" / "v4" / "macro"


def effective_breadth(ret: pd.DataFrame, min_obs: int = 20) -> dict:
    """(Σλ)²/Σλ² sur la matrice de corrélation (paires complètes, min_periods)."""
    x = ret.dropna(how="all")
    cols = [c for c in x.columns if int(x[c].notna().sum()) >= min_obs]
    x = x[cols]
    if len(x) < min_obs or x.shape[1] < 2:
        return {"n_assets": int(x.shape[1]) if len(x) else 0, "n_obs": int(len(x)), "breadth": None}
    c = x.corr(min_periods=min_obs).to_numpy(float)
    n = int(c.shape[0])
    c = np.nan_to_num(c, nan=0.0)
    np.fill_diagonal(c, 1.0)
    try:
        lam = np.clip(np.linalg.eigvalsh(c), 0.0, None)
    except np.linalg.LinAlgError:
        return {"n_assets": n, "n_obs": int(len(x)), "breadth": None}
    s1 = float(lam.sum()); s2 = float((lam ** 2).sum())
    return {"n_assets": n, "n_obs": int(len(x)),
            "breadth": float(s1 ** 2 / s2) if s2 > 0 else None,
            "ratio_to_n": float(s1 ** 2 / s2 / n) if s2 > 0 else None}


def breadth_by_year(ret: pd.DataFrame) -> dict:
    out = {}
    for y, g in ret.groupby(ret.index.year):
        out[int(y)] = effective_breadth(g)
    return out


def marginal_additions(base: pd.DataFrame, extras: dict[str, pd.Series]) -> dict:
    """Δ breadth quand on ajoute une série (colonne) aux rendements de base."""
    b0 = effective_breadth(base)["breadth"]
    out = {"base": b0, "plus": {}}
    for name, s in extras.items():
        d = base.copy()
        d[name] = s.reindex(d.index)
        b1 = effective_breadth(d)["breadth"]
        out["plus"][name] = {"breadth": b1, "delta": None if (b1 is None or b0 is None) else float(b1 - b0),
                             "n_obs": int(len(d.dropna()))}
    return out


def load_book_a_returns() -> pd.DataFrame:
    frames = {}
    for f in sorted(PANEL_DIR.glob("*.parquet")):
        d = pd.read_parquet(f, columns=["ts", "close"]).drop_duplicates("ts").set_index("ts")["close"]
        frames[f.stem] = d
    px = pd.DataFrame(frames).sort_index()
    px.index = pd.DatetimeIndex(px.index)
    if px.index.tz is not None:
        px.index = px.index.tz_localize(None)
    return np.log(px).diff().dropna(how="all")


def load_macro_changes(dates) -> pd.DataFrame:
    """Variations journalières des séries macro (as-of implicite : date d'observation)."""
    d = pd.read_parquet(MACRO_DIR / "macro_daily.parquet")
    d.index = pd.to_datetime(d.index).tz_localize(None)
    dates = pd.DatetimeIndex(dates)
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    d = d.reindex(d.index.union(dates)).ffill().reindex(dates)
    out = {}
    for c in ("DGS2", "DGS10", "DFII10", "DTWEXBGS", "VIXCLS", "VIX3M", "BAMLH0A0HYM2", "slope_10y_2y",
              "vix_term_structure"):
        if c in d.columns:
            out[f"d_{c}"] = pd.Series(d[c]).diff()
    return pd.DataFrame(out, index=dates)


def block_aggregates(ret: pd.DataFrame, blocks: dict[str, list[str]]) -> dict[str, pd.Series]:
    out = {}
    for b, codes in blocks.items():
        cc = [c for c in codes if c in ret.columns]
        if cc:
            out[f"block_{b}"] = ret[cc].mean(axis=1)
    return out


def run(out_path: Path | None = None) -> dict:
    ret = load_book_a_returns()
    dates = ret.index
    uni = json.loads((ROOT / "config" / "universe_v4.json").read_text(encoding="utf-8"))
    blocks = {b: codes for b, codes in uni["book_a"]["blocks"].items() if isinstance(codes, list)}
    macro = load_macro_changes(dates)
    aggs = block_aggregates(ret, blocks)
    res = {"schema_version": "v4.0.0", "definition": "(sum lambda)^2 / sum lambda^2 on daily log-return correlation",
           "by_year_book_a": breadth_by_year(ret),
           "marginal_macro_series": marginal_additions(ret, {c: macro[c] for c in macro.columns}),
           "marginal_block_aggregates": marginal_additions(ret, aggs)}
    p = Path(out_path or ROOT / "reports" / "v4_breadth.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: (v if not isinstance(v, dict) else list(v)[:3]) for k, v in r.items()}, indent=1)[:800])
