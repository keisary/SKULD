"""Modèle de financement point-in-time (swaps) — SKULD v4 Phase A.

Structure (taux annuels en %, `cost_*_pct` = ce que le trader PAIE, positif = coût) :
  - Indices / métaux / énergie (quote CCY) : cost_long(t) = r_ref(t) + m_L ; cost_short(t) = -r_ref(t) + m_S
  - FX (base-quote) : cost_long(t) = r_quote(t) - r_base(t) + m_L ; cost_short(t) = -(r_quote - r_base) + m_S
`r_ref(t)` = taux interbancaire 3 mois de la devise (FRED IR3TIB01*), **disponible avec retard**
(valeur du mois M applicable à partir du 1er du mois M+1) — interdit d'appliquer les swaps 2026 à 2017.
Marges courtier `m_L, m_S` calibrées sur les swaps mesurés 2026 (`data/v4/exness_costs_v4.csv`) :
  m_L = cost_long_mesure - (r_ref 2026) ; m_S = cost_short_mesure + (r_ref 2026)   [indices]
  m_L = cost_long_mesure - (r_quote - r_base) 2026 ; m_S = cost_short_mesure + (r_quote - r_base) 2026  [FX]
Si le swap mesuré est NON_MESURE → marge = None → la jambe reste NON_MESURE (jamais remplacée par 0).
"""
from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "v4" / "macro" / "raw"

CCY_SERIES = {"USD": "IR3TIB01USM156N", "EUR": "IR3TIB01EZM156N", "JPY": "IR3TIB01JPM156N",
              "GBP": "IR3TIB01GBM156N", "AUD": "IR3TIB01AUM156N", "CAD": "IR3TIB01CAM156N",
              "CHF": "IR3TIB01CHM156N", "NZD": "IR3TIB01NZM156N"}
TRIPLE_DEFAULT = 2  # mercredi (convention FX/métaux)


# --------------------------------------------------------------------------- FRED fetch
def fetch_fred(series_id: str, raw_dir: Path | None = None) -> pd.Series:
    """Télécharge (ou lit le cache) une série FRED ; index = date, valeur float."""
    d = Path(raw_dir or RAW)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{series_id}.csv"
    if not f.exists():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        with urllib.request.urlopen(url, timeout=30) as r:
            data = r.read()
        f.write_bytes(data)
    df = pd.read_csv(f)
    date_col = df.columns[0]
    val_col = df.columns[1]
    s = pd.Series(pd.to_numeric(df[val_col], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df[date_col], errors="coerce"))
    return s.dropna().sort_index()


def availability_shift_monthly(s: pd.Series) -> pd.Series:
    """Valeur du mois M disponible à partir du 1er du mois M+1 (conservateur)."""
    idx = pd.to_datetime(s.index)
    return pd.Series(s.to_numpy(), index=(idx + pd.offsets.MonthBegin(1)))


def build_rates_daily(dates, raw_dir: Path | None = None) -> pd.DataFrame:
    """Panel quotidien des taux 3m (% annuel) par devise, retard d'un mois appliqué."""
    dates = pd.DatetimeIndex(dates)
    cols = {}
    for ccy, sid in CCY_SERIES.items():
        s = availability_shift_monthly(fetch_fred(sid, raw_dir))
        cols[ccy] = s.reindex(s.index.union(dates)).ffill().reindex(dates)
    return pd.DataFrame(cols, index=dates)


# --------------------------------------------------------------------------- currency mapping
CCYS = ("USD", "EUR", "JPY", "GBP", "AUD", "CAD", "CHF", "NZD")


def currencies_of(code: str) -> tuple[str | None, str | None]:
    """Retourne (quote_ccy, base_ccy) pour un code v3/v4. base=None pour indices/métaux/énergie."""
    if ".IDX-" in code:
        return code.split("-")[-1], None
    if code.endswith(".CMD-USD"):
        return "USD", None
    if "-" in code:
        b, q = code.split("-")
        if b in CCYS and q in CCYS:  # FX "EUR-USD"
            return q, b
        if q in CCYS:
            return q, None
    return None, None


# --------------------------------------------------------------------------- margins
def measured_cost_pct(costs: pd.DataFrame) -> dict:
    """cost = -swap_bps_day (positif = coût) annualisé : bps/j × 365 / 100.
    sniff les colonnes swap_*_annual_pct si disponibles pour rester lisible."""
    out = {}
    for code, r in costs.iterrows():
        d = {}
        for side, col in (("long", "swap_long_bps_day"), ("short", "swap_short_bps_day")):
            v = r.get(col)
            d[side] = None if (v is None or not np.isfinite(float(v))) else float(-float(v)) * 365.0 / 100.0
        out[code] = d
    return out


def estimate_margins(costs: pd.DataFrame, rates_daily: pd.DataFrame) -> dict:
    """m_L, m_S (points de %) par instrument à partir des swaps mesurés 2026 et des taux 3m 2026."""
    rlast = rates_daily.iloc[-1]
    mc = measured_cost_pct(costs)
    out = {}
    for code, r in costs.iterrows():
        q, b = currencies_of(code)
        rq = float(rlast.get(q)) if q in rlast.index else np.nan
        rb = float(rlast.get(b)) if (b is not None and b in rlast.index) else np.nan
        base_cost = (rq - rb) if b is not None else rq      # coût "sans marge" long
        cl, cs = mc[code]["long"], mc[code]["short"]
        out[code] = {
            "r_ref_2026_pct": None if not np.isfinite(base_cost) else round(base_cost, 4),
            "cost_long_2026_pct": None if cl is None else round(cl, 4),
            "cost_short_2026_pct": None if cs is None else round(cs, 4),
            "m_L_pct": None if (cl is None or not np.isfinite(base_cost)) else round(cl - base_cost, 4),
            "m_S_pct": None if (cs is None or not np.isfinite(base_cost)) else round(cs + base_cost, 4),
        }
    return out


def default_margins(margins: dict, costs: pd.DataFrame, cls_col: str = "cls") -> dict:
    """Complète les marges manquantes par la médiane mesurée de la classe (HYPOTHESE, marquée)."""
    by_cls: dict[str, dict] = {}
    for code, m in margins.items():
        c = costs.at[code, cls_col] if code in costs.index else "?"
        if m["m_L_pct"] is None:
            continue
        by_cls.setdefault(c, {"m_L": [], "m_S": []})
        by_cls[c]["m_L"].append(m["m_L_pct"])
        if m["m_S_pct"] is not None:
            by_cls[c]["m_S"].append(m["m_S_pct"])
    med = {c: {"m_L": float(np.median(v["m_L"])), "m_S": float(np.median(v["m_S"])) if v["m_S"] else None}
           for c, v in by_cls.items()}
    out = dict(margins)
    for code, m in margins.items():
        if m["m_L_pct"] is None:
            c = costs.at[code, cls_col] if code in costs.index else "?"
            if c in med:
                out[code] = {"m_L_pct": med[c]["m_L"] if m["m_L_pct"] is None or m["m_L_pct"] is None else m["m_L_pct"],
                             "m_S_pct": med[c]["m_S"] if m["m_S_pct"] is None else m["m_S_pct"],
                             "source": "median_classe(HYPOTHESE)"}
    return out


# --------------------------------------------------------------------------- daily swap rates (PIT)
def daily_swap_bps(costs: pd.DataFrame, rates_daily: pd.DataFrame, margins: dict,
                   triple_col: str = "triple_swap_day", use_defaults: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne (long, short) DataFrames dates × codes, en bps/jour **signés** (négatif = le trader paie)."""
    dates = rates_daily.index
    codes = list(costs.index)
    dm = default_margins(margins, costs) if use_defaults else margins
    lg = pd.DataFrame(np.nan, index=dates, columns=codes, dtype=float)
    sh = pd.DataFrame(np.nan, index=dates, columns=codes, dtype=float)
    for code in codes:
        q, b = currencies_of(code)
        if q is None or q not in rates_daily.columns:
            continue
        rq = rates_daily[q].to_numpy(float)
        rb = rates_daily[b].to_numpy(float) if (b is not None and b in rates_daily.columns) else None
        base = (rq - rb) if rb is not None else rq
        m = dm.get(code, {})
        mL, mS = m.get("m_L_pct"), m.get("m_S_pct")
        if mL is not None:
            lg[code] = -(base + mL) * 100.0 / 365.0
        if mS is not None:
            sh[code] = -(-base + mS) * 100.0 / 365.0
    return lg, sh


def swap_cost_daily(W: pd.DataFrame, lg: pd.DataFrame, sh: pd.DataFrame,
                    costs: pd.DataFrame, triple_default: int = TRIPLE_DEFAULT) -> pd.Series:
    """Coût swap quotidien (positif = coût) pour un livre de poids quotidiens W (dates × codes)."""
    dates = pd.DatetimeIndex(W.index)
    codes = list(W.columns)
    td = costs["triple_swap_day"].reindex(codes).astype(float).to_numpy()
    td = np.where(np.isfinite(td), td, float(triple_default))
    L = lg.reindex(index=dates, columns=codes).to_numpy(float)
    S = sh.reindex(index=dates, columns=codes).to_numpy(float)
    Wv = W.to_numpy(float)
    long_w = np.where(Wv > 0, Wv, 0.0)
    short_w = np.where(Wv < 0, -Wv, 0.0)
    wd = dates.day_of_week.to_numpy()
    fac = np.where(wd[:, None] == td[None, :], 3.0, 1.0)
    # lg/sh sont signés (négatif = paie) -> coût = -flux
    flow = (long_w * L + short_w * S) * fac
    cost = -np.nansum(flow, axis=1) * 1e-4   # NaN = NON_MESURE -> traité 0 ici, à signaler
    return pd.Series(cost, index=dates)
