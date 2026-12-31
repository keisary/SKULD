"""Coûts Exness v4 — correction `D1` (pip size US30 = 1.0) sans écraser le fichier v3.

Lit `data/exness_costs_dec2026.csv` (v3, inchangé) et écrit `data/v4/exness_costs_v4.csv` :
  - ajoute `pip_size`, `contract_size`, `swap_long_annual_pct`, `swap_short_annual_pct`, `notes`
  - swap USA30 recalculé avec pip=1.0 : −10.5 pips × 1.0 / 49 609,199 × 1e4 = −2,1165 bps/j (−7,73 %/an)
  - note explicite de la contradiction USA500 ($/lot all-in vs 0,40–0,50 pt)
Convention : négatif = le trader paie ; annualisation = bps/j × 365 / 100.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC_V3 = ROOT / "data" / "exness_costs_dec2026.csv"
OUT_V4 = ROOT / "data" / "v4" / "exness_costs_v4.csv"

# Référence D1 (doc Exness) : pip size par symbole ; les valeurs v3 correctes sont conservées.
PIP_SIZE = {"USA500.IDX-USD": 0.1, "USA30.IDX-USD": 1.0, "USATECH.IDX-USD": 0.1,
            "JPN.IDX-JPY": 1.0, "EUS.IDX-EUR": 0.1, "XAU-USD": 0.01, "EUR-USD": 0.0001, "USD-JPY": 0.01}
CONTRACT_SIZE = {"USA500.IDX-USD": 1.0, "USA30.IDX-USD": 1.0, "USATECH.IDX-USD": 1.0, "JPN.IDX-JPY": 1.0,
                 "EUS.IDX-EUR": 1.0, "XAU-USD": 100.0, "EUR-USD": 100000.0, "USD-JPY": 100000.0}
# dernière clôture de référence 2026-12-18 (panel v3)
REF_PRICE = {"USA500.IDX-USD": 7305.865, "USA30.IDX-USD": 49609.199, "USATECH.IDX-USD": 27838.808,
             "JPN.IDX-JPY": 61347.417, "EUS.IDX-EUR": 6119.489, "XAU-USD": 3657.095,
             "EUR-USD": 1.0666, "USD-JPY": 161.736}
# swap long v3 en pips/jour (source du relevé) — nécessaire pour recalculer avec le bon pip.
SWAP_LONG_PIPS = {"USA500.IDX-USD": -15.91, "USA30.IDX-USD": -10.5, "USATECH.IDX-USD": -63.87,
                  "JPN.IDX-JPY": -3.49}
NOTES = {
    "USA500.IDX-USD": "CONTRADICTION: $/lot all-in 0.28 (0.383 bps) vs 0.40-0.50 pt (0.616 bps); le $/lot est retenu; "
                      "spread std NON_MESURE (v3).",
    "USA30.IDX-USD": "D1 FIX: pip size 0.1 -> 1.0 (doc Exness), swap long -10.5 pips -> -2.1165 bps/j (-7.73%/an).",
    "USATECH.IDX-USD": "swap short NON_MESURE.",
    "JPN.IDX-JPY": "spread raw NON_MESURE.",
    "EUS.IDX-EUR": "swaps NON_MESURE.",
    "XAU-USD": "swaps NON_MESURE ; spread std = milieu 0.20-0.237 $/oz.",
    "EUR-USD": "swaps NON_MESURE ; comm raw 2.50 $/side (max 3.50 non utilise).",
    "USD-JPY": "swap short -1.72 pips/j ; std = milieu 1.00-1.14 pip.",
}


def annual_pct(bps_day: float) -> float | None:
    if bps_day is None or (isinstance(bps_day, float) and np.isnan(bps_day)):
        return None
    return float(bps_day) * 365.0 / 100.0


def build_costs_v4(src: Path | None = None, out: Path | None = None) -> dict:
    src = Path(src or SRC_V3)
    out = Path(out or OUT_V4)
    df = pd.read_csv(src, dtype=str)
    for c in ("pip_size", "contract_size", "swap_long_annual_pct", "swap_short_annual_pct"):
        df[c] = ""
    df["notes"] = df["notes"] if "notes" in df.columns else ""
    for i, code in enumerate(df["code"]):
        if code not in PIP_SIZE:
            continue
        pip = PIP_SIZE[code]
        price = REF_PRICE[code]
        df.at[i, "pip_size"] = str(pip)
        df.at[i, "contract_size"] = str(CONTRACT_SIZE[code])
        if code in SWAP_LONG_PIPS and df.at[i, "swap_long_bps_day"] != "NON_MESURE":
            bps = float(SWAP_LONG_PIPS[code]) * pip / price * 1e4  # signé (négatif = paie)
            df.at[i, "swap_long_bps_day"] = f"{bps:.4f}"
        for col, ann_col in (("swap_long_bps_day", "swap_long_annual_pct"),
                             ("swap_short_bps_day", "swap_short_annual_pct")):
            v = df.at[i, col]
            if v not in ("", "NON_MESURE"):
                df.at[i, ann_col] = f"{annual_pct(float(v)):.3f}" if v not in ("",) else ""
        df.at[i, "notes"] = NOTES.get(code, "")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(out)

    # vérifications
    c = df[df["code"].isin(REF_PRICE)].set_index("code")
    usa = ["USA500.IDX-USD", "USA30.IDX-USD", "USATECH.IDX-USD"]
    ann = {k: float(c.at[k, "swap_long_annual_pct"]) for k in usa}
    check = {"usa30_swap_long_bps_day": float(c.at["USA30.IDX-USD", "swap_long_bps_day"]),
             "usa30_swap_long_annual_pct": ann["USA30.IDX-USD"],
             "usa_long_annual_pct": ann,
             "usa_annual_ratio_max_min": max(abs(x) for x in ann.values()) / min(abs(x) for x in ann.values()),
             "usa500_contradiction": NOTES["USA500.IDX-USD"]}
    return {"out": str(out), "rows": int(len(df)), "filled": int((df["source_date"] != "NON_MESURE").sum()),
            "check": check}


def load_costs_v4(path: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path or OUT_V4, dtype=str)
    for c in ("spread_bps_standard", "spread_bps_raw", "commission_bps_rt", "swap_long_bps_day",
              "swap_short_bps_day", "triple_swap_day", "pip_size", "contract_size",
              "swap_long_annual_pct", "swap_short_annual_pct"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].replace("NON_MESURE", np.nan), errors="coerce")
    return df.set_index("code")


def invariance_check(costs: pd.DataFrame) -> dict:
    """Test d'invariance : indices cotés en USD → taux annualisés du même ordre de grandeur (ratio max/min < 2)."""
    idx = ["USA500.IDX-USD", "USA30.IDX-USD", "USATECH.IDX-USD"]
    v = costs.loc[idx, "swap_long_annual_pct"].astype(float).to_numpy()
    finite = np.isfinite(v)
    ratio = float(np.max(np.abs(v[finite])) / np.min(np.abs(v[finite]))) if finite.all() else None
    return {"values_pct": dict(zip(idx, [float(x) for x in v])), "ratio_max_min": ratio,
            "pass": bool(ratio is not None and ratio < 2.0)}


if __name__ == "__main__":
    print(json.dumps(build_costs_v4(), indent=1))
