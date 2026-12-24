"""Audit B3 — colinéarité / VIF des 54 features v3 (et D1 49) + matrice de corrélation.

Sortie : reports/audit_vif.json  (top paires |corr|, VIF max, top 20 VIF).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v3a1_common as C  # noqa: E402
from skuld.features_v3 import FEATURES_V3, WARMUP_V3  # noqa: E402

OUT = ROOT / "reports" / "audit_vif.json"


def vif_table(X: pd.DataFrame) -> list[dict]:
    A = X.to_numpy("float64")
    mu = A.mean(axis=0); sd = A.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (A - mu) / sd
    rows = []
    names = list(X.columns)
    for j in range(Z.shape[1]):
        y = Z[:, j]
        others = np.delete(Z, j, axis=1)
        beta, *_ = np.linalg.lstsq(others, y, rcond=None)
        resid = y - others @ beta
        ss_res = float(resid @ resid); ss_tot = float(y @ y)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        vif = 1.0 / max(1.0 - r2, 1e-12)
        rows.append({"feature": names[j], "vif": float(vif), "r2_others": float(r2)})
    return sorted(rows, key=lambda r: -r["vif"])


def main() -> int:
    p = C.load_panel().sort_values(["code", "ts"]).reset_index(drop=True)
    if "ix" not in p.columns:
        p["ix"] = p.groupby("code", observed=True).cumcount()
    sub = p[(p["ix"] >= WARMUP_V3) & (p["ts"] >= pd.Timestamp("2017-01-01", tz="UTC"))].copy()
    X = sub[list(FEATURES_V3)].replace([np.inf, -np.inf], np.nan).dropna()
    print("VIF rows", len(X), "cols", X.shape[1], flush=True)
    corr0 = X.corr().abs()
    cmat = corr0.to_numpy().copy()
    np.fill_diagonal(cmat, 0.0)
    corr = pd.DataFrame(cmat, index=corr0.index, columns=corr0.columns)
    pairs = (corr.stack().sort_values(ascending=False)
             .loc[lambda s: s.index.get_level_values(0) < s.index.get_level_values(1)])
    top_pairs = [{"a": a, "b": b, "abs_corr": float(v)} for (a, b), v in pairs.head(25).items()]
    vif = vif_table(X)
    out = {"meta": {"date": "2026-12-24", "n_rows": int(len(X)), "n_features": int(X.shape[1]),
                    "sample": "panel v3 2017+, warmup 160"},
           "top_corr_pairs": top_pairs,
           "n_pairs_abs_corr_gt_0.95": int((pairs > 0.95).sum()),
           "n_pairs_abs_corr_gt_0.90": int((pairs > 0.90).sum()),
           "vif_top": vif[:20],
           "vif_gt10": [r["feature"] for r in vif if r["vif"] > 10],
           "vif_gt5": [r["feature"] for r in vif if r["vif"] > 5]}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", OUT, "| VIF>10:", out["vif_gt10"], "| max VIF", out["vif_top"][0], flush=True)
    print("top corr pairs:", top_pairs[:8], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
