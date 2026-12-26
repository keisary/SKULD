"""NIGHT 2 — Exp D : ensemble hybride Transformer panel (A1, 5 seeds) + specialists_pooled (LightGBM par classe).

Combine des rangs percentiles par date :
  - 50/50  : moyenne simple (aucun tuning)              -> primaire
  - 70/30  : poids Transformer 0,7                      -> exploratoire
  - 30/70  : poids Transformer 0,3                      -> exploratoire
Mesure aussi la corrélation des prédictions (Spearman par date) et la complémentarité des folds.

Sortie : out/night2_D/<tag>/... (prédictions) et reports/night2_D_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import night_eval as NE  # noqa: E402

TF_DIR = ROOT / "out" / "night2_A1"
SPEC_DIR = ROOT / "out" / "preds_v3_spec_s0" / "h20"  # colonne "spec" = specialists_pooled


def _load_tf(pred_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    fs = sorted(pred_dir.glob("*.parquet"))
    pr = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    pr["ts"] = pd.to_datetime(pr["ts"], utc=True)
    pr["r"] = pr.groupby(["seed", "ts"], observed=True)["score"].rank(pct=True) - 0.5
    t = pr.groupby(["ts", "code"], observed=True)["r"].mean().rename("T").reset_index()
    base = pr.drop_duplicates(["ts", "code"])[["ts", "code", "r_h20", "z_h20", "scale"]].copy()
    return t, base


def _load_spec(pred_dir: Path) -> pd.DataFrame:
    fs = sorted(pred_dir.glob("*.parquet"))
    sp = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    sp["ts"] = pd.to_datetime(sp["ts"], utc=True)
    sp["S"] = sp.groupby("ts", observed=True)["spec"].rank(pct=True) - 0.5
    return sp[["ts", "code", "S", "r_h", "scale", "fold"]].drop_duplicates(["ts", "code"])


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf-dir", default=str(TF_DIR))
    ap.add_argument("--spec-dir", default=str(SPEC_DIR))
    ap.add_argument("--n-trials", type=int, default=59)
    ap.add_argument("--out", default=str(ROOT / "reports" / "night2_D_eval.json"))
    args = ap.parse_args()

    t, base = _load_tf(Path(args.tf_dir))
    s = _load_spec(Path(args.spec_dir))
    m = t.merge(s, on=["ts", "code"], how="inner").merge(base[["ts", "code", "r_h20"]],
                                                         on=["ts", "code"], how="left")
    print(f"TF {len(t)} rows | SPEC {len(s)} rows | matched {len(m)} rows | dates {m['ts'].nunique()}", flush=True)

    # corrélation des prédictions (Spearman par date)
    cors = []
    for _, g in m.groupby("ts", observed=True):
        if len(g) >= 10:
            cors.append(_rank_corr(g["T"].to_numpy(), g["S"].to_numpy()))
    corr_mean = float(np.nanmean(cors)) if cors else float("nan")

    out: dict = {"corr_spearman_by_date": corr_mean,
                 "n_matched_rows": int(len(m)), "n_dates": int(m["ts"].nunique()),
                 "variants": {}}
    for tag, w in (("D50", 0.5), ("D70", 0.7), ("D30", 0.3)):
        sc = (w * m["T"] + (1.0 - w) * m["S"]).to_numpy("float64")
        pred = pd.DataFrame({"ts": m["ts"].to_numpy(), "code": m["code"].to_numpy("object"),
                             "seed": 0, "score": sc,
                             "r_h20": m["r_h20"].to_numpy("float64"),
                             "scale": m["scale"].to_numpy("float64")})
        rec = NE.evaluate(pred, tag, args.n_trials)
        out["variants"][tag] = rec
        out["variants"][tag]["weight_transformer"] = w
        print(tag, "SR %.3f a_t %.2f b %.3f IC %.4f DSR %.3f S1 %.3f S2 %.3f folds %s" % (
            rec["sharpe"], rec["t_alpha"], rec["beta"], rec["ic"]["ic"], rec["dsr_counted"],
            rec["swap"]["S1"], rec["swap"]["S2"], [round(v, 2) for v in rec["fold_sharpe"].values()]), flush=True)

    # composantes seules sur le même échantillon (T = A1 transformer, S = specialists_pooled)
    for tag, col in (("T_only", "T"), ("S_only", "S")):
        pred = pd.DataFrame({"ts": m["ts"].to_numpy(), "code": m["code"].to_numpy("object"),
                             "seed": 0, "score": m[col].to_numpy("float64"),
                             "r_h20": m["r_h20"].to_numpy("float64"),
                             "scale": m["scale"].to_numpy("float64")})
        rec = NE.evaluate(pred, tag, args.n_trials)
        out["variants"][tag] = rec
        print(tag, "SR %.3f a_t %.2f IC %.4f folds %s" % (
            rec["sharpe"], rec["t_alpha"], rec["ic"]["ic"], [round(v, 2) for v in rec["fold_sharpe"].values()]), flush=True)

    Path(args.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
