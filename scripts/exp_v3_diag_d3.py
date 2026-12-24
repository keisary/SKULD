"""SKULD v3 diagnostic wave — D3 (optional): bond drivers as features / bond-block ablation.

Reuses D1's cross-asset builder with include_bonds=False (5 drivers only: USA500, USATECH,
XAU, WTI, Brent; no USTBOND/BUND/UKGILT) and the D0 retained head. Comparing this variant
with D1 (full 8 drivers) isolates the contribution of the bond drivers (BUND 2016-05+,
UKGILT 2017-12+, USTBOND 2018-12+; NaN before start handled natively by LightGBM).
Also records the NaN share of bond features per fold window and notes (doc only) the idea of
a long-history FX+indices 2003-2016 panel.

Counted trial: 1 (diag/d3/cross_asset_no_bonds) -> N = N_D1 + 1.
Writes out/preds_v3_diag_d3/h20/f*_s0.parquet and reports/exp_v3_diag_d3.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v3diag_common as D  # noqa: E402
import v3a1_common as C  # noqa: E402
import exp_v3_diag_d1 as D1  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3  # noqa: E402

warnings.filterwarnings("ignore")

H = C.H
PRED_DIR = ROOT / "out" / "preds_v3_diag_d3"
D0_REPORT = ROOT / "reports" / "exp_v3_diag_d0.json"
TRIAL_NAME = "diag/d3/cross_asset_no_bonds"
N_TRIALS = D.N_BASE + len(D.countable_d0()) + 1 + 2 + 1   # 45 (after D0 18, D1 1, D2 2)
BOND_MARKERS = ("_ustbond_", "_bund_", "_ukgilt_")


def run(args) -> dict:
    t0 = time.time()
    pred_dir = Path(args.out_preds) if args.out_preds else PRED_DIR
    head = D1.parse_head(Path(args.d0_report) if args.d0_report else D0_REPORT)
    panel = C.load_panel()
    panel, new_cols, diag = D1.build_cross_asset_features(panel, include_bonds=False)
    num_cols = list(C.FEATURES_V3) + new_cols
    print(f"D3 head {head['name']}; {len(C.FEATURES_V3)} base + {len(new_cols)} non-bond new = "
          f"{len(num_cols)} numeric features", flush=True)
    if not args.skip_train:
        for fold in FOLDS_1D_V3:
            rec = D1.train_fold(panel, fold, num_cols, head, out_root=pred_dir, seed=args.seed,
                                n_jobs=args.n_jobs, shap_rows=0, overwrite=args.overwrite)
            print(f"{fold.name}: val_ic {rec['val_ic']:+.4f} ({rec['elapsed_s']}s)", flush=True)

    fits = D1._load_fits(pred_dir, args.seed)
    preds = D1.load_preds(pred_dir, seed=args.seed)
    spreads = C.load_spreads()
    reb, pret = C.rebalance(C.load_panel())
    d_all = preds[preds["ts"].isin(set(reb))].copy()
    dd = d_all[["ts", "code", "scale", "r_h"]].copy()
    dd["score"] = d_all["mu"].to_numpy("float64")
    rec = C.portfolio_eval(dd, pret, spreads, n_trials=int(args.n_trials), n_perm=args.n_perm,
                           perm_seed=args.seed, tag=TRIAL_NAME)
    print(f"{TRIAL_NAME}: {D.fmt_rec(rec)}", flush=True)

    out = {
        "meta": {
            "experiment": "SKULD v3 diag D3 - cross-asset features WITHOUT bond drivers (bond-block ablation)",
            "worktree": str(ROOT), "git_commit": C.git_commit(), "h": H, "q": C.Q,
            "seed": args.seed, "head": head, "d0_report": str(args.d0_report or D0_REPORT),
            "base_features": len(C.FEATURES_V3), "new_features": new_cols,
            "n_numeric_features": len(num_cols),
            "bond_drivers_excluded": ["USTBOND.TR-USD (2018-12+)", "BUND.TR-EUR (2016-05+)",
                                      "UKGILT.TR-GBP (2017-12+)"],
            "driver_coverage": diag["drivers"],
            "note_bond_nan": "in D1 the bond features are NaN before their start dates; folds f1 "
                             "(2017-18) have NaN for USTBOND (2018-12+) and UKGILT (2017-12+), "
                             "f1/f2 for BUND (2016-05+ starts before f1)",
            "note_long_history": "idea (not run): a long-history FX+indices panel 2003-2016 "
                                 "(pre-CHI/US2000/XPT coverage) could be a separate experiment",
            "folds": [f.name for f in FOLDS_1D_V3], "folds_bounds": "FOLD_BOUNDS_V3 (2017-2026)",
            "portfolio": "evalp.run_cs_portfolio q=0.15 invvol scale=rv_20*sqrt(20) min_names=10 spreads_v3 cost x1",
            "null": f"permutation, score shuffled within each date, {args.n_perm} draws, seed {args.seed}",
            "n_trials": int(args.n_trials), "trial": TRIAL_NAME, "counted_trials": [TRIAL_NAME],
            "n_rows_eval": int(len(d_all)), "n_dates_eval": int(d_all["ts"].nunique()),
        },
        "fits": fits,
        "eval": {TRIAL_NAME: rec},
        "_elapsed_s": round(time.time() - t0, 1),
    }
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_v3_diag_d3.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("wrote", outp, f"({out['_elapsed_s']}s)", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--d0-report", default=None)
    ap.add_argument("--out-preds", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--n-jobs", type=int, default=C.N_JOBS)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    args = ap.parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
