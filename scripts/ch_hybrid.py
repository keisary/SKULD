"""Hybride pondéré (rangs percentiles par date) : w_T * rang(T) + w_S * rang(S).

Usage : python scripts/ch_hybrid.py --t-dir out/ch1_T64 --s-dir out/ch1_spec_l15/h20 --col-s spec \
        --w-t 0.7 --tag T67 --n-trials 67 --out reports/ch1_T67_eval.json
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

import ch0_diag as C0  # noqa: E402
import ch_eval as CE  # noqa: E402
import exp_v3_panel_mlp as E  # noqa: E402
from skuld import evalp  # noqa: E402
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CLASS_OF_V3, CODES_V3  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
H = 20
Q = 0.15


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-dir", required=True)
    ap.add_argument("--s-dir", required=True)
    ap.add_argument("--col-s", default="spec")
    ap.add_argument("--w-t", type=float, default=0.7)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-trials", type=int, required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t = CE.load_ensemble(Path(args.t_dir))[["ts", "code", "score", "r_h20", "scale", "cls"]].rename(columns={"score": "T"})
    s = CE.load_ensemble(Path(args.s_dir), args.col_s)[["ts", "code", "score"]].rename(columns={"score": "S"})
    m = t.merge(s, on=["ts", "code"], how="inner")
    m["score"] = args.w_t * m["T"] + (1.0 - args.w_t) * m["S"]
    print(args.tag, "rows", len(m), "dates", m["ts"].nunique(), "corr(T,S)",
          round(float(m[["T", "S"]].corr().iloc[0, 1]), 3), flush=True)

    dates, spreads, df = C0.load_aux()
    m = m.merge(df[["ts", "code", "beta_60"]].rename(columns={"beta_60": "beta"}), on=["ts", "code"], how="left")
    m["cls"] = m["cls"].fillna(m["code"].map(CLASS_OF_V3))

    reb = evalp.rebalance_dates(dates, H)[:-1]
    pret = evalp.period_returns(C0.PD, CODES_V3, reb)
    sc = m[m["ts"].isin(set(reb))].copy()
    sc = sc[np.isfinite(sc["score"]) & np.isfinite(sc["scale"]) & (sc["scale"] > 0)]
    sc = sc[["ts", "code", "score", "scale", "cls", "beta"]].reset_index(drop=True)
    rec, pnl, det, diag = C0.full_metrics(sc, pret, spreads, n_trials=args.n_trials)
    ic = evalp.ic_daily(m.sort_values(["ts", "code"]).reset_index(drop=True), score_col="score", ret_col="r_h20", lag=H - 1)
    tr = C0.tranched_metrics(m, df, spreads, "score", q=Q, variant="base")
    out = {"tag": args.tag, "n_trials": args.n_trials, "w_t": args.w_t, "roll20": E.clean(rec),
           "ic": E.clean(ic), "tranched": E.clean(tr)}
    print(args.tag, "roll20 SR %.3f a_t %.2f b %.3f S1 %.3f S2 %.3f | IC %.4f | tranched SR %.3f ann %.3f S1 %.3f S2 %.3f" % (
        rec["sharpe"], rec["t_alpha"], rec["beta"], rec["swap"]["S1"], rec["swap"]["S2"], ic["ic"],
        tr["sharpe"], tr["ann_ret"], tr["swap"]["S1"], tr["swap"]["S2"]), flush=True)
    outp = Path(args.out) if args.out else ROOT / "reports" / f"ch_{args.tag}_eval.json"
    outp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", outp, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
