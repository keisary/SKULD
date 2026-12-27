"""Évaluation générique d'un ensemble de prédictions OOF (multi-seed) :
   ::20 (harnais standard) + tranché 1/20 + IC.

Usage : python scripts/ch_eval.py --preds-dir out/ch1_T64 --tag T64 --n-trials 64 --out reports/ch1_T64_eval.json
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
import exp_v3_panel_mlp as E  # noqa: E402
from skuld import evalp  # noqa: E402
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CLASS_OF_V3, CODES_V3  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
H = 20
Q = 0.15


def load_ensemble(preds_dir: Path, col: str = "score") -> pd.DataFrame:
    fs = sorted(preds_dir.glob("*.parquet"))
    if not fs:
        raise FileNotFoundError(preds_dir)
    pr = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    pr["ts"] = pd.to_datetime(pr["ts"], utc=True)
    if "seed" not in pr.columns:
        pr["seed"] = 0
    if "r_h20" not in pr.columns and "r_h" in pr.columns:
        pr = pr.rename(columns={"r_h": "r_h20"})
    if col not in pr.columns:
        raise KeyError(f"{col} not in {list(pr.columns)}")
    pr["r"] = pr.groupby(["seed", "ts"], observed=True)[col].rank(pct=True) - 0.5
    t = pr.groupby(["ts", "code"], observed=True)["r"].mean().rename("score").reset_index()
    base = pr.drop_duplicates(["ts", "code"])[["ts", "code", "r_h20", "scale"]].copy()
    if "cls" in pr.columns:
        base["cls"] = pr.drop_duplicates(["ts", "code"])["cls"].astype(str).to_numpy()
    else:
        base["cls"] = base["code"].map(CLASS_OF_V3)
    m = t.merge(base, on=["ts", "code"], how="left")
    return m


def ic_neutral(m: pd.DataFrame, score_col: str = "score", ret_col: str = "r_h20",
               beta_col: str = "beta", lag: int = 19) -> dict:
    """IC du score résiduel après régression cross-section par date sur [1, beta_60] (neutralisation bêta)."""
    df = m.copy()
    out = np.full(len(df), np.nan)
    for _ts, g in df.groupby("ts", observed=True):
        idx = g.index.to_numpy()
        s = g[score_col].to_numpy("float64"); b = g[beta_col].to_numpy("float64")
        ok = np.isfinite(s) & np.isfinite(b)
        if int(ok.sum()) < 5:
            continue
        X = np.column_stack([np.ones(int(ok.sum())), b[ok]])
        coef, *_ = np.linalg.lstsq(X, s[ok], rcond=None)
        r = np.full(len(g), np.nan)
        r[ok] = s[ok] - X @ coef
        out[idx] = r
    df["score_n"] = out
    df = df[np.isfinite(df["score_n"])].sort_values(["ts", "code"]).reset_index(drop=True)
    if len(df) < 100:
        return {"ic": None}
    return evalp.ic_daily(df, score_col="score_n", ret_col=ret_col, lag=lag)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-trials", type=int, required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--col", default="score")
    args = ap.parse_args()

    m = load_ensemble(Path(args.preds_dir), args.col)
    dates, spreads, df = C0.load_aux()
    m = m.merge(df[["ts", "code", "beta_60"]].rename(columns={"beta_60": "beta"}), on=["ts", "code"], how="left")
    m["cls"] = m["cls"].fillna(m["code"].map(CLASS_OF_V3))
    print(args.tag, "rows", len(m), "dates", m["ts"].nunique(), flush=True)

    reb = evalp.rebalance_dates(dates, H)[:-1]
    pret = evalp.period_returns(C0.PD, CODES_V3, reb)

    sc = m[m["ts"].isin(set(reb))].copy()
    sc = sc[np.isfinite(sc["score"]) & np.isfinite(sc["scale"]) & (sc["scale"] > 0)]
    sc["score"] = sc["score"].astype("float64")
    sc = sc[["ts", "code", "score", "scale", "cls", "beta"]].reset_index(drop=True)
    rec, pnl, det, diag = C0.full_metrics(sc, pret, spreads, n_trials=args.n_trials)
    rec["dsr_counted"] = rec.get("dsr_counted")
    ic = evalp.ic_daily(m.sort_values(["ts", "code"]).reset_index(drop=True), score_col="score", ret_col="r_h20", lag=H - 1)
    try:
        ic_n = ic_neutral(m, "score", "r_h20", "beta", H - 1)
    except Exception as ex:  # noqa: BLE001
        ic_n = {"error": str(ex)}
    tr = C0.tranched_metrics(m, df, spreads, "score", q=Q, variant="base")
    out = {"tag": args.tag, "n_trials": args.n_trials, "roll20": E.clean(rec), "ic": E.clean(ic),
           "ic_neutral_beta": E.clean(ic_n), "tranched": E.clean(tr)}
    print(args.tag, "roll20 SR %.3f a_t %.2f b %.3f S1 %.3f S2 %.3f | IC %.4f | tranched SR %.3f ann %.3f S1 %.3f S2 %.3f" % (
        rec["sharpe"], rec["t_alpha"], rec["beta"], rec["swap"]["S1"], rec["swap"]["S2"], ic["ic"],
        tr["sharpe"], tr["ann_ret"], tr["swap"]["S1"], tr["swap"]["S2"]), flush=True)
    outp = Path(args.out) if args.out else ROOT / "reports" / f"ch_{args.tag}_eval.json"
    outp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", outp, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
