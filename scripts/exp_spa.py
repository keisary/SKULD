"""Wave-C robustness: multiplicity tests (White RC / Hansen SPA) + slippage model (wt/exp-spa).

No new selection trials: N stays 187 (docs/TRIALS.md). This is a robustness check of the 8
pre-registered wave-C variants P1..P8, not a new selection round.

Rebuilds the per-period P&L series of P1..P8 with the same code path as
scripts/exp_portfolio_v2.py (build_daily_frame, add_scores, weights_projected,
evalp.run_weight_portfolio), then:
  1. reality_check + spa_test (skuld.multiple_testing) on the (T x 8) per-period P&L matrix
     against the passive EW benchmark (evalp.ew_benchmark) and against a zero benchmark
     (stationary bootstrap, B=2000, block=13 periods by default).
  2. P1 and P3 re-evaluated with slippage_bps in {0.5, 1.0, 2.0} (+ baseline 0.0):
     cost = turnover * (0.5 * spread_bps + slippage_bps) * 1e-4 * cost_mult,
     reporting Sharpe, HAC t-stat (lag h-1) and DSR@187.

Writes reports/exp_spa.json (and prints summary tables).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from skuld import evalp, multiple_testing as mt  # noqa: E402
import exp_portfolio_v2 as v2  # noqa: E402

N_TRIALS = 187          # compteur docs/TRIALS.md (vague D) -- aucun nouvel essai ici
SR_SD_EMP = v2.SR_SD_EMP
SLIPPAGES = (0.0, 0.5, 1.0, 2.0)


def _variant_name(vid: str, score: str, mode: str) -> str:
    return f"{vid}_{score}_{mode}"


def _per_variant_excess(pnl_df: pd.DataFrame, bench: np.ndarray) -> dict:
    """Per-variant mean excess vs the benchmark and naive (iid) studentised t-stat."""
    out = {}
    n = len(pnl_df)
    for name in pnl_df.columns:
        d = pnl_df[name].to_numpy(dtype=float) - bench
        sd = float(np.std(d, ddof=1)) if n > 1 else float("nan")
        out[name] = {
            "mean_excess": float(np.mean(d)),
            "t_naive": float(np.mean(d) / (sd / np.sqrt(n))) if sd > 0 else None,
            "mean_pnl": float(pnl_df[name].mean()),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD", help="shared data/predictions root")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--h", type=int, default=v2.H_DEFAULT)
    ap.add_argument("--q", type=float, default=v2.Q_DEFAULT)
    ap.add_argument("--hl", type=float, default=v2.HL_DEFAULT)
    ap.add_argument("--spread-filter", type=float, default=15.0)
    ap.add_argument("--spread-file", default=None, help="default <root>/data/spreads_pre2016.csv")
    ap.add_argument("--cost-mult", type=float, default=1.0)
    ap.add_argument("--B", type=int, default=2000, help="bootstrap draws for RC/SPA")
    ap.add_argument("--block", type=int, default=13, help="mean block length (periods)")
    ap.add_argument("--slippages", default="0.5,1.0,2.0", help="comma-separated bps per side")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.root)
    spread_file = Path(args.spread_file) if args.spread_file else root / "data" / "spreads_pre2016.csv"
    sp = pd.read_csv(spread_file)
    spreads = sp[["code", "spread_bps_med"]].copy()
    u = spreads.loc[spreads["spread_bps_med"] <= args.spread_filter]
    codes = sorted(u["code"].unique())
    spread_map = spreads.set_index("code")["spread_bps_med"]

    d = v2.build_daily_frame(root, args.seed)
    d = v2.add_scores(d, args.hl)
    x = d[d["code"].isin(codes)].copy()
    x = x[np.isfinite(x["score_v0"].to_numpy(dtype=float))].copy()

    dates = evalp.weekday_dates(x["ts"])
    reb = evalp.rebalance_dates(dates, args.h)
    xr = x[x["ts"].isin(set(reb))].copy()
    pret = evalp.period_returns(root / "data" / "panel" / "1d", codes, reb)
    beta_df = evalp.estimate_daily_betas(root / "data" / "panel" / "1d", codes, reb, lookback=250,
                                         min_obs=60, beta_clip=0.1)
    print(f"universe {len(codes)} codes | rebalances {len(reb)} | pred rows {len(xr)} | beta rows {len(beta_df)}")

    bpnl, _bdet = evalp.ew_benchmark(xr[["ts", "code"]], pret, spreads=spread_map,
                                     cost_mult=args.cost_mult)

    pnls: dict[str, pd.Series] = {}
    weights: dict[str, pd.DataFrame] = {}
    for vid, score, mode in v2.VARIANTS:
        name = _variant_name(vid, score, mode)
        xr2 = xr.copy()
        xr2["score"] = xr2[f"score_{score}"]
        xr2 = xr2[np.isfinite(xr2["score"].to_numpy(dtype=float))].copy()
        w = v2.weights_projected(xr2, "score", beta_df, mode, q=args.q)
        pnl, _det = evalp.run_weight_portfolio(w, pret, spreads=spread_map, cost_mult=args.cost_mult)
        pnls[name] = pnl
        weights[name] = w

    pnl_mat = pd.DataFrame(pnls).sort_index()
    bench_s = bpnl.reindex(pnl_mat.index)
    valid = pnl_mat.notna().all(axis=1) & bench_s.notna()
    n_dropped = int((~valid).sum())
    pnl_mat = pnl_mat.loc[valid]
    bench = bench_s.loc[valid].to_numpy(dtype=float)
    perf = pnl_mat.to_numpy(dtype=float)
    names = list(pnl_mat.columns)

    multiplicity: dict = {}
    for label, bench_arr in (("vs_ew", bench), ("vs_zero", None)):
        rc = mt.reality_check(perf, benchmark=bench_arr, block=args.block, B=args.B, seed=args.seed)
        spa = mt.spa_test(perf, benchmark=bench_arr, block=args.block, B=args.B, seed=args.seed)
        rc["k_best_name"] = names[rc["k_best"]]
        spa["k_best_name"] = names[spa["k_best"]]
        multiplicity[label] = {"reality_check": rc, "spa_test": spa}
        print(f"[{label}] RC stat {rc['stat']:+.3f} p {rc['p']:.4f} best {rc['k_best_name']} | "
              f"SPA stat {spa['stat']:.3f} p_cons {spa['p_consistent']:.4f} "
              f"p_upper {spa['p_upper']:.4f} p_lower {spa['p_lower']:.4f} best {spa['k_best_name']}")

    slip_values = [float(s) for s in str(args.slippages).split(",") if s.strip() != ""]
    slip_grid = sorted(set([0.0] + slip_values))
    slippage_results: dict = {}
    for name in names:
        if not (name.startswith("P1_") or name.startswith("P3_")):
            continue
        recs = []
        for slip in slip_grid:
            pnl_s, det_s = evalp.run_weight_portfolio(weights[name], pret, spreads=spread_map,
                                                      cost_mult=args.cost_mult, slippage_bps=slip)
            st = evalp.summarize(pnl_s, det_s, h=args.h, n_trials=N_TRIALS, sr_sd=SR_SD_EMP)
            b_s, b_det = evalp.ew_benchmark(xr[["ts", "code"]], pret, spreads=spread_map,
                                            cost_mult=args.cost_mult, slippage_bps=slip)
            bst = evalp.summarize(b_s, b_det, h=args.h)
            recs.append({
                "slippage_bps": slip,
                "sharpe": st.get("sharpe"), "t_hac": st.get("t_hac"), "t_naive": st.get("t_naive"),
                "ann_ret": st.get("ann_ret"), "ann_vol": st.get("ann_vol"), "maxdd": st.get("maxdd"),
                "turnover": st.get("turnover"), "cost_per_period": st.get("cost_per_period"),
                "dsr_counted": st.get("dsr_counted"), "dsr_counted_emp": st.get("dsr_counted_emp"),
                "n_periods": st.get("n_periods"),
                "bench_sharpe": bst.get("sharpe"), "bench_t_hac": bst.get("t_hac"),
                "bench_ann_ret": bst.get("ann_ret"),
            })
            sh = float(st.get("sharpe") or 0.0)
            th = float(st.get("t_hac") or 0.0)
            dsr = float(st.get("dsr_counted") or 0.0)
            ann = float(st.get("ann_ret") or 0.0)
            turn = float(st.get("turnover") or 0.0)
            print(f"slippage {slip:.1f} bps | {name[:20]:20s} Sharpe {sh:+.3f} "
                  f"t_hac {th:+.2f} DSR@187 {dsr:.3f} ann {100.0 * ann:+.2f}% turn {turn:.2f}")
        slippage_results[name] = recs

    results = {
        "meta": {
            "experiment": "wave-C robustness: multiplicity (White RC / Hansen SPA) + slippage",
            "note": "aucun nouvel essai de selection: N reste 187 (docs/TRIALS.md); test de robustesse",
            "root": str(root), "seed": args.seed, "h": args.h, "q": args.q, "hl": args.hl,
            "spread_file": str(spread_file), "spread_filter": args.spread_filter,
            "universe_n": len(codes), "n_rebalances": int(len(reb)),
            "n_trials": N_TRIALS, "sr_sd_emp": SR_SD_EMP, "cost_mult": args.cost_mult,
            "B": int(args.B), "block": int(args.block),
            "slippages_bps": slip_grid,
            "variants": [{"id": v, "score": s, "weights": m, "name": _variant_name(v, s, m)}
                         for v, s, m in v2.VARIANTS],
            "n_periods": int(len(pnl_mat)), "n_dropped_rows": n_dropped,
            "columns": names,
            "bootstrap": "stationary bootstrap (circular blocks, geometric lengths, mean=block), "
                         "same indices across variants; MC p-value = (1 + #{V* >= V})/(B+1)",
            "spa_omega": "sample std ddof=1 per strategy (studentisation; periods are disjoint)",
        },
        "multiplicity": multiplicity,
        "per_variant_excess": _per_variant_excess(pnl_mat, bench),
        "slippage": slippage_results,
    }
    results["_elapsed_s"] = round(time.time() - t0, 1)

    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_spa.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(results, indent=1, default=str))
    print("\nwrote", outp, f"({results['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
