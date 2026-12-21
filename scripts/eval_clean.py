"""Clean evaluation of the SKULD cross-sectional protocol with the corrected harness (phase 2).

Applies skuld.evalp (weekday rebalance grid, disjoint period returns on actual closes, simple
returns, measurable costs) to the phase-1 score:
    score = 0.5 * (cross-sectional rank of mu_z h=5  +  cross-sectional rank of mu_z h=20)
    smoothed per instrument with an EMA(halflife=hl) over daily observations
    universe: spread_bps_med <= spread-filter AND cls in --classes
    rebalance every h weekday dates; weights top/bottom q, inv-vol (scale = sigma_t*sqrt(h));
    dollar-neutral (each leg 0.5); costs = turnover * 0.5 * spread_bps * 1e-4 * cost_mult.

Diagnostics reported alongside (same grid, same universe, same costs):
  - passive equal-weight long-only benchmark of the filtered universe (1/N per rebalance date);
  - beta/alpha HAC regression of the strategy on that benchmark, per fold;
  - hedged Sharpe: rolling expanding-window beta (primary) and full-sample beta (diagnostic);
  - DSR at the counted number of trials (--n-trials) and with the empirical cross-trial SR sd.

Also reports the phase-1 numbers (civil-date grid, overlapping r_h, log returns) for comparison.
Writes reports/eval_clean_1d.json (in the current worktree) unless --out is given.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(THIS_ROOT / "src"))

from skuld import evalp  # noqa: E402


def empirical_sr_sd(root: Path, h: int = 5):
    """Cross-trial per-period Sharpe sd of the h=5 family (audit s06 §C / docs/TRIALS.md).

    Reads reports/econ_1d.json, xsec_variants_1d.json and econ_xsec_1d.json under ``root``;
    returns (n_variants, sd) or (0, None) when the reports are unavailable.
    """
    rep = root / "reports"
    try:
        ec = json.loads((rep / "econ_1d.json").read_text())
        xv = json.loads((rep / "xsec_variants_1d.json").read_text())
        xs = json.loads((rep / "econ_xsec_1d.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return 0, None
    sh = [r.get("sharpe") for r in ec[f"h{h}"]["rows"]]
    sh += [r.get("sharpe") for r in xv[f"h{h}"]]
    sh += [v["ls"].get("sharpe") for v in xs[f"h{h}"].values()]
    arr = np.asarray([s for s in sh if s is not None and np.isfinite(s)], dtype=float)
    if arr.size < 2:
        return int(arr.size), None
    ppy = 252.0 / float(h)
    sr_per = arr / math.sqrt(ppy)
    return int(arr.size), float(np.std(sr_per, ddof=1))


def _bench_diag(xr, pret, spread_map, pnl, args, min_periods=26):
    """Passive EW benchmark stats + strategy regression/hedge diagnostics for one run."""
    bpnl, bdet = evalp.ew_benchmark(xr, pret, spreads=spread_map, cost_mult=args.cost_mult)
    bstats = evalp.summarize(bpnl, bdet, h=args.h, psr_trials=(), boot_n=300)
    diag = evalp.regression_diagnostics(pnl, bpnl, h=args.h, min_periods=min_periods)
    return bstats, diag


def _print_diag(prefix, bstats, diag):
    print(f"  {prefix}BENCH  Sharpe {bstats.get('sharpe', float('nan')):+.3f}  "
          f"t_hac {bstats.get('t_hac', float('nan')):+.2f}  ann {bstats.get('ann_ret', float('nan')) * 100:+.2f}%  "
          f"vol {bstats.get('ann_vol', float('nan')) * 100:.1f}%  maxDD {bstats.get('maxdd', float('nan')) * 100:+.1f}%  "
          f"turn {bstats.get('turnover', float('nan')):.2f}  n {bstats.get('n_periods')}")
    hr = diag.get("hedged_rolling", {})
    hf = diag.get("hedged_fullsample", {})
    print(f"  {prefix}REGR   alpha {diag.get('alpha', float('nan')):+.6f}/period (t_hac {diag.get('t_alpha', float('nan')):+.2f})  "
          f"beta {diag.get('beta', float('nan')):+.3f} (t_hac {diag.get('t_beta', float('nan')):+.2f})  "
          f"R2 {diag.get('r2', float('nan')):.3f}")
    print(f"  {prefix}HEDGE  rolling Sharpe {hr.get('sharpe', float('nan')):+.3f} (t_hac {hr.get('t_hac', float('nan')):+.2f}, "
          f"beta mean {hr.get('beta_rolling_mean', float('nan')):+.3f}, n {hr.get('n_periods')})  |  "
          f"full-sample-beta Sharpe {hf.get('sharpe', float('nan')):+.3f} (t_hac {hf.get('t_hac', float('nan')):+.2f})")


def _load_seed(root: Path, seed: int):
    """Load phase-1 predictions for a seed (wide frame: fold, ts, code, cls, ix, r_h, scale, mu5, mu20)."""
    pred_dir = root / "out" / "preds" / "1d"
    parts = {}
    for h in (5, 20):
        frames = []
        for f in sorted((pred_dir / f"h{h}").glob(f"f*_s{seed}.parquet")):
            d = pd.read_parquet(f)
            d["fold"] = f.stem.split("_s")[0]
            frames.append(d[["fold", "ts", "code", "cls", "ix", "r_h", "scale", "mu_z"]].rename(columns={"mu_z": f"mu{h}"}))
        parts[h] = pd.concat(frames, ignore_index=True)
    wide = parts[5].merge(parts[20].drop(columns=["cls", "r_h", "scale"]), on=["fold", "ts", "code", "ix"], how="inner")
    return wide


def _scores_frame(root: Path, seed: int, spreads: pd.DataFrame, hl: float):
    d = _load_seed(root, seed)
    d = d.merge(spreads[["code", "spread_bps_med"]], on="code", how="left")
    d = d.sort_values(["code", "ts"]).reset_index(drop=True)
    d["r5"] = d.groupby("ts", observed=True)["mu5"].rank(pct=True) - 0.5
    d["r20"] = d.groupby("ts", observed=True)["mu20"].rank(pct=True) - 0.5
    d["score_raw"] = 0.5 * (d["r5"] + d["r20"])
    d["score_s"] = evalp.ema_by_code(d, "score_raw", hl)
    return d


def _old_numbers(root: Path, seed: int):
    """Phase-1 computation (final_strategy.py, civil-date grid) for comparison."""
    sys.path.insert(0, str(root / "scripts"))
    import final_strategy as fs  # noqa: PLC0415

    spreads = pd.read_csv(root / "data" / "spreads.csv")[["code", "spread_bps_med"]]
    df = fs.load_seed(seed).merge(spreads, on="code", how="left")
    d = fs.build_scores(df)
    res, _port = fs.run_portfolio(d, seed_val=seed)
    keys = ["n_periods", "sharpe", "tstat", "ann_ret", "ann_vol", "gross_sharpe", "turnover",
            "maxdd_log", "cum", "psr", "dsr15", "dsr30", "dsr50", "fold_sharpe", "yearly"]
    return {k: res.get(k) for k in keys}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD", help="shared data/predictions root")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--h", type=int, default=5)
    ap.add_argument("--q", type=float, default=0.15)
    ap.add_argument("--hl", type=float, default=5.0)
    ap.add_argument("--cost-mult", type=float, default=1.0)
    ap.add_argument("--spread-filter", type=float, default=15.0)
    ap.add_argument("--spread-file", default=None, help="default: <root>/data/spreads.csv")
    ap.add_argument("--classes", nargs="+", default=["fx", "fx_cross", "index", "crypto"])
    ap.add_argument("--min-names", type=int, default=10)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--n-trials", type=int, default=evalp.N_TRIALS_AUDIT,
                    help="counted number of evaluated trials for the DSR (docs/TRIALS.md)")
    ap.add_argument("--min-periods", type=int, default=26,
                    help="minimum periods before the rolling hedge beta is estimated")
    ap.add_argument("--no-diag", action="store_true", help="skip benchmark/beta/alpha/hedged diagnostics")
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-old", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    spread_file = Path(args.spread_file) if args.spread_file else root / "data" / "spreads.csv"
    spreads = pd.read_csv(spread_file)[["code", "spread_bps_med"]].copy()
    spread_map = spreads.set_index("code")["spread_bps_med"]
    n_emp, sr_sd = empirical_sr_sd(root, args.h)
    out: dict = {
        "protocol": "SKULD-CS-MU-BLEND v1 (clean harness)",
        "params": {"h": args.h, "q": args.q, "hl": args.hl, "cost_mult": args.cost_mult,
                   "spread_filter": args.spread_filter, "spread_file": str(spread_file),
                   "classes": args.classes, "min_names": args.min_names,
                   "n_trials": args.n_trials, "min_periods": args.min_periods},
        "trial_accounting": {"n_trials": int(args.n_trials), "empirical_sr_variants": n_emp,
                             "empirical_sr_sd": sr_sd, "registry": "docs/TRIALS.md"},
    }
    score_frames = {}
    for seed in args.seeds:
        d = _scores_frame(root, seed, spreads, args.hl)
        score_frames[seed] = d
        x = d[(d["spread_bps_med"] <= args.spread_filter) & (d["cls"].isin(args.classes))]
        x = x[np.isfinite(x["score_s"].to_numpy(dtype=float))].copy()
        dates = evalp.weekday_dates(x["ts"])
        reb = evalp.rebalance_dates(dates, args.h)
        xr = x[x["ts"].isin(set(reb))].copy()
        xr = xr.rename(columns={"score_s": "score"})[["ts", "code", "score", "scale"]]
        codes = sorted(x["code"].unique())
        pret = evalp.period_returns(root / "data" / "panel" / "1d", codes, reb)
        pnl, detail = evalp.run_cs_portfolio(xr, pret, q=args.q, weight_mode="invvol",
                                             spreads=spread_map, cost_mult=args.cost_mult,
                                             min_names=args.min_names)
        stats = evalp.summarize(pnl, detail, h=args.h, n_trials=args.n_trials, sr_sd=sr_sd)
        merged = xr.merge(pret[["ts", "code", "ret"]], on=["ts", "code"], how="inner")
        ic = evalp.ic_daily(merged, score_col="score", ret_col="ret", lag=0)
        null = evalp.permutation_null(xr, pret, q=args.q, weight_mode="invvol", spreads=spread_map,
                                      cost_mult=args.cost_mult, min_names=args.min_names,
                                      n_perm=args.n_perm, seed=0, h=args.h)
        entry = {"clean": stats, "ic": ic, "null": null}
        if not args.no_diag:
            bstats, diag = _bench_diag(xr, pret, spread_map, pnl, args, min_periods=args.min_periods)
            entry["benchmark"] = bstats
            entry["diag"] = diag
        if not args.skip_old:
            entry["old_phase1"] = _old_numbers(root, seed)
        out[f"seed{seed}"] = entry
        o = entry.get("old_phase1", {})
        print(f"\n=== seed {seed}  [h={args.h} q={args.q} hl={args.hl} cost x{args.cost_mult} "
              f"spread<={args.spread_filter} on {spread_file.name}]")
        print(f"  CLEAN  Sharpe {stats.get('sharpe', float('nan')):+.3f}  t_hac {stats.get('t_hac', float('nan')):+.2f}  "
              f"ann {stats.get('ann_ret', float('nan')) * 100:+.2f}%  vol {stats.get('ann_vol', float('nan')) * 100:.1f}%  "
              f"maxDD {stats.get('maxdd', float('nan')) * 100:+.1f}%  turn {stats.get('turnover', float('nan')):.2f}  "
              f"n {stats.get('n_periods')}  PSR {stats.get('psr', float('nan')):.3f}  "
              f"DSR15/30/50 {stats.get('dsr15', float('nan')):.3f}/{stats.get('dsr30', float('nan')):.3f}/{stats.get('dsr50', float('nan')):.3f}  "
              f"DSR@{args.n_trials} {stats.get('dsr_counted', float('nan')):.3f}  "
              f"DSR@{args.n_trials}_emp {stats.get('dsr_counted_emp', float('nan')):.3f}")
        print("    folds:", {k: (round(v, 2) if v is not None else None) for k, v in stats.get("fold_sharpe", {}).items()})
        print("    yearly:", {k: f"{v['ret'] * 100:+.1f}%" for k, v in stats.get("yearly", {}).items()})
        print(f"    IC (non-overlapping) {ic.get('ic', float('nan')):+.4f} t_hac {ic.get('t_hac', float('nan')):+.2f} n {ic.get('n')}")
        print(f"    null: mean {null.get('mean', float('nan')):+.3f} p95 {null.get('p95', float('nan')):+.3f} max {null.get('max', float('nan')):+.3f}")
        if "benchmark" in entry:
            _print_diag("", entry["benchmark"], entry["diag"])
        if o:
            print(f"  OLD    Sharpe {o.get('sharpe', float('nan')):+.3f}  t {o.get('tstat', float('nan')):+.2f}  "
                  f"ann {o.get('ann_ret', float('nan')) * 100:+.2f}%  vol {o.get('ann_vol', float('nan')) * 100:.1f}%  "
                  f"turn {o.get('turnover', float('nan')):.2f}  n {o.get('n_periods')}")

    # ensemble of seeds: average of the EMA scores across seeds
    if len(score_frames) > 1:
        keys = ["ts", "code"]
        ens = None
        for seed, d in score_frames.items():
            part = d[["ts", "code", "cls", "scale", "score_s", "spread_bps_med"]].rename(columns={"score_s": f"s{seed}"})
            ens = part if ens is None else ens.merge(part.drop(columns=["cls", "scale", "spread_bps_med"]), on=keys, how="inner")
        ens["score_s"] = ens[[f"s{s}" for s in score_frames]].mean(axis=1)
        x = ens[(ens["spread_bps_med"] <= args.spread_filter) & (ens["cls"].isin(args.classes))]
        x = x[np.isfinite(x["score_s"].to_numpy(dtype=float))].copy()
        dates = evalp.weekday_dates(x["ts"])
        reb = evalp.rebalance_dates(dates, args.h)
        xr = x[x["ts"].isin(set(reb))].rename(columns={"score_s": "score"})[["ts", "code", "score", "scale"]]
        codes = sorted(x["code"].unique())
        pret = evalp.period_returns(root / "data" / "panel" / "1d", codes, reb)
        pnl, detail = evalp.run_cs_portfolio(xr, pret, q=args.q, weight_mode="invvol", spreads=spread_map,
                                             cost_mult=args.cost_mult, min_names=args.min_names)
        stats = evalp.summarize(pnl, detail, h=args.h, n_trials=args.n_trials, sr_sd=sr_sd)
        out["ensemble"] = {"clean": stats}
        if not args.no_diag:
            bstats, diag = _bench_diag(xr, pret, spread_map, pnl, args, min_periods=args.min_periods)
            out["ensemble"]["benchmark"] = bstats
            out["ensemble"]["diag"] = diag
        print(f"\n=== ensemble seeds {list(score_frames)}: Sharpe {stats.get('sharpe', float('nan')):+.3f} "
              f"t_hac {stats.get('t_hac', float('nan')):+.2f} DSR30 {stats.get('dsr30', float('nan')):.3f} "
              f"DSR@{args.n_trials} {stats.get('dsr_counted', float('nan')):.3f} "
              f"DSR@{args.n_trials}_emp {stats.get('dsr_counted_emp', float('nan')):.3f}")
        if "benchmark" in out["ensemble"]:
            _print_diag("  ", out["ensemble"]["benchmark"], out["ensemble"]["diag"])

    outp = Path(args.out) if args.out else THIS_ROOT / "reports" / "eval_clean_1d.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str))
    print("\nwrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
