"""Pre-registered beta-neutral variant V1 vs reference V0 and passive EW benchmark (phase 2).

Universe and protocol identical to the pre-2016 reference (reports/eval_clean_pre2016_1d.json,
Sharpe 0.820, seed 0): schedule spread_pre2016 <= 15 bps, classes fx/fx_cross/index/crypto,
score = EMA(halflife 5) of the mean cross-sectional rank of mu_z h=5 and h=20, top/bottom 15 %
(q) inv-vol weights, rebalance every 5 weekday dates, disjoint simple period returns, same costs.

V0 = reference (inv-vol, dollar-neutral; seed 0 = 0.820).
V1 = beta-neutralised (single pre-registered variant):
  - beta_i,t: OLS slope of instrument i's daily simple return on the equal-weight panel market
    daily return over the last 250 panel dates <= t (t included), min 60 overlapping days;
    |beta| clipped from below at 0.10 (sign preserved, 0 -> +0.10), missing beta -> 1.0;
  - weights: V0 signed inv-vol weight a_i divided by beta_i, support restricted to the same
    top/bottom 15 % names; on that support the minimal correction in span{1, beta} imposes
    sum(w)=0 while keeping sum(w*beta)=0 (u.b = sum(a) = 0), then gross exposure rescaled to 1.
Both variants are declared in the trial count: N = 173 (audit) + 2 = 175.
Pre-registered pass criterion: alpha HAC t > 2 AND hedged Sharpe (rolling beta) > 0.5.

Writes reports/exp_econ_v2_1d.json and prints the comparison table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(THIS_ROOT / "src"))
sys.path.insert(0, str(THIS_ROOT / "scripts"))

from skuld import evalp  # noqa: E402
import eval_clean as ec  # noqa: E402

ALLOWED = ["fx", "fx_cross", "index", "crypto"]


def _weights_diagnostics(w: pd.DataFrame, betas: pd.Series) -> dict:
    nz = w[w["w"].abs() > 1e-12]
    if nz.empty:
        return {}
    gm = nz.groupby("ts")["w"].apply(lambda s: float(s.abs().max()))
    return {
        "n_names_nonzero_mean": float(nz.groupby("ts").size().mean()),
        "max_abs_weight_median": float(gm.median()),
        "max_abs_weight_p90": float(gm.quantile(0.9)),
        "share_dates_max_abs_weight_gt_0_3": float((gm > 0.30).mean()),
        "sum_w_abs_mean": float(nz.groupby("ts")["w"].sum().abs().mean()),
        "gross_mean": float(nz.groupby("ts")["w"].apply(lambda s: float(s.abs().sum())).mean()),
    }


def _attach_betas(xr: pd.DataFrame, betas: pd.DataFrame) -> pd.DataFrame:
    out = xr.merge(betas, on=["ts", "code"], how="left")
    out["beta"] = pd.to_numeric(out["beta"], errors="coerce")
    return out


def _run_variant(xr: pd.DataFrame, pret: pd.DataFrame, spread_map, args, label: str, n_trials: int,
                 sr_sd, min_periods: int) -> dict:
    pnl, detail = evalp.run_cs_portfolio(xr, pret, q=args.q, weight_mode=label, spreads=spread_map,
                                         cost_mult=args.cost_mult, min_names=args.min_names)
    stats = evalp.summarize(pnl, detail, h=args.h, n_trials=n_trials, sr_sd=sr_sd)
    merged = xr.merge(pret[["ts", "code", "ret"]], on=["ts", "code"], how="inner")
    ic = evalp.ic_daily(merged, score_col="score", ret_col="ret", lag=0)
    null = evalp.permutation_null(xr, pret, q=args.q, weight_mode=label, spreads=spread_map,
                                  cost_mult=args.cost_mult, min_names=args.min_names,
                                  n_perm=args.n_perm, seed=0, h=args.h)
    return {"clean": stats, "ic": ic, "null": null, "_pnl": pnl}


def _add_bench(xr: pd.DataFrame, pret: pd.DataFrame, spread_map, args, entry: dict, n_trials: int,
               sr_sd, min_periods: int) -> dict:
    bpnl, bdet = evalp.ew_benchmark(xr, pret, spreads=spread_map, cost_mult=args.cost_mult)
    bstats = evalp.summarize(bpnl, bdet, h=args.h, psr_trials=(), boot_n=300, n_trials=n_trials,
                             sr_sd=sr_sd)
    diag = evalp.regression_diagnostics(entry["_pnl"], bpnl, h=args.h, min_periods=min_periods)
    entry["diag"] = diag
    return {"benchmark": bstats, "benchmark_pnl": bpnl}


def _eval_universe(d: pd.DataFrame, spreads_map, args, n_trials: int, sr_sd, rets, mkt,
                   log_prefix: str) -> dict:
    x = d[(d["spread_bps_med"] <= args.spread_filter) & (d["cls"].isin(args.classes))]
    x = x[np.isfinite(x["score_s"].to_numpy(dtype=float))].copy()
    dates = evalp.weekday_dates(x["ts"])
    reb = evalp.rebalance_dates(dates, args.h)
    xr = x[x["ts"].isin(set(reb))].rename(columns={"score_s": "score"})[["ts", "code", "score", "scale"]].copy()
    codes = sorted(x["code"].unique())
    pret = evalp.period_returns(args.panel_dir, codes, reb)
    betas = evalp.estimate_daily_betas(args.panel_dir, codes, reb, lookback=args.beta_lookback,
                                       min_obs=args.beta_min_obs, beta_clip=args.beta_clip,
                                       rets=rets, mkt=mkt)
    xr1 = _attach_betas(xr, betas)
    missing_beta = int((~np.isfinite(xr1["beta"].to_numpy(dtype=float))).sum())

    v0 = _run_variant(xr, pret, spread_map=spreads_map, args=args, label="invvol",
                      n_trials=n_trials, sr_sd=sr_sd, min_periods=args.min_periods)
    v1 = _run_variant(xr1, pret, spread_map=spreads_map, args=args, label="beta_neutral",
                      n_trials=n_trials, sr_sd=sr_sd, min_periods=args.min_periods)
    bench_out = _add_bench(xr, pret, spreads_map, args, v0, n_trials, sr_sd, args.min_periods)
    bpnl = bench_out["benchmark_pnl"]
    for e in (v0, v1):
        e["diag"] = evalp.regression_diagnostics(e["_pnl"], bpnl, h=args.h, min_periods=args.min_periods)
        del e["_pnl"]
    w1 = evalp.build_weights(xr1, q=args.q, weight_mode="beta_neutral", min_names=args.min_names)
    bmed = betas.groupby("code")["beta"].median()
    v1["weights"] = _weights_diagnostics(w1, bmed)
    v0["weights"] = _weights_diagnostics(evalp.build_weights(xr, q=args.q, weight_mode="invvol",
                                                             min_names=args.min_names), bmed)
    bstats = bench_out["benchmark"]
    res = {
        "n_universe": len(codes),
        "n_periods": int(len(reb) - 1),
        "missing_beta_rows": missing_beta,
        "beta_summary": {"median_per_code_median": float(bmed.median()),
                         "p10_per_code_median": float(bmed.quantile(0.1)),
                         "p90_per_code_median": float(bmed.quantile(0.9)),
                         "share_negative": float((betas["beta"] < 0).mean())},
        "benchmark": bstats,
        "v0": v0,
        "v1": v1,
    }
    print(f"\n=== {log_prefix}  [n_universe {len(codes)}, periods {len(reb) - 1}, "
          f"missing beta {missing_beta}]")
    print(f"  {'run':<10s} {'Sharpe':>7s} {'t_hac':>6s} {'ann%':>7s} {'beta':>6s} {'t_beta':>6s} "
          f"{'alpha_t':>7s} {'hedgeRoll':>9s} {'hedgeFull':>9s} {'DSR':>6s} {'DSRemp':>6s}")
    for nm, e in (("passif", {"clean": bstats}), ("V0", v0), ("V1", v1)):
        st = e["clean"]
        dg = e.get("diag", {})
        if nm == "passif":
            print(f"  {nm:<10s} {st['sharpe']:+7.3f} {st['t_hac']:+6.2f} {st['ann_ret'] * 100:+7.2f} "
                  f"{'-':>6s} {'-':>6s} {'-':>7s} {'-':>9s} {'-':>9s} {st.get('dsr_counted', float('nan')):6.3f} "
                  f"{st.get('dsr_counted_emp', float('nan')):6.3f}")
        else:
            print(f"  {nm:<10s} {st['sharpe']:+7.3f} {st['t_hac']:+6.2f} {st['ann_ret'] * 100:+7.2f} "
                  f"{dg.get('beta', float('nan')):+6.3f} {dg.get('t_beta', float('nan')):+6.2f} "
                  f"{dg.get('t_alpha', float('nan')):+7.2f} {dg['hedged_rolling'].get('sharpe', float('nan')):+9.3f} "
                  f"{dg['hedged_fullsample'].get('sharpe', float('nan')):+9.3f} "
                  f"{st.get('dsr_counted', float('nan')):6.3f} {st.get('dsr_counted_emp', float('nan')):6.3f}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD")
    ap.add_argument("--panel-dir", default=None, help="default: <root>/data/panel/1d")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--h", type=int, default=5)
    ap.add_argument("--q", type=float, default=0.15)
    ap.add_argument("--hl", type=float, default=5.0)
    ap.add_argument("--cost-mult", type=float, default=1.0)
    ap.add_argument("--spread-filter", type=float, default=15.0)
    ap.add_argument("--spread-file", default=None, help="default: <root>/data/spreads_pre2016.csv")
    ap.add_argument("--classes", nargs="+", default=ALLOWED)
    ap.add_argument("--min-names", type=int, default=10)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--n-trials", type=int, default=evalp.N_TRIALS_AUDIT + 2,
                    help="audit 173 + V0/V1 declared (docs/TRIALS.md)")
    ap.add_argument("--beta-lookback", type=int, default=250)
    ap.add_argument("--beta-min-obs", type=int, default=60)
    ap.add_argument("--beta-clip", type=float, default=0.1)
    ap.add_argument("--min-periods", type=int, default=26,
                    help="minimum periods before the rolling hedge beta is estimated")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    args.panel_dir = Path(args.panel_dir) if args.panel_dir else root / "data" / "panel" / "1d"
    spread_file = Path(args.spread_file) if args.spread_file else root / "data" / "spreads_pre2016.csv"
    spreads = pd.read_csv(spread_file)[["code", "spread_bps_med"]].copy()
    spread_map = spreads.set_index("code")["spread_bps_med"]
    n_emp, sr_sd = ec.empirical_sr_sd(root, args.h)
    rets, mkt = evalp.daily_market_returns(args.panel_dir)

    out: dict = {
        "protocol": "SKULD-CS-MU-BLEND v1 — V0 reference vs V1 beta-neutral (pre-registered)",
        "params": {
            "h": args.h, "q": args.q, "hl": args.hl, "cost_mult": args.cost_mult,
            "spread_filter": args.spread_filter, "spread_file": str(spread_file),
            "classes": args.classes, "min_names": args.min_names, "n_perm": args.n_perm,
            "beta_lookback": args.beta_lookback, "beta_min_obs": args.beta_min_obs,
            "beta_clip": args.beta_clip, "beta_market": "equal-weight panel daily return (all panel dates)",
            "beta_window": "last 250 panel dates <= t (t included), daily simple returns",
            "v1_weights": "V0 signed inv-vol weight / beta, support top/bottom q; minimal span{1,beta} "
                          "correction to sum(w)=0 (beta stays 0); rescaled to gross 1",
            "hedge_rolling": f"expanding OLS beta on period returns strictly before t, min_periods={args.min_periods}",
        },
        "trial_accounting": {
            "n_trials": int(args.n_trials), "audit_trials": int(evalp.N_TRIALS_AUDIT),
            "declared_variants": ["V0", "V1"], "registry": "docs/TRIALS.md",
            "empirical_sr_variants": n_emp, "empirical_sr_sd": sr_sd,
        },
        "criteria": {"alpha_t_gt": 2.0, "hedged_sharpe_gt": 0.5,
                     "hedged_sharpe_definition": "rolling expanding beta"},
    }
    score_frames = {}
    for seed in args.seeds:
        d = ec._scores_frame(root, seed, spreads, args.hl)
        score_frames[seed] = d
        out[f"seed{seed}"] = _eval_universe(d, spread_map, args, args.n_trials, sr_sd, rets, mkt,
                                            f"seed {seed}")

    if len(score_frames) > 1:
        keys = ["ts", "code"]
        ens = None
        for seed, d in score_frames.items():
            part = d[["ts", "code", "cls", "scale", "score_s", "spread_bps_med"]].rename(
                columns={"score_s": f"s{seed}"})
            ens = part if ens is None else ens.merge(part.drop(columns=["cls", "scale", "spread_bps_med"]),
                                                     on=keys, how="inner")
        ens["score_s"] = ens[[f"s{s}" for s in score_frames]].mean(axis=1)
        out["ensemble"] = _eval_universe(ens, spread_map, args, args.n_trials, sr_sd, rets, mkt, "ensemble")

    def _crit(entry: dict) -> dict:
        dg = entry["v1"]["diag"]
        a_t = float(dg["t_alpha"])
        hs = float(dg["hedged_rolling"]["sharpe"])
        return {"alpha_t": a_t, "hedged_sharpe_rolling": hs,
                "hedged_sharpe_fullsample": float(dg["hedged_fullsample"]["sharpe"]),
                "pass": bool(np.isfinite(a_t) and np.isfinite(hs) and a_t > 2.0 and hs > 0.5)}

    verdict = {"criterion": "alpha HAC t > 2 AND hedged Sharpe (rolling) > 0.5",
               "by_run": {k: _crit(out[k]) for k in out if isinstance(out[k], dict) and "v1" in out[k]}}
    verdict["pass"] = bool(verdict["by_run"].get("seed0", {}).get("pass", False))
    out["verdict"] = verdict

    outp = Path(args.out) if args.out else THIS_ROOT / "reports" / "exp_econ_v2_1d.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str))
    print("\nverdict:", json.dumps(verdict, indent=1))
    print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
