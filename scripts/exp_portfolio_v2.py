"""Wave-C: beta- and class-neutral cross-sectional portfolios on the clean harness (SKULD phase 2).

Goal: test whether the cross-sectional scores (new CS heads from phase 2, the phase-1 mu_z blend,
and classic price factors) survive honest neutralisation of the market beta and of the asset-class
bets that made the phase-1 protocol a beta bet (docs/research/eval_audit.md).

Scores (daily, cross-sectional percentile rank by date, then EMA halflife 5 per instrument):
  v0      : 0.5 * (rank mu_z h5 + rank mu_z h20)                 phase-1 reference score
  cs      : 0.5 * (rank mu_z_cs h5 + rank mu_z_cs h20)           CS-target heads (5 folds, v2 run)
  dir_cs  : 0.5 * (rank p_dir_cs h5 + rank p_dir_cs h20)
  rev20   : -rank(ret_20)   (cross-sectional short-term reversal)
  rev5    : -rank(ret_5)
  mom60   : rank(ret_60)    (cross-sectional momentum)

Weight constructors (per rebalance date, sum(w)=0, gross=1):
  proj_beta     : w0 = inv-vol top/bottom q (as V0)  -> minimal projection out of {1, beta}
  proj_beta_cls : same                                -> projection out of {1, beta, class dummies}
  rank_beta     : w0 = demeaned score over universe -> projection out of {1, beta}
  rank_beta_cls : same                                -> projection out of {1, beta, class dummies}

Universe: pre-2016 spread table (no look-ahead), spread_bps_med <= 15, all classes present in it.
Beta: skuld.evalp.estimate_daily_betas (250-day OLS on the EW panel market return, 60 obs min).

Pre-registered variants (counted as new trials: N = 175 + 8 = 183):
  P1 cs proj_beta_cls | P2 cs proj_beta | P3 v0 proj_beta_cls | P4 v0 proj_beta
  P5 cs rank_beta_cls | P6 rev20 proj_beta_cls | P7 mom60 proj_beta_cls | P8 dir_cs proj_beta_cls
Pass criterion (same as the audit): alpha t_hac > 2 AND hedged rolling Sharpe > 0.5.
P0 (replication check, not counted): v0 with plain inv-vol weights (expected ~0.820 on pre-2016 filter).

Writes reports/exp_portfolio_v2.json and prints a summary table.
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

from skuld import evalp  # noqa: E402
from skuld.panel import load_panel  # noqa: E402

N_TRIALS = 183          # 175 (audit registry) + 8 pre-registered variants below
SR_SD_EMP = 0.0454      # empirical cross-trial per-period SR sd (docs/TRIALS.md, h=5 family)
H_DEFAULT = 5
Q_DEFAULT = 0.15
HL_DEFAULT = 5.0

VARIANTS = [
    ("P1", "cs", "proj_beta_cls"),
    ("P2", "cs", "proj_beta"),
    ("P3", "v0", "proj_beta_cls"),
    ("P4", "v0", "proj_beta"),
    ("P5", "cs", "rank_beta_cls"),
    ("P6", "rev20", "proj_beta_cls"),
    ("P7", "mom60", "proj_beta_cls"),
    ("P8", "dir_cs", "proj_beta_cls"),
]


def _load_preds(pred_dir: Path, h: int, seed: int, cols: list[str]) -> pd.DataFrame:
    frames = []
    for f in sorted((pred_dir / f"h{h}").glob(f"f*_s{seed}.parquet")):
        d = pd.read_parquet(f, columns=cols)
        d["fold"] = f.stem.split("_s")[0]
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"no preds for h={h} under {pred_dir}")
    return pd.concat(frames, ignore_index=True)


def build_daily_frame(root: Path, seed: int = 0) -> pd.DataFrame:
    """Wide daily frame: ref mu_z (h5/h20), v2 CS scores (h5/h20), panel factors, scale, cls."""
    ref = root / "out" / "preds" / "1d"
    v2 = root / "out" / "preds_v2" / "1d"
    a5 = _load_preds(ref, 5, seed, ["ts", "code", "cls", "ix", "scale", "mu_z"]).rename(columns={"mu_z": "mu5"})
    a20 = _load_preds(ref, 20, seed, ["ts", "code", "ix", "mu_z"]).rename(columns={"mu_z": "mu20"})
    b5 = _load_preds(v2, 5, seed, ["ts", "code", "ix", "mu_z_cs", "p_dir_cs"]).rename(
        columns={"mu_z_cs": "cs5", "p_dir_cs": "pcs5"})
    b20 = _load_preds(v2, 20, seed, ["ts", "code", "ix", "mu_z_cs", "p_dir_cs"]).rename(
        columns={"mu_z_cs": "cs20", "p_dir_cs": "pcs20"})
    d = a5.merge(a20[["fold", "ts", "code", "mu20"]], on=["fold", "ts", "code"], how="inner")
    d = d.merge(b5[["fold", "ts", "code", "cs5", "pcs5"]], on=["fold", "ts", "code"], how="inner")
    d = d.merge(b20[["fold", "ts", "code", "cs20", "pcs20"]], on=["fold", "ts", "code"], how="inner")
    p = load_panel("1d", columns=["ts", "code", "ret_5", "ret_20", "ret_60"])
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    d["ts"] = pd.to_datetime(d["ts"], utc=True).dt.as_unit("ns")
    d = d.merge(p, on=["ts", "code"], how="left")
    return d.sort_values(["code", "ts"]).reset_index(drop=True)


def add_scores(d: pd.DataFrame, hl: float = HL_DEFAULT) -> pd.DataFrame:
    """Cross-sectional rank scores (per date) then per-code EMA; adds columns score_<name>."""
    by = d.groupby("ts", observed=True)
    r = lambda col: by[col].rank(pct=True) - 0.5  # noqa: E731
    raw = {
        "v0": 0.5 * (r("mu5") + r("mu20")),
        "cs": 0.5 * (r("cs5") + r("cs20")),
        "dir_cs": 0.5 * (r("pcs5") + r("pcs20")),
        "rev20": -r("ret_20"),
        "rev5": -r("ret_5"),
        "mom60": r("ret_60"),
    }
    for name, s in raw.items():
        d[f"raw_{name}"] = s.astype("float64")
        d[f"score_{name}"] = evalp.ema_by_code(d, f"raw_{name}", hl)
    return d


def weights_projected(xr: pd.DataFrame, score_col: str, beta_df: pd.DataFrame, mode: str,
                      q: float = Q_DEFAULT, min_names: int = 10, beta_clip: float = 0.1) -> pd.DataFrame:
    """Per-date weights: base vector w0 (top/bottom q inv-vol or demeaned rank), projected so that
    sum(w)=0, sum(w*beta)=0 and (with the _cls modes) the sum within each asset class is 0."""
    x = xr[["ts", "code", "cls", "score", "scale"]].merge(beta_df, on=["ts", "code"], how="left")
    x["beta"] = x["beta"].fillna(1.0)
    parts = []
    for ts, g in x.groupby("ts", sort=True):
        sc = g["score"].to_numpy(dtype=float)
        ok = np.isfinite(sc)
        if ok.sum() < min_names:
            continue
        gg = g.loc[ok].reset_index(drop=True)
        n = len(gg)
        s = gg["score"].to_numpy(dtype=float)
        cls = gg["cls"].astype(str).to_numpy()
        b = gg["beta"].to_numpy(dtype=float)
        b = np.where(np.abs(b) < beta_clip, np.where(b < 0, -beta_clip, float(beta_clip)), b)
        cons = [np.ones(n), b]
        if mode.endswith("_cls"):
            for c in sorted(set(cls)):
                cons.append((cls == c).astype(float))
        if mode.startswith("proj"):
            k = max(1, int(np.floor(n * q)))
            order = np.argsort(s, kind="mergesort")
            li, si = order[-k:], order[:k]
            sca = np.clip(gg["scale"].to_numpy(dtype=float), 1e-8, None)
            inv = 1.0 / sca
            w0 = np.zeros(n, dtype=float)
            w0[li] = 0.5 * inv[li] / inv[li].sum()
            w0[si] = -0.5 * inv[si] / inv[si].sum()
        elif mode.startswith("rank"):
            w0 = s - s.mean()
        elif mode == "plain":
            k = max(1, int(np.floor(n * q)))
            order = np.argsort(s, kind="mergesort")
            li, si = order[-k:], order[:k]
            sca = np.clip(gg["scale"].to_numpy(dtype=float), 1e-8, None)
            inv = 1.0 / sca
            w0 = np.zeros(n, dtype=float)
            w0[li] = 0.5 * inv[li] / inv[li].sum()
            w0[si] = -0.5 * inv[si] / inv[si].sum()
            cons = []
        else:
            raise ValueError(mode)
        w = evalp.project_weights(w0, cons)
        gross = float(np.abs(w).sum())
        if gross > 1e-12:
            w = w / gross
        parts.append(pd.DataFrame({"ts": ts, "code": gg["code"].to_numpy(), "w": w}))
    if not parts:
        return pd.DataFrame(columns=["ts", "code", "w"])
    return pd.concat(parts, ignore_index=True)


def weight_diagnostics(w: pd.DataFrame, beta_df: pd.DataFrame, cls_map: dict) -> dict:
    """Check constraints: max |sum w|, max |sum w*beta|, max |class sum|, concentration."""
    x = w.merge(beta_df, on=["ts", "code"], how="left")
    x["beta"] = x["beta"].fillna(1.0)
    x["cls"] = x["code"].map(cls_map)
    x["wb"] = x["w"] * x["beta"]
    g = x.groupby("ts")
    out = {
        "max_abs_sum_w": float(g["w"].sum().abs().max()),
        "max_abs_sum_wbeta": float(g["wb"].sum().abs().max()),
        "max_abs_class_sum": float(x.groupby(["ts", "cls"])["w"].sum().abs().max()),
        "median_max_abs_w": float(g["w"].apply(lambda s: s.abs().max()).median()),
        "mean_gross": float(g["w"].apply(lambda s: s.abs().sum()).mean()),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD", help="shared data/predictions root")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--h", type=int, default=H_DEFAULT)
    ap.add_argument("--q", type=float, default=Q_DEFAULT)
    ap.add_argument("--hl", type=float, default=HL_DEFAULT)
    ap.add_argument("--spread-filter", type=float, default=15.0)
    ap.add_argument("--spread-file", default=None, help="default <root>/data/spreads_pre2016.csv")
    ap.add_argument("--cost-mult", type=float, default=1.0)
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

    d = build_daily_frame(root, args.seed)
    d = add_scores(d, args.hl)
    x = d[d["code"].isin(codes)].copy()
    x = x[np.isfinite(x["score_v0"].to_numpy(dtype=float))].copy()
    cls_map = x.drop_duplicates("code").set_index("code")["cls"].to_dict()

    dates = evalp.weekday_dates(x["ts"])
    reb = evalp.rebalance_dates(dates, args.h)
    xr = x[x["ts"].isin(set(reb))].copy()
    pret = evalp.period_returns(root / "data" / "panel" / "1d", codes, reb)
    beta_df = evalp.estimate_daily_betas(root / "data" / "panel" / "1d", codes, reb, lookback=250,
                                         min_obs=60, beta_clip=0.1)
    print(f"universe {len(codes)} codes | rebalances {len(reb)} | pred rows {len(xr)} | beta rows {len(beta_df)}")

    # benchmark (same grid & universe)
    bpnl, bdet = evalp.ew_benchmark(xr[["ts", "code"]], pret, spreads=spread_map, cost_mult=args.cost_mult)
    bstats = evalp.summarize(bpnl, bdet, h=args.h, n_trials=N_TRIALS, sr_sd=SR_SD_EMP)

    results: dict = {
        "meta": {
            "experiment": "wave-C portfolio v2: beta/class-neutral cross-sectional portfolios",
            "root": str(root), "seed": args.seed, "h": args.h, "q": args.q, "hl": args.hl,
            "spread_file": str(spread_file), "spread_filter": args.spread_filter,
            "universe_n": len(codes), "n_rebalances": int(len(reb)),
            "n_trials": N_TRIALS, "sr_sd_emp": SR_SD_EMP,
            "pass_criterion": "alpha t_hac > 2 AND hedged rolling Sharpe > 0.5",
            "variants": [{"id": v, "score": s, "weights": m} for v, s, m in VARIANTS],
        },
        "benchmark_ew": {k: bstats.get(k) for k in ("sharpe", "t_hac", "ann_ret", "ann_vol", "maxdd",
                                                    "turnover", "n_periods", "dsr_counted")},
        "runs": {},
    }

    def run_one(name: str, score: str, mode: str, counted: bool = True) -> dict:
        xr2 = xr.copy()
        xr2["score"] = xr2[f"score_{score}"]
        xr2 = xr2[np.isfinite(xr2["score"].to_numpy(dtype=float))].copy()
        w = weights_projected(xr2, "score", beta_df, mode, q=args.q)
        pnl, detail = evalp.run_weight_portfolio(w, pret, spreads=spread_map, cost_mult=args.cost_mult)
        stats = evalp.summarize(pnl, detail, h=args.h, n_trials=N_TRIALS if counted else None,
                                sr_sd=SR_SD_EMP if counted else None)
        diag = evalp.regression_diagnostics(pnl, bpnl, h=args.h)
        wd = weight_diagnostics(w, beta_df, cls_map)
        merged = xr2[["ts", "code", "score"]].merge(pret[["ts", "code", "ret"]], on=["ts", "code"], how="inner")
        ic = evalp.ic_daily(merged, score_col="score", ret_col="ret", lag=0)
        hr = diag.get("hedged_rolling", {})
        rec = {
            "score": score, "weights": mode,
            "sharpe": stats.get("sharpe"), "t_hac": stats.get("t_hac"), "ann_ret": stats.get("ann_ret"),
            "ann_vol": stats.get("ann_vol"), "maxdd": stats.get("maxdd"), "turnover": stats.get("turnover"),
            "dsr_counted": stats.get("dsr_counted"), "dsr_counted_emp": stats.get("dsr_counted_emp"),
            "beta": diag.get("beta"), "t_beta": diag.get("t_beta"),
            "alpha": diag.get("alpha"), "t_alpha": diag.get("t_alpha"),
            "hedged_rolling_sharpe": hr.get("sharpe"), "hedged_rolling_t": hr.get("t_hac"),
            "hedged_full_sharpe": diag.get("hedged_fullsample", {}).get("sharpe"),
            "ic": ic.get("ic"), "ic_t": ic.get("t_hac"),
            "n_periods": stats.get("n_periods"),
            "fold_sharpe": stats.get("fold_sharpe"), "yearly": stats.get("yearly"),
            "weight_diag": wd,
            "pass": bool((diag.get("t_alpha") or 0) > 2 and (hr.get("sharpe") or -9) > 0.5) if counted else None,
        }
        results["runs"][name] = rec
        return rec

    # replication check (not counted)
    run_one("P0_v0_plain", "v0", "plain", counted=False)
    for vid, score, mode in VARIANTS:
        run_one(f"{vid}_{score}_{mode}", score, mode, counted=True)

    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_portfolio_v2.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(results, indent=1, default=str))
    results["_elapsed_s"] = round(time.time() - t0, 1)
    outp.write_text(json.dumps(results, indent=1, default=str))

    # summary table
    print(f"\nEW passive benchmark: Sharpe {bstats.get('sharpe'):+.3f} t {bstats.get('t_hac'):+.2f} "
          f"ann {bstats.get('ann_ret') * 100:+.2f}%")
    hdr = f"{'variant':26s} {'Sh':>6s} {'t_hac':>6s} {'ann%':>7s} {'beta':>6s} {'t_a':>6s} {'t_alpha':>7s} {'hedgeSh':>7s} {'hedgeT':>6s} {'DSR':>5s} {'turn':>5s} {'IC':>7s} {'pass':>5s}"
    print(hdr)
    for name, r in results["runs"].items():
        print(f"{name:26s} {r['sharpe']:+6.3f} {r['t_hac']:+6.2f} {100 * r['ann_ret']:+7.2f} {r['beta']:+6.2f} "
              f"{r['t_beta']:+6.2f} {r['t_alpha']:+7.2f} {r['hedged_rolling_sharpe']:+7.3f} {r['hedged_rolling_t']:+6.2f} "
              f"{r['dsr_counted'] or 0:5.3f} {r['turnover']:5.2f} {r['ic']:+7.4f} {str(r['pass']):>5s}")
    print("\nwrote", outp, f"({results['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
