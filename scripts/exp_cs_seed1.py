"""Seed-1 replication and {0,1}-ensemble of the cross-sectional score (wave C, P1/P3) on the clean harness.

P1 = score `cs`  : 0.5 * (rank mu_z_cs h5 + rank mu_z_cs h20) per date, EMA halflife 5 per code,
                   projected weights `proj_beta_cls` (sum w = 0, sum w*beta = 0, class-neutral), q = 0.15.
P3 = score `v0`  : same construction on the base head mu_z (reference, already counted in wave C).

Runs (base h = 5, same grid/universe/costs as scripts/exp_portfolio_v2.py):
  - P1 seed 0        : replication check of the published seed-0 number (not counted again)
  - P1 seed 1        : NEW trial #1
  - P1 ensemble {0,1}: NEW trial #2   -> N_TRIALS = 187 + 2 = 189
  - P3 seed 1, P3 ensemble {0,1} : reference checks (already reported in robustness_portfolio_v2)
  - all of the above at h = 20 as well (secondary horizon, reported but not recounted: wave C counted
    variants per score/weight only, not per horizon).

Ensemble definition (identical in spirit to robustness_portfolio_v2.py for v0): per seed,
raw_s = 0.5 * (rank(cs5) + rank(cs20)) computed cross-sectionally per date on the full panel;
raw_ens = 0.5 * (raw_s0 + raw_s1); score_ens = EMA_5(raw_ens) per code. Then the same weight
projection and harness as P1.

Inputs: D:/SKULD/out/preds_v2/1d (seed 0 CS heads, read-only), out/preds_v2_s1/1d (seed 1 CS heads,
written by `scripts/run_heads.py --only-cs` in this worktree), D:/SKULD/out/preds/1d (base heads,
seeds 0 and 1), D:/SKULD/data/spreads_pre2016.csv, D:/SKULD/data/panel/1d.

Writes reports/exp_cs_seed1.json and prints a summary table.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld import evalp  # noqa: E402
from skuld.panel import load_panel  # noqa: E402

N_TRIALS = 189             # 187 (docs/TRIALS.md, wave D) + 2 new trials (P1 seed 1, P1 ensemble)
SR_SD_EMP = 0.0454         # empirical cross-trial per-period SR sd (docs/TRIALS.md, h=5 family)
H_BASE = 5
H_LIST = (5, 20)
Q_DEFAULT = 0.15
HL_DEFAULT = 5.0


def _load_mod():
    spec = importlib.util.spec_from_file_location("exp_portfolio_v2", ROOT / "scripts" / "exp_portfolio_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MOD = _load_mod()


def _load_preds(pred_dir: Path, h: int, seed: int, cols: list[str]) -> pd.DataFrame | None:
    files = sorted((pred_dir / f"h{h}").glob(f"f*_s{seed}.parquet"))
    if not files:
        return None
    frames = []
    for f in files:
        d = pd.read_parquet(f, columns=cols)
        d["fold"] = f.stem.split("_s")[0]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def build_frame(root: Path, preds_v2_root: Path, seed: int) -> pd.DataFrame:
    """Wide daily frame for one seed: meta (cls, ix, scale from base seed 0) + mu5/mu20 + cs5/cs20."""
    ref = root / "out" / "preds" / "1d"
    meta5 = _load_preds(ref, 5, 0, ["ts", "code", "cls", "ix", "scale"])
    a5 = _load_preds(ref, 5, seed, ["ts", "code", "mu_z"]).rename(columns={"mu_z": "mu5"})
    a20 = _load_preds(ref, 20, seed, ["ts", "code", "mu_z"]).rename(columns={"mu_z": "mu20"})
    d = meta5.merge(a5, on=["fold", "ts", "code"], how="inner").merge(a20, on=["fold", "ts", "code"], how="inner")
    b5 = _load_preds(preds_v2_root, 5, seed, ["ts", "code", "mu_z_cs", "p_dir_cs"])
    b20 = _load_preds(preds_v2_root, 20, seed, ["ts", "code", "mu_z_cs", "p_dir_cs"])
    if b5 is None or b20 is None:
        raise FileNotFoundError(f"missing CS preds for seed {seed} under {preds_v2_root}")
    b5 = b5.rename(columns={"mu_z_cs": "cs5", "p_dir_cs": "pcs5"})
    b20 = b20.rename(columns={"mu_z_cs": "cs20", "p_dir_cs": "pcs20"})
    d = d.merge(b5, on=["fold", "ts", "code"], how="inner").merge(b20, on=["fold", "ts", "code"], how="inner")
    d["ts"] = pd.to_datetime(d["ts"], utc=True).dt.as_unit("ns")
    return d.sort_values(["code", "ts"]).reset_index(drop=True)


def raw_scores(d: pd.DataFrame) -> pd.DataFrame:
    """Adds raw_v0, raw_cs, raw_dir_cs columns (cross-sectional percentile ranks per date)."""
    by = d.groupby("ts", observed=True)
    r = lambda col: by[col].rank(pct=True) - 0.5  # noqa: E731
    d["raw_v0"] = (0.5 * (r("mu5") + r("mu20"))).astype("float64")
    d["raw_cs"] = (0.5 * (r("cs5") + r("cs20"))).astype("float64")
    d["raw_dir_cs"] = (0.5 * (r("pcs5") + r("pcs20"))).astype("float64")
    return d


def with_ema(d: pd.DataFrame, raw_col: str, name: str, hl: float) -> pd.DataFrame:
    d = d.copy()
    d[f"score_{name}"] = evalp.ema_by_code(d, raw_col, hl)
    return d


def ensemble_frame(d0: pd.DataFrame, d1: pd.DataFrame, raw_col: str, hl: float) -> pd.DataFrame:
    """Ensemble of two seeds: raw_ens = mean of the two per-seed raw rank scores, then EMA."""
    keys = ["ts", "code"]
    e = d0[["ts", "code", "cls", "scale", raw_col]].rename(columns={raw_col: "a"}).merge(
        d1[["ts", "code", raw_col]].rename(columns={raw_col: "b"}), on=keys, how="inner")
    e[f"{raw_col}_ens"] = 0.5 * (e["a"] + e["b"])
    e["score_ens"] = evalp.ema_by_code(e, f"{raw_col}_ens", hl)
    return e


def seed_agreement(d0: pd.DataFrame, d1: pd.DataFrame) -> dict:
    """How much do the two seeds agree? Mean per-date Spearman of raw scores, on the inner-joined keys."""
    m = d0[["ts", "code", "raw_cs", "raw_v0"]].merge(
        d1[["ts", "code", "raw_cs", "raw_v0"]], on=["ts", "code"], how="inner",
        suffixes=("_s0", "_s1"))
    out = {}
    for name in ("raw_cs", "raw_v0"):
        ics = []
        for _ts, g in m.groupby("ts", sort=True, observed=True):
            if len(g) < 5:
                continue
            r = g[f"{name}_s0"].rank().corr(g[f"{name}_s1"].rank())
            if np.isfinite(r):
                ics.append(float(r))
        arr = np.asarray(ics, dtype=float)
        out[name] = {"n_dates": int(arr.size), "mean_spearman": float(arr.mean()),
                     "p05_spearman": float(np.quantile(arr, 0.05))}
    return out


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


class Harness:
    """Caches period returns and betas per (h, lookback, clip) like robustness_portfolio_v2.Runner."""

    def __init__(self, root: Path, codes: list[str], spreads: pd.Series, panel_dir: Path):
        self.root = root
        self.codes = codes
        self.spreads = spreads
        self.panel_dir = panel_dir
        self.rets, self.mkt = evalp.daily_market_returns(panel_dir)
        self._pret: dict[tuple, tuple] = {}
        self._betas: dict[tuple, pd.DataFrame] = {}

    def pret(self, h: int, dates):
        key = (h, len(dates), str(dates[0]), str(dates[-1]))
        if key not in self._pret:
            reb = evalp.rebalance_dates(dates, h)
            self._pret[key] = (reb, evalp.period_returns(self.panel_dir, self.codes, reb))
        return self._pret[key]

    def betas(self, h: int, dates, lookback: int = 250, clip: float = 0.10) -> pd.DataFrame:
        key = (h, len(dates), str(dates[0]), str(dates[-1]), lookback, clip)
        if key not in self._betas:
            reb, _ = self.pret(h, dates)
            self._betas[key] = evalp.estimate_daily_betas(self.panel_dir, self.codes, reb, lookback=lookback,
                                                          min_obs=60, beta_clip=clip, rets=self.rets, mkt=self.mkt)
        return self._betas[key]

    def run(self, d: pd.DataFrame, score_col: str, mode: str, h: int, q: float = Q_DEFAULT,
            cost_mult: float = 1.0, counted: bool = True, label: str = "") -> dict:
        x = d[d["code"].isin(self.codes)].copy()
        x["score"] = x[score_col]
        x = x[np.isfinite(x["score"].to_numpy(dtype=float))].copy()
        dts = evalp.weekday_dates(x["ts"])
        reb, pret = self.pret(h, dts)
        xr = x[x["ts"].isin(set(reb))].copy()
        beta_df = self.betas(h, dts)
        w = _MOD.weights_projected(xr, "score", beta_df, mode, q=q)
        pnl, detail = evalp.run_weight_portfolio(w, pret, spreads=self.spreads, cost_mult=cost_mult)
        stats = evalp.summarize(pnl, detail, h=h, n_trials=N_TRIALS if counted else None,
                                sr_sd=SR_SD_EMP if counted else None)
        bpnl, _ = evalp.ew_benchmark(xr[["ts", "code"]], pret, spreads=self.spreads, cost_mult=cost_mult)
        diag = evalp.regression_diagnostics(pnl, bpnl, h=h)
        hr = diag.get("hedged_rolling", {})
        cls_map = x.drop_duplicates("code").set_index("code")["cls"].to_dict()
        wd = _MOD.weight_diagnostics(w, beta_df, cls_map)
        maxw = w.assign(aw=w["w"].abs()).groupby("ts")["aw"].max()
        merged = xr[["ts", "code", "score"]].merge(pret[["ts", "code", "ret"]], on=["ts", "code"], how="inner")
        ic = evalp.ic_daily(merged, score_col="score", ret_col="ret", lag=0)
        rec = {
            "label": label, "score_col": score_col, "weights": mode, "h": h, "q": q,
            "counted": bool(counted),
            "sharpe": stats.get("sharpe"), "t_hac": stats.get("t_hac"), "t_naive": stats.get("t_naive"),
            "ann_ret": stats.get("ann_ret"), "ann_vol": stats.get("ann_vol"), "maxdd": stats.get("maxdd"),
            "cum": stats.get("cum"), "turnover": stats.get("turnover"),
            "cost_per_period": stats.get("cost_per_period"), "gross_sharpe": stats.get("gross_sharpe"),
            "dsr_counted": stats.get("dsr_counted"), "dsr_counted_emp": stats.get("dsr_counted_emp"),
            "sharpe_ci95": stats.get("sharpe_ci95"),
            "beta": diag.get("beta"), "t_beta": diag.get("t_beta"),
            "alpha": diag.get("alpha"), "t_alpha": diag.get("t_alpha"), "r2": diag.get("r2"),
            "hedged_rolling_sharpe": hr.get("sharpe"), "hedged_rolling_t": hr.get("t_hac"),
            "hedged_full_sharpe": diag.get("hedged_fullsample", {}).get("sharpe"),
            "ic": ic.get("ic"), "ic_t": ic.get("t_hac"), "ic_n": ic.get("n"),
            "n_periods": stats.get("n_periods"), "fold_sharpe": stats.get("fold_sharpe"),
            "yearly": stats.get("yearly"),
            "n_weight_dates": int(w["ts"].nunique()), "n_weight_rows": int(len(w)),
            "weight_diag": wd,
            "median_max_abs_w": float(maxw.median()), "p99_max_abs_w": float(maxw.quantile(0.99)),
            "max_max_abs_w": float(maxw.max()),
            "pass": bool((diag.get("t_alpha") or 0.0) > 2 and (hr.get("sharpe") or -9.0) > 0.5) if counted else None,
        }
        return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD", help="shared data / reference predictions root")
    ap.add_argument("--v2-s0", default=None, help="seed-0 CS preds dir (default <root>/out/preds_v2/1d)")
    ap.add_argument("--v2-s1", default=None, help="seed-1 CS preds dir (default <ROOT>/out/preds_v2_s1/1d)")
    ap.add_argument("--q", type=float, default=Q_DEFAULT)
    ap.add_argument("--hl", type=float, default=HL_DEFAULT)
    ap.add_argument("--spread-filter", type=float, default=15.0)
    ap.add_argument("--cost-mult", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.root)
    v2_s0 = Path(args.v2_s0) if args.v2_s0 else root / "out" / "preds_v2" / "1d"
    v2_s1 = Path(args.v2_s1) if args.v2_s1 else ROOT / "out" / "preds_v2_s1" / "1d"
    spread_file = root / "data" / "spreads_pre2016.csv"
    sp = pd.read_csv(spread_file)
    spreads = sp.set_index("code")["spread_bps_med"].astype(float)
    u = sp.loc[sp["spread_bps_med"] <= args.spread_filter]
    codes = sorted(u["code"].unique())
    panel_dir = root / "data" / "panel" / "1d"

    d0 = raw_scores(build_frame(root, v2_s0, 0))
    d1 = raw_scores(build_frame(root, v2_s1, 1))
    print(f"frame seed0 {len(d0)} rows | seed1 {len(d1)} rows | codes {d0['code'].nunique()}/{d1['code'].nunique()}")
    assert len(d0) == len(d1), "seed 0 and seed 1 frames differ in size"

    s0 = with_ema(d0, "raw_cs", "cs_s0", args.hl)
    s1 = with_ema(d1, "raw_cs", "cs_s1", args.hl)
    ens_cs = ensemble_frame(d0, d1, "raw_cs", args.hl)
    v1 = with_ema(d1, "raw_v0", "v0_s1", args.hl)
    ens_v0 = ensemble_frame(d0, d1, "raw_v0", args.hl)

    H = Harness(root, codes, spreads, panel_dir)
    out: dict = {
        "meta": {
            "experiment": "seed-1 replication + {0,1} ensemble of the wave-C cross-sectional portfolios (P1/P3)",
            "root": str(root), "worktree": str(ROOT), "git_commit": git_commit(),
            "seeds": [0, 1], "h_list": list(H_LIST), "h_base_counted": H_BASE, "q": args.q, "hl": args.hl,
            "spread_file": str(spread_file), "spread_filter": args.spread_filter,
            "cost_mult": args.cost_mult, "universe_n": len(codes),
            "n_trials": N_TRIALS, "sr_sd_emp": SR_SD_EMP,
            "counted_trials": ["P1_cs_seed1 (h5)", "P1_cs_ens01 (h5)"],
            "n_trials_before": 187,
            "pass_criterion": "alpha t_hac > 2 AND hedged rolling Sharpe > 0.5",
            "ensemble_definition": "raw_ens = 0.5*(raw_s0 + raw_s1) where raw_s = 0.5*(rank mu_z_cs h5 + "
                                   "rank mu_z_cs h20) per date on the full panel; score_ens = EMA_5(raw_ens) per code",
            "score_cs": "0.5 * (rank mu_z_cs h5 + rank mu_z_cs h20) per date, EMA halflife 5 per code",
            "score_v0": "0.5 * (rank mu_z h5 + rank mu_z h20) per date, EMA halflife 5 per code",
            "inputs": {"preds_v2_seed0": str(v2_s0), "preds_v2_seed1": str(v2_s1),
                       "base_preds": str(root / "out" / "preds" / "1d"), "panel": str(panel_dir)},
            "row_counts": {"seed0": int(len(d0)), "seed1": int(len(d1))},
        },
        "runs": {},
        "seed_agreement": seed_agreement(d0, d1),
    }

    specs = [
        ("P1_cs_s0", s0, "score_cs_s0", False, "replication check: P1 seed 0 (published Sharpe 1.676, DSR@183 0.999)"),
        ("P1_cs_s1", s1, "score_cs_s1", True, "NEW trial: P1 seed 1"),
        ("P1_cs_ens01", ens_cs, "score_ens", True, "NEW trial: P1 ensemble seeds {0,1}"),
        ("P3_v0_s1", v1, "score_v0_s1", False, "reference: P3 seed 1 (v0)"),
        ("P3_v0_ens01", ens_v0, "score_ens", False, "reference: P3 ensemble seeds {0,1} (v0)"),
    ]
    for h in H_LIST:
        for name, frame, col, counted, label in specs:
            rec = H.run(frame, col, "proj_beta_cls", h=h, q=args.q, cost_mult=args.cost_mult,
                        counted=counted and h == H_BASE, label=label)
            rec["counted"] = bool(counted and h == H_BASE)
            out["runs"][f"h{h}/{name}"] = rec
            print(f"h{h} {name:14s} SR {rec['sharpe']:+.3f} t {rec['t_hac']:+.2f} a_t {rec['t_alpha']:+.2f} "
                  f"hedge {rec['hedged_rolling_sharpe']:+.3f} beta {rec['beta']:+.3f} "
                  f"DSR {rec['dsr_counted'] or 0:.3f} turn {rec['turnover']:.2f} n {rec['n_periods']}"
                  f" ({time.time() - t0:.0f}s)", flush=True)

    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_cs_seed1.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str))

    print("\n| run | Sharpe | t_hac | ann% | vol% | maxDD% | turn | beta (t) | alpha t | hedged Sh | DSR@189 | IC | n |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, r in out["runs"].items():
        print(f"| {k} | {r['sharpe']:+.3f} | {r['t_hac']:+.2f} | {100 * r['ann_ret']:+.2f} | "
              f"{100 * r['ann_vol']:.2f} | {100 * r['maxdd']:+.2f} | {r['turnover']:.2f} | "
              f"{r['beta']:+.3f} ({r['t_beta']:+.2f}) | {r['t_alpha']:+.2f} | {r['hedged_rolling_sharpe']:+.3f} | "
              f"{r['dsr_counted'] or 0:.3f} | {r['ic']:+.4f} | {r['n_periods']} |")
    print("\nwrote", outp, f"({out['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
