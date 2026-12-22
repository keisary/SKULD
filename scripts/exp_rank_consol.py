"""W1c: consolidation of P1_rank (lambdarank CS head, W1b) before adoption (wt/w1c-consol).

P1_rank: score = 0.5*(rank mu_rank h5 + rank mu_rank h20) per date, EMA halflife 5 per code,
weights proj_beta_cls (q=0.15), universe 59 (spread_pre2016 <= 15 bps), costs x1, harness =
exp_cs_seed1.Harness. Published seed-0 number (reports/exp_rank_cs.json, h5/P1_rank): Sharpe
2.2877, t_hac 6.44, alpha t 6.26, hedged 2.291, turnover 0.309, folds 5/5.

Runs (h5 counted, h20 reported but not recounted, same convention as W5a / wave C):
  (a) retrain the lambdarank predictions for seed 0 and seed 1 by sub-process
      (`scripts/exp_rank_cs.py --root ... --seed S --out-preds ... --skip-portfolio
      --out out/rank_train_sS.json`; the nested JSON goes to out/, never to reports/);
  (b) evaluate P1_rank seed 0 (replication of 2.288), P1_rank seed 1 (NEW trial #1),
      ensemble {0,1} = EMA_5(0.5*(raw_s0 + raw_s1)) (NEW trial #2),
      V1 hysteresis q_hold=0.20 on the rank score seed 0 (NEW trial #3);
  (c) cost stress x2 / x3 on P1_rank seed 0 (h5 and h20, not counted);
  (d) White Reality Check + Hansen SPA on the per-period P&L series of P1_rank h5 vs the passive
      EW benchmark (evalp.ew_benchmark) and vs zero (B=2000, block=13, seed=0).

N_TRIALS = 196 + 3 = 199 (docs/TRIALS.md).

Writes reports/exp_rank_consol.json.
Usage:
  D:/SKULD/.venv/Scripts/python.exe scripts/exp_rank_consol.py --root D:/SKULD
  ... --skip-train   (reuse out/preds_rank_s0 / s1)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from skuld import evalp, multiple_testing as mt  # noqa: E402
import exp_cs_seed1 as CS1  # noqa: E402
import exp_portfolio_w5 as W5  # noqa: E402

_MOD = CS1._MOD  # exp_portfolio_v2: weights_projected, weight_diagnostics

N_TRIALS = 199             # 196 (docs/TRIALS.md, after W1b) + 3 new trials (W1c)
N_TRIALS_BEFORE = 196
SR_SD_EMP = 0.0454         # empirical cross-trial per-period SR sd (docs/TRIALS.md, h=5 family)
H_BASE = 5
H_LIST = (5, 20)
Q_DEFAULT = 0.15
Q_HOLD_DEFAULT = 0.20
HL_DEFAULT = 5.0
SEEDS = (0, 1)
COSTS_STRESS = (2.0, 3.0)
B_DEFAULT = 2000
BLOCK_DEFAULT = 13
P1_RANK_H5_SHARPE_PUBLISHED = 2.2877  # reports/exp_rank_cs.json h5/P1_rank (exact 2.287738...)


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


# --------------------------------------------------------------------------- training
def train_seed(root: Path, seed: int, pred_root: Path, n_jobs: int = 3) -> dict:
    """Re-train the lambdarank predictions of one seed via scripts/exp_rank_cs.py."""
    nested = ROOT / "out" / f"rank_train_s{seed}.json"
    nested.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts" / "exp_rank_cs.py"),
           "--root", str(root), "--seed", str(seed), "--out-preds", str(pred_root),
           "--skip-portfolio", "--out", str(nested), "--n-jobs", str(n_jobs)]
    t0 = time.time()
    print("[train]", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    print(res.stdout[-4000:], flush=True)
    if res.returncode != 0:
        print(res.stderr[-4000:], flush=True)
        raise RuntimeError(f"exp_rank_cs.py seed {seed} failed rc={res.returncode}")
    fits = {}
    if nested.exists():
        nj = json.loads(nested.read_text())
        fits = nj.get("rank_fits", {})
    return {"seed": seed, "pred_root": str(pred_root), "rc": res.returncode,
            "elapsed_s": round(time.time() - t0, 1),
            "best_iteration": {k: v.get("best_iteration") for k, v in fits.items()},
            "val_ndcg10": {k: v.get("val_ndcg10") for k, v in fits.items()},
            "n_train_full": {k: v.get("n_train_full") for k, v in fits.items()}}


# --------------------------------------------------------------------------- frames
def load_rank_preds(pred_root: Path, h: int, seed: int) -> pd.DataFrame:
    files = sorted((pred_root / "1d" / f"h{h}").glob(f"f*_s{seed}.parquet"))
    if not files:
        raise FileNotFoundError(f"no rank preds h{h} seed {seed} under {pred_root}")
    frames = []
    for f in files:
        d = pd.read_parquet(f, columns=["ts", "code", "cls", "ix", "r_h", "scale", "mu_rank"])
        d["fold"] = f.stem.split("_s")[0]
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["ts"] = pd.to_datetime(d["ts"], utc=True).dt.as_unit("ns")
    return d


def build_frame(pred_root: Path, seed: int) -> pd.DataFrame:
    """Wide daily frame for one seed: meta (cls, ix, scale from h5) + mu_rank h5/h20."""
    r5 = load_rank_preds(pred_root, 5, seed).rename(columns={"mu_rank": "m5"})
    r20 = load_rank_preds(pred_root, 20, seed)[["ts", "code", "mu_rank"]].rename(columns={"mu_rank": "m20"})
    d = r5.merge(r20, on=["ts", "code"], how="inner")
    d = d.drop_duplicates(["ts", "code"], keep="last")
    return d.sort_values(["code", "ts"]).reset_index(drop=True)


def add_raw(d: pd.DataFrame) -> pd.DataFrame:
    """raw_rank = 0.5*(rank_pct(m5) + rank_pct(m20)) - 0.5 per date (same as exp_rank_cs)."""
    by = d.groupby("ts", observed=True)
    r = lambda col: by[col].rank(pct=True) - 0.5  # noqa: E731
    d["raw_rank"] = (0.5 * (r("m5") + r("m20"))).astype("float64")
    return d


def with_ema(d: pd.DataFrame, raw_col: str, name: str, hl: float) -> pd.DataFrame:
    d = d.copy()
    d[f"score_{name}"] = evalp.ema_by_code(d, raw_col, hl)
    return d


def ensemble_frame(d0: pd.DataFrame, d1: pd.DataFrame, raw_col: str, hl: float) -> tuple[pd.DataFrame, dict]:
    keys = ["ts", "code"]
    e = d0[["ts", "code", "cls", "ix", "scale", raw_col]].rename(columns={raw_col: "a"}).merge(
        d1[["ts", "code", raw_col]].rename(columns={raw_col: "b"}), on=keys, how="inner")
    e[f"{raw_col}_ens"] = 0.5 * (e["a"] + e["b"])
    e["score_ens"] = evalp.ema_by_code(e, f"{raw_col}_ens", hl)
    info = {"n_rows_s0": int(len(d0)), "n_rows_s1": int(len(d1)), "n_rows_inner": int(len(e)),
            "n_dates": int(e["ts"].nunique()), "n_codes": int(e["code"].nunique()),
            "raw_spearman_seeds": float(e["a"].corr(e["b"], method="spearman"))}
    e = e.sort_values(["code", "ts"]).reset_index(drop=True)
    return e, info


def seed_agreement(d0: pd.DataFrame, d1: pd.DataFrame) -> dict:
    """Per-date Spearman of the raw composite rank score across seeds + per-horizon check."""
    m = d0[["ts", "code", "raw_rank", "m5", "m20"]].merge(
        d1[["ts", "code", "raw_rank", "m5", "m20"]], on=["ts", "code"], how="inner",
        suffixes=("_s0", "_s1"))
    out = {"n_rows": int(len(m)), "n_dates": int(m["ts"].nunique())}
    for name in ("raw_rank", "m5", "m20"):
        arr = []
        for _ts, g in m.groupby("ts", sort=True, observed=True):
            if len(g) < 5:
                continue
            c = g[f"{name}_s0"].rank().corr(g[f"{name}_s1"].rank())
            if np.isfinite(c):
                arr.append(float(c))
        a = np.asarray(arr, dtype=float)
        out[name] = {"n_dates": int(a.size), "mean_spearman": float(a.mean()),
                     "p05_spearman": float(np.quantile(a, 0.05))}
    return out


# --------------------------------------------------------------------------- evaluation
def eval_variant(H: CS1.Harness, d: pd.DataFrame, score_col: str, h: int, q: float, q_hold: float,
                 cost_mult: float, counted: bool, label: str, variant: str,
                 hyst: bool = False) -> tuple[dict, pd.Series]:
    """Verbatim accounting of CS1.Harness.run, with explicit weights (V1 hysteresis option) and
    the net per-period P&L series returned for the multiplicity tests."""
    x = d[d["code"].isin(H.codes)].copy()
    x["score"] = x[score_col]
    x = x[np.isfinite(x["score"].to_numpy(dtype=float))].copy()
    dts = evalp.weekday_dates(x["ts"])
    reb, pret = H.pret(h, dts)
    xr = x[x["ts"].isin(set(reb))].copy()
    beta_df = H.betas(h, dts)
    extra: dict = {}
    if hyst:
        w, hdiag = W5.weights_projected_hyst(xr, "score", beta_df, q=q, q_hold=q_hold)
        extra["hyst_diag"] = hdiag
    else:
        w = _MOD.weights_projected(xr, "score", beta_df, "proj_beta_cls", q=q)
    pnl, detail = evalp.run_weight_portfolio(w, pret, spreads=H.spreads, cost_mult=cost_mult)
    stats = evalp.summarize(pnl, detail, h=h, n_trials=N_TRIALS if counted else None,
                            sr_sd=SR_SD_EMP if counted else None)
    bpnl, _ = evalp.ew_benchmark(xr[["ts", "code"]], pret, spreads=H.spreads, cost_mult=cost_mult)
    diag = evalp.regression_diagnostics(pnl, bpnl, h=h)
    hr = diag.get("hedged_rolling", {})
    cls_map = x.drop_duplicates("code").set_index("code")["cls"].to_dict()
    wd = _MOD.weight_diagnostics(w, beta_df, cls_map)
    maxw = w.assign(aw=w["w"].abs()).groupby("ts")["aw"].max()
    merged = xr[["ts", "code", "score"]].merge(pret[["ts", "code", "ret"]], on=["ts", "code"], how="inner")
    ic = evalp.ic_daily(merged, score_col="score", ret_col="ret", lag=0)
    folds = stats.get("fold_sharpe") or {}
    rec = {
        "label": label, "variant": variant, "score_col": score_col, "h": h, "q": q,
        "q_hold": q_hold if hyst else None, "cost_mult": cost_mult, "counted": bool(counted),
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
        "n_periods": stats.get("n_periods"), "fold_sharpe": folds,
        "folds_pos": int(sum(1 for v in folds.values() if v is not None and v > 0)), "yearly": stats.get("yearly"),
        "n_weight_dates": int(w["ts"].nunique()), "n_weight_rows": int(len(w)),
        "weight_diag": wd, "median_max_abs_w": float(maxw.median()),
        "p99_max_abs_w": float(maxw.quantile(0.99)), "max_max_abs_w": float(maxw.max()),
        "pass": bool((diag.get("t_alpha") or 0.0) > 2 and (hr.get("sharpe") or -9.0) > 0.5) if counted else None,
    }
    rec.update(extra)
    return rec, pnl


def multiplicity(pnl: pd.Series, bench: pd.Series, B: int, block: int, seed: int, h: int = 5) -> dict:
    idx = pnl.index.intersection(bench.index)
    p = pnl.reindex(idx).to_numpy(dtype=float)
    b = bench.reindex(idx).to_numpy(dtype=float)
    bst = evalp.summarize(bench.reindex(idx), h=h)
    ex = p - b
    out: dict = {"n_periods": int(len(idx)), "mean_pnl": float(p.mean()), "sd_pnl": float(p.std(ddof=1)),
                 "mean_bench": float(b.mean()),
                 "excess_mean": float(ex.mean()), "excess_t_naive": float(ex.mean() / (ex.std(ddof=1) / np.sqrt(len(idx)))),
                 "bench_stats": {"sharpe": bst.get("sharpe"), "t_hac": bst.get("t_hac"),
                                 "ann_ret": bst.get("ann_ret"), "ann_vol": bst.get("ann_vol")}}
    for label, bench_arr in (("vs_ew", b), ("vs_zero", None)):
        rc = mt.reality_check(p, benchmark=bench_arr, block=block, B=B, seed=seed)
        spa = mt.spa_test(p, benchmark=bench_arr, block=block, B=B, seed=seed)
        out[label] = {"reality_check": rc, "spa_test": spa}
        print(f"[{label}] RC stat {rc['stat']:+.3f} p {rc['p']:.4f} | SPA stat {spa['stat']:.3f} "
              f"p_cons {spa['p_consistent']:.4f} p_upper {spa['p_upper']:.4f} "
              f"p_lower {spa['p_lower']:.4f} ({len(idx)} periods)", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD", help="shared data / reference predictions root")
    ap.add_argument("--preds-s0", default=None, help="rank preds seed 0 (default <ROOT>/out/preds_rank_s0)")
    ap.add_argument("--preds-s1", default=None, help="rank preds seed 1 (default <ROOT>/out/preds_rank_s1)")
    ap.add_argument("--skip-train", action="store_true", help="reuse existing rank predictions")
    ap.add_argument("--n-jobs", type=int, default=3)
    ap.add_argument("--q", type=float, default=Q_DEFAULT)
    ap.add_argument("--q-hold", type=float, default=Q_HOLD_DEFAULT)
    ap.add_argument("--hl", type=float, default=HL_DEFAULT)
    ap.add_argument("--spread-filter", type=float, default=15.0)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--block", type=int, default=BLOCK_DEFAULT)
    ap.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed for RC/SPA")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.root)
    p0 = Path(args.preds_s0) if args.preds_s0 else ROOT / "out" / "preds_rank_s0"
    p1 = Path(args.preds_s1) if args.preds_s1 else ROOT / "out" / "preds_rank_s1"
    spread_file = root / "data" / "spreads_pre2016.csv"
    sp = pd.read_csv(spread_file)
    spreads = sp.set_index("code")["spread_bps_med"].astype(float)
    u = sp.loc[sp["spread_bps_med"] <= args.spread_filter]
    codes = sorted(u["code"].unique())
    panel_dir = root / "data" / "panel" / "1d"

    train: dict = {}
    if not args.skip_train:
        train["s0"] = train_seed(root, 0, p0, n_jobs=args.n_jobs)
        train["s1"] = train_seed(root, 1, p1, n_jobs=args.n_jobs)

    d0 = add_raw(build_frame(p0, 0))
    d1 = add_raw(build_frame(p1, 1))
    print(f"frame seed0 {len(d0)} rows | seed1 {len(d1)} rows | codes {d0['code'].nunique()}/{d1['code'].nunique()}"
          f" | universe {len(codes)} ({time.time() - t0:.0f}s)", flush=True)

    s0 = with_ema(d0, "raw_rank", "rank_s0", args.hl)
    s1 = with_ema(d1, "raw_rank", "rank_s1", args.hl)
    ens, ens_info = ensemble_frame(d0, d1, "raw_rank", args.hl)
    print(f"ensemble {ens_info} ({time.time() - t0:.0f}s)", flush=True)

    H = CS1.Harness(root, codes, spreads, panel_dir)
    out: dict = {
        "meta": {
            "experiment": "W1c: consolidation of P1_rank (lambdarank CS head) — seed 1, ensemble {0,1}, "
                          "V1 hysteresis on rank score, cost stress x2/x3, RC/SPA",
            "root": str(root), "worktree": str(ROOT), "git_commit": git_commit(),
            "seeds": list(SEEDS), "h_list": list(H_LIST), "h_base_counted": H_BASE,
            "q": args.q, "q_hold": args.q_hold, "hl": args.hl,
            "spread_file": str(spread_file), "spread_filter": args.spread_filter,
            "cost_mult_base": 1.0, "costs_stress": list(COSTS_STRESS), "universe_n": len(codes),
            "n_trials": N_TRIALS, "n_trials_before": N_TRIALS_BEFORE, "sr_sd_emp": SR_SD_EMP,
            "counted_trials": ["P1_rank_seed1 (h5)", "P1_rank_ens01 (h5)", "V1_hyst_rank (h5)"],
            "pass_criterion": "alpha t_hac > 2 AND hedged rolling Sharpe > 0.5",
            "definitions": {
                "P1_rank": "0.5*(rank mu_rank h5 + rank mu_rank h20) per date, EMA_5 per code, "
                           "proj_beta_cls q=0.15, universe 59, costs x1",
                "ens01": "raw_ens = 0.5*(raw_rank_s0 + raw_rank_s1) on inner-joined (ts, code), "
                         "score_ens = EMA_5(raw_ens) per code, same weights",
                "V1_hyst": f"hysteresis on the rank score seed 0: enter top/bottom q={args.q}, keep "
                           f"while inside top/bottom q_hold={args.q_hold}; inv-vol legs + "
                           f"{{1, beta, class}} projection",
            },
            "multiplicity": {"tests": ["White Reality Check", "Hansen SPA"], "benchmarks": ["ew", "zero"],
                             "B": args.B, "block": args.block, "seed": args.seed,
                             "series": "net per-period P&L of P1_rank seed 0 h5 (costs x1)"},
            "inputs": {"rank_preds_s0": str(p0), "rank_preds_s1": str(p1), "panel": str(panel_dir)},
            "row_counts": {"seed0": int(len(d0)), "seed1": int(len(d1)), "ensemble": int(len(ens))},
            "ensemble_info": ens_info,
        },
        "train": train,
        "seed_agreement": seed_agreement(d0, d1),
        "runs": {},
        "stress": {},
        "multiplicity": {},
    }

    specs = [
        ("P1_rank_s0", s0, "score_rank_s0", False, "replication check: P1_rank seed 0 (published Sharpe 2.288)", False),
        ("P1_rank_s1", s1, "score_rank_s1", True, "NEW trial #1: P1_rank seed 1", False),
        ("P1_rank_ens01", ens, "score_ens", True, "NEW trial #2: P1_rank ensemble seeds {0,1}", False),
        ("V1_hyst_rank", s0, "score_rank_s0", True, "NEW trial #3: V1 hysteresis q_hold=0.20 on rank score seed 0", True),
    ]
    pnl_store: dict = {}
    # harness reference for the replication check (exact CS1.Harness.run path)
    ref_h5 = H.run(s0, "score_rank_s0", "proj_beta_cls", h=H_BASE, q=args.q, cost_mult=1.0,
                   counted=False, label="harness reference P1_rank s0 h5")
    for h in H_LIST:
        counted_h = h == H_BASE
        for name, frame, col, counted, label, hyst in specs:
            rec, pnl = eval_variant(H, frame, col, h, args.q, args.q_hold, 1.0,
                                    counted and counted_h, label, name, hyst=hyst)
            out["runs"][f"h{h}/{name}"] = rec
            if h == H_BASE:
                pnl_store[name] = pnl
            print(f"h{h} {name:14s} SR {rec['sharpe']:+.3f} t {rec['t_hac']:+.2f} a_t {rec['t_alpha']:+.2f} "
                  f"hedge {'n/a' if rec['hedged_rolling_sharpe'] is None else format(rec['hedged_rolling_sharpe'], '+.3f')} "
                  f"turn {rec['turnover']:.2f} DSR {rec['dsr_counted'] or 0:.3f} folds {rec['folds_pos']}/5 "
                  f"n {rec['n_periods']} ({time.time() - t0:.0f}s)", flush=True)

    # replication check vs the published W1b number and vs the harness path
    rec_s0 = out["runs"][f"h{H_BASE}/P1_rank_s0"]
    diff_pub = abs(float(rec_s0["sharpe"]) - P1_RANK_H5_SHARPE_PUBLISHED)
    diff_h = abs(float(rec_s0["sharpe"]) - float(ref_h5["sharpe"]))
    out["meta"]["replication_check"] = {
        "expected_sharpe_h5": P1_RANK_H5_SHARPE_PUBLISHED, "abs_diff": diff_pub, "ok": bool(diff_pub < 0.01),
        "harness_run_sharpe": ref_h5["sharpe"], "abs_diff_vs_harness_run": diff_h,
        "harness_path_identical": bool(diff_h < 1e-9),
    }
    print(f"[REPLICA] P1_rank_s0 h5 sharpe={rec_s0['sharpe']:.6f} diff_pub={diff_pub:.6f} "
          f"diff_harness={diff_h:.2e} ok={diff_pub < 0.01}", flush=True)

    # ---- (c) cost stress x2 / x3 on P1_rank seed 0
    for h in H_LIST:
        base = out["runs"][f"h{h}/P1_rank_s0"]
        out["stress"][f"h{h}/cost_x1"] = {"cost_mult": 1.0, "sharpe": base["sharpe"], "t_hac": base["t_hac"],
                                           "t_alpha": base["t_alpha"], "turnover": base["turnover"],
                                           "cost_per_period": base["cost_per_period"],
                                           "ann_ret": base["ann_ret"], "maxdd": base["maxdd"],
                                           "hedged_rolling_sharpe": base["hedged_rolling_sharpe"],
                                           "folds_pos": base["folds_pos"]}
        for cm in COSTS_STRESS:
            rec, _pnl = eval_variant(H, s0, "score_rank_s0", h, args.q, args.q_hold, cm, False,
                                      f"stress costs x{cm:g} P1_rank seed 0", f"cost_x{cm:g}")
            key = f"h{h}/cost_x{cm:g}"
            out["stress"][key] = {"cost_mult": cm, "sharpe": rec["sharpe"], "t_hac": rec["t_hac"],
                                  "t_alpha": rec["t_alpha"], "turnover": rec["turnover"],
                                  "cost_per_period": rec["cost_per_period"], "ann_ret": rec["ann_ret"],
                                  "maxdd": rec["maxdd"], "hedged_rolling_sharpe": rec["hedged_rolling_sharpe"],
                                  "folds_pos": rec["folds_pos"], "n_periods": rec["n_periods"]}
            print(f"stress h{h} x{cm:g} SR {rec['sharpe']:+.3f} t {rec['t_hac']:+.2f} a_t {rec['t_alpha']:+.2f} "
                  f"hedge {rec['hedged_rolling_sharpe']:+.3f} ann {100 * rec['ann_ret']:+.2f}% "
                  f"cost/p {rec['cost_per_period']:.5f} ({time.time() - t0:.0f}s)", flush=True)

    # ---- (d) SPA / Reality Check on the P1_rank h5 net P&L series
    xr, beta_df, pret = W5.prep(H, s0, "score_rank_s0", H_BASE)
    w = _MOD.weights_projected(xr, "score", beta_df, "proj_beta_cls", q=args.q)
    pnl, _det = evalp.run_weight_portfolio(w, pret, spreads=H.spreads, cost_mult=1.0)
    bench, _bdet = evalp.ew_benchmark(xr[["ts", "code"]], pret, spreads=H.spreads, cost_mult=1.0)
    same = float(np.max(np.abs(pnl.sort_index().to_numpy() - pnl_store["P1_rank_s0"].sort_index().to_numpy())))
    out["multiplicity"] = multiplicity(pnl, bench, args.B, args.block, args.seed, h=H_BASE)
    out["multiplicity"]["pnl_series_matches_harness_path_max_abs_diff"] = same

    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_rank_consol.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str))

    print("\n| run | h | Sharpe | t_hac | alpha t | couvert | DSR@199 | turn | folds+ | ann% |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, r in out["runs"].items():
        print(f"| {k} | {r['h']} | {r['sharpe']:+.3f} | {r['t_hac']:+.2f} | {r['t_alpha']:+.2f} | "
              f"{'n/a' if r['hedged_rolling_sharpe'] is None else format(r['hedged_rolling_sharpe'], '+.3f')} | "
              f"{r['dsr_counted'] or 0:.3f} | {r['turnover']:.2f} | {r['folds_pos']}/5 | {100 * r['ann_ret']:+.2f} |")
    print("\nwrote", outp, f"({out['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
