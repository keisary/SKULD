"""W1d: final validation of P1_rank (lambdarank CS head) before declaring it "passe".

P1_rank (W1b, consolidated W1c): score = 0.5*(rank mu_rank h5 + rank mu_rank h20) per date,
EMA halflife 5 per code, weights proj_beta_cls q=0.15, universe 59 (spread_pre2016 <= 15 bps),
costs x1, harness exp_cs_seed1.Harness. Published seed-0 h5: Sharpe 2.2877, t_hac 6.44,
alpha t 6.26, hedged 2.291, turnover 0.309, folds 5/5 (docs/EXP_RANK_CONSOL.md).

What was still missing (docs/briefs/... W1d):
  (a) retrain the seed-0 lambdarank predictions into out/preds_rank_s0 if absent
      (sub-process scripts/exp_rank_cs.py --seed 0 --out-preds out/preds_rank_s0);
  (b) null permutation for P1_rank h5: shuffle the EMA score within each date (100 draws,
      seed_base 1000+i), rebuild proj_beta_cls weights q=0.15 on the same rebalance rows,
      universe and costs, recompute the net P&L -> null distribution of the Sharpe
      (mean, p95, max) vs observed 2.288. Method = robustness_portfolio_v2.Runner.run(perm_seed=...)
      (NOT evalp.permutation_null, which defaults to weight_mode="invvol" and applies no
      beta/class projection);
  (c) one-at-a-time sensitivity, pre-registered: q in {0.10, 0.20} and hl in {3, 10}
      (4 variants, h5 counted -> docs/TRIALS.md N 199 -> 203) via the exp_cs_seed1 Harness
      accounting (exp_rank_consol.eval_variant).

Writes reports/exp_rank_validate.json.
Usage:
  D:/SKULD/.venv/Scripts/python.exe scripts/exp_rank_validate.py --root D:/SKULD
  ... --skip-train   (reuse out/preds_rank_s0)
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

from skuld import evalp  # noqa: E402
from skuld.splits import FOLDS  # noqa: E402
import exp_rank_consol as C  # noqa: E402

CS1 = C.CS1
W5 = C.W5
_MOD = C._MOD

N_TRIALS = 203             # 199 (docs/TRIALS.md, after W1c) + 4 new trials (W1d sensitivity)
N_TRIALS_BEFORE = 199
SR_SD_EMP = 0.0454         # empirical cross-trial per-period SR sd (docs/TRIALS.md, h=5 family)
H_BASE = 5
Q_DEFAULT = 0.15
HL_DEFAULT = 5.0
SPREAD_FILTER = 15.0
COST_MULT = 1.0
N_PERMS = 100
PERM_SEED_BASE = 1000      # same convention as robustness_portfolio_v2.py (perm_seed = 1000 + i)
SENS_Q = (0.10, 0.20)
SENS_HL = (3.0, 10.0)
P1_RANK_H5_SHARPE_PUBLISHED = 2.2877  # reports/exp_rank_cs.json h5/P1_rank


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


# --------------------------------------------------------------------------- (a) predictions
def preds_complete(pred_root: Path) -> bool:
    n_folds = len(FOLDS["1d"])
    for h in (5, 20):
        d = pred_root / "1d" / f"h{h}"
        if len(list(d.glob("f*_s0.parquet"))) < n_folds:
            return False
    return True


def train_seed0(root: Path, pred_root: Path, n_jobs: int = 3) -> dict:
    """Re-train the seed-0 lambdarank predictions via scripts/exp_rank_cs.py (sub-process)."""
    nested = ROOT / "out" / "rank_validate_train_s0.json"
    nested.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts" / "exp_rank_cs.py"),
           "--root", str(root), "--seed", "0", "--out-preds", str(pred_root),
           "--skip-portfolio", "--out", str(nested), "--n-jobs", str(n_jobs)]
    t0 = time.time()
    print("[train]", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    print(res.stdout[-3000:], flush=True)
    if res.returncode != 0:
        print(res.stderr[-3000:], flush=True)
        raise RuntimeError(f"exp_rank_cs.py seed 0 failed rc={res.returncode}")
    fits = {}
    if nested.exists():
        fits = json.loads(nested.read_text()).get("rank_fits", {})
    return {"seed": 0, "pred_root": str(pred_root), "rc": res.returncode,
            "elapsed_s": round(time.time() - t0, 1),
            "best_iteration": {k: v.get("best_iteration") for k, v in fits.items()},
            "val_ndcg10": {k: v.get("val_ndcg10") for k, v in fits.items()},
            "n_test": {k: v.get("n_test") for k, v in fits.items()}}


# --------------------------------------------------------------------------- (b) null permutation
def _sharpe(pnl: pd.Series, h: int) -> float:
    sd = float(pnl.std(ddof=1))
    return float(pnl.mean() / sd * np.sqrt(252.0 / h)) if sd > 0 else float("nan")


def null_permutation(xr: pd.DataFrame, beta_df: pd.DataFrame, pret: pd.DataFrame, spreads: pd.Series,
                     q: float, n_perm: int, seed_base: int, h: int = H_BASE) -> dict:
    """Shuffle the EMA score within each date on the rebalance rows (universe already applied),
    rebuild proj_beta_cls weights + net P&L (same costs), recompute the Sharpe.
    Mirrors robustness_portfolio_v2.Runner.run(perm_seed=...) exactly."""
    def run_once(frame: pd.DataFrame) -> float:
        w = _MOD.weights_projected(frame, "score", beta_df, "proj_beta_cls", q=q)
        pnl, _det = evalp.run_weight_portfolio(w, pret, spreads=spreads, cost_mult=COST_MULT)
        return _sharpe(pnl, h)

    obs = run_once(xr)
    sharpes = []
    t0 = time.time()
    for i in range(int(n_perm)):
        rng = np.random.default_rng(seed_base + i)
        x = xr.copy()
        x["score"] = x.groupby("ts", observed=True)["score"].transform(lambda s: rng.permutation(s.to_numpy()))
        s = run_once(x)
        if np.isfinite(s):
            sharpes.append(float(s))
        if (i + 1) % 10 == 0:
            print(f"[null] {i + 1}/{n_perm} draws, last {s:+.3f}, elapsed {time.time() - t0:.0f}s", flush=True)
    arr = np.asarray(sharpes, dtype=float)
    out = {
        "n": int(arr.size), "perm_seed_base": int(seed_base),
        "mean": float(arr.mean()), "sd": float(arr.std(ddof=1)) if arr.size > 1 else None,
        "min": float(arr.min()), "p05": float(np.quantile(arr, 0.05)),
        "p95": float(np.quantile(arr, 0.95)), "max": float(arr.max()),
        "obs": float(obs), "frac_null_ge_obs": float((arr >= obs).mean()),
        "null_max_minus_obs": float(arr.max() - obs),
        "obs_above_null_max": bool(obs > arr.max()),
        "n_weight_dates": int(xr["ts"].nunique()), "n_weight_rows": int(len(xr)),
        "elapsed_s": round(time.time() - t0, 1),
        "sharpes": [round(float(v), 6) for v in arr],
    }
    return out


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD", help="shared data / reference predictions root")
    ap.add_argument("--preds-s0", default=None, help="rank preds seed 0 (default <ROOT>/out/preds_rank_s0)")
    ap.add_argument("--skip-train", action="store_true", help="reuse existing rank predictions")
    ap.add_argument("--n-jobs", type=int, default=3)
    ap.add_argument("--perms", type=int, default=N_PERMS)
    ap.add_argument("--seed-base", type=int, default=PERM_SEED_BASE)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.root)
    p0 = Path(args.preds_s0) if args.preds_s0 else ROOT / "out" / "preds_rank_s0"
    spread_file = root / "data" / "spreads_pre2016.csv"
    sp = pd.read_csv(spread_file)
    spreads = sp.set_index("code")["spread_bps_med"].astype(float)
    u = sp.loc[sp["spread_bps_med"] <= SPREAD_FILTER]
    codes = sorted(u["code"].unique())
    panel_dir = root / "data" / "panel" / "1d"

    setattr(C, "N_TRIALS", N_TRIALS)
    C.SR_SD_EMP = SR_SD_EMP
    setattr(CS1, "N_TRIALS", N_TRIALS)
    CS1.SR_SD_EMP = SR_SD_EMP

    train: dict = {"preds_present_before": preds_complete(p0)}
    if not args.skip_train and not train["preds_present_before"]:
        train["run"] = train_seed0(root, p0, n_jobs=args.n_jobs)
    train["preds_complete_after"] = preds_complete(p0)
    if not train["preds_complete_after"]:
        raise FileNotFoundError(f"rank predictions seed 0 incomplete under {p0}")

    d0 = C.add_raw(C.build_frame(p0, 0))
    s0_b5 = C.with_ema(d0, "raw_rank", "rank_s0", HL_DEFAULT)
    print(f"frame seed0 {len(d0)} rows | codes {d0['code'].nunique()} | universe {len(codes)} "
          f"({time.time() - t0:.0f}s)", flush=True)

    H = CS1.Harness(root, codes, spreads, panel_dir)

    # replication of the published number through the exact harness path
    base = H.run(s0_b5, "score_rank_s0", "proj_beta_cls", h=H_BASE, q=Q_DEFAULT, cost_mult=COST_MULT,
                 counted=False, label="replication check P1_rank seed 0 h5")
    diff_pub = abs(float(base["sharpe"]) - P1_RANK_H5_SHARPE_PUBLISHED)
    print(f"[REPLICA] P1_rank s0 h5 sharpe={base['sharpe']:.6f} diff_pub={diff_pub:.2e} "
          f"t_hac {base['t_hac']:+.2f} a_t {base['t_alpha']:+.2f} hedge {base['hedged_rolling_sharpe']:+.3f} "
          f"turn {base['turnover']:.2f} folds {sum(1 for v in (base.get('fold_sharpe') or {}).values() if v and v > 0)}/5",
          flush=True)

    # ---- (b) null permutation on the P1_rank h5 score (EMA_5, same rebalance rows / weights / costs)
    xr, beta_df, pret = W5.prep(H, s0_b5, "score_rank_s0", H_BASE)
    null = null_permutation(xr, beta_df, pret, spreads, Q_DEFAULT, args.perms, args.seed_base, h=H_BASE)
    null["replication_abs_diff"] = abs(null["obs"] - float(base["sharpe"]))
    print(f"[NULL] n {null['n']} mean {null['mean']:+.3f} sd {null['sd']:+.3f} p95 {null['p95']:+.3f} "
          f"max {null['max']:+.3f} | obs {null['obs']:+.3f} | above_null_max {null['obs_above_null_max']} "
          f"({null['elapsed_s']:.0f}s)", flush=True)

    # ---- (c) sensitivity: q in {0.10, 0.20}, hl in {3, 10} (h=5, counted)
    sens: dict = {}
    specs = []
    for q in SENS_Q:
        specs.append((f"q={q:g}", s0_b5, "score_rank_s0", q, HL_DEFAULT))
    for hl in SENS_HL:
        col = f"score_rank_hl{hl:g}"
        frame = C.with_ema(d0, "raw_rank", f"rank_hl{hl:g}", hl)
        specs.append((f"hl={hl:g}", frame, col, Q_DEFAULT, hl))
    for key, frame, col, q, hl in specs:
        rec, pnl = C.eval_variant(H, frame, col, H_BASE, q, 0.20, COST_MULT, True,
                                  f"NEW trial (W1d sensitivity {key}, h5 counted)", key)
        rec["sensitivity_param"] = key
        rec["hl_effective"] = hl
        rec["delta_sharpe_vs_base"] = float(rec["sharpe"]) - float(base["sharpe"])
        sens[key] = rec
        print(f"[SENS] {key:8s} SR {rec['sharpe']:+.3f} t {rec['t_hac']:+.2f} a_t {rec['t_alpha']:+.2f} "
              f"hedge {rec['hedged_rolling_sharpe']:+.3f} turn {rec['turnover']:.2f} "
              f"DSR@203 {rec['dsr_counted'] or 0:.3f} folds {rec['folds_pos']}/5 pass {rec['pass']} "
              f"({time.time() - t0:.0f}s)", flush=True)
    n_above_2 = int(sum(1 for r in sens.values() if float(r["sharpe"]) > 2.0))
    n_pass = int(sum(1 for r in sens.values() if r.get("pass")))
    summary = {
        "base_sharpe_h5": float(base["sharpe"]), "published_sharpe_h5": P1_RANK_H5_SHARPE_PUBLISHED,
        "null_max": null["max"], "null_p95": null["p95"], "null_mean": null["mean"],
        "obs_above_null_max": null["obs_above_null_max"],
        "n_sens_variants": len(sens), "n_sens_above_2": n_above_2, "n_sens_pass": n_pass,
        "sens_sharpes": {k: float(r["sharpe"]) for k, r in sens.items()},
        "sens_min_sharpe": float(min(r["sharpe"] for r in sens.values())),
    }

    out = {
        "meta": {
            "experiment": "W1d: final validation of P1_rank — null permutation (100 draws) + "
                          "sensitivity q in {0.10, 0.20} and hl in {3, 10}",
            "root": str(root), "worktree": str(ROOT), "git_commit": git_commit(),
            "h_base_counted": H_BASE, "q": Q_DEFAULT, "hl": HL_DEFAULT,
            "spread_file": str(spread_file), "spread_filter": SPREAD_FILTER,
            "cost_mult": COST_MULT, "universe_n": len(codes),
            "n_trials": N_TRIALS, "n_trials_before": N_TRIALS_BEFORE, "sr_sd_emp": SR_SD_EMP,
            "counted_trials": [f"sensitivity {k} (h5)" for k in ("q=0.1", "q=0.2", "hl=3", "hl=10")],
            "pass_criterion": "alpha t_hac > 2 AND hedged rolling Sharpe > 0.5",
            "definitions": {
                "P1_rank": "0.5*(rank mu_rank h5 + rank mu_rank h20) per date, EMA_5 per code, "
                           "proj_beta_cls q=0.15, universe 59, costs x1",
                "null": "shuffle the EMA score within each date on the rebalance rows of the universe, "
                        "rebuild proj_beta_cls weights q=0.15, same costs x1, net P&L Sharpe "
                        "(method of scripts/robustness_portfolio_v2.py Runner.run(perm_seed=1000+i); "
                        "evalp.permutation_null is NOT used: its default weight_mode=invvol applies "
                        "no beta/class projection)",
                "sensitivity": "one-at-a-time around base (h5, q=0.15, hl=5): q in {0.10, 0.20} with hl=5; "
                               "hl in {3, 10} with q=0.15; accounting = exp_rank_consol.eval_variant "
                               "(same Harness, proj_beta_cls, universe 59, costs x1)",
            },
            "inputs": {"rank_preds_s0": str(p0), "panel": str(panel_dir)},
        },
        "train": train,
        "replication": {
            "expected_sharpe_h5": P1_RANK_H5_SHARPE_PUBLISHED, "abs_diff": float(diff_pub),
            "ok": bool(diff_pub < 0.01), "harness_run": base,
        },
        "null": {"h5/P1_rank": null},
        "sensitivity": sens,
        "summary": summary,
        "_elapsed_s": round(time.time() - t0, 1),
    }
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_rank_validate.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str))

    print("\n| variante | Sharpe | t_hac | alpha t | couvert | DSR@203 | turn | folds + | delta vs base |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(f"| base P1_rank h5 | {base['sharpe']:+.3f} | {base['t_hac']:+.2f} | {base['t_alpha']:+.2f} | "
          f"{base['hedged_rolling_sharpe']:+.3f} | – | {base['turnover']:.2f} | "
          f"{sum(1 for v in (base.get('fold_sharpe') or {}).values() if v and v > 0)}/5 | – |")
    for k, r in sens.items():
        print(f"| {k} | {r['sharpe']:+.3f} | {r['t_hac']:+.2f} | {r['t_alpha']:+.2f} | "
              f"{r['hedged_rolling_sharpe']:+.3f} | {r['dsr_counted'] or 0:.3f} | {r['turnover']:.2f} | "
              f"{r['folds_pos']}/5 | {r['delta_sharpe_vs_base']:+.3f} |")
    print(f"\nnull: mean {null['mean']:+.3f} p95 {null['p95']:+.3f} max {null['max']:+.3f} vs obs "
          f"{null['obs']:+.3f} | variants > 2: {n_above_2}/{len(sens)} | pass: {n_pass}/{len(sens)}")
    print("wrote", outp, f"({out['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
