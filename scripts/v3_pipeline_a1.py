"""SKULD v3 — Phase 2.5: approach A1 pipeline (one command, steps A -> F) + gates + trial count.

A. data check      : 31-code v3 panel, folds FOLDS_1D_V3, 54 FEATURES_V3, rebalance grid
B. 2.1 rank head   : scripts/exp_v3_rank.py            (lambdarank ES, MSE control, fix300)
C. 2.2 specialists : scripts/exp_v3_specialists.py     (fx/index/metal + global + combos)
D. 2.3 directional : scripts/exp_v3_dir.py             (binary head, AUC/Brier/ECE)
E. 2.4 distribution: scripts/exp_v3_dist.py            (t(nu)*s*sigma_combo, GARCH recal, envelope)
F. gates + verdict : PASS/FAIL per pre-registered criterion, every evaluated head in one table,
                     N counted = 12, the full trial list.

Diagnostics (no new trial): IC of the 4 naive baselines at the same rebalance dates (computed from
the panel columns exactly like scripts/baselines_v3.py), and IC by class of the 2.1/2.2 scores.

By default the pipeline RETRAINS everything (rank ~2 min, specialists ~9 min, dir ~1.5 min, dist
~1 min, evaluations ~8 min). With --skip-train it reuses out/preds_v3_{rank,spec,dir}_s0 and only
re-runs the evaluations (the predictions were produced by the same scripts, same seed).

Writes reports/v3_pipeline_a1.json (and refreshes reports/exp_v3_{rank,specialists,dir,dist}.json
with the final trial count).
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v3a1_common as C  # noqa: E402
import exp_v3_dir  # noqa: E402
import exp_v3_dist  # noqa: E402
import exp_v3_rank  # noqa: E402
import exp_v3_specialists  # noqa: E402
from skuld.features_v3 import FEATURES_V3, WARMUP_V3  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402

warnings.filterwarnings("ignore")

H = C.H
REPORTS = ROOT / "reports"

# Every variant evaluated on the v3 harness in this approach (publication order).
TRIALS = [
    ("rank/lambdarank_h20", "2.1", "LGBMRanker lambdarank K=5 ndcg@10 early stop, h=20, score mu_rank"),
    ("rank/mse_control_h20", "2.1", "LGBMRegressor MSE on z_h20_cs, same X/params/folds, score mu_mse"),
    ("rank/lambdarank_h20_fix300", "2.1", "same ranker, fixed 300 trees, no early stopping (diagnostic, chosen on val)"),
    ("spec/fx_h20", "2.2", "LGBMRegressor on fx rows only (12 names), min_names=5"),
    ("spec/index_h20", "2.2", "LGBMRegressor on index rows only (12 names), min_names=5"),
    ("spec/metal_h20", "2.2", "LGBMRegressor on metal rows only (7 names), min_names=5"),
    ("spec/pooled_h20", "2.2", "mixture of experts: each name scored by its class specialist (raw z prediction), 31 names"),
    ("spec/combination_eq_h20", "2.2", "G + S_cls (equal-weight mean of global rank and within-class specialist rank)"),
    ("spec/combination_nnls_h20", "2.2", "NNLS of the centred rank of z_h20_cs on (G, S_cls) fitted on OOF predictions"),
    ("spec/combination_ridge_z_f1_smoke", "2.2", "unconstrained ridge on z with the same OOF design, evaluated on fold f1 only, "
                                                  "rejected before the full evaluation (negative global weight) - counted conservatively"),
    ("dir/binary_h20", "2.3", "LGBMClassifier on sign(r_h20), Platt calibrated + simple portfolio rule p_cal-0.5"),
    ("dist/t_nu_s_sigma_combo_rf_h20", "2.4", "t(nu)*s*sigma_combo, (nu,s) roll-forward on the previous calendar year"),
    ("dist/envelope_M_A_sigma_combo_rf_h20", "2.4", "empirical quantiles of M/sigma_combo, A/sigma_combo roll-forward"),
]
N_TRIALS = len(TRIALS)


class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _base_ns(args, out: Path, n_trials: int) -> _NS:
    return _NS(skip_train=bool(args.skip_train), folds=None, out_preds=None, out=str(out),
               seed=C.SEED, n_jobs=C.N_JOBS, n_perm=int(args.n_perm), n_trials=int(n_trials))


# --------------------------------------------------------------------------------------- A: data
def step_a() -> dict:
    cols = ["ts", "code", "cls", "close"] + list(FEATURES_V3)
    parts = []
    for c in CODES_V3:
        p = pd.read_parquet(C.PD / f"{c}.parquet", columns=cols)
        p["code"] = c
        parts.append(p)
    p = pd.concat(parts, ignore_index=True)
    p["ts"] = pd.to_datetime(p["ts"], utc=True)
    n_dates = int(p["ts"].nunique())
    # finite share of features after the warmup rows (per code index >= WARMUP_V3)
    p = p.sort_values(["code", "ts"])
    p["ix"] = p.groupby("code", observed=True).cumcount()
    post = p[p["ix"] >= WARMUP_V3]
    fin = float(np.mean(np.isfinite(post[list(FEATURES_V3)].to_numpy("float64"))))
    reb, _pret = C.rebalance(p[["ts"]])
    fold_reb = {}
    for f in FOLDS_1D_V3:
        a = pd.Timestamp(f.test_start, tz="UTC")
        b = pd.Timestamp(f.test_end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        fold_reb[f.name] = int(((reb >= a) & (reb <= b)).sum())
    return {"n_codes": int(p["code"].nunique()), "n_rows": int(len(p)), "n_dates": n_dates,
            "n_features": len(FEATURES_V3), "finite_share_after_warmup": fin,
            "n_reb_total": int(len(reb)), "n_reb_2017_2026": int(sum(fold_reb.values())),
            "fold_reb_dates": fold_reb,
            "dow_max": int(pd.DatetimeIndex(p["ts"]).day_of_week.max()),
            "pass": bool(p["code"].nunique() == 31 and fin >= 0.99 and len(FEATURES_V3) == 54
                         and int(pd.DatetimeIndex(p["ts"]).day_of_week.max()) <= 4)}


# ----------------------------------------------------------------- diagnostics (no new trial)
def diag_baseline_ic(reb) -> dict:
    """Daily rank IC of the 4 naive cross-sectional baselines at the same rebalance dates."""
    cols = ["ts", "code", "close", "ret_5", "rv_20", "sma_ratio_20_60", "r_h20"]
    parts = [pd.read_parquet(C.PD / f"{c}.parquet", columns=cols) for c in CODES_V3]
    p = pd.concat(parts, ignore_index=True)
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    p = p.sort_values(["code", "ts"]).reset_index(drop=True)
    p["logc"] = np.log(p["close"].to_numpy("float64"))
    g = p.groupby("code", observed=True)["logc"]
    p["mom_12_1"] = g.shift(20) - g.shift(272)
    p["meanrev_5"] = -p["ret_5"]
    p["trend_20_60"] = p["sma_ratio_20_60"]
    p["lowvol"] = -p["rv_20"]
    d = p[p["ts"].isin(set(reb))].copy()
    out = {}
    for name in ("mom_12_1", "meanrev_5", "trend_20_60", "lowvol"):
        dd = d.rename(columns={name: "score"}).rename(columns={"r_h20": "ret"})
        dd = dd[np.isfinite(dd["score"].to_numpy("float64")) & np.isfinite(dd["ret"].to_numpy("float64"))]
        ic = C.evalp.ic_daily(dd, score_col="score", ret_col="ret", lag=H - 1)
        out[name] = {"ic": ic.get("ic"), "t_hac": ic.get("t_hac"), "n": ic.get("n")}
    out["max_ic"] = float(max(v["ic"] for v in out.values() if v.get("ic") is not None))
    return out


def diag_ic_by_class(spec_preds: pd.DataFrame, reb) -> dict:
    """Daily rank IC by class (and overall) for the 2.1/2.2 scores at the rebalance dates."""
    d = spec_preds[spec_preds["ts"].isin(set(reb))].copy()
    cols = {"mu_mse": "mu_mse", "spec": "spec", "mu_combo_eq": "mu_combo_eq", "mu_combo_nnls": "mu_combo_nnls"}
    out: dict = {}
    for cname, g in d.groupby("cls", sort=True):
        out[cname] = {"n_dates": int(g["ts"].nunique())}
        for label, col in cols.items():
            dd = g[["ts", "code", "r_h"]].copy()
            dd["score"] = g[col].to_numpy("float64")
            dd = dd.rename(columns={"r_h": "ret"})
            dd = dd[np.isfinite(dd["score"].to_numpy("float64")) & np.isfinite(dd["ret"].to_numpy("float64"))]
            ic = C.evalp.ic_daily(dd, score_col="score", ret_col="ret", lag=H - 1)
            out[cname][label] = {"ic": ic.get("ic"), "t_hac": ic.get("t_hac"), "n": ic.get("n")}
    out["all"] = {}
    for label, col in cols.items():
        dd = d[["ts", "code", "r_h"]].copy()
        dd["score"] = d[col].to_numpy("float64")
        dd = dd.rename(columns={"r_h": "ret"})
        ic = C.evalp.ic_daily(dd, score_col="score", ret_col="ret", lag=H - 1)
        out["all"][label] = {"ic": ic.get("ic"), "t_hac": ic.get("t_hac"), "n": ic.get("n")}
    return out


# ---------------------------------------------------------------------------------------- gates
def _rank_gate(rec: dict, base_ic: float) -> dict:
    ic = rec["ic"].get("ic")
    folds = rec.get("fold_sharpe") or {}
    n_pos = int(sum(1 for v in folds.values() if v is not None and v > 0))
    crit = {
        "ic_gt_baseline": bool(ic is not None and ic > base_ic),
        "ic_t_gt_2": bool(rec["ic"].get("t_hac") is not None and rec["ic"]["t_hac"] > 2.0),
        "sharpe_gt_ew_same_period": bool(rec["sharpe"] > rec["bench_same_period"]["sharpe"]),
        "alpha_t_gt_2": bool(rec["t_alpha"] is not None and rec["t_alpha"] > 2.0),
        "folds_positive_5_of_5": bool(n_pos == 5),
        "dsr_counted_ge_0_95": bool(rec["dsr_counted"] is not None and rec["dsr_counted"] >= 0.95),
        "null_p_le_0_05": bool(rec["null"].get("p_value") is not None and rec["null"]["p_value"] <= 0.05),
        "costs_x2_positive": bool(rec["costs"]["x2"]["sharpe"] is not None and rec["costs"]["x2"]["sharpe"] > 0),
        "costs_x3_positive": bool(rec["costs"]["x3"]["sharpe"] is not None and rec["costs"]["x3"]["sharpe"] > 0),
    }
    return {"criteria": crit, "pass": bool(all(crit.values())), "folds_positive": n_pos,
            "baseline_ic_max": float(base_ic)}


def _spec_gate(spec: dict, ic_by_class: dict) -> dict:
    ev = spec["eval"]
    g = ev["global_mse"]
    combos = {"specialists_pooled": ev["specialists_pooled"], "combination_eq": ev["combination_eq"],
              "combination_nnls": ev["combination_nnls"]}
    specs = {k: ev[k] for k in ("spec_fx", "spec_index", "spec_metal")}
    best_spec_sharpe_name = max(specs, key=lambda k: specs[k]["sharpe"] or -1e9)
    best_spec_sharpe = specs[best_spec_sharpe_name]["sharpe"]
    out: dict = {"global": {"ic": g["ic"]["ic"], "sharpe": g["sharpe"], "t_alpha": g["t_alpha"]},
                 "specialists": {k: {"ic_within_class": v["ic"]["ic"], "ic_t": v["ic"]["t_hac"],
                                     "sharpe": v["sharpe"], "t_hac": v["t_hac"]} for k, v in specs.items()},
                 "best_specialist_by_sharpe": {"name": best_spec_sharpe_name, "sharpe": best_spec_sharpe},
                 "combinations": {}}
    for name, rec in combos.items():
        crit = {
            "ic_gt_global": bool(rec["ic"]["ic"] > g["ic"]["ic"]),
            "sharpe_gt_global": bool(rec["sharpe"] > g["sharpe"]),
            "sharpe_gt_best_specialist": bool(rec["sharpe"] > (best_spec_sharpe or -1e9)),
        }
        out["combinations"][name] = {"ic": rec["ic"]["ic"], "ic_t": rec["ic"]["t_hac"], "sharpe": rec["sharpe"],
                                     "t_hac": rec["t_hac"], "t_alpha": rec["t_alpha"],
                                     "dsr": rec["dsr_counted"], "null_p": rec["null"].get("p_value"),
                                     "criteria": crit, "pass_core": bool(all(crit.values()))}
    # like-for-like IC: within each class, combo / global / specialist on the same rows
    lfl = {}
    for c in ("fx", "index", "metal"):
        lbl = {"fx": "spec_fx", "index": "spec_index", "metal": "spec_metal"}[c]
        lfl[c] = {"spec": ic_by_class.get(c, {}).get("spec", {}).get("ic"),
                  "global": ic_by_class.get(c, {}).get("mu_mse", {}).get("ic"),
                  "combo_eq": ic_by_class.get(c, {}).get("mu_combo_eq", {}).get("ic"),
                  "combo_nnls": ic_by_class.get(c, {}).get("mu_combo_nnls", {}).get("ic"),
                  "spec_metric": lbl}
    out["ic_like_for_like_by_class"] = lfl
    out["ic_like_for_like_criteria"] = {
        c: {"combo_eq_gt_spec": bool((lfl[c]["combo_eq"] or -9) > (lfl[c]["spec"] or 9)),
            "combo_nnls_gt_spec": bool((lfl[c]["combo_nnls"] or -9) > (lfl[c]["spec"] or 9)),
            "combo_eq_gt_global": bool((lfl[c]["combo_eq"] or -9) > (lfl[c]["global"] or 9)),
            "combo_nnls_gt_global": bool((lfl[c]["combo_nnls"] or -9) > (lfl[c]["global"] or 9))}
        for c in ("fx", "index", "metal")}
    ws = spec.get("weight_stability") or {}
    sh = ws.get("spec_share") or {}
    out["weight_stability"] = {"nnls_spec_share": sh,
                               "nnls_stable_le_50pct": bool(sh.get("spread_over_mean") is not None
                                                             and sh["spread_over_mean"] <= 0.5),
                               "eq_weights": "fixed equal weights (G + S_cls) -> stable by construction"}
    out["pass"] = bool(any(v["pass_core"] for v in out["combinations"].values()))
    return out


def _dir_gate(d: dict) -> dict:
    m = d["metrics"]["p_cal"]
    crit = {"auc_gt_0_52": bool(m["auc"]["auc_pooled"] > 0.52),
            "brier_skill_gt_0": bool((m["brier"]["brier_skill_vs_base"] or -1) > 0),
            "ece_lt_0_05": bool(m["brier"]["ece"] < 0.05)}
    return {"criteria": crit, "pass": bool(all(crit.values())),
            "auc_pooled_cal": m["auc"]["auc_pooled"], "auc_pooled_raw": d["metrics"]["p_raw"]["auc"]["auc_pooled"],
            "auc_daily_mean": m["auc"]["auc_daily_mean"],
            "auc_by_fold": d["by_fold"]["p_cal"], "auc_by_class": d["by_class"]["p_cal"],
            "brier": m["brier"]["brier"], "brier_skill_vs_base": m["brier"]["brier_skill_vs_base"],
            "brier_skill_vs_05": m["brier"]["brier_skill_vs_05"], "ece": m["brier"]["ece"],
            "hit_rate": m["brier"]["hit_rate"],
            "portfolio_rule": {k: d["portfolio_rule"].get(k) for k in
                               ("sharpe", "t_hac", "t_alpha", "beta", "turnover", "n_periods", "dsr_counted")}}


def _dist_gate(d: dict) -> dict:
    dd = d["dist"]
    env = d["envelope"]
    j90 = env["env_combo"]["joint"].get("joint_90_90")
    crit = {"crps_lt_garch_recal": bool(dd["combo_cal"]["crps"] < dd["garch_recal"]["crps"]),
            "pinball_M_lt_atr14": bool(env["env_combo"]["pinball_M"] < env["base_atr14"]["pinball_M"]),
            "joint_90_90_in_0_78_0_84": bool(j90 is not None and 0.78 <= j90 <= 0.84)}
    return {"criteria": crit, "pass": bool(all(crit.values())),
            "crps": {k: v["crps"] for k, v in dd.items()},
            "cov90": {k: v["cov90"] for k, v in dd.items()},
            "pit_ks_p": {k: v["pit_ks_p"] for k, v in dd.items()},
            "pit_note": "PIT rejected (KS p=0) for every model — documented failure, accepted per roadmap 2.4",
            "dm_combo_vs_garch": d["dm"].get("combo_vs_garch"), "dm_combo_vs_rv20": d["dm"].get("combo_vs_rv20"),
            "by_fold_crps": d["dist_by_fold"],
            "envelope": {"env_combo": {k: env["env_combo"][k] for k in ("pinball_M", "pinball_A", "joint", "r_inside_90")},
                         "base_atr14": {k: env["base_atr14"][k] for k in ("pinball_M", "pinball_A", "joint", "r_inside_90")}}}


# ------------------------------------------------------------------------------------------ run
def run(args) -> dict:
    t0 = time.time()
    rdir = Path(args.reports_dir) if getattr(args, "reports_dir", None) else REPORTS
    outp = Path(args.out) if args.out else rdir / "v3_pipeline_a1.json"
    payload: dict = {
        "meta": {
            "experiment": "SKULD v3 phase 2.5 — approach A1 (tabular LightGBM + lambdarank) pipeline A->F",
            "worktree": str(ROOT), "git_commit": C.git_commit(), "h": H, "q": C.Q,
            "folds": [f.name for f in FOLDS_1D_V3], "panel": "data/panel_v3/1d (31 codes)",
            "spreads": "data/spreads_v3.csv", "seed": C.SEED, "skip_train": bool(args.skip_train),
            "n_perm": int(args.n_perm), "n_trials": int(args.n_trials),
            "trials": [{"id": a, "step": b, "what": c} for a, b, c in TRIALS],
        },
        "steps": {}, "gates": {}, "summary_table": {},
    }
    def _save():
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")

    # ---- A
    t1 = time.time()
    a = step_a()
    payload["steps"]["A_data"] = a
    print(f"A data: {a['n_codes']} codes, {a['n_rows']} rows, {a['n_dates']} dates, "
          f"finite {a['finite_share_after_warmup']:.4f}, reb {a['n_reb_total']} ({a['n_reb_2017_2026']} in 2017-2026), "
          f"pass {a['pass']} ({time.time() - t1:.0f}s)", flush=True)
    _save()

    nt = int(args.n_trials)
    # ---- B
    t1 = time.time()
    rep_rank = exp_v3_rank.run(_base_ns(args, rdir / "exp_v3_rank.json", nt))
    payload["steps"]["B_rank"] = {"elapsed_s": round(time.time() - t1, 1),
                                  "eval": {k: {kk: v.get(kk) for kk in
                                               ("sharpe", "t_hac", "t_alpha", "beta", "turnover", "dsr_counted",
                                                "ic", "fold_sharpe", "costs", "null", "bench_same_period",
                                                "n_periods")}
                                           for k, v in rep_rank["eval"].items()}}
    print(f"B done ({time.time() - t1:.0f}s)", flush=True)
    _save()

    # ---- C
    t1 = time.time()
    rep_spec = exp_v3_specialists.run(_base_ns(args, rdir / "exp_v3_specialists.json", nt))
    payload["steps"]["C_specialists"] = {"elapsed_s": round(time.time() - t1, 1),
                                         "eval": {k: {kk: v.get(kk) for kk in
                                                      ("sharpe", "t_hac", "t_alpha", "beta", "turnover",
                                                       "dsr_counted", "ic", "fold_sharpe", "null",
                                                       "bench_same_period", "n_periods")}
                                                  for k, v in rep_spec["eval"].items()},
                                         "weight_stability": rep_spec.get("weight_stability")}
    print(f"C done ({time.time() - t1:.0f}s)", flush=True)
    _save()

    # ---- D
    t1 = time.time()
    rep_dir = exp_v3_dir.run(_base_ns(args, rdir / "exp_v3_dir.json", nt))
    payload["steps"]["D_dir"] = {"elapsed_s": round(time.time() - t1, 1),
                                 "auc": {k: rep_dir["metrics"][k]["auc"] for k in rep_dir["metrics"]},
                                 "brier": {k: rep_dir["metrics"][k]["brier"] for k in rep_dir["metrics"]}}
    print(f"D done ({time.time() - t1:.0f}s)", flush=True)
    _save()

    # ---- E
    t1 = time.time()
    rep_dist = exp_v3_dist.run(_NS(out=str(rdir / "exp_v3_dist.json"), n_trials=nt))
    payload["steps"]["E_dist"] = {"elapsed_s": round(time.time() - t1, 1), "dist": rep_dist["dist"],
                                  "dm": rep_dist["dm"], "envelope": {
                                      k: {kk: vv for kk, vv in rep_dist["envelope"][k].items() if kk != "by_fold_pinball_M"}
                                      for k in ("env_combo", "base_atr14")}}
    print(f"E done ({time.time() - t1:.0f}s)", flush=True)
    _save()

    # ---- F: diagnostics + gates + summary table
    t1 = time.time()
    reb, _pret = C.rebalance(C.load_panel())
    base = diag_baseline_ic(reb)
    spec_preds = exp_v3_specialists.load_spec_preds(exp_v3_specialists.PRED_DIR, seed=C.SEED)
    ic_cls = diag_ic_by_class(spec_preds, reb)
    payload["diagnostics"] = {"baseline_ic_same_dates": base, "ic_by_class_2_1_2_2": ic_cls}

    gates = {
        "G_data": {"pass": a["pass"], "finite_share_after_warmup": a["finite_share_after_warmup"],
                   "n_codes": a["n_codes"], "n_rows": a["n_rows"]},
        "G_rank": {k: _rank_gate(v, base["max_ic"]) for k, v in rep_rank["eval"].items()},
        "G_spec": _spec_gate(rep_spec, ic_cls),
        "G_dir": _dir_gate(rep_dir),
        "G_dist": _dist_gate(rep_dist),
    }
    payload["gates"] = gates

    table = {}
    for step, rep in (("2.1", rep_rank["eval"]), ("2.2", rep_spec["eval"]),
                      ("2.3", {"dir_portfolio_rule": rep_dir["portfolio_rule"]})):
        for k, v in rep.items():
            table[k] = {"step": step, "sharpe": v.get("sharpe"), "t_hac": v.get("t_hac"),
                        "t_alpha": v.get("t_alpha"), "ic": (v.get("ic") or {}).get("ic"),
                        "ic_t": (v.get("ic") or {}).get("t_hac"), "dsr_counted": v.get("dsr_counted"),
                        "null_p": (v.get("null") or {}).get("p_value"),
                        "fold_sharpe": v.get("fold_sharpe"), "turnover": v.get("turnover"),
                        "n_periods": v.get("n_periods")}
    payload["summary_table"] = table
    payload["gates_summary"] = {
        "G_data": gates["G_data"]["pass"],
        "G_rank_any_head": bool(any(g["pass"] for g in gates["G_rank"].values())),
        "G_rank_best_head": {k: g["pass"] for k, g in gates["G_rank"].items()},
        "G_spec": gates["G_spec"]["pass"],
        "G_spec_core": {k: v["pass_core"] for k, v in gates["G_spec"]["combinations"].items()},
        "G_spec_weights_stable_nnls": gates["G_spec"]["weight_stability"]["nnls_stable_le_50pct"],
        "G_dir": gates["G_dir"]["pass"],
        "G_dist": gates["G_dist"]["pass"],
    }
    print("F gates:", json.dumps(payload["gates_summary"], default=str), flush=True)
    print(f"F done ({time.time() - t1:.0f}s)", flush=True)

    payload["_elapsed_s"] = round(time.time() - t0, 1)
    _save()
    print("wrote", outp, f"({payload['_elapsed_s']}s)")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true",
                    help="reuse out/preds_v3_{rank,spec,dir}_s0 (evaluations only)")
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--reports-dir", default=None)
    args = ap.parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
