"""W5a: portfolio construction variants on top of the P1 cross-sectional score (wave 5, worktree wt/w5-portfolio).

P1 baseline (seed 0, NOT recounted here): score `cs` = 0.5*(rank mu_z_cs h5 + rank mu_z_cs h20)
per date, EMA halflife 5 per code, weights proj_beta_cls q=0.15, universe 59 (spread <= 15 bps),
pre-2016 spreads, costs x1. Published: Sharpe 1.676, t_hac 4.73, alpha t 4.64, hedged rolling 1.69,
turnover 0.50 (reports/exp_cs_seed1.json, docs/EXP_PORTFOLIO_V2.md).

Three PRE-REGISTERED variants (parameters fixed a priori), each evaluated at h=5 (counted trial)
and h=20 (reported, not recounted, same convention as wave C / exp_cs_seed1):

  V1 hysteresis/turnover : keep the previous leg membership while the score stays on the same side
     of a wider hold band q_hold = 0.20 (enter top/bottom q=0.15, exit only when leaving the
     top/bottom 0.20); inv-vol weights within each leg, then the same {1, beta, class} projection.
  V2 vol-targeting       : scale_t = min(1.5, target_vol / realized vol) where realized vol is the
     std of P1's NET per-period P&L over the last 60 periods strictly before the rebalance date
     (scale = 1.0 until 60 past periods exist), target = 2.0% annualized. Applied to the P1
     weights; turnover/costs are computed on the scaled weights.
  V3 score/sigma         : raw = 0.5*(rank(cs5/sigma_combo5) + rank(cs20/sigma_combo20)) per date,
     EMA_5 per code, same q=0.15 selection. sigma_combo(t, code, h) = sqrt(h*sqrt(har_var *
     sig_mult^2/h)) from exp_distrib_v3._forecast_fold (HAR-RV OLS + GJR-GARCH(1,1)-t fitted on
     each fold's train window only — the module-A sigma of docs/EXP_VOL_V2.md / scripts/skuld_v3.py).

New trials counted at h=5: V1, V2, V3 -> N_TRIALS = 192 + 3 = 195 (docs/TRIALS.md).
Pass criterion (same as wave C): alpha t_hac > 2 AND hedged rolling Sharpe > 0.5.

Writes reports/exp_portfolio_w5.json and prints a summary table with deltas vs P1.
Usage:
  D:/SKULD/.venv/Scripts/python.exe scripts/exp_portfolio_w5.py --root D:/SKULD
"""
from __future__ import annotations

import argparse
import json
import math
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
from skuld.panel import load_panel  # noqa: E402
from skuld.splits import FOLDS  # noqa: E402
from skuld.volmodels import forward_variance  # noqa: E402
import exp_cs_seed1 as CS1  # noqa: E402
import exp_distrib_v3 as ED  # noqa: E402

_MOD = CS1._MOD  # exp_portfolio_v2: weights_projected, weight_diagnostics

N_TRIALS = 195             # 192 (docs/TRIALS.md, wave 1) + 3 new trials (V1, V2, V3 at h=5)
N_TRIALS_BEFORE = 192
SR_SD_EMP = 0.0454          # empirical cross-trial per-period SR sd (docs/TRIALS.md, h=5 family)
H_BASE = 5
H_LIST = (5, 20)
Q_DEFAULT = 0.15
Q_HOLD_DEFAULT = 0.20
HL_DEFAULT = 5.0
TARGET_ANN_VOL_DEFAULT = 0.02
VT_WINDOW_DEFAULT = 60
VT_CAP_DEFAULT = 1.5
P1_H5_SHARPE_PUBLISHED = 1.6761685312969736  # reports/exp_cs_seed1.json h5/P1_cs_s0


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def sigma_combo_frame(root: Path, h: int, cache: Path | None = None) -> pd.DataFrame:
    """sigma_combo(t, code, h) on the 5 daily folds' test rows, train-only fits (module A).

    Same code path as scripts/exp_distrib_v3.py / scripts/skuld_v3.py: HAR-RV OLS + GJR-GARCH(1,1)-t
    per fold, sigma_combo = sqrt(h * sqrt(har_var * sig_mult^2 / h)). Cached parquet per h.
    """
    if cache is not None and cache.exists():
        df = pd.read_parquet(cache)
        df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.as_unit("ns")
        return df[["ts", "code", "sigma_combo"]]
    panel = ED._load(h)
    fwd = np.full(len(panel), np.nan)
    for _, idx in panel.groupby("code", sort=False).indices.items():
        fwd[idx] = forward_variance(panel["close"].to_numpy("float64")[idx], h)
    panel["fwd"] = fwd
    codes = sorted(panel["code"].unique())
    parts = []
    for fold in FOLDS["1d"]:
        te = ED._forecast_fold(panel, fold, h, codes)
        parts.append(te[["ts", "code", "har_var", "sig_mult"]].copy())
    ev = pd.concat(parts, ignore_index=True)
    hv = np.maximum(ev["har_var"].to_numpy("float64"), 1e-18)
    gm = np.maximum(ev["sig_mult"].to_numpy("float64") ** 2 / h, 1e-18)
    ev["sigma_combo"] = np.sqrt(h * np.sqrt(hv * gm))
    out = ev[["ts", "code", "sigma_combo"]].copy()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache, index=False)
    return out


def prep(H: CS1.Harness, d: pd.DataFrame, score_col: str, h: int):
    """Filtered universe x -> weekday calendar -> rebalance dates -> xr frame + betas (as Harness.run)."""
    x = d[d["code"].isin(H.codes)].copy()
    x["score"] = x[score_col]
    x = x[np.isfinite(x["score"].to_numpy(dtype=float))].copy()
    dts = evalp.weekday_dates(x["ts"])
    reb, pret = H.pret(h, dts)
    xr = x[x["ts"].isin(set(reb))].copy()
    beta_df = H.betas(h, dts)
    return xr, beta_df, pret


def evaluate(H: CS1.Harness, score_col: str, h: int, counted: bool, label: str, variant: str,
              xr: pd.DataFrame, beta_df: pd.DataFrame, w: pd.DataFrame,
              extra: dict | None = None, pret: pd.DataFrame | None = None) -> tuple[dict, pd.Series]:
    """Same accounting/diagnostics as CS1.Harness.run, but with explicit weights w."""
    if pret is None:
        dts = evalp.weekday_dates(xr["ts"])
        reb, pret = H.pret(h, dts)
    pnl, detail = evalp.run_weight_portfolio(w, pret, spreads=H.spreads, cost_mult=H.cost_mult)
    stats = evalp.summarize(pnl, detail, h=h, psr_trials=(N_TRIALS,),
                            n_trials=N_TRIALS if counted else None,
                            sr_sd=SR_SD_EMP if counted else None)
    bpnl, _bdet = evalp.ew_benchmark(xr[["ts", "code"]], pret, spreads=H.spreads,
                                     cost_mult=H.cost_mult)
    diag = evalp.regression_diagnostics(pnl, bpnl, h=h)
    hr = diag.get("hedged_rolling", {})
    cls_map = xr.drop_duplicates("code").set_index("code")["cls"].to_dict()
    wd = _MOD.weight_diagnostics(w, beta_df, cls_map)
    maxw = w.assign(aw=w["w"].abs()).groupby("ts")["aw"].max()
    merged = xr[["ts", "code", "score"]].merge(pret[["ts", "code", "ret"]], on=["ts", "code"], how="inner")
    ic = evalp.ic_daily(merged, score_col="score", ret_col="ret", lag=0)
    folds = stats.get("fold_sharpe") or {}
    folds_pos = int(sum(1 for v in folds.values() if v is not None and v > 0))
    rec = {
        "label": label, "variant": variant, "score_col": score_col, "h": h,
        "counted": bool(counted),
        "sharpe": stats.get("sharpe"), "t_hac": stats.get("t_hac"), "t_naive": stats.get("t_naive"),
        "ann_ret": stats.get("ann_ret"), "ann_vol": stats.get("ann_vol"),
        "maxdd": stats.get("maxdd"), "cum": stats.get("cum"),
        "turnover": stats.get("turnover"), "cost_per_period": stats.get("cost_per_period"),
        "gross_sharpe": stats.get("gross_sharpe"), "psr": stats.get("psr"),
        "dsr195": stats.get("dsr195"),
        "dsr_counted": stats.get("dsr_counted"), "dsr_counted_emp": stats.get("dsr_counted_emp"),
        "sharpe_ci95": stats.get("sharpe_ci95"),
        "beta": diag.get("beta"), "t_beta": diag.get("t_beta"),
        "alpha": diag.get("alpha"), "t_alpha": diag.get("t_alpha"), "r2": diag.get("r2"),
        "ann_alpha": diag.get("ann_alpha"),
        "hedged_rolling_sharpe": hr.get("sharpe"), "hedged_rolling_t": hr.get("t_hac"),
        "hedged_full_sharpe": diag.get("hedged_fullsample", {}).get("sharpe"),
        "ic": ic.get("ic"), "ic_t": ic.get("t_hac"), "ic_n": ic.get("n"),
        "n_periods": stats.get("n_periods"), "fold_sharpe": folds, "folds_pos": folds_pos,
        "yearly": stats.get("yearly"),
        "n_weight_dates": int(w["ts"].nunique()), "n_weight_rows": int(len(w)),
        "weight_diag": wd,
        "median_max_abs_w": float(maxw.median()), "p99_max_abs_w": float(maxw.quantile(0.99)),
        "max_max_abs_w": float(maxw.max()),
        "pass": bool((diag.get("t_alpha") or 0.0) > 2 and (hr.get("sharpe") or -9.0) > 0.5) if counted else None,
    }
    if extra:
        rec.update(extra)
    return rec, pnl


def weights_projected_hyst(xr: pd.DataFrame, score_col: str, beta_df: pd.DataFrame,
                          q: float = Q_DEFAULT, q_hold: float = Q_HOLD_DEFAULT,
                          min_names: int = 10, beta_clip: float = 0.1):
    """V1: per-date weights with hysteresis on leg membership (enter at q, exit at q_hold), then
    the same inv-vol / {1, beta, class} projection as _MOD.weights_projected."""
    x = xr[["ts", "code", "cls", "score", "scale"]].merge(beta_df, on=["ts", "code"], how="left")
    x["beta"] = x["beta"].fillna(1.0)
    parts = []
    prev_long: set[str] = set()
    prev_short: set[str] = set()
    diag = {"n_long": [], "n_short": [], "retention": [], "entries": [], "exits": []}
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
        codes = gg["code"].to_numpy()
        k = max(1, int(np.floor(n * q)))
        k_hold = max(k, int(np.floor(n * q_hold)))
        order = np.argsort(s, kind="mergesort")
        pos = np.empty(n, dtype=np.int64)
        pos[order] = np.arange(n)
        fresh_long = set(codes[order[-k:]].tolist())
        fresh_short = set(codes[order[:k]].tolist())
        hold_long = set(codes[pos >= n - k_hold].tolist())
        hold_short = set(codes[pos < k_hold].tolist())
        cur_long = (fresh_long | (prev_long & hold_long)) - fresh_short
        cur_short = (fresh_short | (prev_short & hold_short)) - fresh_long
        cur_long -= cur_short
        cur_short -= cur_long
        li = np.isin(codes, list(cur_long))
        si = np.isin(codes, list(cur_short))
        sca = np.clip(gg["scale"].to_numpy(dtype=float), 1e-8, None)
        inv = 1.0 / sca
        w0 = np.zeros(n, dtype=float)
        if li.any():
            w0[li] = 0.5 * inv[li] / inv[li].sum()
        if si.any():
            w0[si] = -0.5 * inv[si] / inv[si].sum()
        cons = [np.ones(n), b]
        for c in sorted(set(cls)):
            cons.append((cls == c).astype(float))
        w = evalp.project_weights(w0, cons)
        gross = float(np.abs(w).sum())
        if gross > 1e-12:
            w = w / gross
        parts.append(pd.DataFrame({"ts": ts, "code": codes, "w": w}))
        if prev_long or prev_short:
            ret_l = len(cur_long & prev_long) / max(1, len(prev_long))
            ret_s = len(cur_short & prev_short) / max(1, len(prev_short))
            diag["retention"].append(0.5 * (ret_l + ret_s))
            ent = len((cur_long | cur_short) - (prev_long | prev_short))
            exi = len((prev_long | prev_short) - (cur_long | cur_short))
            diag["entries"].append(float(ent))
            diag["exits"].append(float(exi))
        diag["n_long"].append(int(li.sum()))
        diag["n_short"].append(int(si.sum()))
        prev_long, prev_short = cur_long, cur_short
    if not parts:
        return pd.DataFrame(columns=["ts", "code", "w"]), {}
    hdiag = {
        "q": float(q), "q_hold": float(q_hold),
        "mean_n_long": float(np.mean(diag["n_long"])), "mean_n_short": float(np.mean(diag["n_short"])),
        "mean_retention": float(np.mean(diag["retention"])) if diag["retention"] else None,
        "mean_entries_per_date": float(np.mean(diag["entries"])) if diag["entries"] else None,
        "mean_exits_per_date": float(np.mean(diag["exits"])) if diag["exits"] else None,
    }
    return pd.concat(parts, ignore_index=True), hdiag


def vol_target_scales(pnl_ref: pd.Series, w_dates, h: int, target_ann: float,
                      window: int = VT_WINDOW_DEFAULT, cap: float = VT_CAP_DEFAULT) -> np.ndarray:
    """V2: scale per rebalance date = min(cap, target_period_vol / realized net vol of P1 over the
    last `window` periods strictly before the date; 1.0 until `window` past periods exist)."""
    hist = pnl_ref.sort_index()
    tgt = float(target_ann) * math.sqrt(h / 252.0)
    scales = []
    for ts in pd.DatetimeIndex(w_dates):
        past = hist[hist.index < ts]
        if len(past) < int(window):
            scales.append(1.0)
            continue
        v = float(past.iloc[-int(window):].std(ddof=1))
        scales.append(min(float(cap), tgt / v) if v > 0 else 1.0)
    return np.asarray(scales, dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD", help="shared data / reference predictions root")
    ap.add_argument("--v2-s0", default=None, help="seed-0 CS preds dir (default <root>/out/preds_v2/1d)")
    ap.add_argument("--q", type=float, default=Q_DEFAULT)
    ap.add_argument("--q-hold", type=float, default=Q_HOLD_DEFAULT)
    ap.add_argument("--hl", type=float, default=HL_DEFAULT)
    ap.add_argument("--spread-filter", type=float, default=15.0)
    ap.add_argument("--cost-mult", type=float, default=1.0)
    ap.add_argument("--target-ann-vol", type=float, default=TARGET_ANN_VOL_DEFAULT)
    ap.add_argument("--vt-window", type=int, default=VT_WINDOW_DEFAULT)
    ap.add_argument("--vt-cap", type=float, default=VT_CAP_DEFAULT)
    ap.add_argument("--sigma-cache-dir", default=None, help="default <worktree>/out/sigma_combo_w5 (gitignored)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.root)
    v2_s0 = Path(args.v2_s0) if args.v2_s0 else root / "out" / "preds_v2" / "1d"
    cache_dir = Path(args.sigma_cache_dir) if args.sigma_cache_dir else ROOT / "out" / "sigma_combo_w5"
    spread_file = root / "data" / "spreads_pre2016.csv"
    sp = pd.read_csv(spread_file)
    spreads = sp.set_index("code")["spread_bps_med"].astype(float)
    u = sp.loc[sp["spread_bps_med"] <= args.spread_filter]
    codes = sorted(u["code"].unique())
    panel_dir = root / "data" / "panel" / "1d"

    # ---- P1 frame (seed 0, identical to exp_cs_seed1) ----
    d0 = CS1.raw_scores(CS1.build_frame(root, v2_s0, 0))
    s0 = CS1.with_ema(d0, "raw_cs", "cs_s0", args.hl)
    print(f"frame seed0 {len(s0)} rows | codes {s0['code'].nunique()} | universe {len(codes)}", flush=True)

    # ---- V3 frame: score/σ_combo ----
    d3 = s0.copy()
    sigma_cov = {}
    for h in H_LIST:
        sig = sigma_combo_frame(root, h, cache_dir / f"h{h}.parquet")
        d3 = d3.merge(sig.rename(columns={"sigma_combo": f"sig{h}"}), on=["ts", "code"], how="left")
        sigma_cov[h] = {"n_sigma_rows": int(len(sig)),
                        "coverage_on_frame": float(d3[f"sig{h}"].notna().mean())}
        print(f"sigma_combo h{h}: {len(sig)} rows, frame coverage {sigma_cov[h]['coverage_on_frame']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    d3["cs5_s"] = d3["cs5"] / d3["sig5"]
    d3["cs20_s"] = d3["cs20"] / d3["sig20"]
    by = d3.groupby("ts", observed=True)
    r = lambda col: by[col].rank(pct=True) - 0.5  # noqa: E731
    d3["raw_css"] = (0.5 * (r("cs5_s") + r("cs20_s"))).astype("float64")
    d3["score_css"] = evalp.ema_by_code(d3, "raw_css", args.hl)

    H = CS1.Harness(root, codes, spreads, panel_dir)
    H.cost_mult = float(args.cost_mult)
    out: dict = {
        "meta": {
            "experiment": "W5a portfolio construction: hysteresis (V1), vol-targeting (V2), score/sigma (V3) on P1",
            "root": str(root), "worktree": str(ROOT), "git_commit": git_commit(),
            "seed": 0, "h_list": list(H_LIST), "h_base_counted": H_BASE,
            "q": args.q, "q_hold": args.q_hold, "hl": args.hl,
            "spread_file": str(spread_file), "spread_filter": args.spread_filter,
            "cost_mult": args.cost_mult, "universe_n": len(codes),
            "n_trials": N_TRIALS, "n_trials_before": N_TRIALS_BEFORE, "sr_sd_emp": SR_SD_EMP,
            "counted_trials": ["V1_hysteresis (h5)", "V2_voltarget (h5)", "V3_score_sigma (h5)"],
            "pass_criterion": "alpha t_hac > 2 AND hedged rolling Sharpe > 0.5",
            "definitions": {
                "P1": "0.5*(rank mu_z_cs h5 + rank mu_z_cs h20) per date, EMA_5 per code, "
                      "proj_beta_cls q=0.15 (replication check, not recounted)",
                "V1_hysteresis": f"enter top/bottom q={args.q}, keep previous membership while inside "
                                  f"top/bottom q_hold={args.q_hold}; inv-vol legs + {{1, beta, class}} projection",
                "V2_voltarget": f"scale_t = min({args.vt_cap}, ({args.target_ann_vol:.4f} per-period target) / "
                                f"realized net vol of P1 over last {args.vt_window} periods, past only, "
                                f"1.0 until {args.vt_window} obs); applied to P1 weights",
                "V3_score_sigma": "raw = 0.5*(rank(cs5/sigma_combo5) + rank(cs20/sigma_combo20)) per date, "
                                  "EMA_5 per code, same q selection",
            },
            "sigma_combo": "sqrt(h*sqrt(har_var*sig_mult^2/h)), HAR-RV OLS + GJR-GARCH(1,1)-t "
                           "train-only per fold (exp_distrib_v3._forecast_fold)",
            "inputs": {"preds_v2_seed0": str(v2_s0), "base_preds": str(root / "out" / "preds" / "1d"),
                       "panel": str(panel_dir), "sigma_cache_dir": str(cache_dir)},
            "row_counts": {"seed0": int(len(s0))},
            "sigma_coverage": sigma_cov,
        },
        "runs": {},
    }

    variants = [("P1", "P1 (replication, non compté)"),
                ("V1_hyst", "V1 hystérésis q_hold=0.20"),
                ("V2_vt", "V2 vol-target 2%/60p/cap1.5"),
                ("V3_ssig", "V3 score/σ_combo")]
    for h in H_LIST:
        counted_h = h == H_BASE
        # ---- P1 baseline ----
        xr, beta_df, pret = prep(H, s0, "score_cs_s0", h)
        w_p1 = _MOD.weights_projected(xr, "score", beta_df, "proj_beta_cls", q=args.q)
        rec_p1, pnl_p1 = evaluate(H, "score_cs_s0", h, False, "P1 seed 0 (replication, not counted)",
                                   "P1", xr, beta_df, w_p1, pret=pret)
        out["runs"][f"h{h}/P1"] = rec_p1
        if h == H_BASE:
            diff = abs(float(rec_p1["sharpe"]) - P1_H5_SHARPE_PUBLISHED)
            out["meta"]["replication_check"] = {
                "expected_sharpe_h5": P1_H5_SHARPE_PUBLISHED, "abs_diff": diff,
                "ok": bool(diff < 0.01)}
            print(f"[REPLICA] P1_h5 sharpe={rec_p1['sharpe']:.6f} diff={diff:.6f} ok={diff<0.01}", flush=True)

        # ---- V1 hysteresis ----
        w_v1, hdiag = weights_projected_hyst(xr, "score", beta_df, q=args.q, q_hold=args.q_hold)
        rec_v1, _ = evaluate(H, "score_cs_s0", h, counted_h, "V1 hysteresis/turnover",
                              "V1", xr, beta_df, w_v1, extra={"hyst_diag": hdiag}, pret=pret)
        out["runs"][f"h{h}/V1_hyst"] = rec_v1

        # ---- V2 vol-targeting ----
        w_dates = pd.DatetimeIndex(sorted(w_p1["ts"].unique()))
        scales = vol_target_scales(pnl_p1, w_dates, h, args.target_ann_vol,
                                   window=args.vt_window, cap=args.vt_cap)
        scale_map = {ts: s for ts, s in zip(w_dates, scales)}
        w_v2 = w_p1.copy()
        w_v2["w"] = (w_v2["w"] * w_v2["ts"].map(scale_map)).astype(float)
        vt = {"target_ann_vol": args.target_ann_vol, "window": args.vt_window, "cap": args.vt_cap,
              "vol_source": "P1 net pnl, last 60 periods, past only",
              "scale_mean": float(np.mean(scales)), "scale_median": float(np.median(scales)),
              "scale_min": float(np.min(scales)), "scale_max": float(np.max(scales)),
              "frac_at_cap": float(np.mean(scales >= args.vt_cap - 1e-12)),
              "frac_below_1": float(np.mean(scales < 1.0)),
              "mean_gross_exposure": float(np.mean(scales))}
        rec_v2, _ = evaluate(H, "score_cs_s0", h, counted_h, "V2 vol-targeting on P1",
                              "V2", xr, beta_df, w_v2, extra={"vt_diag": vt}, pret=pret)
        out["runs"][f"h{h}/V2_vt"] = rec_v2

        # ---- V3 score/sigma ----
        xr3, beta_df3, pret3 = prep(H, d3, "score_css", h)
        w_v3 = _MOD.weights_projected(xr3, "score", beta_df3, "proj_beta_cls", q=args.q)
        rec_v3, _ = evaluate(H, "score_css", h, counted_h, "V3 score/sigma_combo",
                              "V3", xr3, beta_df3, w_v3, pret=pret3)
        out["runs"][f"h{h}/V3_ssig"] = rec_v3

        for name, _lbl in variants:
            rec = out["runs"][f"h{h}/{name}"]
            print(f"h{h} {name:8s} SR {rec['sharpe']:+.3f} t {rec['t_hac']:+.2f} a_t {rec['t_alpha']:+.2f} "
                  f"hedge {'n/a' if rec['hedged_rolling_sharpe'] is None else format(rec['hedged_rolling_sharpe'], '+.3f')} turn {rec['turnover']:.2f} "
                  f"DSR@195 {rec['dsr195']:.3f} folds+ {rec['folds_pos']}/5 ({time.time() - t0:.0f}s)",
                  flush=True)

    # ---- comparison (delta vs P1, same h) ----
    comp = []
    for h in H_LIST:
        p1 = out["runs"][f"h{h}/P1"]
        for name, _lbl in variants:
            rr = out["runs"][f"h{h}/{name}"]
            comp.append({
                "h": h, "variant": name, "sharpe": rr["sharpe"],
                "delta_sharpe_vs_p1": float(rr["sharpe"] - p1["sharpe"]),
                "t_hac": rr["t_hac"], "t_alpha": rr["t_alpha"],
                "hedged_rolling_sharpe": rr["hedged_rolling_sharpe"],
                "dsr195": rr["dsr195"], "turnover": rr["turnover"],
                "folds_pos": rr["folds_pos"], "n_periods": rr["n_periods"],
                "ann_ret": rr["ann_ret"], "ann_vol": rr["ann_vol"],
                "cost_per_period": rr["cost_per_period"], "counted": rr["counted"],
                "pass": rr["pass"],
            })
    out["comparison"] = comp
    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_portfolio_w5.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str))

    print("\n| run | h | Sharpe | Δ vs P1 | t_hac | alpha t | Sh. couvert | DSR@195 | turn | folds+ | ann% | vol% |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in comp:
        print(f"| {c['variant']} | {c['h']} | {c['sharpe']:+.3f} | {c['delta_sharpe_vs_p1']:+.3f} | "
              f"{c['t_hac']:+.2f} | {c['t_alpha']:+.2f} | {'n/a' if c['hedged_rolling_sharpe'] is None else format(c['hedged_rolling_sharpe'], '+.3f')} | "
              f"{c['dsr195']:.3f} | {c['turnover']:.2f} | {c['folds_pos']}/5 | "
              f"{100 * c['ann_ret']:+.2f} | {100 * c['ann_vol']:.2f} |")
    print("\nwrote", outp, f"({out['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
