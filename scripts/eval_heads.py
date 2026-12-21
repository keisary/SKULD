"""Evaluate SKULD head predictions against baselines (per fold and pooled).

Usage: python scripts/eval_heads.py --tf 1d --horizons 1 5 20
Writes reports/eval_{tf}.json and prints a compact summary.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.eval_candles import envelope_metrics  # noqa: E402
from skuld.metrics import (  # noqa: E402
    brier,
    coverage,
    crps_from_samples,
    dm_test,
    ece,
    log_loss_metric,
    pinball,
)
from skuld.models.baselines import QUANTILE_LEVELS, samples_from_quantiles  # noqa: E402

PRED_DIR = ROOT / "out" / "preds"
REP_DIR = ROOT / "reports"
LEVELS = list(QUANTILE_LEVELS)
QKEYS = [int(round(l * 100)) for l in LEVELS]


def crps_rows(y: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Per-observation CRPS from samples (N, K) via the energy form."""
    s = np.sort(samples, axis=1)
    k = s.shape[1]
    w = (2.0 * np.arange(k) + 1.0 - k) / (k * k)
    half = s @ w
    return np.abs(samples - y[:, None]).mean(axis=1) - half


def dm_on_dates(ts: pd.Series, loss_a: np.ndarray, loss_b: np.ndarray, h: int) -> tuple[float, float]:
    """DM test on per-date cross-sectional mean loss difference (handles CS dependence at a date)."""
    d = pd.DataFrame({"ts": ts.to_numpy(), "d": loss_a - loss_b}).groupby("ts")["d"].mean().to_numpy()
    if len(d) < 10:
        return (0.0, 1.0)
    stat, p = dm_test(d, np.zeros_like(d), h=h)
    return float(stat), float(p)


def _trend_block(df: pd.DataFrame, h: int) -> dict:
    res = {}
    m = df["dir_h"].isin([0, 1]) & df["p_dir"].notna()
    y = df.loc[m, "dir_h"].to_numpy("float64")
    p = df.loc[m, "p_dir"].to_numpy("float64")
    pb = df.loc[m, "base_p_dir"].to_numpy("float64")
    res["dir_n"] = int(m.sum())
    res["dir_logloss"] = log_loss_metric(y, p)
    res["dir_logloss_base"] = log_loss_metric(y, pb)
    res["dir_brier"] = brier(y, p)
    res["dir_brier_base"] = brier(y, pb)
    res["dir_ece"] = ece(y, p)
    res["dir_acc"] = float(((p > 0.5) == (y > 0.5)).mean())
    res["dir_acc_base"] = float(max(y.mean(), 1 - y.mean()))
    la = -(y * np.log(np.clip(p, 1e-12, 1 - 1e-12)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1 - 1e-12)))
    lb = -(y * np.log(np.clip(pb, 1e-12, 1 - 1e-12)) + (1 - y) * np.log(np.clip(1 - pb, 1e-12, 1 - 1e-12)))
    stat, pval = dm_on_dates(df.loc[m, "ts"], la, lb, h)
    res["dir_dm_stat"] = stat
    res["dir_dm_p"] = pval

    m = df["tb_h"].isin([-1, 0, 1]) & df["p_tb_bear"].notna()
    tb = df.loc[m, "tb_h"].to_numpy()
    P = df.loc[m, ["p_tb_bear", "p_tb_hold", "p_tb_bull"]].to_numpy("float64")
    cls = np.where(tb == -1, 0, np.where(tb == 0, 1, 2))
    ptrue = np.clip(P[np.arange(len(cls)), cls], 1e-12, 1)
    res["tb_n"] = int(m.sum())
    res["tb_logloss"] = float(-np.mean(np.log(ptrue)))
    res["tb_acc"] = float((P.argmax(axis=1) == cls).mean())
    base = df.loc[m, ["base_p_tb_bear", "base_p_tb_hold", "base_p_tb_bull"]].to_numpy("float64")
    res["tb_logloss_base"] = float(-np.mean(np.log(np.clip(base[np.arange(len(cls)), cls], 1e-12, 1))))
    res["tb_acc_base"] = float((base.argmax(axis=1) == cls).mean())
    la = -np.log(ptrue)
    lb = -np.log(np.clip(base[np.arange(len(cls)), cls], 1e-12, 1))
    stat, pval = dm_on_dates(df.loc[m, "ts"], la, lb, h)
    res["tb_dm_stat"] = stat
    res["tb_dm_p"] = pval
    res["tb_shares"] = {str(k): float(v) for k, v in pd.Series(tb).value_counts(normalize=True).round(3).items()}
    return res


def _return_block(df: pd.DataFrame, h: int) -> dict:
    res = {}
    m = df["r_h"].notna() & df["scale"].notna() & (df["scale"] > 0) & df["qz_50"].notna()
    d = df.loc[m].reset_index(drop=True)
    y = d["r_h"].to_numpy("float64")
    scale = d["scale"].to_numpy("float64")
    Q = d[[f"qz_{k:02d}" for k in QKEYS]].to_numpy("float64") * scale[:, None]
    B = d[[f"base_qz_{k:02d}" for k in QKEYS]].to_numpy("float64") * scale[:, None]
    res["n"] = int(len(d))

    # pinball per level (head vs unconditional baseline)
    res["pinball"] = {f"q{k:02d}": float(pinball(y, Q[:, j], LEVELS[j])) for j, k in enumerate(QKEYS)}
    res["pinball_base"] = {f"q{k:02d}": float(pinball(y, B[:, j], LEVELS[j])) for j, k in enumerate(QKEYS)}

    # CRPS from quantile pseudo-samples
    smp = samples_from_quantiles(Q, LEVELS, 201)
    res["crps"] = float(crps_from_samples(y, smp))
    smp_b = samples_from_quantiles(B, LEVELS, 201)
    res["crps_base"] = float(crps_from_samples(y, smp_b))
    res["coverage90"] = coverage(y, Q[:, 0], Q[:, -1])
    res["pit_uniform_p"] = float(st.kstest(np.mean(smp < y[:, None], axis=1), "uniform").pvalue)
    res["pinball_mean"] = float(np.mean(list(res["pinball"].values())))
    res["pinball_base_mean"] = float(np.mean(list(res["pinball_base"].values())))

    # DM: per-row CRPS difference vs unconditional base
    la = crps_rows(y, smp)
    lb = crps_rows(y, smp_b)
    stat, pval = dm_on_dates(d["ts"], la, lb, h)
    res["crps_dm_stat"], res["crps_dm_p"] = stat, pval

    # GARCH-t baseline on the subset where sigma1 is available
    mg = np.isfinite(d["sigma1"].to_numpy("float64")) & (d["sigma1"].to_numpy("float64") > 0) & np.isfinite(d["nu"].to_numpy("float64"))
    if mg.sum() > 100:
        dg = d.loc[mg].reset_index(drop=True)
        yg = dg["r_h"].to_numpy("float64")
        sh = dg["sigma1"].to_numpy("float64") * np.sqrt(h)
        nu = np.clip(dg["nu"].to_numpy("float64"), 2.5, 60.0)
        u = (np.arange(201) + 0.5) / 201
        # unit-variance t samples per row: ppf(u, df) / sqrt(df/(df-2)) * scale
        smp_g = st.t.ppf(u[None, :], df=nu[:, None]) * sh[:, None] / np.sqrt(nu[:, None] / (nu[:, None] - 2.0))
        res["garch_n"] = int(mg.sum())
        res["crps_garch"] = float(crps_from_samples(yg, smp_g))
        res["pinball_garch_q50"] = float(pinball(yg, sh * 0.0, 0.5))
        Qg = st.t.ppf(np.array(LEVELS)[None, :], df=nu[:, None]) * sh[:, None] / np.sqrt(nu[:, None] / (nu[:, None] - 2.0))
        res["pinball_garch"] = {f"q{k:02d}": float(pinball(yg, Qg[:, j], LEVELS[j])) for j, k in enumerate(QKEYS)}
        res["coverage90_garch"] = coverage(yg, Qg[:, 0], Qg[:, -1])
        la_g = crps_rows(yg, smp_g)
        lb_g = crps_rows(yg, smp_b[: len(yg)] if len(smp_b) == len(yg) else samples_from_quantiles(Qg[:, :], LEVELS, 201))
        stat, pval = dm_on_dates(dg["ts"], la_g, lb_g, h)
        res["garch_dm_stat"], res["garch_dm_p"] = stat, pval
        # head vs garch on the same rows
        Qh = dg[[f"qz_{k:02d}" for k in QKEYS]].to_numpy("float64") * dg["scale"].to_numpy("float64")[:, None]
        smp_h = samples_from_quantiles(Qh, LEVELS, 201)
        res["crps_head_on_garch_rows"] = float(crps_from_samples(yg, smp_h))
        la_h = crps_rows(yg, smp_h)
        stat, pval = dm_on_dates(dg["ts"], la_h, la_g, h)
        res["head_vs_garch_dm_stat"], res["head_vs_garch_dm_p"] = stat, pval
    return res


def _candle_block(df: pd.DataFrame, h: int) -> dict:
    res = {}
    m = (df["scale"].notna() & (df["scale"] > 0) & df["qM_50"].notna() & df["qm_50"].notna()
         & df["M_h"].notna() & df["m_h"].notna())
    d = df.loc[m].reset_index(drop=True)
    res["n"] = int(len(d))
    for side, col in (("M", "M_h"), ("m", "m_h")):
        y = np.abs(d[col].to_numpy("float64"))
        Q = d[[f"q{side}_{k:02d}" for k in QKEYS]].to_numpy("float64")
        B = d[[f"base_q{side}_{k:02d}" for k in QKEYS]].to_numpy("float64")
        res[f"{side}_pinball"] = {f"q{k:02d}": float(pinball(y, Q[:, j], LEVELS[j])) for j, k in enumerate(QKEYS)}
        res[f"{side}_pinball_base"] = {f"q{k:02d}": float(pinball(y, B[:, j], LEVELS[j])) for j, k in enumerate(QKEYS)}
        res[f"{side}_pinball_mean"] = float(np.mean(list(res[f"{side}_pinball"].values())))
        res[f"{side}_pinball_base_mean"] = float(np.mean(list(res[f"{side}_pinball_base"].values())))
        res[f"{side}_coverage90"] = coverage(y, Q[:, 0], Q[:, -1])
        res[f"{side}_coverage90_base"] = coverage(y, B[:, 0], B[:, -1])
        # PIT via quantile interpolation: fraction of mass below y using the quantile grid
        pit = np.interp(y, np.array(LEVELS), np.ones(len(LEVELS)))  # placeholder
        # simple PIT proxy: mean over levels of indicator(y > q_level) mapped to level index -> use empirical:
        # PIT ≈ interpolate level against (q_level) curve at y
        pit_vals = np.array([np.interp(yi, Q[i], LEVELS, left=0.0, right=1.0) for i, yi in enumerate(y)])
        res[f"{side}_pit_uniform_p"] = float(st.kstest(pit_vals, "uniform").pvalue)
        la = np.abs(y - Q[:, 2])  # pinball at median as a quick loss proxy
        lb = np.abs(y - B[:, 2])
        stat, pval = dm_on_dates(d["ts"], la, lb, h)
        res[f"{side}_dm_stat"], res[f"{side}_dm_p"] = stat, pval

    # Joint envelope evaluation (eval_candles): joint coverage, bivariate energy score,
    # width CRPS, K-line coherence and PIT correlation. Additive JSON keys; every figure
    # is computed on the rows where both excursions, the return and all grids are present.
    mj = m & df["r_h"].notna() & df["qz_50"].notna() & df["base_qM_50"].notna() & df["base_qm_50"].notna()
    dj = df.loc[mj].reset_index(drop=True)
    if len(dj) > 0:
        qM = dj[[f"qM_{k:02d}" for k in QKEYS]].to_numpy("float64")
        qA = dj[[f"qm_{k:02d}" for k in QKEYS]].to_numpy("float64")
        qz = dj[[f"qz_{k:02d}" for k in QKEYS]].to_numpy("float64")
        bqM = dj[[f"base_qM_{k:02d}" for k in QKEYS]].to_numpy("float64")
        bqA = dj[[f"base_qm_{k:02d}" for k in QKEYS]].to_numpy("float64")
        M = dj["M_h"].to_numpy("float64")
        A = np.abs(dj["m_h"].to_numpy("float64"))
        res["envelope"] = envelope_metrics(
            M, A, dj["r_h"].to_numpy("float64"), qM, qA, qz,
            dj["scale"].to_numpy("float64"), LEVELS,
            base_qM=bqM, base_qA=bqA, n_samples=32,
        )
        # share of realised returns outside the predicted envelope (coherence of the bar)
        r = dj["r_h"].to_numpy("float64")
        res["envelope"]["share_r_outside"] = float(((r > qM[:, -1]) | (r < -qA[:, -1])).mean())
        res["envelope"]["share_r_outside_base"] = float(((r > bqM[:, -1]) | (r < -bqA[:, -1])).mean())
    return res


def evaluate(tf: str, horizons: list[int], seed: int = 0, out_json: str | None = None) -> dict:
    out = {}
    for h in horizons:
        files = sorted((PRED_DIR / tf / f"h{h}").glob(f"f*_s{seed}.parquet"))
        if not files:
            print("no preds for", tf, h)
            continue
        frames = []
        for f in files:
            d = pd.read_parquet(f)
            d["fold"] = f.stem.split("_s")[0]
            frames.append(d)
        df = pd.concat(frames, ignore_index=True)
        per_fold = {}
        for fn, g in df.groupby("fold"):
            per_fold[fn] = {"trend": _trend_block(g, h), "return": _return_block(g, h), "candle": _candle_block(g, h)}
        pooled = {"trend": _trend_block(df, h), "return": _return_block(df, h), "candle": _candle_block(df, h)}
        out[f"h{h}"] = {"pooled": pooled, "per_fold": per_fold}
        print(f"\n=== {tf} h={h}  (folds={list(per_fold)})")
        t = pooled["trend"]; r = pooled["return"]; cc = pooled["candle"]
        print(f" DIR  logloss {t['dir_logloss']:.4f} vs base {t['dir_logloss_base']:.4f} | brier {t['dir_brier']:.4f} vs {t['dir_brier_base']:.4f}"
              f" | acc {t['dir_acc']:.3f} vs {t['dir_acc_base']:.3f} | ECE {t['dir_ece']:.4f} | DM p={t['dir_dm_p']:.3g}")
        print(f" TB   logloss {t['tb_logloss']:.4f} vs base {t['tb_logloss_base']:.4f} | acc {t['tb_acc']:.3f} vs {t['tb_acc_base']:.3f} | DM p={t['tb_dm_p']:.3g}")
        print(f" RET  CRPS {r['crps']:.5f} vs base {r['crps_base']:.5f} (DM p={r['crps_dm_p']:.3g})"
              + (f" | GARCH {r.get('crps_garch', float('nan')):.5f} (h-GARCH stat={r.get('head_vs_garch_dm_stat', float('nan')):.2f} p={r.get('head_vs_garch_dm_p', float('nan')):.3g})" if 'crps_garch' in r else "")
              + f" | cov90 {r['coverage90']:.3f} | pinball {r['pinball_mean']:.5f} vs {r['pinball_base_mean']:.5f}")
        print(f" CAND M pinball {cc['M_pinball_mean']:.6f} vs base {cc['M_pinball_base_mean']:.6f} (DM p={cc['M_dm_p']:.3g}) | cov90 {cc['M_coverage90']:.3f} vs {cc['M_coverage90_base']:.3f} | PIT ks p={cc['M_pit_uniform_p']:.3g}")
        print(f"      m pinball {cc['m_pinball_mean']:.6f} vs base {cc['m_pinball_base_mean']:.6f} (DM p={cc['m_dm_p']:.3g}) | cov90 {cc['m_coverage90']:.3f} vs {cc['m_coverage90_base']:.3f} | PIT ks p={cc['m_pit_uniform_p']:.3g}")
        if "envelope" in cc:
            ev = cc["envelope"]; jt = ev["joint"]; jb = ev["joint_base"]
            print(f" ENV  joint95 {jt['joint_95_95']:.4f} (prod {jt['prod_marg_95']:.4f}, nom {jt['nominal_95_95']:.4f}, base {jb['joint_95_95']:.4f})"
                  f" | joint90 {jt['joint_90_90']:.4f} (prod {jt['prod_marg_90']:.4f}, nom {jt['nominal_90_90']:.4f}, base {jb['joint_90_90']:.4f})")
            print(f"      ES {ev['energy']['independent']:.6f} vs base {ev['energy']['base']:.6f} (gain {100 * ev['energy']['gain_vs_base']:+.1f} %) | contre-mon. {ev['energy']['countermonotone']:.6f}"
                  f" | CRPS(R) {ev['crps_range']['independent']:.6f} vs base {ev['crps_range']['base']:.6f} (gain {100 * ev['crps_range']['gain_counter_vs_base']:+.1f} %)")
            print(f"      coh viol_hi {ev['coherence']['viol_close_hi']:.4f} viol_lo {ev['coherence']['viol_close_lo']:.4f} crossing {ev['coherence']['crossing_any']:.4f}"
                  f" | r hors env. {ev['share_r_outside']:.4f} vs base {ev['share_r_outside_base']:.4f} | PIT corr {ev['pit']['corr']['pearson']:.3f}")
    REP_DIR.mkdir(exist_ok=True)
    out_path = Path(out_json) if out_json else REP_DIR / f"eval_{tf}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    print("\nwrote", out_path)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="1d", choices=["1d", "1h"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 20])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="JSON output path (default reports/eval_{tf}.json)")
    args = ap.parse_args()
    evaluate(args.tf, args.horizons, args.seed, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
