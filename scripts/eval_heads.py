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

from skuld.evalp import ic_daily  # noqa: E402
from skuld.metrics import (  # noqa: E402
    brier,
    coverage,
    crps_from_samples,
    dm_test,
    ece,
    log_loss_metric,
    pinball,
    roc_auc,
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
    res["dir_auc"] = roc_auc(y, p)
    res["dir_auc_base"] = roc_auc(y, pb)
    res["dir_ece_base"] = ece(y, pb)
    res["dir_logloss_delta_base"] = res["dir_logloss_base"] - res["dir_logloss"]
    res["dir_bss_base"] = 1.0 - res["dir_brier"] / res["dir_brier_base"] if res["dir_brier_base"] > 0 else 0.0
    res["dir_logloss_skill_base"] = 1.0 - res["dir_logloss"] / res["dir_logloss_base"] if res["dir_logloss_base"] > 0 else 0.0
    la = -(y * np.log(np.clip(p, 1e-12, 1 - 1e-12)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1 - 1e-12)))
    lb = -(y * np.log(np.clip(pb, 1e-12, 1 - 1e-12)) + (1 - y) * np.log(np.clip(1 - pb, 1e-12, 1 - 1e-12)))
    stat, pval = dm_on_dates(df.loc[m, "ts"], la, lb, h)
    res["dir_dm_stat"] = stat
    res["dir_dm_p"] = pval

    # v2: drift prior and offset reference columns (written by run_heads --dir-variant prod)
    for tag, col in (("prior", "p_dir_prior"), ("offset", "p_dir_offset")):
        if col not in df.columns:
            continue
        mp = m & df[col].notna()
        yt = df.loc[mp, "dir_h"].to_numpy("float64")
        pt = df.loc[mp, col].to_numpy("float64")
        lt = log_loss_metric(yt, pt)
        bt = brier(yt, pt)
        res[f"dir_logloss_{tag}"] = lt
        res[f"dir_brier_{tag}"] = bt
        res[f"dir_ece_{tag}"] = ece(yt, pt)
        res[f"dir_auc_{tag}"] = roc_auc(yt, pt)
        res[f"dir_acc_{tag}"] = float(((pt > 0.5) == (yt > 0.5)).mean())
        res[f"dir_logloss_delta_{tag}"] = lt - res["dir_logloss"]
        res[f"dir_bss_{tag}"] = 1.0 - res["dir_brier"] / bt if bt > 0 else 0.0
        res[f"dir_logloss_skill_{tag}"] = 1.0 - res["dir_logloss"] / lt if lt > 0 else 0.0
        lref = -(yt * np.log(np.clip(pt, 1e-12, 1 - 1e-12)) + (1 - yt) * np.log(np.clip(1 - pt, 1e-12, 1 - 1e-12)))
        lm = -(yt * np.log(np.clip(df.loc[mp, "p_dir"].to_numpy("float64"), 1e-12, 1 - 1e-12))
              + (1 - yt) * np.log(np.clip(1 - df.loc[mp, "p_dir"].to_numpy("float64"), 1e-12, 1 - 1e-12)))
        stat, pval = dm_on_dates(df.loc[mp, "ts"], lm, lref, h)
        res[f"dir_dm_{tag}_stat"] = stat
        res[f"dir_dm_{tag}_p"] = pval

    if "p_tb_bear" in df.columns:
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


def _cs_block(df: pd.DataFrame, h: int) -> dict:
    """Daily cross-sectional rank IC of mu_z_cs / p_dir_cs vs z_h_cs (HAC lag h-1)."""
    res = {}
    ret_col = "z_cs" if "z_cs" in df.columns else f"z_h{h}_cs"
    if ret_col not in df.columns:
        return res
    for score in ("mu_z_cs", "p_dir_cs"):
        if score not in df.columns:
            continue
        sub = df[["ts", score, ret_col]].dropna()
        if len(sub) == 0:
            continue
        sub = sub.rename(columns={score: "score", ret_col: "ret"})
        res[score] = ic_daily(sub, score_col="score", ret_col="ret", lag=int(h) - 1)
    return res


def _return_block(df: pd.DataFrame, h: int) -> dict:
    if "qz_50" not in df.columns or "scale" not in df.columns:
        return {}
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
    if "qM_50" not in df.columns or "qm_50" not in df.columns:
        return {}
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
    return res


def evaluate(tf: str, horizons: list[int], seed: int = 0, pred_dir=None, write_report: bool = True,
             blocks: list[str] | None = None) -> dict:
    pred_root = Path(pred_dir) if pred_dir is not None else PRED_DIR
    wanted = set(blocks) if blocks is not None else {"trend", "return", "candle", "cs"}

    def _blocks(g: pd.DataFrame, h: int) -> dict:
        r = {}
        if "trend" in wanted:
            r["trend"] = _trend_block(g, h)
        if "return" in wanted:
            r["return"] = _return_block(g, h)
        if "candle" in wanted:
            r["candle"] = _candle_block(g, h)
        if "cs" in wanted:
            r["cs"] = _cs_block(g, h)
        return r

    out = {}
    for h in horizons:
        files = sorted((pred_root / tf / f"h{h}").glob(f"f*_s{seed}.parquet"))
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
            per_fold[fn] = _blocks(g, h)
        pooled = _blocks(df, h)
        out[f"h{h}"] = {"pooled": pooled, "per_fold": per_fold}
        print(f"\n=== {tf} h={h}  (folds={list(per_fold)})")
        t = pooled.get("trend", {}); r = pooled.get("return", {}); cc = pooled.get("candle", {}); c = pooled.get("cs", {})
        if t:
            print(f" DIR  logloss {t['dir_logloss']:.4f} vs base {t['dir_logloss_base']:.4f} | brier {t['dir_brier']:.4f} vs {t['dir_brier_base']:.4f}"
                  f" | acc {t['dir_acc']:.3f} vs {t['dir_acc_base']:.3f} | ECE {t['dir_ece']:.4f} | DM p={t['dir_dm_p']:.3g}")
            if "dir_auc" in t:
                line = (f" DIR+ AUC {t['dir_auc']:.4f} vs base {t['dir_auc_base']:.4f}"
                        f" | LL {t['dir_logloss']:.5f} vs base {t['dir_logloss_base']:.5f}"
                        f" | BSS base {t['dir_bss_base']:+.4f}")
                if "dir_logloss_prior" in t:
                    line += (f" || prior LL {t['dir_logloss_prior']:.5f} (delta {t['dir_logloss'] - t['dir_logloss_prior']:+.5f})"
                             f" AUC {t['dir_auc_prior']:.4f} BSS {t['dir_bss_prior']:+.4f} ECE {t['dir_ece_prior']:.4f}"
                             f" DM p={t['dir_dm_prior_p']:.3g}")
                print(line)
        if "tb_logloss" in t:
            print(f" TB   logloss {t['tb_logloss']:.4f} vs base {t['tb_logloss_base']:.4f} | acc {t['tb_acc']:.3f} vs {t['tb_acc_base']:.3f} | DM p={t['tb_dm_p']:.3g}")
        if r:
            print(f" RET  CRPS {r['crps']:.5f} vs base {r['crps_base']:.5f} (DM p={r['crps_dm_p']:.3g})"
                  + (f" | GARCH {r.get('crps_garch', float('nan')):.5f} (h-GARCH stat={r.get('head_vs_garch_dm_stat', float('nan')):.2f} p={r.get('head_vs_garch_dm_p', float('nan')):.3g})" if 'crps_garch' in r else "")
                  + f" | cov90 {r['coverage90']:.3f} | pinball {r['pinball_mean']:.5f} vs {r['pinball_base_mean']:.5f}")
        if cc:
            print(f" CAND M pinball {cc['M_pinball_mean']:.6f} vs base {cc['M_pinball_base_mean']:.6f} (DM p={cc['M_dm_p']:.3g}) | cov90 {cc['M_coverage90']:.3f} vs {cc['M_coverage90_base']:.3f} | PIT ks p={cc['M_pit_uniform_p']:.3g}")
            print(f"      m pinball {cc['m_pinball_mean']:.6f} vs base {cc['m_pinball_base_mean']:.6f} (DM p={cc['m_dm_p']:.3g}) | cov90 {cc['m_coverage90']:.3f} vs {cc['m_coverage90_base']:.3f} | PIT ks p={cc['m_pit_uniform_p']:.3g}")
        for name, v in c.items():
            print(f" CS   {name:8s} IC {v['ic']:+.4f} t_hac {v['t_hac']:+.2f} (n={v['n']})")
    if write_report:
        REP_DIR.mkdir(exist_ok=True)
        (REP_DIR / f"eval_{tf}.json").write_text(json.dumps(out, indent=1))
        print("\nwrote", REP_DIR / f"eval_{tf}.json")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="1d", choices=["1d", "1h"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 20])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    evaluate(args.tf, args.horizons, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
