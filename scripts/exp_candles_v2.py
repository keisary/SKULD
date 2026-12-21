"""Phase-2 candle experiments: ATR-14 volatility scale baseline (A1) and split-conformal tail
widening of the LightGBM excursion heads (A2) on the phase-1 out-of-sample predictions.

A1  Rebuild the unconditional excursion baseline with scale = atr_14_pct * sqrt(h)
    (train-only quantiles per fold, purged like the heads) and score its pinball against the
    rv20-based baseline already stored in the predictions (base_qM_*/base_qm_*) and against
    the phase-1 LightGBM candle head (qM_*/qm_*).

A2  Per (horizon, asset class) split-conformal correction of the head envelope tails,
    calibrated roll-forward on the previous calendar year's out-of-sample predictions
    (score in volatility-scale units, one-sided alpha=0.05 on each bound), followed by a
    K-line coherence projection (close quantiles qz*scale must sit inside the envelope).
    Reports joint 90/90 and 95/95 coverage, bivariate energy score and CRPS of the width
    R = M + A, before and after.

Reads the phase-1 predictions and panels read-only from D:/SKULD; writes
reports/exp_candles_v2.json in this worktree and prints a summary table.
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

from skuld.eval_candles import (  # noqa: E402
    conformal_scaled_shift,
    coupling_uniforms,
    crps_rows,
    energy_score,
    joint_coverage,
    quantile_samples,
)
from skuld.metrics import pinball  # noqa: E402
from skuld.panel import load_panel  # noqa: E402
from skuld.splits import FOLDS  # noqa: E402

LEVELS = [0.05, 0.25, 0.5, 0.75, 0.95]
QK = [5, 25, 50, 75, 95]
REF_PREDS = Path("D:/SKULD/out/preds/1d")
ALPHA = 0.05
N_SAMPLES = 32


def load_preds(h: int, seed: int, ref: Path) -> pd.DataFrame:
    files = sorted((ref / f"h{h}").glob(f"f*_s{seed}.parquet"))
    if not files:
        raise FileNotFoundError(f"no predictions for h={h} under {ref}")
    parts = []
    for f in files:
        d = pd.read_parquet(f)
        d["fold"] = f.name.split("_")[0]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.as_unit("ns")
    df["year"] = df["ts"].dt.year.astype(int)
    return df


def load_panel_cols(h: int) -> pd.DataFrame:
    cols = ["ts", "code", "ix", "atr_14_pct", f"M_h{h}", f"m_h{h}"]
    p = load_panel("1d", columns=cols)
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    return p


def atr_quantiles_per_fold(panel: pd.DataFrame, df: pd.DataFrame, h: int) -> dict:
    """Train-only quantiles of M/(atr*sqrt h) and A/(atr*sqrt h), purged per instrument."""
    out: dict[str, dict] = {}
    sq = float(np.sqrt(h))
    mM, mm = f"M_h{h}", f"m_h{h}"
    for fold in FOLDS["1d"]:
        t_end = pd.Timestamp(fold.train_end, tz="UTC")
        sub = df.loc[df["fold"] == fold.name, ["code", "ix"]]
        first_ix = sub.groupby("code")["ix"].min().rename("first_test_ix").reset_index()
        tr = panel.merge(first_ix, on="code", how="inner")
        mask = (tr["ts"] <= t_end) & (tr["ix"] <= tr["first_test_ix"] - h - 1)
        tr = tr.loc[mask]
        sa = tr["atr_14_pct"].to_numpy("float64") * sq
        ok = np.isfinite(sa) & (sa > 0) & np.isfinite(tr[mM].to_numpy("float64")) & np.isfinite(tr[mm].to_numpy("float64"))
        mn = tr[mM].to_numpy("float64")[ok] / sa[ok]
        an = -tr[mm].to_numpy("float64")[ok] / sa[ok]
        out[fold.name] = {
            "qM": np.quantile(mn, LEVELS).tolist(),
            "qA": np.quantile(an, LEVELS).tolist(),
            "n_train": int(ok.sum()),
        }
    return out


def _mean_pinball(y: np.ndarray, Q: np.ndarray) -> float:
    return float(np.mean([pinball(y, Q[:, j], LEVELS[j]) for j in range(Q.shape[1])]))


def _pinball_levels(y: np.ndarray, Q: np.ndarray) -> dict:
    return {f"q{k:02d}": float(pinball(y, Q[:, j], LEVELS[j])) for j, k in enumerate(QK)}


def _grids_from(df: pd.DataFrame, prefix: str) -> np.ndarray:
    return df[[f"{prefix}_{k:02d}" for k in QK]].to_numpy("float64")


def _a_from_m(qm_grid: np.ndarray) -> np.ndarray:
    """A = |m| grid: the qm_* columns already store quantiles of |m| in ascending order."""
    return qm_grid


def conformal_adjust(
    M: np.ndarray,
    A: np.ndarray,
    qM: np.ndarray,
    qA: np.ndarray,
    sa: np.ndarray,
    qz05: np.ndarray,
    qz95: np.ndarray,
    scale_pred: np.ndarray,
    year: np.ndarray,
    cls: np.ndarray,
    alpha: float = ALPHA,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Roll-forward (h, class) split-conformal widening of the envelope tails + coherence."""
    n = M.size
    qM2 = qM.copy()
    qA2 = qA.copy()
    years = np.unique(year)
    factors: dict = {}
    for Y in years:
        prev = [Y - 1] if (Y - 1) in years else [y for y in years if y < Y]
        cal_all = np.isin(year, prev)
        for c in np.unique(cls):
            rows = (year == Y) & (cls == c)
            if not rows.any():
                continue
            cal = cal_all & (cls == c)
            if cal.sum() < 100:
                cal = cal_all  # pooled fallback across classes
            if cal.sum() < 20:
                factors[f"{Y}|{c}"] = {"n_cal": int(cal.sum()), "fallback": "no_calibration"}
                continue
            c_hiM = conformal_scaled_shift(M[cal], qM[cal, -1], sa[cal], alpha=alpha)
            c_loM = conformal_scaled_shift(-M[cal], -qM[cal, 0], sa[cal], alpha=alpha)
            c_hiA = conformal_scaled_shift(A[cal], qA[cal, -1], sa[cal], alpha=alpha)
            c_loA = conformal_scaled_shift(-A[cal], -qA[cal, 0], sa[cal], alpha=alpha)
            s = sa[rows]
            qM2[rows, -1] = qM[rows, -1] + c_hiM * s
            qM2[rows, 0] = qM[rows, 0] - c_loM * s
            qA2[rows, -1] = qA[rows, -1] + c_hiA * s
            qA2[rows, 0] = qA[rows, 0] - c_loA * s
            factors[f"{Y}|{c}"] = {
                "n_cal": int(cal.sum()),
                "c_hiM": float(c_hiM), "c_loM": float(c_loM),
                "c_hiA": float(c_hiA), "c_loA": float(c_loA),
            }
    # K-line coherence projection: close quantiles must sit inside the envelope
    qM2[:, -1] = np.maximum(qM2[:, -1], qz95 * scale_pred)
    qA2[:, -1] = np.maximum(qA2[:, -1], -qz05 * scale_pred)
    qM2 = np.maximum(qM2, 0.0)
    qA2 = np.maximum(qA2, 0.0)
    qM2 = np.maximum.accumulate(qM2, axis=1)
    qA2 = np.maximum.accumulate(qA2, axis=1)
    return qM2, qA2, factors


def evaluate_h(h: int, seed: int, ref: Path, with_es: bool = True) -> dict:
    t0 = time.time()
    df = load_preds(h, seed, ref)
    panel = load_panel_cols(h)
    df = df.merge(panel[["ts", "code", "atr_14_pct"]], on=["ts", "code"], how="left")
    df["sa"] = df["atr_14_pct"].to_numpy("float64") * np.sqrt(h)

    ok = (
        np.isfinite(df["sa"]) & (df["sa"] > 0)
        & np.isfinite(df["M_h"]) & np.isfinite(df["m_h"])
        & np.isfinite(df["scale"]) & (df["scale"] > 0)
        & df["qM_95"].notna() & df["qm_05"].notna()
    )
    d = df.loc[ok].reset_index(drop=True)
    n = len(d)
    M = d["M_h"].to_numpy("float64")
    A = -d["m_h"].to_numpy("float64")
    sa = d["sa"].to_numpy("float64")
    cls = d["cls"].astype(str).to_numpy()
    year = d["year"].to_numpy()
    scale_pred = d["scale"].to_numpy("float64")

    qM_head = _grids_from(d, "qM")
    qA_head = _a_from_m(_grids_from(d, "qm"))
    qM_base = _grids_from(d, "base_qM")
    qA_base = _a_from_m(_grids_from(d, "base_qm"))

    # ---------------- A1: ATR-14 baseline ----------------
    tq = atr_quantiles_per_fold(panel, df, h)
    qM_atr = np.empty_like(qM_head)
    qA_atr = np.empty_like(qA_head)
    for fn, qd in tq.items():
        m = (d["fold"].to_numpy() == fn)
        if m.any():
            qM_atr[m] = np.asarray(qd["qM"])[None, :] * sa[m, None]
            qA_atr[m] = np.asarray(qd["qA"])[None, :] * sa[m, None]
    a1 = {
        "n_train_per_fold": {k: v["n_train"] for k, v in tq.items()},
        "qM_norm_train": {k: v["qM"] for k, v in tq.items()},
        "qA_norm_train": {k: v["qA"] for k, v in tq.items()},
        "pinball_M_mean": {
            "head": _mean_pinball(M, qM_head),
            "base_rv20": _mean_pinball(M, qM_base),
            "atr14": _mean_pinball(M, qM_atr),
        },
        "pinball_A_mean": {
            "head": _mean_pinball(A, qA_head),
            "base_rv20": _mean_pinball(A, qA_base),
            "atr14": _mean_pinball(A, qA_atr),
        },
        "pinball_M_by_level": {
            "head": _pinball_levels(M, qM_head),
            "base_rv20": _pinball_levels(M, qM_base),
            "atr14": _pinball_levels(M, qM_atr),
        },
        "pinball_A_by_level": {
            "head": _pinball_levels(A, qA_head),
            "base_rv20": _pinball_levels(A, qA_base),
            "atr14": _pinball_levels(A, qA_atr),
        },
    }

    # ---------------- A2: conformal tail widening ----------------
    qz05 = d["qz_05"].to_numpy("float64")
    qz95 = d["qz_95"].to_numpy("float64")
    qM2, qA2, factors = conformal_adjust(M, A, qM_head, qA_head, sa, qz05, qz95, scale_pred, year, cls)

    uc = coupling_uniforms(N_SAMPLES, "marginal")
    ui = coupling_uniforms(N_SAMPLES, "independent")

    def _bundle(qMg, qAg, M_, A_):
        jc = joint_coverage(M_, A_, qMg, qAg, LEVELS)
        out = {
            "joint_95_95": jc["joint_95_95"], "prod_marg_95": jc["prod_marg_95"],
            "joint_90_90": jc["joint_90_90"], "prod_marg_90": jc["prod_marg_90"],
            "marg_M_95": jc["marg_M_95"], "marg_A_95": jc["marg_A_95"],
            "marg_M_90": jc["marg_M_90"], "marg_A_90": jc["marg_A_90"],
            "pinball_M_mean": _mean_pinball(M_, qMg), "pinball_A_mean": _mean_pinball(A_, qAg),
        }
        if with_es:
            sM = quantile_samples(qMg, LEVELS, uc, clip_min=0.0)
            sA = quantile_samples(qAg, LEVELS, ui, clip_min=0.0)
            es = energy_score(M_, A_, sM, sA, chunk=2000)
            cs = crps_rows(M_ + A_, sM + sA)
            out["energy_score"] = float(np.mean(es))
            out["crps_R"] = float(np.mean(cs))
        return out

    b_before = _bundle(qM_head, qA_head, M, A)
    b_after = _bundle(qM2, qA2, M, A)

    # restrict the before/after comparison to rows that had a calibration year
    calibrated = np.array([int(y) > int(year.min()) for y in year])
    a2 = {
        "alpha": ALPHA,
        "share_rows_with_cal_year": float(calibrated.mean()),
        "before": b_before,
        "after": b_after,
        "before_calibrated_rows": _bundle(qM_head[calibrated], qA_head[calibrated], M[calibrated], A[calibrated]) if calibrated.any() else None,
        "after_calibrated_rows": _bundle(qM2[calibrated], qA2[calibrated], M[calibrated], A[calibrated]) if calibrated.any() else None,
        "factors": factors,
    }
    res = {
        "h": h, "n_test": int(n), "n_dropped_atr_missing": int(len(df) - n),
        "A1_atr14": a1, "A2_conformal": a2,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 20])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref", default=str(REF_PREDS))
    ap.add_argument("--no-es", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "reports" / "exp_candles_v2.json"))
    args = ap.parse_args()

    out = {}
    for h in args.horizons:
        r = evaluate_h(h, args.seed, Path(args.ref), with_es=not args.no_es)
        out[f"h{h}"] = r
        a1 = r["A1_atr14"]
        a2 = r["A2_conformal"]
        print(
            f"\n=== h={h} n={r['n_test']} (drop {r['n_dropped_atr_missing']}) ==="
            f"\n pinball M  head {a1['pinball_M_mean']['head']:.6f} | base_rv20 {a1['pinball_M_mean']['base_rv20']:.6f}"
            f" | atr14 {a1['pinball_M_mean']['atr14']:.6f}"
            f"\n pinball A  head {a1['pinball_A_mean']['head']:.6f} | base_rv20 {a1['pinball_A_mean']['base_rv20']:.6f}"
            f" | atr14 {a1['pinball_A_mean']['atr14']:.6f}"
            f"\n joint95  before {a2['before']['joint_95_95']:.4f} -> after {a2['after']['joint_95_95']:.4f}"
            f" (nominal 0.9025) | joint90 before {a2['before']['joint_90_90']:.4f} -> after {a2['after']['joint_90_90']:.4f} (nominal 0.81)"
            f"\n pinballM after {a2['after']['pinball_M_mean']:.6f} | pinballA after {a2['after']['pinball_A_mean']:.6f}"
        )
        if "energy_score" in a2["before"]:
            print(
                f" ES before {a2['before']['energy_score']:.6f} -> after {a2['after']['energy_score']:.6f}"
                f" | CRPS(R) before {a2['before']['crps_R']:.6f} -> after {a2['after']['crps_R']:.6f}"
            )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("\nwrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
