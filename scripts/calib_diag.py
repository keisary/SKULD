"""Calibration diagnostic for SKULD 1d out-of-sample predictions.

For every horizon h in {1, 5, 20} and every fold f1..f5 this script reports:

- return quantiles in z space (``z_h`` vs ``qz_*``) and r space (``r_h`` vs ``qz_* * scale``);
- excursion quantiles for M (``M_h`` vs ``qM_*``) and m (``|m_h|`` vs ``qm_*``);
- pooled / per-fold / per-asset-class coverage, PIT histogram deviation, KS p-value and
  mean pinball loss (see ``skuld.calib.pit_summary``).

It also runs a *diagnostic* spread-correction experiment: for each fold, ``scale_calibrator``
is fitted on the fold's FIRST TEST YEAR and applied to the remaining test years. This shows
the achievable correction and its stability across folds. It is NOT the final protocol (the
calibrator must never see test labels); the recommended training-time fix is to fit it on the
inner validation slice of each train window and store the scale with the predictions.

Writes ``reports/calib_diag_1d.json`` and prints a compact summary.

Usage: python scripts/calib_diag.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.calib import apply_scale, pit_summary, scale_calibrator
from skuld.models.baselines import QUANTILE_LEVELS
from skuld.splits import FOLDS_1D

PRED_DIR = ROOT / "out" / "preds"
REP_PATH = ROOT / "reports" / "calib_diag_1d.json"
TF = "1d"
HORIZONS = (1, 5, 20)
FOLDS = ("f1", "f2", "f3", "f4", "f5")
FOLD_BY_NAME = {f.name: f for f in FOLDS_1D}
LEVELS = list(QUANTILE_LEVELS)
KEYS = [round(lv * 100) for lv in LEVELS]
TARGETS = ("return_z", "return_r", "M", "m")
S_MIN, S_MAX = 0.2, 5.0

SCALE_DIAG_NOTE = (
    "DIAGNOSTIC ONLY, not the final protocol: scale_calibrator is fitted on each fold's "
    "FIRST TEST YEAR and applied to the remaining test years to show the achievable "
    "correction and its stability. A deployable protocol fits the calibrator on the inner "
    "validation slice of the train window and stores it with the predictions."
)


def _q_matrix(df: pd.DataFrame, prefix: str) -> np.ndarray:
    """Quantile matrix (N, L) with tiny numerical crossings removed by cumulative max."""
    q = df[[f"{prefix}_{k:02d}" for k in KEYS]].to_numpy("float64")
    return np.maximum.accumulate(q, axis=1)


def _prep(df: pd.DataFrame) -> dict[str, dict]:
    """Extract finite, row-aligned arrays for each calibration target."""
    ts = df["ts"].to_numpy()
    cls = df["cls"].astype(str).to_numpy()
    fold = df["fold"].astype(str).to_numpy()
    r = df["r_h"].to_numpy("float64")
    z = df["z_h"].to_numpy("float64")
    sc = df["scale"].to_numpy("float64")
    qz = _q_matrix(df, "qz")
    qM = _q_matrix(df, "qM")
    qm = _q_matrix(df, "qm")
    M = df["M_h"].to_numpy("float64")
    m = df["m_h"].to_numpy("float64")

    ret_mask = (
        np.isfinite(r) & np.isfinite(z) & np.isfinite(sc) & (sc > 0.0) & np.isfinite(qz).all(axis=1)
    )
    m_mask = np.isfinite(M) & np.isfinite(qM).all(axis=1)
    mm_mask = np.isfinite(m) & np.isfinite(qm).all(axis=1)

    out: dict[str, dict] = {}

    def add(name: str, y: np.ndarray, Q: np.ndarray, mask: np.ndarray) -> None:
        out[name] = {
            "ts": ts[mask],
            "cls": cls[mask],
            "fold": fold[mask],
            "y": y[mask],
            "Q": Q[mask],
        }

    add("return_z", z, qz, ret_mask)
    add("return_r", r, qz * sc[:, None], ret_mask)
    add("M", M, qM, m_mask)
    add("m", np.abs(m), qm, mm_mask)
    return out


def _compact(s: dict) -> dict:
    """Compact, JSON-friendly view of a ``pit_summary`` result."""
    c90 = s["coverage"].get("0.05-0.95", {})
    c50 = s["coverage"].get("0.25-0.75", {})
    return {
        "n": int(s["n"]),
        "coverage90": round(float(c90.get("empirical", float("nan"))), 6),
        "coverage50": round(float(c50.get("empirical", float("nan"))), 6),
        "ks_stat": round(float(s["ks_stat"]), 6),
        "ks_p": float(f"{s['ks_p']:.6g}"),
        "pit_deviation": round(float(s["pit_deviation"]), 6),
        "mean_pinball": round(float(s["mean_pinball"]), 8),
    }


def _full(s: dict) -> dict:
    """Full ``pit_summary`` result with rounded floats for the pooled blocks."""
    cov = {
        key: {k2: round(float(v2), 6) for k2, v2 in val.items()}
        for key, val in s["coverage"].items()
    }
    return {
        "n": int(s["n"]),
        "coverage": cov,
        "pit_hist": [round(float(v), 6) for v in s["pit_hist"]],
        "pit_deviation": round(float(s["pit_deviation"]), 6),
        "pit_max_bin_deviation": round(float(s["pit_max_bin_deviation"]), 6),
        "ks_stat": round(float(s["ks_stat"]), 6),
        "ks_p": float(f"{s['ks_p']:.6g}"),
        "pinball": {k: round(float(v), 8) for k, v in s["pinball"].items()},
        "mean_pinball": round(float(s["mean_pinball"]), 8),
    }


def _summary(y: np.ndarray, Q: np.ndarray) -> dict:
    return pit_summary(y, Q, LEVELS)


def _load(h: int) -> pd.DataFrame:
    frames = []
    for fn in FOLDS:
        p = PRED_DIR / TF / f"h{h}" / f"{fn}_s0.parquet"
        d = pd.read_parquet(p)
        d["fold"] = fn
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def _scale_diag(targets: dict[str, dict]) -> dict:
    """Fit the calibrator on the first test year per fold, evaluate on the rest."""
    per_fold_out: dict[str, dict] = {}
    pooled: dict[str, dict] = {
        name: {"y": [], "Q": [], "Q_after": [], "s": {}} for name in TARGETS
    }
    for fn in FOLDS:
        fold = FOLD_BY_NAME[fn]
        t0 = pd.Timestamp(fold.test_start, tz="UTC")
        t_cut = t0 + pd.DateOffset(years=1)
        fold_entry: dict = {"targets": {}}
        for name in TARGETS:
            t = targets[name]
            in_fold = t["fold"] == fn
            ts = t["ts"][in_fold]
            y = t["y"][in_fold]
            Q = t["Q"][in_fold]
            fit_mask = ts < t_cut
            eval_mask = ~fit_mask
            y_fit, Q_fit = y[fit_mask], Q[fit_mask]
            y_eval, Q_eval = y[eval_mask], Q[eval_mask]

            s = scale_calibrator(Q_fit, LEVELS, y_fit, s_min=S_MIN, s_max=S_MAX)
            Q_fit_after = apply_scale(Q_fit, LEVELS, s)
            Q_eval_after = apply_scale(Q_eval, LEVELS, s)

            fold_entry["targets"][name] = {
                "s": round(float(s), 6),
                "n_fit": len(y_fit),
                "n_eval": len(y_eval),
                "fit_window": [
                    str(pd.Timestamp(ts[fit_mask].min()).date()),
                    str(pd.Timestamp(ts[fit_mask].max()).date()),
                ],
                "eval_window": [
                    str(pd.Timestamp(ts[eval_mask].min()).date()),
                    str(pd.Timestamp(ts[eval_mask].max()).date()),
                ],
                "fit_before": _compact(_summary(y_fit, Q_fit)),
                "fit_after": _compact(_summary(y_fit, Q_fit_after)),
                "eval_before": _compact(_summary(y_eval, Q_eval)),
                "eval_after": _compact(_summary(y_eval, Q_eval_after)),
            }
            pooled[name]["y"].append(y_eval)
            pooled[name]["Q"].append(Q_eval)
            pooled[name]["Q_after"].append(Q_eval_after)
            pooled[name]["s"][fn] = round(float(s), 6)
        per_fold_out[fn] = fold_entry

    pooled_out: dict[str, dict] = {}
    for name in TARGETS:
        y_all = np.concatenate(pooled[name]["y"])
        Q_all = np.concatenate(pooled[name]["Q"])
        Q_all_after = np.concatenate(pooled[name]["Q_after"])
        before = _compact(_summary(y_all, Q_all))
        after = _compact(_summary(y_all, Q_all_after))
        s_vals = list(pooled[name]["s"].values())
        pooled_out[name] = {
            "n": len(y_all),
            "s_by_fold": pooled[name]["s"],
            "s_mean": round(float(np.mean(s_vals)), 6),
            "s_min": round(float(np.min(s_vals)), 6),
            "s_max": round(float(np.max(s_vals)), 6),
            "before": before,
            "after": after,
            "delta_coverage90": round(after["coverage90"] - before["coverage90"], 6),
            "delta_pinball_pct": round(
                100.0 * (after["mean_pinball"] - before["mean_pinball"]) / before["mean_pinball"], 3
            ),
        }
    return {
        "note": SCALE_DIAG_NOTE,
        "fit_rule": "fold's first test year (test_start .. test_start + 1 year, exclusive)",
        "eval_rule": "remaining test years of the fold",
        "s_bounds": [S_MIN, S_MAX],
        "per_fold": per_fold_out,
        "pooled_eval": pooled_out,
    }


def diagnose(h: int) -> dict:
    df = _load(h)
    targets = _prep(df)

    pooled = {
        name: _full(_summary(targets[name]["y"], targets[name]["Q"])) for name in TARGETS
    }

    per_fold: dict[str, dict] = {}
    for fn in FOLDS:
        entry: dict = {}
        for name in TARGETS:
            t = targets[name]
            m = t["fold"] == fn
            entry[name] = _compact(_summary(t["y"][m], t["Q"][m]))
        entry["n"] = int((df["fold"] == fn).sum())
        per_fold[fn] = entry

    classes: set[str] = set()
    for name in TARGETS:
        classes.update(np.unique(targets[name]["cls"]).tolist())
    per_class: dict[str, dict] = {}
    for c in sorted(classes):
        entry_c: dict = {"targets": {}}
        for name in TARGETS:
            t = targets[name]
            m = t["cls"] == c
            if not m.any():
                continue
            entry_c["targets"][name] = _compact(_summary(t["y"][m], t["Q"][m]))
            entry_c["n"] = int((df["cls"].astype(str) == c).sum())
        per_class[c] = entry_c

    scale_diag = _scale_diag(targets)
    return {
        "pooled": pooled,
        "per_fold": per_fold,
        "per_class": per_class,
        "scale_diag": scale_diag,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibration diagnostic for SKULD 1d predictions")
    ap.add_argument("--out", default=str(REP_PATH))
    args = ap.parse_args()

    result = {
        "meta": {
            "tf": TF,
            "horizons": list(HORIZONS),
            "folds": list(FOLDS),
            "levels": LEVELS,
            "targets": list(TARGETS),
            "generated_by": "scripts/calib_diag.py",
            "note": (
                "Calibration diagnostic only. Return quantiles qz_* are in z space and are "
                "multiplied by `scale` to obtain r space; M/m quantiles are already in log "
                "return units with m evaluated on |m_h|. Tiny non-monotone quantile crossings "
                "are removed by a cumulative maximum across levels."
            ),
            "scale_diag_note": SCALE_DIAG_NOTE,
            "scale_calibrator": {
                "form": "median + s * (q - median)",
                "objective": "mean pinball loss over all quantile levels",
                "s_bounds": [S_MIN, S_MAX],
            },
        },
        "horizons": {},
    }

    for h in HORIZONS:
        print(f"\n=== {TF} h={h} ===")
        res = diagnose(h)
        result["horizons"][f"h{h}"] = res

        print(" pooled (cov90 / cov50 / KS p / PIT dev / mean pinball):")
        for name in TARGETS:
            b = res["pooled"][name]
            c90 = b["coverage"]["0.05-0.95"]["empirical"]
            c50 = b["coverage"]["0.25-0.75"]["empirical"]
            print(
                f"   {name:9s} n={b['n']:6d} cov90={c90:.4f} cov50={c50:.4f} "
                f"ks_p={b['ks_p']:.3g} pit_dev={b['pit_deviation']:.4f} "
                f"pinball={b['mean_pinball']:.4f}"
            )
        print(" scale diagnostic (first test year fit -> rest of fold, pooled eval):")
        sd = res["scale_diag"]["pooled_eval"]
        for name in TARGETS:
            d = sd[name]
            print(
                f"   {name:9s} s={d['s_min']:.3f}..{d['s_max']:.3f} "
                f"cov90 {d['before']['coverage90']:.4f}->{d['after']['coverage90']:.4f} "
                f"pinball {d['before']['mean_pinball']:.5f}->{d['after']['mean_pinball']:.5f} "
                f"({d['delta_pinball_pct']:+.2f}%)"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1))
    print("\nwrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
