"""Compute GARCH(1,1)-t one-step sigma forecasts for every test row of each fold.

Output: out/base/{tf}_{fold}_garch.parquet with columns ts, code, sigma1, nu.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.models.baselines import garch_sigma_path  # noqa: E402
from skuld.panel import load_panel  # noqa: E402
from skuld.splits import FOLDS, _ts  # noqa: E402

OUT = ROOT / "out" / "base"


def compute_fold(args: tuple) -> dict:
    tf, fold_name = args
    fold = next(f for f in FOLDS[tf] if f.name == fold_name)
    t_end = _ts(fold.train_end)
    t0 = _ts(fold.test_start)
    t1 = _ts(fold.test_end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    t_start = time.time()

    panel = load_panel(tf, columns=["ts", "code", "ix", "close"])
    panel = panel.sort_values(["code", "ix"])
    rows = []
    for code, g in panel.groupby("code", observed=True):
        g = g.sort_values("ix")
        close = g["close"].to_numpy("float64")
        ts_ns = g["ts"].dt.as_unit("ns").astype("int64").to_numpy()
        logr = np.empty(len(close)); logr[0] = np.nan
        logr[1:] = np.log(close[1:] / close[:-1])
        train_mask = ts_ns <= int(t_end.value)
        test_mask = (ts_ns >= int(t0.value)) & (ts_ns <= int(t1.value))
        tr = logr[train_mask]
        te = logr[test_mask]
        if len(te) == 0:
            continue
        sig, nu = garch_sigma_path(tr, te)
        sub = g.loc[test_mask, ["ts"]].copy()
        sub["code"] = code
        sub["sigma1"] = sig
        sub["nu"] = nu
        rows.append(sub)
    out = pd.concat(rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{tf}_{fold_name}_garch.parquet"
    out.to_parquet(p, index=False)
    return {"tf": tf, "fold": fold_name, "rows": len(out), "elapsed_s": round(time.time() - t_start, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="1d", choices=["1d", "1h"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    jobs = [(args.tf, f.name) for f in FOLDS[args.tf]]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(compute_fold, j) for j in jobs]
        for fut in as_completed(futs):
            print(fut.result(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
