"""Refresh the GARCH baseline columns (sigma1, nu) inside saved prediction files.

Phase-1 predictions embedded the GARCH baseline computed by the buggy path (constant-vol fallback,
nu=8 everywhere). After fixing skuld.models.baselines.garch_sigma_path and rebuilding
out/base/{tf}_{fold}_garch.parquet, this script rewrites sigma1/nu in each out/preds file from the
fresh baseline so eval_heads.py compares the heads against a real GARCH(1,1)-t.

Usage: python scripts/refresh_garch_baseline.py --tf 1d [--seeds 0 1] [--dry-run]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="1d", choices=["1d", "1h"])
    ap.add_argument("--preds-root", default=str(ROOT / "out" / "preds"))
    ap.add_argument("--base-dir", default=str(ROOT / "out" / "base"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    preds_root = Path(args.preds_root) / args.tf
    base_dir = Path(args.base_dir)
    n_files = 0
    for hdir in sorted(preds_root.iterdir()):
        if not hdir.is_dir() or not hdir.name.startswith("h"):
            continue
        for s in args.seeds:
            for p in sorted(hdir.glob(f"f*_s{s}.parquet")):
                fold = p.name.split("_")[0]  # f1..f5
                g = pd.read_parquet(base_dir / f"{args.tf}_{fold}_garch.parquet")
                g["ts"] = pd.to_datetime(g["ts"], utc=True).dt.as_unit("ns")
                df = pd.read_parquet(p)
                df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.as_unit("ns")
                keep = [c for c in df.columns if c not in ("sigma1", "nu")]
                df = df[keep].merge(g[["ts", "code", "sigma1", "nu"]], on=["ts", "code"], how="left")
                nmatch = int(df["sigma1"].notna().sum())
                print(f"{p.relative_to(preds_root)}: rows {len(df)} matched {nmatch} nu8 {float((df['nu']==8.0).mean()):.3f}")
                if not args.dry_run:
                    df.to_parquet(p, index=False)
                n_files += 1
    print("files updated:", n_files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
