"""Construit les features et labels v4 (Phase B) + QC + manifeste SHA256. 0 essai.

Sorties : data/v4/features_v4.parquet, data/v4/labels_v4.parquet,
          data/v4/manifest.json, reports/v4_qc.json
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from skuld_v4 import breadth as BR  # noqa: E402
from skuld_v4 import features_v4 as F4  # noqa: E402
from skuld_v4 import heartbeat as HB  # noqa: E402
from skuld_v4 import labels_v4 as L4  # noqa: E402

V4 = ROOT / "data" / "v4"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    t0 = time.time()
    V4.mkdir(parents=True, exist_ok=True)
    HB.beat("orchestrator", "B", "build_panel_start", "running")
    panel = F4.load_panel()
    print("panel", panel.shape, "dates", panel["ts"].nunique(), "codes", panel["code"].nunique(), flush=True)

    feat, fmeta = F4.build_features_v4(panel)
    print("features", feat.shape, "in %.0fs" % (time.time() - t0), flush=True)

    # QC : doublons, couverture, collinéarité (sur un échantillon temporel)
    dup = int(feat.duplicated(["ts", "code"]).sum())
    fcols = fmeta["feature_cols"]
    sample = feat[fcols].iloc[::10]
    kept, dropped = F4.collinearity_filter(sample, thr=0.95)
    # colonnes constantes ou quasi vides
    nan_share = feat[fcols].isna().mean().sort_values(ascending=False)
    empty = [c for c in fcols if float(nan_share.get(c, 0)) > 0.95]
    keep_final = [c for c in kept if c not in set(empty)]

    feat_out = feat[["ts", "code", "available_at_utc", "staleness_days", "stale"] + keep_final].copy()
    feat_out.to_parquet(V4 / "features_v4.parquet", index=False)
    print("features written", feat_out.shape, flush=True)

    lab, lmeta = L4.build_labels_v4(panel)
    dup_l = int(lab.duplicated(["ts", "code"]).sum())
    lab.to_parquet(V4 / "labels_v4.parquet", index=False)
    print("labels written", lab.shape, flush=True)

    # splits walk-forward
    dates = pd.DatetimeIndex(sorted(panel["ts"].unique()))
    splits = L4.walk_forward_splits(dates)

    # breadth
    br = BR.run()
    bl = {str(k): v for k, v in br.get("by_year_book_a", {}).items()}

    qc = {"schema_version": "v4.0.0", "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "panel": {"rows": int(len(panel)), "dates": int(panel["ts"].nunique()), "codes": int(panel["code"].nunique()),
                    "start": str(panel["ts"].min().date()), "end": str(panel["ts"].max().date())},
          "features": {**{k: v for k, v in fmeta.items() if k not in ("feature_cols", "context")},
                       "context_meta": {k: v for k, v in fmeta["context"].items() if k != "cols"},
                       "duplicates": dup, "n_kept_after_collinearity": len(keep_final),
                       "n_dropped_collinear": len(dropped), "dropped_collinear": dropped[:60],
                       "empty_cols": empty,
                       "nan_share_top": {k: float(v) for k, v in nan_share.head(15).items()}},
          "labels": {**lmeta, "duplicates": dup_l, "splits": splits},
          "breadth": {"by_year_book_a": bl,
                      "marginal_macro": {k: {"delta": v["delta"]} for k, v in br["marginal_macro_series"]["plus"].items()},
                      "marginal_block": {k: {"delta": v["delta"]} for k, v in br["marginal_block_aggregates"]["plus"].items()}}}
    (ROOT / "reports" / "v4_qc.json").write_text(json.dumps(qc, indent=1), encoding="utf-8")

    files = ["exness_costs_v4.csv", "mt5_symbols.json", "features_v4.parquet", "labels_v4.parquet",
             "macro/macro_daily.parquet", "macro/macro_available_at.parquet", "macro/cftc_weekly.parquet"]
    man = {"schema_version": "v4.0.0", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "artifacts": {f: {"sha256": sha256(V4 / f), "bytes": int((V4 / f).stat().st_size)} for f in files
                         if (V4 / f).exists()},
           "counts": {"features_rows": int(len(feat_out)), "features_cols": len(keep_final),
                      "labels_rows": int(len(lab)), "n_dates": int(panel["ts"].nunique())}}
    (V4 / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")

    HB.beat("orchestrator", "B", "build_panel_done", "ok", elapsed_s=round(time.time() - t0, 1))
    print("QC:", json.dumps({k: qc["features"][k] for k in ("duplicates", "n_kept_after_collinearity",
                                                             "n_dropped_collinear")}), flush=True)
    print("done in %.0fs" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
