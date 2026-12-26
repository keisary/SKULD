"""CHANTIER 1 — specialists_pooled multi-seed (T65 : leaves 31 / min_child 200 ; T66 : leaves 15 / min_child 300).

Réutilise la logique de exp_v3_specialists._fit_predict_mse (LGBMRegressor par classe sur z_h20_cs,
early stopping l2 sur les 15 % dernières dates) — sans les blocs OOF ni les combinaisons.
Écrit out/ch1_spec_<tag>/h20/f{k}_s{seed}.parquet (ts, code, cls, fold, seed, spec, r_h20, z_h20_cs, scale).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v3a1_common as C  # noqa: E402
import exp_v3_specialists as S  # noqa: E402
from skuld.splits import split_panel  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3  # noqa: E402

H = C.H
CLASSES = ["fx", "index", "metal"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--min-child", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    C.PARAMS = dict(C.PARAMS)
    C.PARAMS["num_leaves"] = int(args.leaves)
    C.PARAMS["min_child_samples"] = int(args.min_child)

    panel = C.load_panel()
    out_root = Path(args.out_dir)
    (out_root / f"h{H}").mkdir(parents=True, exist_ok=True)
    fold_names = args.folds or [f.name for f in FOLDS_1D_V3]
    folds = {f.name: f for f in FOLDS_1D_V3}
    t0 = time.time()
    for fn in fold_names:
        path = out_root / f"h{H}" / f"{fn}_s{args.seed}.parquet"
        if args.skip_train and path.exists():
            print("skip", path.name, flush=True)
            continue
        fold = folds[fn]
        train, test = split_panel(panel, fold, H)
        tr = S._prep(train)
        te = test.sort_values(["ts", "code"]).reset_index(drop=True)
        spec = np.full(len(te), np.nan)
        for c in CLASSES:
            m_tr = (tr["cls"] == c).to_numpy()
            m_te = (te["cls"] == c).to_numpy()
            if m_te.sum() == 0:
                continue
            sp, it = S._fit_predict_mse(tr.loc[m_tr], te.loc[m_te], args.seed, args.n_jobs)
            spec[m_te] = sp
        out = pd.DataFrame({"ts": te["ts"].to_numpy(), "code": te["code"].astype(str).to_numpy(),
                            "cls": te["cls"].astype(str).to_numpy(), "fold": fn, "seed": int(args.seed),
                            "spec": spec, "r_h20": te["r_h20"].to_numpy("float64"),
                            "z_h20_cs": te["z_h20_cs"].to_numpy("float64"),
                            "scale": te["scale"].to_numpy("float64")})
        out.to_parquet(path, index=False)
        print(f"{args.tag} {fn} s{args.seed}: n={len(out)} finite={np.isfinite(spec).mean():.3f} "
              f"t={time.time()-t0:.0f}s", flush=True)
    print(f"done {args.tag} s{args.seed} in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
