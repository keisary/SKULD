"""Phase C-bis — C12 (M1_lgb_clean) et C13 (M1_rank lambdarank) sur CS+CSB+Contexte."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lightgbm as lgb  # noqa: E402
import v4_phase_c_run as RUN  # noqa: E402
from skuld_v4 import phase_c_pipeline as PL  # noqa: E402


def lambdarank_fit_predict(df, cols, ys, di, fold, seed=0, n_levels=10):
    p = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[5], max_depth=4, num_leaves=15,
             min_data_in_leaf=300, learning_rate=0.05, feature_fraction=0.65, bagging_fraction=0.8,
             bagging_freq=1, lambda_l2=8.0, verbose=-1, num_threads=8, seed=seed, label_gain=[2 ** i - 1 for i in range(n_levels)])
    X = df[cols].to_numpy(np.float32)
    tr = (di <= fold["train_end"]) & np.isfinite(ys)
    idx = np.where(tr)[0]
    d = df["ts"].to_numpy()
    g = pd.Series(d[idx])
    sizes = g.groupby(g).size().to_numpy()
    # labels : rang par date 0..n_levels-1
    yv = ys[idx]
    lab = pd.Series(yv).groupby(g.to_numpy()).rank(pct=True).to_numpy()
    lab = np.minimum((lab * n_levels).astype(int), n_levels - 1).astype(float)
    ds = lgb.Dataset(X[idx], label=lab, group=sizes, free_raw_data=False)
    m = lgb.train(p, ds, num_boost_round=300)
    return m.predict(X)


def main() -> int:
    t0 = time.time()
    df, blocks = PL.load_merged()
    di = PL.date_factor(df)
    folds = PL.folds_from_qc()
    sigma = RUN.load_sigma(df)
    sf = RUN.build_sigma_full(df)
    sigma = {h: np.where(np.isfinite(sigma[h]), sigma[h], sf[h]) for h in PL.H_LIST}
    groups = PL.groups(df)
    cols = groups["cs"] + groups["ctx"]
    print("cols", len(cols), flush=True)

    # C12 : M1_lgb_clean (5 seeds, H=10/20/60)
    if "m1" in sys.argv:
        RUN.run_lgb(df, di, folds, sigma, cols, "M1_lgb_clean", seeds=(0, 1, 2, 3, 4), h_list=(10, 20, 60))
        print("C12 done %.0fs" % (time.time() - t0), flush=True)

    # C13 : M1_rank
    if "rank" in sys.argv:
        mu = {}
        for h in (10, 20, 60):
            s = sigma[h]
            for t in PL.TARGETS:
                y = df[RUN.tcol(h, t)].to_numpy(float)
                ys = np.clip(y / np.where(s > 0, s, np.nan), -4, 4)
                out = np.full(len(df), np.nan)
                for f in folds:
                    acc = np.zeros(len(df)); n = 0
                    tr = di <= f["train_end"]
                    valid = (di > int(f["train_end"] * 0.85)) & (di <= f["train_end"])
                    for sd in (0, 1, 2, 3, 4):
                        pr = lambdarank_fit_predict(df, cols, ys, di, f, seed=sd)
                        # calibrage cross-sectionnel sur la validation interne
                        k = PL.cs_scale(pr[valid], ys[valid], df["ts"].to_numpy()[valid])
                        if np.isfinite(k) and k > 0:
                            pr = pr * k
                        acc += np.where(np.isfinite(pr), pr, 0.0); n += 1
                    pred = acc / n
                    m = (di >= f["test_start"]) & (di <= f["test_end"]) & np.isfinite(pred)
                    out[m] = pred[m] * s[m]
                mu[(h, t)] = out
                print(f"  M1_rank {h} {t} done %.0fs" % (time.time() - t0), flush=True)
        RUN.save_oof("M1_rank", df, mu, sigma)
    print("ALL DONE %.0fs" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
