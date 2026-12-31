"""Phase C-bis — C10 (M3 : LGB log-RV + smearing + Ledoit-Wolf) et C11 (calibration causale mu & nu, CRPS vs B0)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lightgbm as lgb  # noqa: E402
from skuld_v4 import phase_c_pipeline as PL  # noqa: E402
from skuld_v4 import phase_c_eval as EV  # noqa: E402

PC = PL.PC
V4 = PL.V4
H_LIST = PL.H_LIST
TARGETS = PL.TARGETS
NU_GRID = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0)


def build_X(df, h):
    pr = PL.har_predictors(df, h)
    d = df[["ts", "code"]].merge(pr, on=["ts", "code"], how="left")
    extra = [c for c in ("ts_rv_20", "ts_rv_60", "ctx_vix", "ctx_slope_10y_2y") if c in df.columns]
    X = np.column_stack([d[["x_h", "x_5", "x_20", "x_60"]].to_numpy(float)] +
                        [df[c].to_numpy(float) for c in extra])
    return X, df[f"log_rv_{h}"].to_numpy(float)


def fit_lgb_logrv(X, y, di, folds, params, seed=0):
    """OOF + full : un modèle par fold (train ≤ train_end), un modèle global pour les lignes hors OOF."""
    out = np.full(len(y), np.nan)
    p = dict(params); p["seed"] = seed
    for f in folds:
        tr = (di <= f["train_end"]) & np.isfinite(y) & np.isfinite(X).all(axis=1)
        te = (di >= f["test_start"]) & (di <= f["test_end"])
        if tr.sum() < 2000:
            continue
        m = lgb.train(p, lgb.Dataset(X[tr], label=y[tr]), num_boost_round=300)
        mu = m.predict(X)
        resid = y[tr] - mu[tr]
        smear = float(np.mean(np.exp(resid)))
        s = np.sqrt(np.maximum(np.exp(mu), 0.0) * smear) * 1e4
        out[te] = s[te]
    # global (remplit les lignes d'entraînement)
    allok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    mg = lgb.train(p, lgb.Dataset(X[allok], label=y[allok]), num_boost_round=300)
    mu = mg.predict(X); smear = float(np.mean(np.exp(y[allok] - mu[allok])))
    sg = np.sqrt(np.maximum(np.exp(mu), 0.0) * smear) * 1e4
    out = np.where(np.isfinite(out), out, sg)
    return out


def main() -> int:
    df, blocks = PL.load_merged()
    di = PL.date_factor(df)
    folds = PL.folds_from_qc()
    params = dict(objective="l2", num_leaves=15, max_depth=4, min_data_in_leaf=500, learning_rate=0.05,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=8)
    sig_m3, report = {}, {}
    sig_har = pd.read_parquet(PC / "sigma_oof.parquet")
    for h in H_LIST:
        X, y = build_X(df, h)
        s = fit_lgb_logrv(X, y, di, folds, params)
        # calibration train (par fold, délai h) : E[r^2/s^2] = 1 sur r_raw
        yr = df[f"r_raw_bps_{h}"].to_numpy(float)
        sc = s.copy()
        for f in folds:
            tr = (di <= f["train_end"] - h) & np.isfinite(yr) & np.isfinite(sc) & (sc > 0)
            te = (di >= f["test_start"]) & (di <= f["test_end"])
            if tr.sum() > 500:
                c = float(np.sqrt(np.mean((yr[tr] / sc[tr]) ** 2)))
                sc[te] = sc[te] * c
        sig_m3[h] = sc
        te_all = np.zeros(len(df), bool)
        for f in folds:
            te_all |= (di >= f["test_start"]) & (di <= f["test_end"])
        rec = {}
        for nm, arr in (("har", sig_har[f"sigma_{h}"].to_numpy(float)), ("m3", sc)):
            ok = te_all & np.isfinite(arr) & (arr > 0)
            rec[nm] = {}
            for tg in ("r_raw", "eps_neut"):
                yv = df[f"{tg}_bps_{h}"].to_numpy(float)
                k = ok & np.isfinite(yv)
                rec[nm][tg] = float(np.mean((yv[k] / arr[k]) ** 2))
        report[f"h{h}"] = rec
        print(f"C10 h={h}: r2sigma har={ {k: round(v,3) for k,v in rec['har'].items()} } m3={ {k: round(v,3) for k,v in rec['m3'].items()} }", flush=True)

    # Ledoit-Wolf sur rendements 5j (proxy, 2j absent du panneau scellé)
    from sklearn.covariance import LedoitWolf
    piv = df.pivot_table(index="ts", columns="code", values="r_raw_bps_5")
    Xr = piv.dropna(how="all").fillna(0.0).to_numpy(float)
    lw = LedoitWolf().fit(Xr)
    lw_out = {"schema_version": "v4.0.0", "proxy": "rendements 5j (r_raw_bps_5) — 2j absent du panneau scelle",
              "n_obs": int(len(Xr)), "shrinkage": float(lw.shrinkage_),
              "codes": list(piv.columns), "cov": lw.covariance_.tolist(),
              "corr": (lw.covariance_ / np.outer(np.sqrt(np.diag(lw.covariance_)), np.sqrt(np.diag(lw.covariance_)))).tolist()}
    (V4 / "frozen").mkdir(parents=True, exist_ok=True)
    (V4 / "frozen" / "ledoit_wolf_m3.json").write_text(json.dumps(lw_out), encoding="utf-8")

    pd.DataFrame({f"sigma_m3_{h}": sig_m3[h] for h in H_LIST}).to_parquet(PC / "sigma_m3_full.parquet", index=False)
    (ROOT / "reports" / "v4_phase_cbis_c10.json").write_text(json.dumps(
        {"r2_sigma_oof": report, "ledoit_wolf_shrinkage": float(lw.shrinkage_),
         "ledoit_wolf_n_obs": int(len(Xr))}, indent=1), encoding="utf-8")

    # ---------------- C11 : calibration causale k_cs et nu ; CRPS vs B0 avec sigma_M3
    models = [m for m in ("B1", "M1_lgb", "M2_tf", "E") if (PC / f"oof_{m}.parquet").exists()]
    oofs = {m: pd.read_parquet(PC / f"oof_{m}.parquet") for m in models}
    fid = np.full(len(df), -1)
    for i, f in enumerate(folds):
        fid[(di >= f["test_start"]) & (di <= f["test_end"])] = i
    out11 = {}
    rng = np.random.default_rng(0)
    for h in H_LIST:
        s = sig_m3[h]
        for tg in TARGETS:
            y = df[f"{tg}_bps_{h}"].to_numpy(float)
            base_ok = np.isfinite(y) & np.isfinite(s) & (s > 0) & (fid >= 0)
            def crps_vec(mu, s_, nu):
                taus = (np.arange(41) + 0.5) / 41
                z = stats.t.ppf(taus, nu)
                sc = s_ * np.sqrt((nu - 2) / nu)
                q = mu[:, None] + sc[:, None] * z[None, :]
                return EV.crps_from_quantiles(y, q)
            c_b0 = crps_vec(np.zeros(len(df)), s, 5.0)
            rec = {"n": int(base_ok.sum()), "crps_b0_nu5": float(np.nanmean(c_b0[base_ok]))}
            for m in models:
                mu = oofs[m][f"mu_{h}_{tg}"].to_numpy(float)
                ok = base_ok & np.isfinite(mu)
                if ok.sum() < 2000:
                    continue
                # k_cs causal : par fold, estimé sur les folds passés (délai h)
                mu_cal = np.full(len(df), np.nan)
                ks = []
                for i in range(len(folds)):
                    te = ok & (fid == i)
                    past = ok & (fid >= 0) & (fid < i)
                    k = 1.0
                    if past.sum() > 3000:
                        num = 0.0; den = 0.0
                        d = pd.DataFrame({"ts": df["ts"].to_numpy()[past], "m": mu[past], "y": y[past]}).dropna()
                        g = d.groupby("ts")
                        num = float(g.apply(lambda gg: np.cov(gg["m"], gg["y"])[0, 1] if len(gg) > 4 else np.nan, include_groups=False).sum())
                        den = float(g["m"].var().sum())
                        if den > 0:
                            k = num / den
                    ks.append(k)
                    mu_cal[te] = mu[te] * k
                okc = ok & np.isfinite(mu_cal)
                # nu : choisi sur passé (fold 0: 5)
                z = (y[okc] - mu_cal[okc]) / s[okc]
                nun = 5.0
                if len(z) > 5000:
                    best = None
                    zz = z[np.isfinite(z)]
                    if len(zz) > 20000:
                        zz = zz[:: max(1, len(zz) // 20000)]
                    for nu in NU_GRID:
                        ll = float(np.mean(stats.t.logpdf(zz, nu)))
                        if best is None or ll > best[1]:
                            best = (nu, ll)
                    nun = best[0]
                c_cal = crps_vec(mu_cal, s, nun)
                d_ = c_cal[okc] - c_b0[okc]
                # bootstrap par blocs de dates (IC95 de la difference moyenne)
                dts = pd.Series(d_, index=pd.DatetimeIndex(df["ts"].to_numpy()[okc])).groupby(level=0).mean()
                vals = dts.to_numpy(float)
                boots = []
                for _ in range(100):
                    idx = rng.integers(0, len(vals), len(vals))
                    boots.append(np.mean(vals[idx]))
                lo, hi = np.percentile(boots, [2.5, 97.5])
                rec[m] = {"k_mean": float(np.mean(ks)), "nu": nun,
                          "crps_cal": float(np.nanmean(c_cal[okc])),
                          "crps_raw_nu5": float(np.nanmean(crps_vec(mu, s, 5.0)[okc])),
                          "delta_vs_b0": float(np.mean(d_)), "ci95": [float(lo), float(hi)]}
            out11[f"{h}_{tg}"] = rec
            print(f"C11 h={h} {tg}: B0 {rec['crps_b0_nu5']:.1f} | " + " ".join(
                f"{m} cal {rec[m]['crps_cal']:.1f} (d {rec[m]['delta_vs_b0']:+.1f}, CI [{rec[m]['ci95'][0]:+.1f},{rec[m]['ci95'][1]:+.1f}], nu {rec[m]['nu']})"
                for m in models if m in rec), flush=True)
    (ROOT / "reports" / "v4_phase_cbis_c11.json").write_text(json.dumps(out11, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
