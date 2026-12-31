"""SKULD v4 Phase C — runner : B0, B1, ablation, B2 (HMM), M1 (LightGBM), M3 (HAR+LGB log-RV),
E (stacking), CQR Mondrian, évaluation + OOF gelé. 0 essai hors registre (chaque essai est déclaré avant)."""
from __future__ import annotations

import argparse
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

from skuld_v4 import phase_c_eval as EV  # noqa: E402
from skuld_v4 import phase_c_pipeline as PL  # noqa: E402
from skuld_v4 import registry as RG  # noqa: E402
from skuld_v4 import heartbeat as HB  # noqa: E402

V4 = PL.V4; PC = PL.PC; H_LIST = PL.H_LIST; TARGETS = PL.TARGETS


def tcol(h, t):
    return f"{t}_bps_{h}"


def ensure_pc():
    PC.mkdir(parents=True, exist_ok=True)


def save_oof(name: str, df: pd.DataFrame, mu: dict, sigma: dict):
    out = df[["ts", "code"]].copy()
    for (h, t), arr in mu.items():
        out[f"mu_{h}_{t}"] = arr
    for h, arr in sigma.items():
        out[f"sigma_{h}"] = arr
    out.to_parquet(PC / f"oof_{name}.parquet", index=False)


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------- sigma
def build_sigma(df, di, folds) -> pd.DataFrame:
    """σ̂ HAR par horizon, OOF (uniquement les lignes des fenêtres de test)."""
    sig = {}
    for h in H_LIST:
        s = np.full(len(df), np.nan)
        for f in folds:
            sv = PL.fit_sigma_har(df, h, f)
            m = (di >= f["test_start"]) & (di <= f["test_end"]) & np.isfinite(sv)
            s[m] = sv[m]
        sig[h] = s
        log(f"sigma HAR h={h}: n={np.isfinite(s).sum()}, median={np.nanmedian(s):.1f} bps")
    return {h: sig[h] for h in H_LIST}


def build_sigma_full(df) -> dict:
    """σ̂ HAR ajusté sur tout l'échantillon (pour les lignes d'entraînement hors fenêtres OOF)."""
    out = {}
    for h in H_LIST:
        pred = PL.har_predictors(df, h)
        d = df[["ts", "code", f"log_rv_{h}"]].merge(pred, on=["ts", "code"], how="left")
        X = d[["x_h", "x_5", "x_20", "x_60"]].to_numpy(float)
        y = d[f"log_rv_{h}"].to_numpy(float)
        ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
        Xa = np.column_stack([np.ones(len(X)), X])
        coef = np.linalg.lstsq(Xa[ok], y[ok], rcond=None)[0]
        mu = Xa @ coef
        smear = float(np.mean(np.exp(y[ok] - mu[ok])))
        sig = np.sqrt(np.maximum(np.exp(np.where(np.isfinite(mu), mu, np.nan)) * smear, 0.0)) * 1e4
        yr = df[f"r_raw_bps_{h}"].to_numpy(float)
        mk = np.isfinite(yr) & np.isfinite(sig) & (sig > 0)
        c = float(np.sqrt(np.mean((yr[mk] / sig[mk]) ** 2))) if mk.sum() > 500 else 1.0
        out[h] = sig * (c if np.isfinite(c) and c > 0 else 1.0)
    return out


def load_sigma(df):
    p = PC / "sigma_oof.parquet"
    if p.exists():
        d = pd.read_parquet(p)
        if len(d) == len(df) and all(f"sigma_{h}" in d.columns for h in H_LIST):
            return {h: d[f"sigma_{h}"].to_numpy(float) for h in H_LIST}
    return None


# --------------------------------------------------------------------------- B0
def run_b0(df, di, folds, sigma, out_csv="b0"):
    """B0 : μ = 0 (+ variante dérive par actif)."""
    mu = {}
    for h in H_LIST:
        for t in TARGETS:
            mu[(h, t)] = np.zeros(len(df))
    save_oof("B0", df, mu, sigma)
    return mu


# --------------------------------------------------------------------------- B1 / ablation / B2
def run_ridge(df, di, folds, sigma, cols, name, tgt_list=TARGETS, h_list=H_LIST):
    mu = {}
    for h in h_list:
        for t in tgt_list:
            y = df[tcol(h, t)].to_numpy(float)
            s = sigma[h]
            ys = np.clip(y / np.where(s > 0, s, np.nan), -4.0, 4.0)   # standardisation + winsorisation ±4σ
            out = np.full(len(df), np.nan)
            for f in folds:
                df2 = df.assign(_y=ys)
                pred = PL.ridge_fit_predict(df2, cols, "_y", h, f, di)
                m = (di >= f["test_start"]) & (di <= f["test_end"]) & np.isfinite(pred)
                out[m] = pred[m] * s[m]
            mu[(h, t)] = out
    save_oof(name, df, mu, sigma)
    return mu


# --------------------------------------------------------------------------- M1 LightGBM
LGB_PARAMS = dict(objective="huber", alpha=0.6, max_depth=4, num_leaves=15, min_data_in_leaf=300,
                  learning_rate=0.02, feature_fraction=0.65, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=8.0, verbose=-1, num_threads=8, seed=0, deterministic=True)


def lgb_fit_predict(df, cols, y, di, fold, params=None, seed=0, n_estimators=600):
    import lightgbm as lgb
    p = dict(LGB_PARAMS); p["seed"] = seed; p["bagging_seed"] = seed + 1; p["feature_fraction_seed"] = seed + 2
    X = df[cols].to_numpy(np.float32)
    tr = di <= fold["train_end"]
    ok = np.isfinite(y)
    # validation interne chronologique (derniers 15 % du train, purge 60)
    t_end = fold["train_end"]; v_start = int(t_end * 0.85)
    valid = (di > v_start) & (di <= t_end) & ok
    fit = (di <= v_start - 60) & ok
    dtr = lgb.Dataset(X[fit], label=y[fit], free_raw_data=True)
    dva = lgb.Dataset(X[valid], label=y[valid], reference=dtr, free_raw_data=True)
    m = lgb.train(p, dtr, num_boost_round=n_estimators, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)])
    pv = m.predict(X[valid], num_iteration=m.best_iteration)
    k_cs = PL.cs_scale(pv, y[valid], df["ts"].to_numpy()[valid])
    return m.predict(X, num_iteration=m.best_iteration) * k_cs


def run_lgb(df, di, folds, sigma, cols, name="M1_lgb", seeds=(0, 1, 2), h_list=H_LIST, tgt_list=TARGETS):
    mu = {}
    for h in h_list:
        for t in tgt_list:
            y = df[tcol(h, t)].to_numpy(float)
            # cible standardisée
            ys = np.clip(y / np.where(np.isfinite(sigma[h]) & (sigma[h] > 0), sigma[h], np.nan), -4.0, 4.0)
            out = np.full(len(df), np.nan); cnt = np.zeros(len(df))
            for f in folds:
                acc = np.zeros(len(df)); n = 0
                for sd in seeds:
                    pr = lgb_fit_predict(df, cols, ys, di, f, seed=sd)
                    acc += np.where(np.isfinite(pr), pr, 0.0); n += 1
                pred = acc / max(n, 1)
                m = (di >= f["test_start"]) & (di <= f["test_end"]) & np.isfinite(pred)
                out[m] = pred[m] * sigma[h][m]; cnt[m] += 1
            mu[(h, t)] = out
            log(f"  {name} h={h} {t}: n={np.isfinite(out).sum()}")
    save_oof(name, df, mu, sigma)
    return mu


# --------------------------------------------------------------------------- M3 (HAR + LGB log-RV)
def run_m3(df, di, folds, sigma, cols, name="M3_lgb_rv"):
    """σ̂_LGB sur log_rv_h : features = prédicteurs HAR + contexte ; smearing de Duan ; compare à HAR."""
    out = {}
    for h in H_LIST:
        sv_all = np.full(len(df), np.nan)
        for f in folds:
            import lightgbm as lgb
            pr = PL.har_predictors(df, h)
            d = df[["ts", "code", f"log_rv_{h}"]].merge(pr, on=["ts", "code"], how="left")
            tr = di <= f["train_end"]
            y = d[f"log_rv_{h}"].to_numpy(float)
            X = np.column_stack([d[["x_h", "x_5", "x_20", "x_60"]].to_numpy(float),
                                 df["ts_rv_20"].to_numpy(float), df["ctx_vix"].to_numpy(float) if "ctx_vix" in df.columns else np.zeros(len(df))])
            ok = tr & np.isfinite(y) & np.isfinite(X).all(axis=1)
            t_end = f["train_end"]; v_start = int(t_end * 0.85)
            valid = np.where(ok & (di > v_start) & (di <= t_end))[0]
            fit = np.where(ok & (di <= v_start - 60))[0]
            p = dict(LGB_PARAMS); p.update(objective="l2", num_leaves=15, max_depth=4, min_data_in_leaf=500)
            if len(valid) < 100 or len(fit) < 500:
                continue
            dtr = lgb.Dataset(X[fit], label=y[fit]); dva = lgb.Dataset(X[valid], label=y[valid], reference=dtr)
            m = lgb.train(p, dtr, num_boost_round=400, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)])
            mu_log = m.predict(X, num_iteration=m.best_iteration)
            resid = y[fit] - m.predict(X[fit], num_iteration=m.best_iteration)
            smear = float(np.mean(np.exp(resid)))
            s = np.sqrt(np.maximum(np.exp(mu_log) * smear, 0.0)) * 1e4
            mrow = (di >= f["test_start"]) & (di <= f["test_end"]) & np.isfinite(s)
            sv_all[mrow] = s[mrow]
        out[h] = sv_all
        log(f"M3 lgb log_rv h={h}: n={np.isfinite(sv_all).sum()}")
    out_df = pd.DataFrame({f"sigma_{h}": out[h] for h in H_LIST})
    out_df.to_parquet(PC / "sigma_m3.parquet", index=False)
    return out


# --------------------------------------------------------------------------- evaluation helpers
def load_oof(name):
    return pd.read_parquet(PC / f"oof_{name}.parquet")


def eval_oof(df, name, sigma, blocks, sp500_by_h, qcols_from_sigma=True):
    """Évalue un modèle : pour chaque h, target → IC, t_DK, β/R² sp500, CRPS (loi t), E[r²/σ̂²], cov80.",
    Quantiles : μ ± σ·t_{τ,ν} avec σ = sigma[h]."""
    o = load_oof(name)
    res = {}
    for h in H_LIST:
        if f"sigma_{h}" not in o.columns:
            continue
        s = o[f"sigma_{h}"].to_numpy(float)
        sp = sp500_by_h[h]
        for t in TARGETS:
            if f"mu_{h}_{t}" not in o.columns:
                continue
            mu = o[f"mu_{h}_{t}"].to_numpy(float)
            y = df[tcol(h, t)].to_numpy(float)
            ok = np.isfinite(mu) & np.isfinite(y) & np.isfinite(s) & (s > 0)
            d = pd.DataFrame({"ts": df["ts"], "code": df["code"], "mu": mu, "y": y, "s": s})[ok].copy()
            if len(d) < 1000:
                res[f"{h}_{t}"] = {"n": int(len(d))}
                continue
            # CRPS via quantiles t
            taus = (np.arange(41) + 0.5) / 41
            z = PL.stats.t.ppf(taus, PL.NU_T)
            scale = d["s"].to_numpy(float) * np.sqrt((PL.NU_T - 2) / PL.NU_T)
            q = d["mu"].to_numpy(float)[:, None] + scale[:, None] * z[None, :]
            c = EV.crps_from_quantiles(d["y"].to_numpy(float), q)
            pit = PL.stats.t.cdf((d["y"].to_numpy(float) - d["mu"].to_numpy(float)) / scale, PL.NU_T)
            cov80 = float(np.mean((pit >= 0.1) & (pit <= 0.9)))
            r = EV.evaluate_predictions(d.rename(columns={"mu": "pred", "y": "tgt"}), "pred", "tgt", h, blocks, sp)
            r.update({"crps": float(np.mean(c)), "cov80": cov80,
                      "r2_sigma": float(np.mean((d["y"] / d["s"]) ** 2)),
                      "n": int(len(d)), "n_dates": int(d["ts"].nunique())})
            res[f"{h}_{t}"] = r
    return res


def sp500_series(df, h):
    w = df[df["code"] == "USA500.IDX-USD"].set_index("ts")[tcol(h, "r_raw")]
    return w


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="sigma,b0")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    ensure_pc()
    t0 = time.time()
    df, blocks = PL.load_merged()
    di = PL.date_factor(df)
    folds = PL.folds_from_qc()
    log(f"data {df.shape} dates={df['ts'].nunique()} folds={len(folds)}")
    blk_ser = pd.Series(blocks)
    groups = PL.groups(df)
    all_cols = groups["ts"] + groups["cs"] + groups["ctx"]

    parts = args.only.split(",")
    sigma = load_sigma(df)
    if sigma is None:
        sigma = build_sigma(df, di, folds)
        pd.DataFrame({f"sigma_{h}": sigma[h] for h in H_LIST}).to_parquet(PC / "sigma_oof.parquet", index=False)
        log(f"sigma built in {time.time()-t0:.0f}s")
    sf = build_sigma_full(df)
    sigma_full = sf
    sigma = {h: np.where(np.isfinite(sigma[h]), sigma[h], sigma_full[h]) for h in H_LIST}
    if "b0" in parts:
        run_b0(df, di, folds, sigma)
        log("B0 done")
    if "b1" in parts:
        run_ridge(df, di, folds, sigma, all_cols, "B1")
        log(f"B1 done {time.time()-t0:.0f}s")
    if "ablation" in parts:
        run_ridge(df, di, folds, sigma, groups["ts"], "B1_ts", tgt_list=("eps_neut",), h_list=(20,))
        run_ridge(df, di, folds, sigma, groups["cs"], "B1_cs", tgt_list=("eps_neut",), h_list=(20,))
        log(f"ablation done {time.time()-t0:.0f}s")
    if "b2" in parts:
        hf = PL.build_hmm_features(df)
        df = df.merge(hf, on="ts", how="left")
        df["hmm_p0"] = df["hmm_p0"].fillna(0.5); df["hmm_p1"] = df["hmm_p1"].fillna(0.5)
        (df[["ts", "code", "hmm_p0", "hmm_p1"]]).to_parquet(PC / "hmm_features.parquet", index=False)
        run_ridge(df, di, folds, sigma, all_cols + ["hmm_p0", "hmm_p1"], "B2")
        log(f"B2 done {time.time()-t0:.0f}s")
    if "m3" in parts:
        run_m3(df, di, folds, sigma, all_cols)
        log(f"M3 done {time.time()-t0:.0f}s")
    if "m1" in parts:
        sd = tuple(int(x) for x in args.seeds.split(","))
        run_lgb(df, di, folds, sigma, all_cols, "M1_lgb", seeds=sd)
        log(f"M1 done {time.time()-t0:.0f}s")
    log("ALL DONE %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
