"""Phase C-bis repère : fix C10 (sigma_target direct par cible) + C11 (k_cs borne [0,1], CRPS vs B0)."""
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

from skuld_v4 import phase_c_pipeline as PL  # noqa: E402
from skuld_v4 import phase_c_eval as EV  # noqa: E402

PC = PL.PC
H_LIST = PL.H_LIST
TARGETS = PL.TARGETS
NU_GRID = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0)


def har_sigma_target(df, h, tg, di, folds):
    """σ̂_target : OLS HAR sur log(y²+eps) (y = cible), smearing Duan, calibration train E[y²/σ²]=1 avec délai h."""
    y = df[f"{tg}_bps_{h}"].to_numpy(float)
    pr = PL.har_predictors(df, h)
    d = df[["ts", "code"]].merge(pr, on=["ts", "code"], how="left")
    X = d[["x_h", "x_5", "x_20", "x_60"]].to_numpy(float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    ly = np.log(y ** 2 + 1e-6)
    Xa = np.column_stack([np.ones(len(X)), X])
    out = np.full(len(df), np.nan)
    for f in folds:
        tr = (di <= f["train_end"] - h) & ok & np.isfinite(ly)
        te = (di >= f["test_start"]) & (di <= f["test_end"])
        if tr.sum() < 2000:
            continue
        coef = np.linalg.lstsq(Xa[tr], ly[tr], rcond=None)[0]
        mu = Xa @ coef
        smear = float(np.mean(np.exp(ly[tr] - mu[tr])))
        s = np.sqrt(np.maximum(np.exp(mu), 0.0) * smear) * 1e4
        c = float(np.sqrt(np.mean((y[tr] / s[tr]) ** 2)))
        out[te] = s[te] * c
    # complement global (lignes hors OOF) pour usage éventuel
    allok = ok & np.isfinite(ly)
    coef = np.linalg.lstsq(Xa[allok], ly[allok], rcond=None)[0]
    mu = Xa @ coef
    smear = float(np.mean(np.exp(ly[allok] - mu[allok])))
    sg = np.sqrt(np.maximum(np.exp(mu), 0.0) * smear) * 1e4
    c = float(np.sqrt(np.mean((y[allok] / sg[allok]) ** 2)))
    sg = sg * c
    out = np.where(np.isfinite(out), out, sg)
    return out


def main() -> int:
    df, blocks = PL.load_merged()
    di = PL.date_factor(df)
    folds = PL.folds_from_qc()
    te_all = np.zeros(len(df), bool)
    for f in folds:
        te_all |= (di >= f["test_start"]) & (di <= f["test_end"])
    sig = {}
    r2 = {}
    for h in H_LIST:
        for tg in TARGETS:
            s = har_sigma_target(df, h, tg, di, folds)
            sig[(h, tg)] = s
            y = df[f"{tg}_bps_{h}"].to_numpy(float)
            k = te_all & np.isfinite(y) & np.isfinite(s) & (s > 0)
            r2[f"{h}_{tg}"] = float(np.mean((y[k] / s[k]) ** 2))
            print(f"sigma_target h={h} {tg}: E[y2/s2] OOF = {r2[f'{h}_{tg}']:.3f}", flush=True)
    pd.DataFrame({f"sigmat_{h}_{tg}": sig[(h, tg)] for h in H_LIST for tg in TARGETS}).to_parquet(
        PC / "sigma_target_full.parquet", index=False)

    # ---------- C11 : CRPS avec sigma_target et k_cs borné [0,1]
    models = [m for m in ("B1", "M1_lgb", "M2_tf", "E", "M1_lgb_clean") if (PC / f"oof_{m}.parquet").exists()]
    oofs = {m: pd.read_parquet(PC / f"oof_{m}.parquet") for m in models}
    fid = np.full(len(df), -1)
    for i, f in enumerate(folds):
        fid[(di >= f["test_start"]) & (di <= f["test_end"])] = i
    rng = np.random.default_rng(0)
    out11 = {"r2_sigma_target_oof": r2, "crps": {}}
    for h in H_LIST:
        for tg in TARGETS:
            s = sig[(h, tg)]
            y = df[f"{tg}_bps_{h}"].to_numpy(float)
            ok0 = np.isfinite(y) & np.isfinite(s) & (s > 0) & (fid >= 0)
            taus = (np.arange(41) + 0.5) / 41

            def crps(mu, nu):
                z = stats.t.ppf(taus, nu); sc = s * np.sqrt((nu - 2) / nu)
                q = mu[:, None] + sc[:, None] * z[None, :]
                return EV.crps_from_quantiles(y, q)

            rec = {"b0_nu5": float(np.nanmean(crps(np.zeros(len(df)), 5.0)[ok0]))}
            for m in models:
                col = f"mu_{h}_{tg}"
                if col not in oofs[m].columns:
                    continue
                mu = oofs[m][col].to_numpy(float)
                ok = ok0 & np.isfinite(mu)
                if ok.sum() < 2000:
                    continue
                muc = np.full(len(df), np.nan)
                for i in range(len(folds)):
                    te = ok & (fid == i)
                    past = ok & (fid >= 0) & (fid < i)
                    k = 1.0
                    if past.sum() > 3000:
                        d = pd.DataFrame({"ts": df["ts"].to_numpy()[past], "m": mu[past], "y": y[past]}).dropna()
                        g = d.groupby("ts")
                        num = float(g.apply(lambda gg: np.cov(gg["m"], gg["y"])[0, 1] if len(gg) > 4 else np.nan,
                                            include_groups=False).sum())
                        den = float(g["m"].var().sum()) + 1e-6
                        k = float(np.clip(num / den, 0.0, 1.0))
                    muc[te] = mu[te] * k
                okc = ok & np.isfinite(muc)
                z = (y[okc] - muc[okc]) / s[okc]
                best = None
                zz = z[np.isfinite(z)]
                if len(zz) > 20000:
                    zz = zz[:: len(zz) // 20000]
                for nu in NU_GRID:
                    ll = float(np.mean(stats.t.logpdf(zz, nu))) if len(zz) else -1e18
                    if best is None or ll > best[1]:
                        best = (nu, ll)
                nun = best[0] if best else 5.0
                c_cal = crps(muc, nun); c_b0 = crps(np.zeros(len(df)), nun)
                dd = c_cal[okc] - c_b0[okc]
                dts = pd.Series(dd, index=pd.DatetimeIndex(df["ts"].to_numpy()[okc])).groupby(level=0).mean().to_numpy()
                boots = [float(np.mean(dts[rng.integers(0, len(dts), len(dts))])) for _ in range(100)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                rec[m] = {"crps_cal": float(np.mean(c_cal[okc])), "crps_b0_same": float(np.mean(c_b0[okc])),
                          "delta": float(np.mean(dd)), "ci95": [float(lo), float(hi)], "nu": nun}
                print(f"  h{h} {tg} {m}: d {rec[m]['delta']:+.2f} CI [{lo:+.2f},{hi:+.2f}] nu {nun}", flush=True)
            out11["crps"][f"{h}_{tg}"] = rec
    (ROOT / "reports" / "v4_phase_cbis_fix.json").write_text(json.dumps(out11, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
