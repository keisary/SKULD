"""C15 E_v2 (horizon-specialist) + C16 CQR Mondrian + gel OOF c-bis + clôture registre."""
from __future__ import annotations

import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from skuld_v4 import phase_c_pipeline as PL  # noqa: E402
from skuld_v4 import phase_c_eval as EV  # noqa: E402
from skuld_v4 import registry as RG  # noqa: E402

PC = PL.PC; H3 = (10, 20, 60); TG = PL.TARGETS
CAND = {10: ["M1_lgb", "M1_lgb_clean", "M1_rank", "M2_tf_v2", "B1"],
        20: ["M1_lgb", "M1_lgb_clean", "M1_rank", "M2_tf_v2", "B1"],
        60: ["B1", "B2", "M2_tf_v2", "M1_lgb_clean", "M1_rank"]}


def main():
    df, blocks = PL.load_merged()
    di = PL.date_factor(df); folds = PL.folds_from_qc()
    fid = np.full(len(df), -1)
    for i, f in enumerate(folds):
        fid[(di >= f["test_start"]) & (di <= f["test_end"])] = i
    sigt = pd.read_parquet(PC / "sigma_target_full.parquet")
    S = {(h, t): sigt[f"sigmat_{h}_{t}"].to_numpy(float) for h in PL.H_LIST for t in TG}
    names = ["B0", "B1", "B2", "M1_lgb", "M1_lgb_clean", "M1_rank", "M2_tf", "M2_tf_v2", "E"]
    oofs = {m: pd.read_parquet(PC / f"oof_{m}.parquet") for m in names if (PC / f"oof_{m}.parquet").exists()}
    print("oofs:", list(oofs))

    def daily_ic(pred, y, ts):
        d = pd.DataFrame({"ts": ts, "p": pred, "y": y}).dropna()
        return d.groupby("ts").apply(lambda g: EV._pearson(g["p"], g["y"]), include_groups=False)

    out = df[["ts", "code"]].copy()
    qc = {}
    for h in H3:
        for t in TG:
            y = df[f"{t}_bps_{h}"].to_numpy(float); s = S[(h, t)]
            cands = [m for m in CAND[h] if m in oofs and f"mu_{h}_{t}" in oofs[m].columns]
            M = {m: oofs[m][f"mu_{h}_{t}"].to_numpy(float) for m in cands}
            mu = np.full(len(df), np.nan)
            for i in range(len(folds)):
                te = fid == i
                past = (fid >= 0) & (fid < i)
                w = {}
                for m in cands:
                    ok = past & np.isfinite(M[m]) & np.isfinite(y)
                    if ok.sum() > 3000:
                        ic = daily_ic(M[m][ok], y[ok], df["ts"].to_numpy()[ok]).mean()
                        w[m] = max(float(ic), 0.0)
                    else:
                        w[m] = 1.0
                tot = sum(w.values())
                if tot <= 0:
                    w = {m: 1.0 for m in cands}; tot = len(cands)
                w = {m: 0.5 * w[m] / tot + 0.5 / len(cands) for m in cands}
                mu_i = sum(w[m] * np.nan_to_num(M[m], nan=0.0) for m in cands)
                # k_cs causal (passé)
                k = 1.0
                okp = past & np.isfinite(mu_i) & np.isfinite(y)
                if okp.sum() > 3000:
                    d = pd.DataFrame({"ts": df["ts"].to_numpy()[okp], "m": mu_i[okp], "y": y[okp]}).dropna()
                    g = d.groupby("ts")
                    num = float(g.apply(lambda gg: np.cov(gg["m"], gg["y"])[0, 1] if len(gg) > 4 else np.nan,
                                        include_groups=False).sum()); den = float(g["m"].var().sum()) + 1e-6
                    k = float(np.clip(num / den, 0, 1))
                mu[te] = mu_i[te] * k
            out[f"mu_{h}_{t}"] = mu
            # evaluation : IC, t_nw, t_dk, R2 sp500, ΔCRPS vs B0
            ok = np.isfinite(mu) & np.isfinite(y) & np.isfinite(s) & (s > 0)
            d = pd.DataFrame({"ts": df["ts"], "code": df["code"], "pred": mu, "tgt": y})[ok]
            ic = EV.daily_ic(d, "pred", "tgt")
            r = {"n": int(len(d)), "ic_cs": float(ic.mean()), "t_nw": EV.nw_tstat(ic.to_numpy(float), h - 1),
                 "t_dk": EV.t_dk(d, "pred", "tgt", h - 1)}
            taus = (np.arange(41) + 0.5) / 41; z = stats.t.ppf(taus, 5.0); sc = s * np.sqrt(3 / 5)
            c = EV.crps_from_quantiles(y, mu[:, None] + sc[:, None] * z[None, :])
            c0 = EV.crps_from_quantiles(y, np.zeros(len(y))[:, None] + sc[:, None] * z[None, :])
            dd = (c - c0)[ok]
            rng = np.random.default_rng(0)
            dts = pd.Series(dd, index=pd.DatetimeIndex(df["ts"].to_numpy()[ok])).groupby(level=0).mean().to_numpy()
            boots = [float(np.mean(dts[rng.integers(0, len(dts), len(dts))])) for _ in range(100)]
            r["delta_crps"] = float(np.mean(dd)); r["ci95"] = [float(x) for x in np.percentile(boots, [2.5, 97.5])]
            qc[f"{h}_{t}"] = r
            print(f"E_v2 h{h} {t}: IC {r['ic_cs']:.4f} t_nw {r['t_nw']:.2f} t_dk {r['t_dk']:.2f} dCRPS {r['delta_crps']:+.2f} CI [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}]", flush=True)
    for h in PL.H_LIST:
        for t in TG:
            out[f"sigmat_{h}_{t}"] = S[(h, t)]
    out.to_parquet(PC / "oof_E_v2.parquet", index=False)

    # --- CQR Mondrian sur E_v2 / sigma_target (fold 0 non calibre)
    z05 = stats.t.ppf(0.10, 5.0) * np.sqrt(3 / 5); z95 = stats.t.ppf(0.90, 5.0) * np.sqrt(3 / 5)
    blk = df["code"].map(blocks).to_numpy()
    cqr = {}
    for h in H3:
        for t in TG:
            y = df[f"{t}_bps_{h}"].to_numpy(float); mu = out[f"mu_{h}_{t}"].to_numpy(float); s = S[(h, t)]
            ok = np.isfinite(y) & np.isfinite(mu) & np.isfinite(s) & (s > 0)
            sc = s * np.sqrt(3 / 5); qlo = mu + sc * z05; qhi = mu + sc * z95
            score = np.maximum(qlo - y, y - qhi)
            vt = np.ones(len(df))
            for i in range(1, len(folds)):
                past = (fid >= 0) & (fid < i) & np.isfinite(s)
                te = fid == i
                if past.sum() > 200:
                    a, b = np.quantile(s[past], [1 / 3, 2 / 3]); vt[te] = np.digitize(s[te], [a, b])
            cr, cc, wd = [], [], []
            for i in range(1, len(folds)):
                te = (fid == i) & ok; cal = (fid >= 0) & (fid < i) & ok
                adj = np.zeros(len(df))
                for gk in set(zip(blk[cal].tolist(), vt[cal].tolist())):
                    gm = (blk == gk[0]) & (vt == gk[1])
                    m = cal & gm & np.isfinite(score)
                    q = np.quantile(score[m], 0.8 * (1 + 1 / max(int(m.sum()), 1))) if m.sum() >= 200 else \
                        np.quantile(score[cal], 0.8)
                    adj[te & gm] = q
                lo = qlo[te] - adj[te]; hi = qhi[te] + adj[te]
                cr.append(float(np.mean((y[te] >= qlo[te]) & (y[te] <= qhi[te]))))
                cc.append(float(np.mean((y[te] >= lo) & (y[te] <= hi))))
                wd.append(float(np.mean(hi - lo)))
            cqr[f"{h}_{t}"] = {"cov80_raw": float(np.mean(cr)), "cov80_cqr": float(np.mean(cc)),
                               "width": float(np.mean(wd))}
    # --- gel + manifeste + registre
    fro = df[["ts", "code"]].copy()
    for m in ("B1", "M1_lgb", "M1_lgb_clean", "M1_rank", "M2_tf", "M2_tf_v2", "E"):
        if m in oofs:
            for c in oofs[m].columns:
                if c.startswith("mu_"):
                    fro[f"{m}_{c}"] = oofs[m][c].to_numpy(float)
    for c in out.columns:
        if c.startswith("mu_"):
            fro[f"E_v2_{c}"] = out[c].to_numpy(float)
    for h in PL.H_LIST:
        for t in TG:
            fro[f"sigmat_{h}_{t}"] = S[(h, t)]
    fp = ROOT / "data" / "v4" / "frozen" / "skuld_v4_axe1_oof_cbis.parquet"
    fro.to_parquet(fp, index=False)
    sha = hashlib.sha256(fp.read_bytes()).hexdigest()
    manp = ROOT / "data" / "v4" / "manifest.json"
    man = json.loads(manp.read_text(encoding="utf-8"))
    man["artifacts"]["frozen/skuld_v4_axe1_oof_cbis.parquet"] = {"sha256": sha, "bytes": int(fp.stat().st_size)}
    manp.write_text(json.dumps(man, indent=1), encoding="utf-8")
    rec = RG.append({"type": "meta", "n_cumule": 88, "n_era": 16, "n_forward": 0, "n_eff_conservative": 89,
                     "phase": "C-bis", "note": "C10-C16 executes (C10 M3 sigma target, C11 calib, C12 M1_lgb_clean, C13 M1_rank, C14 M2_tf_v2, C15 E_v2, C16 CQR+gel)."})
    log = {"E_v2": qc, "cqr": cqr, "oof_cbis_sha256": sha, "registry_seq": rec["seq"], "counters": RG.counters(),
           "verify": RG.verify()["ok"]}
    (ROOT / "reports" / "v4_phase_cbis_final.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print("sha", sha, "counters", RG.counters(), "verify", RG.verify()["ok"])


if __name__ == "__main__":
    main()
