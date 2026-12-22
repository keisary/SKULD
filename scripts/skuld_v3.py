"""SKULD v3 — pipeline unifié A→B→C→D→E→F (1d) et rapport unique avec gates PASS/FAIL.

Pour chaque horizon h ∈ {5, 20}, en un seul passage (panel chargé une fois, σ_combo calculé une
fois par fold via exp_distrib_v3._forecast_fold, réutilisé par B/C/D) :

  A) σ_combo = sqrt(h · sqrt(HAR_var · GJR_mult²/h)) — HAR-RV OLS + GJR-GARCH(1,1)-t ajustés
     sur le train du fold uniquement (même code que scripts/exp_vol.py / exp_distrib_v3.py).
  B) distribution r_h ~ t(ν·s·σ_combo, (ν, s) choisis sur l'année civile précédente (CRPS min,
     roll-forward) — réplique exp_distrib_v3 (CRPS/cov90/PIT) et compare à GARCH recal.
  C) enveloppe quantiles empiriques roll-forward des ratios M/σ et A/σ (année Y−1 → Y),
     pinball M/A + couverture jointe 90/90, 95/95 — réplique exp_envelope_v3 env_combo.
  D) barrières ±k·σ_combo (k=1, plancher = demi-spread médian pré-2016) via
     skuld.barriers.barrier_race_from_barrier + proba de course Platt/isotonique roll-forward
     depuis p_tb_bull/(p_tb_bull+p_tb_bear) — réplique exp_barrier2 (Brier skill h5 +0.0015).
  E) portefeuille P1 : score mu_z_cs seed 0 = 0.5·(rang h5 + rang h20) par date, EMA_5,
     poids proj_beta_cls q=0.15, univers 59 (spread ≤ 15 bps) → P&L net via Harness (evalp).
  F) robustesse : coûts ×2 et ×3 sur P1 (Harness.run cost_mult=2,3) ; null permutation cité
     (docs/EXP_PORTFOLIO_V2.md §4 : max −0.45) ; SPA cité (reports/exp_spa.json) — non relancés.
     Gates G1–G6 : {value, threshold, pass, source}.

Aucun nouvel essai : le pipeline agrège des modules déjà comptés (N = 191, docs/TRIALS.md).

Écrit reports/skuld_v3_1d.json (ou --out). Usage :
  D:/SKULD/.venv/Scripts/python.exe scripts/skuld_v3.py --root D:/SKULD --horizons 5 20 \
      --out reports/skuld_v3_1d.json
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from skuld.barriers import barrier_race_from_barrier  # noqa: E402
from skuld.calib import pit_from_quantiles, scale_calibrator  # noqa: E402
from skuld.metrics import coverage, crps_from_quantiles, pinball  # noqa: E402
from skuld.volmodels import forward_variance  # noqa: E402
import exp_cs_seed1 as CS1  # noqa: E402
import exp_distrib_v3 as ED  # noqa: E402
import exp_envelope_v3 as EE  # noqa: E402
import exp_barrier2 as EB  # noqa: E402
import exp_rank_consol as RC  # noqa: E402

N_TRIALS = 203          # adopted head (lambdarank, W1b/W1c/W1d) — docs/TRIALS.md
N_TRIALS_CS = 191       # legacy CS head, reference only
SR_SD_EMP = 0.0454
Q = 0.15
HL = 5.0
BASE_H = 5
SPREAD_FILTER = 15.0
K_BARRIER = 1.0

TARGETS = {
    "h5": {"crps": 0.012915, "cov90": 0.8997, "garch_crps": 0.013982,
           "pinball_M": 0.003700, "atr14_pinball_M": 0.004200, "joint_90_90": 0.8210,
           "brier_skill_platt": 0.0015},
    "h20": {"crps": 0.026024, "cov90": 0.9019, "garch_crps": 0.028241,
            "pinball_M": 0.007780, "atr14_pinball_M": 0.008866, "joint_90_90": 0.8148,
            "brier_skill_platt": -0.0150},
    "P1_h5": {"sharpe": 1.676, "t_hac": 4.73, "t_alpha": 4.64, "hedged_rolling_sharpe": 1.692,
              "dsr_counted": 0.999},
    "P1_rank_h5": {"sharpe": 2.288, "t_hac": 6.44, "t_alpha": 6.26, "hedged_rolling_sharpe": 2.291,
                   "dsr_counted": 1.000},
}


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _sigma_combo(ev: pd.DataFrame, h: int) -> np.ndarray:
    """σ_combo_h = sqrt(h · sqrt(har_var · sig_mult²/h)) (même formule que exp_distrib_v3)."""
    hv = np.maximum(ev["har_var"].to_numpy("float64"), 1e-18)
    gm = np.maximum(ev["sig_mult"].to_numpy("float64") ** 2 / h, 1e-18)
    return np.sqrt(h * np.sqrt(hv * gm))


def _dist_metrics(y: np.ndarray, Qm: np.ndarray) -> dict:
    ok = np.isfinite(y) & np.all(np.isfinite(Qm), axis=1)
    if int(ok.sum()) == 0:
        return {"n": 0, "crps": None, "cov90": None, "pit_ks_p": None, "width90": None}
    pit = pit_from_quantiles(y[ok], Qm[ok], ED.LEVELS)
    ks = st.kstest(pit, "uniform")
    return {"n": int(ok.sum()),
            "crps": float(crps_from_quantiles(y[ok], Qm[ok], ED.LEVELS)),
            "cov90": float(coverage(y[ok], Qm[ok, 0], Qm[ok, -1])),
            "pit_ks_p": float(ks.pvalue),
            "width90": float(np.mean(Qm[ok, -1] - Qm[ok, 0]))}


def _distribution(ev_raw: pd.DataFrame, h: int, root: Path) -> dict:
    """B) t(ν)·s·σ_combo roll-forward + baseline GARCH recal (même chemin que exp_distrib_v3)."""
    ev = ev_raw.rename(columns={f"r_h{h}": "r_h"}).copy()
    ev = ev[np.isfinite(ev["r_h"].to_numpy("float64"))].reset_index(drop=True)
    y = ev["r_h"].to_numpy("float64")
    sig = _sigma_combo(ev, h)
    years = ev["ts"].dt.year.to_numpy()
    s_combo = np.ones(len(ev))
    nu_combo = np.full(len(ev), 5.0)
    calib_log: dict[str, dict] = {}
    for Y in sorted(set(years.tolist())):
        cal = years == (Y - 1)
        cur = years == Y
        if cal.sum() < 500:
            continue
        nu_c, s_c = ED._calib_year(ev[cal], y[cal], sig[cal])
        if np.isfinite(nu_c):
            nu_combo[cur] = nu_c
            s_combo[cur] = s_c
            calib_log[str(int(Y))] = {"nu": float(nu_c), "s": float(s_c)}
    Q = np.empty((len(ev), len(ED.LEVELS)))
    for nu in np.unique(nu_combo):
        m = nu_combo == nu
        Q[m] = ED._q(sig[m] * s_combo[m], ED.LEVELS, float(nu))
    out = _dist_metrics(y, Q)

    # baseline GARCH recal (sigma1/nu de out/base, s calibré roll-forward) — même code que ED
    base = ED._load_base(root, h).rename(columns={"sigma1": "sigma1_base", "nu": "nu_base"})
    evg = ev.merge(base[["ts", "code", "fold", "sigma1_base", "nu_base"]],
                   on=["ts", "code", "fold"], how="left")
    yg = evg["r_h"].to_numpy("float64")
    sig_base = evg["sigma1_base"].to_numpy("float64") * math.sqrt(h)
    nu_base = evg["nu_base"].to_numpy("float64")
    yearsg = evg["ts"].dt.year.to_numpy()
    s_garch = np.ones(len(evg))
    garch_calib: dict[str, float] = {}
    for Y in sorted(set(yearsg.tolist())):
        cal = yearsg == (Y - 1)
        cur = yearsg == Y
        if cal.sum() < 500:
            continue
        idx_cal = np.where(cal)[0]
        idx_cal = idx_cal[np.isfinite(sig_base[idx_cal]) & (sig_base[idx_cal] > 0)
                          & np.isfinite(nu_base[idx_cal]) & np.isfinite(yg[idx_cal])]
        if idx_cal.size == 0:
            continue
        nu_cal = np.clip(nu_base[idx_cal], 2.5, 60.0)
        zz = st.t.ppf(ED.LEVELS[None, :], df=nu_cal[:, None]) / np.sqrt(nu_cal[:, None] / (nu_cal[:, None] - 2.0))
        Qg = sig_base[idx_cal][:, None] * zz
        try:
            sg = float(scale_calibrator(Qg, ED.LEVELS, yg[idx_cal], s_min=0.5, s_max=2.0))
        except Exception:  # noqa: BLE001
            sg = 1.0
        s_garch[cur] = sg
        garch_calib[str(int(Y))] = sg
    nub = np.clip(nu_base, 2.5, 60.0)
    zb = st.t.ppf(ED.LEVELS[None, :], df=nub[:, None]) / np.sqrt(nub[:, None] / (nub[:, None] - 2.0))
    Q_garch = (sig_base * s_garch)[:, None] * zb
    out["garch_cal"] = _dist_metrics(yg, Q_garch)
    out["calib_by_year"] = calib_log
    out["garch_calib_by_year"] = garch_calib
    out["calib_last"] = {"nu_combo": float(nu_combo[-1]), "s_combo": float(s_combo[-1]),
                         "s_garch": float(s_garch[-1])}
    return out


def _envelope(ev_raw: pd.DataFrame, h: int, root: Path) -> dict:
    """C) enveloppe quantiles empiriques roll-forward M/σ, A/σ (env_combo) + baseline ATR-14."""
    ev = ev_raw.rename(columns={f"M_h{h}": "M", f"m_h{h}": "m", f"r_h{h}": "r"}).copy()
    ev["A"] = -ev["m"]
    ev["sig"] = _sigma_combo(ev, h)
    ev = ev.merge(EE._load_preds(root, h), on=["ts", "code", "fold"], how="left")
    ev = ev[np.isfinite(ev["M"].to_numpy("float64"))
            & np.isfinite(ev["A"].to_numpy("float64"))].reset_index(drop=True)
    M = ev["M"].to_numpy("float64")
    A = ev["A"].to_numpy("float64")
    r = ev["r"].to_numpy("float64")
    sig = ev["sig"].to_numpy("float64")
    years = ev["ts"].dt.year.to_numpy()
    QMc = np.full((len(ev), 5), np.nan)
    QAc = np.full((len(ev), 5), np.nan)
    for Y in sorted(set(years.tolist())):
        cal = (years == (Y - 1)) & np.isfinite(sig) & np.isfinite(M) & np.isfinite(A) & (sig > 0)
        cur = (years == Y) & np.isfinite(sig) & (sig > 0)
        if cal.sum() < 500 or cur.sum() == 0:
            continue
        qrm = np.quantile(M[cal] / sig[cal], EE.LEVELS)
        qra = np.quantile(A[cal] / sig[cal], EE.LEVELS)
        QMc[cur] = sig[cur, None] * qrm[None, :]
        QAc[cur] = sig[cur, None] * qra[None, :]
    out = {"env_combo": EE._metrics(M, A, r, QMc, QAc, "env_combo")}
    QMb = ev[["base_qM_05", "base_qM_25", "base_qM_50", "base_qM_75", "base_qM_95"]].to_numpy("float64")
    QAb = ev[["base_qm_05", "base_qm_25", "base_qm_50", "base_qm_75", "base_qm_95"]].to_numpy("float64")
    out["base_ATR14"] = EE._metrics(M, A, r, QMb, QAb, "base_ATR14")
    QMh = ev[["qM_05", "qM_25", "qM_50", "qM_75", "qM_95"]].to_numpy("float64")
    QAh = ev[["qm_05", "qm_25", "qm_50", "qm_75", "qm_95"]].to_numpy("float64")
    out["head"] = EE._metrics(M, A, r, QMh, QAh, "head")
    return out


def _barriers(panel: pd.DataFrame, ev_raw: pd.DataFrame, h: int, root: Path,
              floor_map: dict, k: float = K_BARRIER) -> dict:
    """D) barrières ±k·σ_combo + proba de course Platt/isotonique roll-forward (réplique exp_barrier2)."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    sig = _sigma_combo(ev_raw, h)
    smap = pd.DataFrame({"ts": ev_raw["ts"].to_numpy(), "code": ev_raw["code"].to_numpy(), "sigc": sig})
    pnl = panel.merge(smap, on=["ts", "code"], how="left").sort_values(["code", "ix"]).reset_index(drop=True)
    n = len(pnl)
    side = np.full(n, np.nan)
    tau = np.full(n, np.nan)
    lp = np.full(n, np.nan)
    spay = np.full(n, np.nan)
    bb = np.full(n, np.nan)
    sigc = pnl["sigc"].to_numpy("float64")
    for code, idx in pnl.groupby("code", sort=False).indices.items():
        b = np.maximum(float(k) * sigc[idx], float(floor_map.get(code, 0.0)))
        o = barrier_race_from_barrier(pnl.iloc[idx], h, b)
        side[idx] = o[f"br_side_h{h}"].to_numpy(dtype="float64", na_value=np.nan)
        tau[idx] = o[f"br_tau_h{h}"].to_numpy(dtype="float64", na_value=np.nan)
        bb[idx] = o[f"br_b_h{h}"].to_numpy(dtype="float64")
        lp[idx] = o[f"br_long_h{h}"].to_numpy(dtype="float64")
        spay[idx] = o[f"br_short_h{h}"].to_numpy(dtype="float64")
    pnl["br_side"], pnl["br_tau"], pnl["br_b"] = side, tau, bb
    pnl["br_long"], pnl["br_short"] = lp, spay

    valid = np.isfinite(side)
    labels = {"n_valid": int(valid.sum()),
              "share_decided": float(np.isin(side[valid], [1.0, -1.0]).mean()),
              "share_none": float((side[valid] == 0.0).mean()),
              "share_ambiguous": float((side[valid] == -2.0).mean()),
              "tau_mean_decided": float(np.nanmean(tau[valid & np.isin(side, [1.0, -1.0])]))}

    tb = EB._load_tb(root, h)
    m = pnl.merge(tb, on=["ts", "code"], how="left")
    p = (m["p_tb_bull"].to_numpy("float64")
         / np.clip(m["p_tb_bull"].to_numpy("float64") + m["p_tb_bear"].to_numpy("float64"), 1e-12, None))
    dec = np.isin(side, [1.0, -1.0]) & np.isfinite(p)
    y = (side == 1.0).astype(float)
    years = m["ts"].dt.year.to_numpy()
    p_iso = np.full(len(m), np.nan)
    p_platt = np.full(len(m), np.nan)
    for Y in sorted(set(years.tolist())):
        cal = (years == (Y - 1)) & dec
        cur = (years == Y) & dec
        if cal.sum() < 200 or cur.sum() == 0:
            continue
        iso = IsotonicRegression(out_of_bounds="clip").fit(p[cal], y[cal])
        p_iso[cur] = iso.predict(p[cur])
        lr = LogisticRegression(C=1.0).fit(EB._logit(p[cal])[:, None], y[cal].astype(int))
        p_platt[cur] = lr.predict_proba(EB._logit(p[cur])[:, None])[:, 1]
    ok = dec & np.isfinite(p_iso) & np.isfinite(p_platt)
    race = {"raw": EB._race_metrics(y[ok], p[ok]),
            "isotonic": EB._race_metrics(y[ok], p_iso[ok]),
            "platt": EB._race_metrics(y[ok], p_platt[ok]),
            "share_calibrated": float(ok.sum() / max(dec.sum(), 1))}
    return {"k": float(k), "floor": "median pre-2016 half-spread (log units)",
            "labels": labels, "race": race}


def _gate(value, threshold: str, passed: bool, source: str, **extra) -> dict:
    g = {"value": value, "threshold": threshold, "pass": bool(passed), "source": source}
    g.update(extra)
    return g


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD")
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 20])
    ap.add_argument("--out", default=None)
    ap.add_argument("--head", choices=["rank", "cs"], default="rank",
                    help="CS head: rank = lambdarank (adopted, N=203) ; cs = legacy GBM mu_z_cs (N=191)")
    args = ap.parse_args()
    global N_TRIALS
    t0 = time.time()
    root = Path(args.root)
    rank_head = args.head == "rank"
    N_TRIALS = N_TRIALS if rank_head else N_TRIALS_CS

    sp = pd.read_csv(root / "data" / "spreads_pre2016.csv")
    spreads = sp.set_index("code")["spread_bps_med"].astype(float)
    codes_u = sorted(sp.loc[sp["spread_bps_med"] <= SPREAD_FILTER, "code"].unique())
    floor_map = (spreads * 1e-4).to_dict()
    panel_dir = root / "data" / "panel" / "1d"

    # cadre P1 seed 0 + harnais propre — tête adoptée par défaut : lambdarank (W1b/W1c/W1d)
    if rank_head:
        pred_root = root / "out" / "preds_rank_s0"
        if not (pred_root / "1d" / "h5" / "f1_s0.parquet").exists():
            print("rank preds missing -> training seed 0 (exp_rank_cs.py) ...", flush=True)
            subprocess.run([sys.executable, str(ROOT / "scripts" / "exp_rank_cs.py"), "--root", str(root),
                            "--seed", "0", "--out-preds", str(pred_root)], check=True)
        d0 = RC.build_frame(pred_root, 0)
        d0 = RC.add_raw(d0)
        s0 = RC.with_ema(d0, "raw_rank", "rank_s0", HL)
        score_col, head_tag = "score_rank_s0", "P1_rank_s0"
        score_desc = ("0.5*(rank_pct mu_rank h5 + rank_pct mu_rank h20) per date, EMA halflife 5, "
                      "proj_beta_cls q=0.15 — lambdarank head (W1b), N=203 (W1c/W1d)")
    else:
        d0 = CS1.raw_scores(CS1.build_frame(root, root / "out" / "preds_v2" / "1d", 0))
        s0 = CS1.with_ema(d0, "raw_cs", "P1", HL)
        score_col, head_tag = "score_P1", "P1_cs_s0"
        score_desc = "0.5*(rank mu_z_cs h5 + rank mu_z_cs h20) per date, EMA halflife 5, proj_beta_cls q=0.15"
    CS1.N_TRIALS = N_TRIALS
    H = CS1.Harness(root, codes_u, spreads, panel_dir)

    res: dict = {
        "meta": {
            "experiment": "SKULD v3 — pipeline unifié A→B→C→D→E→F (1d, 93 actifs, OHLCV seul)",
            "root": str(root), "worktree": str(ROOT), "git_commit": git_commit(),
            "horizons": args.horizons, "n_trials": N_TRIALS, "sr_sd_emp": SR_SD_EMP,
            "head": args.head,
            "trials_note": f"pipeline unifié (aucun nouvel essai) — N={N_TRIALS}",
            "universe": {"spread_file": "data/spreads_pre2016.csv", "spread_filter": SPREAD_FILTER,
                         "n_codes": len(codes_u)},
            "score_P1": score_desc,
            "modules": {
                "A": "skuld.volmodels (HAR-RV OLS + GJR-GARCH(1,1)-t) via exp_distrib_v3._forecast_fold, train-only",
                "B": "t(nu)*s*sigma_combo roll-forward (previous calendar year OOS rows) + GARCH recal baseline",
                "C": "empirical M/sigma, A/sigma quantiles roll-forward + ATR-14 baseline",
                "D": "barriers +-k*sigma_combo (floor spread), race prob Platt/isotonic roll-forward",
                "E": f"P1 seed0 (head={args.head}) weights proj_beta_cls q=0.15 on 59-name universe, evalp Harness, N_TRIALS={N_TRIALS}",
                "F": "costs x2/x3 via Harness.run; null permutation and SPA cited, not rerun",
            },
            "replication_targets": TARGETS,
        },
        "horizons": {},
    }

    for h in args.horizons:
        t1 = time.time()
        panel = EE._load(root, h)
        fwd = np.full(len(panel), np.nan)
        for _, idx in panel.groupby("code", sort=False).indices.items():
            fwd[idx] = forward_variance(panel["close"].to_numpy("float64")[idx], h)
        panel["fwd"] = fwd
        codes_all = sorted(panel["code"].unique())
        parts = [ED._forecast_fold(panel, fold, h, codes_all) for fold in ED.FOLDS["1d"]]
        ev = pd.concat(parts, ignore_index=True)

        sig_all = _sigma_combo(ev, h)
        a_vol = {
            "n": int(len(ev)), "n_codes": int(ev["code"].nunique()),
            "folds": {str(k): int(v) for k, v in ev.groupby("fold").size().items()},
            "sigma_combo_median": float(np.nanmedian(sig_all)),
            "sigma_combo_mean": float(np.nanmean(sig_all)),
            "formula": "sqrt(h * sqrt(har_var * sig_mult^2 / h))",
            "train_only": True,
        }
        print(f"\n=== h={h} n={len(ev)} === [{time.time() - t1:.0f}s panel+forecast]", flush=True)
        b_dist = _distribution(ev, h, root)
        print(f" B distribution: n {b_dist['n']} CRPS {b_dist['crps']:.6f} cov90 {b_dist['cov90']:.4f} "
              f"PITp {b_dist['pit_ks_p']:.4f} | garch CRPS {b_dist['garch_cal']['crps']:.6f}", flush=True)
        c_env = _envelope(ev, h, root)
        ec = c_env["env_combo"]
        eb = c_env["base_ATR14"]
        print(f" C envelope: pinM {ec['pinball_M']:.6f} pinA {ec['pinball_A']:.6f} "
              f"joint90 {ec['joint']['joint_90_90']:.4f} joint95 {ec['joint']['joint_95_95']:.4f} | "
              f"ATR14 pinM {eb['pinball_M']:.6f} joint90 {eb['joint']['joint_90_90']:.4f}", flush=True)
        d_bar = _barriers(panel, ev, h, root, floor_map, K_BARRIER)
        rp = d_bar["race"]["platt"]
        rr = d_bar["race"]["raw"]
        print(f" D barriers: valid {d_bar['labels']['n_valid']} decided {d_bar['labels']['share_decided']:.3f} "
              f"tau {d_bar['labels']['tau_mean_decided']:.2f} | platt BSS {rp['brier_skill']:+.4f} "
              f"(raw {rr['brier_skill']:+.4f}) AUC {rp['auc']:.4f} ECE {rp['ece']:.4f}", flush=True)
        rec = H.run(s0, score_col, "proj_beta_cls", h=h, q=Q, cost_mult=1.0, counted=True,
                    label=f"{head_tag} proj_beta_cls h{h} c2c costs x1")
        print(f" E P1 h{h}: SR {rec['sharpe']:+.3f} t {rec['t_hac']:+.2f} alpha_t {rec['t_alpha']:+.2f} "
              f"hedged {rec['hedged_rolling_sharpe']:+.3f} DSR@{N_TRIALS} {rec['dsr_counted'] or 0:.4f} "
              f"folds {[round(v, 2) if v is not None else None for v in (rec['fold_sharpe'] or {}).values()]} "
              f"({time.time() - t1:.0f}s)", flush=True)
        res["horizons"][f"h{h}"] = {"A_vol": a_vol, "B_distribution": b_dist,
                                    "C_envelope": c_env, "D_barriers": d_bar,
                                    "E_portfolio": {"P1_seed0": rec},
                                    "elapsed_s": round(time.time() - t1, 1)}

    # ---------------- F) robustesse ----------------
    hbase = BASE_H if BASE_H in args.horizons else args.horizons[0]
    costs = {}
    for mult in (2.0, 3.0):
        rc = H.run(s0, score_col, "proj_beta_cls", h=hbase, q=Q, cost_mult=mult, counted=True,
                   label=f"{head_tag} proj_beta_cls h{hbase} c2c costs x{int(mult)}")
        costs[f"x{int(mult)}"] = rc
        print(f" F costs x{int(mult)}: SR {rc['sharpe']:+.3f} t {rc['t_hac']:+.2f} alpha_t {rc['t_alpha']:+.2f} "
              f"hedged {rc['hedged_rolling_sharpe']:+.3f} DSR@{N_TRIALS} {rc['dsr_counted'] or 0:.4f}", flush=True)
    rob = json.loads((ROOT / "reports" / "robustness_portfolio_v2.json").read_text())
    null_cite = {
        "source": "reports/robustness_portfolio_v2.json (null) ; docs/EXP_PORTFOLIO_V2.md §4",
        "note": "cité, non relancé (100 permutations, score mélangé par date, seed 0)",
        "perms": rob.get("meta", {}).get("perms"), "P1": rob["null"]["P1"], "P3": rob["null"]["P3"],
    }
    spa_d = json.loads((ROOT / "reports" / "exp_spa.json").read_text())
    v0 = spa_d["multiplicity"]["vs_zero"]
    ve = spa_d["multiplicity"]["vs_ew"]
    slip2 = [x for x in spa_d["slippage"]["P1_cs_proj_beta_cls"] if float(x["slippage_bps"]) == 2.0][0]
    spa_cite = {
        "source": "reports/exp_spa.json ; docs/EXP_SPA.md",
        "note": "cité, non relancé (B=2000, bloc 13 ; N=187 au moment du SPA, aucun nouvel essai depuis)",
        "n_trials_at_run": spa_d["meta"].get("n_trials"),
        "vs_zero": {"reality_check_p": v0["reality_check"]["p"],
                    "spa_p_consistent": v0["spa_test"]["p_consistent"],
                    "spa_stat": v0["spa_test"]["stat"],
                    "k_best_name": v0["spa_test"]["k_best_name"]},
        "vs_ew": {"reality_check_p": ve["reality_check"]["p"],
                  "spa_p_consistent": ve["spa_test"]["p_consistent"],
                  "spa_p_upper": ve["spa_test"]["p_upper"]},
        "slippage_2bps_P1": {k: slip2.get(k) for k in ("slippage_bps", "sharpe", "t_hac", "ann_ret",
                                                       "maxdd", "turnover", "dsr_counted", "n_periods")},
    }
    res["robustness"] = {"base_h": hbase, "costs": costs, "null_permutation": null_cite, "spa": spa_cite}

    # ---------------- gates G1–G6 ----------------
    gates: dict[str, dict] = {}
    g1_val, g1_ok = {}, True
    for h in args.horizons:
        b = res["horizons"][f"h{h}"]["B_distribution"]
        ok_h = bool(b["crps"] < b["garch_cal"]["crps"] and 0.88 <= b["cov90"] <= 0.92)
        g1_ok &= ok_h
        g1_val[f"h{h}"] = {"crps": round(b["crps"], 6),
                           "crps_garch_recal": round(b["garch_cal"]["crps"], 6),
                           "cov90": round(b["cov90"], 4), "pass": ok_h}
    gates["G1_distribution"] = _gate(
        g1_val, "CRPS combo_cal < CRPS garch_cal (0.013982 h5 / 0.028241 h20) AND cov90 in [0.88, 0.92]",
        g1_ok, "horizons.h*.B_distribution (réplique reports/exp_distrib_v3.json ; docs/EXP_DISTRIB_V3.md)")

    g2_val, g2_ok = {}, True
    for h in args.horizons:
        c = res["horizons"][f"h{h}"]["C_envelope"]
        m, base = c["env_combo"], c["base_ATR14"]
        j90 = float(m["joint"]["joint_90_90"])
        ok_h = bool(m["pinball_M"] < base["pinball_M"] and 0.78 <= j90 <= 0.84)
        g2_ok &= ok_h
        g2_val[f"h{h}"] = {"pinball_M": round(m["pinball_M"], 6),
                           "atr14_pinball_M": round(base["pinball_M"], 6),
                           "joint_90_90": round(j90, 4), "pass": ok_h}
    gates["G2_envelope"] = _gate(
        g2_val, "pinball M < ATR-14 (0.004200 h5 / 0.008866 h20) AND joint 90/90 in [0.78, 0.84]",
        g2_ok, "horizons.h*.C_envelope.env_combo vs base_ATR14 (réplique reports/exp_envelope_v3.json ; docs/EXP_ENVELOPE_V3.md)")

    g3_val, g3_ok = {}, True
    for h in args.horizons:
        d = res["horizons"][f"h{h}"]["D_barriers"]
        bss_p = float(d["race"]["platt"]["brier_skill"])
        ok_h = bool(bss_p > 0)
        g3_ok &= ok_h
        g3_val[f"h{h}"] = {"brier_skill_platt": round(bss_p, 5),
                           "brier_skill_isotonic": round(float(d["race"]["isotonic"]["brier_skill"]), 5),
                           "brier_skill_raw": round(float(d["race"]["raw"]["brier_skill"]), 5),
                           "auc_platt": round(float(d["race"]["platt"]["auc"]), 4),
                           "ece_platt": round(float(d["race"]["platt"]["ece"]), 4),
                           "pass": ok_h}
    gates["G3_barriers"] = _gate(
        g3_val, "Brier skill calibré (Platt roll-forward) > 0 sur chaque horizon",
        g3_ok, "horizons.h*.D_barriers.race.platt (réplique reports/exp_barrier2.json ; docs/EXP_BARRIER2_V3.md)")

    p1 = res["horizons"][f"h{hbase}"]["E_portfolio"]["P1_seed0"]
    folds = p1.get("fold_sharpe") or {}
    folds_pos = bool(folds) and all(v is not None and v > 0 for v in folds.values())
    g4_ok = bool((p1["t_alpha"] or 0) > 2 and (p1["hedged_rolling_sharpe"] or -9) > 0.5
                 and (p1["dsr_counted"] or 0) >= 0.95 and folds_pos)
    gates["G4_portfolio"] = _gate(
        {"sharpe": round(p1["sharpe"], 4), "t_hac": round(p1["t_hac"], 4),
         "alpha_t": round(p1["t_alpha"], 4), "hedged_rolling_sharpe": round(p1["hedged_rolling_sharpe"], 4),
         "dsr_counted_at_N": round(p1["dsr_counted"], 4), "folds_positive": folds_pos,
         "fold_sharpe": {k: (round(v, 4) if v is not None else None) for k, v in folds.items()},
         "n_periods": p1["n_periods"]},
        f"alpha t_hac > 2 AND Sharpe couvert roulant > 0.5 AND DSR@{N_TRIALS} >= 0.95 AND folds 5/5 > 0",
        g4_ok, "horizons.h5.E_portfolio.P1_seed0 (P1_rank ; recoupe reports/exp_rank_cs.json, exp_rank_consol.json, exp_rank_validate.json ; docs/EXP_RANK_CS.md)")

    for gid, mult in (("G5_costs_x2", 2), ("G6_costs_x3", 3)):
        rc = costs[f"x{mult}"]
        ok_c = bool((rc["t_alpha"] or 0) > 2 and (rc["hedged_rolling_sharpe"] or -9) > 0.5)
        gates[gid] = _gate(
            {"sharpe": round(rc["sharpe"], 4), "t_hac": round(rc["t_hac"], 4),
             "alpha_t": round(rc["t_alpha"], 4),
             "hedged_rolling_sharpe": round(rc["hedged_rolling_sharpe"], 4),
             "dsr_counted_at_N": round(rc["dsr_counted"], 4), "n_periods": rc["n_periods"]},
            f"alpha t_hac > 2 AND Sharpe couvert roulant > 0.5 (coûts ×{mult}, P1 h{hbase})",
            ok_c, f"robustness.costs.x{mult} (Harness.run cost_mult={mult} ; recoupe docs/EXP_PORTFOLIO_V2.md §4)")
    res["gates"] = gates
    res["_elapsed_s"] = round(time.time() - t0, 1)

    outp = Path(args.out) if args.out else ROOT / "reports" / "skuld_v3_1d.json"
    if not outp.is_absolute():
        outp = ROOT / outp
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1, default=str))

    print("\n=== GATES ===", flush=True)
    for gid, g in gates.items():
        print(f" {gid:18s} {'PASS' if g['pass'] else 'FAIL'} | {g['value']}", flush=True)
    print("\nwrote", outp, f"({res['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
