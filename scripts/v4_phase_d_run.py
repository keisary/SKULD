"""Phase D (Axe 2) — QP w+/w- multi-horizon, couts reels (TC + swaps PIT), tranche 1/20, stress, DSR/PBO/SPA.

Usage: python scripts/v4_phase_d_run.py [--register] [--only D01,D02] [--quick]
"""
from __future__ import annotations

import glob
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from skuld_v4 import funding_pit as FP  # noqa: E402
from skuld_v4 import registry as RG  # noqa: E402

import cvxpy as cp  # noqa: E402

V4 = ROOT / "data" / "v4"
RN = 31  # actifs Livre A
H_LIST = (5, 10, 20, 60)
TARGET = "eps_neut"

# specialists par horizon (verdict C01-C16)
SPEC = {5: ["M2_tf_mu_5_eps_neut"], 10: ["E_mu_10_eps_neut"],
        20: ["M1_lgb_mu_20_eps_neut"], 60: ["B1_mu_60_eps_neut", "M1_rank_mu_60_eps_neut", "E_v2_mu_60_eps_neut"]}


# ----------------------------------------------------------------------------- data
def load_data():
    oof = pd.read_parquet(V4 / "frozen" / "skuld_v4_axe1_oof_cbis.parquet")
    oof["ts"] = pd.to_datetime(oof["ts"]).dt.tz_localize(None).dt.normalize()
    lw = json.loads((V4 / "frozen" / "ledoit_wolf_m3.json").read_text())
    codes = lw["codes"]
    sig = pd.read_parquet(V4 / "phase_c" / "sigma_target_full.parquet")
    sig = pd.concat([oof[["ts", "code"]], sig], axis=1)
    # retours journaliers
    fs = sorted(glob.glob(str(ROOT / "data" / "panel_v3" / "1d" / "*.parquet")))
    rr = []
    for f in fs:
        d = pd.read_parquet(f, columns=["ts", "code", "ret_1"])
        rr.append(d)
    R = pd.concat(rr)
    R["ts"] = pd.to_datetime(R["ts"]).dt.tz_localize(None).dt.normalize()
    Rw = R.pivot_table(index="ts", columns="code", values="ret_1")[codes]
    return oof, sig, Rw, codes, lw


def wide(oof, col):
    return oof.pivot_table(index="ts", columns="code", values=col)


def build_signals(oof, codes):
    """mu_h (dates x codes, bps) par horizon + alpha journalier cumule => phi1..phi4."""
    mus = {}
    for h in H_LIST:
        parts = [wide(oof, c) for c in SPEC[h] if c in oof.columns]
        m = parts[0] if len(parts) == 1 else pd.concat(parts).groupby(level=0).mean()
        mus[h] = m.reindex(columns=codes)
    phi = {
        1: mus[5] / 5.0,
        2: (mus[10] - mus[5]) / 5.0,
        3: (mus[20] - mus[10]) / 10.0,
        4: (mus[60] - mus[20]) / 40.0,
    }
    return mus, phi


# ----------------------------------------------------------------------------- LCB causal
def lcb_weights(oof, lab, codes, h, z=1.0):
    """lambda_h(t) = max(0, 1 - z*se/mean) sur IC journaliers passes (IC vs eps_neut_bps_h, delai h)."""
    y = lab.pivot_table(index="ts", columns="code", values=f"eps_neut_bps_{h}")[codes]
    mu = oof.pivot_table(index="ts", columns="code", values=SPEC[h][0])[codes]
    both = mu.notna() & y.notna()
    ic = []
    for t in both.index:
        m = both.loc[t]
        if m.sum() < 8:
            ic.append(np.nan); continue
        a = mu.loc[t, m]; b = y.loc[t, m]
        ic.append(float(np.corrcoef(a, b)[0, 1]))
    ic = pd.Series(ic, index=both.index)
    # statistique causale avec delai h jours (expanding)
    mu_ic = ic.expanding(min_periods=200).mean().shift(h)
    se_ic = (ic.expanding(min_periods=200).std() / np.sqrt(np.arange(1, len(ic) + 1)).clip(1)).shift(h)
    lam = (1.0 - z * se_ic / mu_ic.abs().replace(0, np.nan)).clip(0.0, 1.0).fillna(0.0)
    lam[mu_ic <= 0] = 0.0
    return lam


# ----------------------------------------------------------------------------- couts / structure
def load_costs(oof, codes, Rw):
    c = pd.read_csv(V4 / "exness_costs_v4.csv").set_index("code")
    for cc in ("spread_bps_standard", "spread_bps_raw", "commission_bps_rt", "swap_long_bps_day",
               "swap_short_bps_day", "triple_swap_day", "swap_long_annual_pct", "swap_short_annual_pct"):
        if cc in c.columns:
            c[cc] = pd.to_numeric(c[cc], errors="coerce")
    sp = pd.to_numeric(c["spread_bps_standard"], errors="coerce")
    # fallback : mediane des spreads mesures (standard) ; sinon 1.0 bps
    med = float(sp.dropna().median())
    tc = sp.reindex(codes).fillna(med).to_numpy(float)
    # swaps PIT via funding_pit
    dates = pd.DatetimeIndex(Rw.index)
    rates = FP.build_rates_daily(dates)
    mg = FP.estimate_margins(c, rates)
    lg, sh = FP.daily_swap_bps(c, rates, mg, triple_col="triple_swap_day", use_defaults=True)
    print("swaps: lg mean abs", float(np.nanmean(np.abs(lg.to_numpy()))), "sh", float(np.nanmean(np.abs(sh.to_numpy()))), flush=True)
    lg = lg.reindex(index=dates, columns=codes).fillna(0.0)
    sh = sh.reindex(index=dates, columns=codes).fillna(0.0)
    return tc, lg, sh, float(sp.notna().sum()), med


def _margins(codes):
    cl = set()
    out = {}
    return out


def factor_loadings(Rw, codes):
    """Betas roulants 250j sur 3 facteurs causaux (equity, usd, commodities)."""
    cls = {}
    try:
        u = json.loads((ROOT / "config" / "universe_v4.json").read_text())
        for k, v in u["book_a"]["instruments"].items():
            cls[k] = v["block"]
    except Exception:
        pass
    eq = [c for c in codes if cls.get(c, "").startswith("eq_")]
    usd = [c for c in codes if cls.get(c) == "fx_usd_majors"]
    cmd = [c for c in codes if cls.get(c, "") in ("energie", "metal_precieux", "metal_industriel")]
    F = pd.DataFrame({"eq": Rw[eq].mean(1), "usd": Rw[usd].mean(1), "cmd": Rw[cmd].mean(1)})
    B = pd.DataFrame(index=Rw.index, columns=codes, dtype=float)
    out = {}
    X = F.to_numpy(float)
    for i, c in enumerate(codes):
        y = Rw[c].to_numpy(float)
        bet = np.full((len(Rw), 3), np.nan)
        for t in range(250, len(Rw)):
            sl = slice(t - 250, t)
            Xw = X[sl]; yw = y[sl]
            ok = np.isfinite(Xw).all(1) & np.isfinite(yw)
            if ok.sum() < 60:
                continue
            A = np.column_stack([np.ones(ok.sum()), Xw[ok]])
            bet[t] = np.linalg.lstsq(A, yw[ok], rcond=None)[0][1:4]
        out[c] = bet
    return out


# ----------------------------------------------------------------------------- simulation
def simulate(W: pd.DataFrame, Rw: pd.DataFrame, tc, lg, sh, tc_mult=1.0, swap_mult=1.0, phases=20):
    """W: dates x codes poids cibles (rebalance quotidien). Tranche 1/20 : 20 phases."""
    dates = W.index.intersection(Rw.index)
    W = W.reindex(dates).fillna(0.0)
    Rn = Rw.reindex(dates).fillna(0.0)
    tcn = pd.Series(tc, index=W.columns)
    lgn = lg.reindex(dates).fillna(0.0); shn = sh.reindex(dates).fillna(0.0)
    n = len(dates)
    Wv = W.to_numpy(float); Rv = Rn.to_numpy(float)
    turn = np.zeros(n); pnl_g = np.zeros(n); tc_c = np.zeros(n)
    per_phase_pnl = np.zeros((phases, n))
    for k in range(phases):
        wk = np.zeros(Wv.shape[1]); prev = np.zeros(Wv.shape[1])
        for t in range(n):
            if t % phases == k:
                prev = wk.copy(); wk = Wv[t]
                tr = float(np.sum(tcn.to_numpy() * np.abs(wk - prev)))
                turn[t] += tr / phases; tc_c[t] += tr / phases * tc_mult
            if t + 1 < n:
                p = float(wk @ Rv[t + 1]) * 1e4
                pnl_g[t] += p / phases
                per_phase_pnl[k, t] = p
    # carry sur poids moyens (approximation tranchee) : cout = -(swap * position)
    Wpos = np.maximum(W.to_numpy(float), 0.0); Wneg = np.minimum(W.to_numpy(float), 0.0)
    cl = (-lgn.to_numpy(float) * Wpos).sum(1)
    cs = (-shn.to_numpy(float) * Wneg).sum(1)
    carry = (cl + cs) * swap_mult
    pnl = pnl_g - tc_c - carry
    return {"dates": dates, "gross": pnl_g, "tc": tc_c, "carry_long": cl * swap_mult,
            "carry_short": cs * swap_mult, "pnl": pnl, "turnover": turn, "per_phase": per_phase_pnl}


def stats(pnl, dates, turnover=None, gross=None, tc=None, cl=None, cs=None, per_phase=None):
    p = np.asarray(pnl, float)
    mu = float(np.mean(p)); sd = float(np.std(p, ddof=1)) or 1e-12
    sr = mu / sd * np.sqrt(252)
    ann = mu * 252; vol = sd * np.sqrt(252)
    eq = np.cumsum(p); dd = float(np.max(np.maximum.accumulate(eq) - eq))
    out = {"sr": sr, "ann_bps": ann, "vol_bps": vol, "maxdd_bps": dd, "maxdd_over_vol": dd / vol if vol else np.nan,
           "n": int(len(p))}
    if turnover is not None:
        out["turnover_ann"] = float(np.mean(turnover) * 252)
    if gross is not None:
        out["gross_bps"] = float(np.mean(gross) * 252)
    if tc is not None:
        out["tc_bps"] = float(np.mean(tc) * 252)
    if cl is not None:
        out["carry_long_bps"] = float(np.mean(cl) * 252); out["carry_short_bps"] = float(np.mean(cs) * 252)
    if per_phase is not None:
        srs = []
        for k in range(per_phase.shape[0]):
            x = per_phase[k]; s = np.std(x[1:], ddof=1) or 1e-12
            srs.append(np.mean(x[1:]) / s * np.sqrt(252))
        out["phase_sr_min"] = float(np.min(srs)); out["phase_sr_med"] = float(np.median(srs)); out["phase_sr_max"] = float(np.max(srs))
    return out


def dsr(pnl, n_trials, sr_grid=None):
    from scipy import stats as st
    p = np.asarray(pnl, float)
    n = len(p); sr = np.mean(p) / (np.std(p, ddof=1) or 1e-12)
    skew = float(st.skew(p)); kurt = float(st.kurtosis(p, fisher=False))
    # SR annualise
    SR = sr * np.sqrt(252)
    sr0 = np.sqrt(np.log(n_trials)) * 0 + 0  # benchmark 0
    # DSR Bailey-Lopez de Prado
    var_sr = (1 - skew * sr + (kurt - 1) / 4 * sr ** 2) / (n - 1)
    z = sr / np.sqrt(var_sr) if var_sr > 0 else 0.0
    # adjust for trials: E[max SR] approx sqrt(V) * ((1-gamma)Phi^-1(1-1/N) + gamma Phi^-1(1-1/(N e)))
    gamma = 0.5772156649
    emax = np.sqrt(var_sr) * ((1 - gamma) * st.norm.ppf(1 - 1 / n_trials) + gamma * st.norm.ppf(1 - 1 / (n_trials * np.e)))
    z2 = (sr - emax) / np.sqrt(var_sr) if var_sr > 0 else 0
    return float(st.norm.cdf(z2)), float(SR)


def pbo_cscv(P, S=8):
    """PBO par CSCV sur une matrice (T x M) de PnL quotidiens."""
    P = np.asarray(P, float); T, M = P.shape
    edges = np.linspace(0, T, S + 1).astype(int)
    blocks = [P[edges[i]:edges[i + 1]] for i in range(S)]
    from itertools import combinations
    cnt = 0; wins = 0
    for comb in combinations(range(S), S // 2):
        is_ = np.concatenate([blocks[i] for i in comb])
        oos = np.concatenate([blocks[i] for i in range(S) if i not in comb])
        si = is_.mean(0) / (is_.std(0, ddof=1) + 1e-12); so = oos.mean(0) / (oos.std(0, ddof=1) + 1e-12)
        best = int(np.argmax(si))
        cnt += 1
        if so[best] < np.median(so):
            wins += 1
    return float(wins / cnt)


def spa(P, bench, nboot=500, seed=0):
    """SPA de Hansen (test max studentise, bootstrap stationnaire simplifie) vs bench (T,)."""
    P = np.asarray(P, float); b = np.asarray(bench, float)
    D = P - b[:, None]; T, M = D.shape
    mu = D.mean(0); sd = D.std(0, ddof=1) + 1e-12
    tstat = np.sqrt(T) * mu / sd
    rng = np.random.default_rng(seed)
    best = int(np.argmax(tstat))
    # recentrage : d_i - max(0, mu_i)
    adj = np.where(mu > 0, mu, 0.0)
    Dc = D - adj[None, :]
    maxb = []
    for _ in range(nboot):
        bl = 10
        idx = []
        while len(idx) < T:
            s = rng.integers(0, T - bl); idx.extend(range(s, min(s + bl, T)))
        idx = np.array(idx[:T])
        Db = Dc[idx]
        m = Db.mean(0); s_ = Db.std(0, ddof=1) + 1e-12
        maxb.append(float(np.max(np.sqrt(T) * m / s_)))
    p = float(np.mean(np.array(maxb) >= tstat[best]))
    return p, float(tstat[best])


# ----------------------------------------------------------------------------- QP
def solve_path(a: pd.DataFrame, Rw: pd.DataFrame, sig0: float, Sigma, Bfac, lam=1.0,
               tc_vec=None, lg=None, sh=None, use_carry=False, gross_cap=1.0, asset_cap=0.12,
               class_cap=0.35, tn_cap=0.05, gross_prev=None, quick=False):
    dates = a.index
    idx = list(a.columns)
    n = len(idx)
    Av = np.nan_to_num(a.to_numpy(float))
    Sig = np.asarray(Sigma, float); rs = float(np.median(np.diag(Sig))) or 1.0
    Sm = Sig * lam / rs + np.eye(n) * 1e-6
    Bm = np.asarray(Bfac, float)
    tcv = np.zeros(n) if tc_vec is None else np.asarray(tc_vec, float)
    W = np.zeros((len(dates), n)); Wprev = np.zeros(n)
    w = cp.Variable(n); wp = cp.Variable(n, nonneg=True); wm = cp.Variable(n, nonneg=True)
    t = cp.Variable(n)
    p_a = cp.Parameter(n); p_prev = cp.Parameter(n)
    p_cl = cp.Parameter(n); p_cs = cp.Parameter(n)
    cons = [w == wp - wm, t >= w - p_prev, t >= -(w - p_prev),
            cp.sum(w) == 0, cp.abs(w) <= asset_cap, cp.sum(cp.abs(w)) <= gross_cap,
            cp.norm(Bm @ w, "inf") <= tn_cap]
    base = -p_a @ w + cp.quad_form(w, cp.psd_wrap(Sm)) + cp.sum(cp.multiply(tcv, t))
    carry = p_cl @ wp + p_cs @ wm
    obj = cp.Minimize(base + (carry if use_carry else 0))
    prob = cp.Problem(obj, cons)
    for i, d in enumerate(dates):
        p_a.value = Av[i]; p_prev.value = Wprev
        if use_carry:
            p_cl.value = -np.nan_to_num(lg[i]) if lg is not None else np.zeros(n)
            p_cs.value = -np.nan_to_num(sh[i]) if sh is not None else np.zeros(n)
        try:
            prob.solve(solver=cp.CLARABEL, warm_start=True)
            if w.value is None:
                raise ValueError
            Wprev = np.asarray(w.value, float)
        except Exception:
            Wprev = Wprev
        if gross_prev is not None and i % 50 == 0:
            Wprev = Wprev * min(1.0, gross_cap / max(np.sum(np.abs(Wprev)), 1e-9))
        W[i] = Wprev
    return pd.DataFrame(W, index=dates, columns=idx)


# ----------------------------------------------------------------------------- main
CONFIGS = {
    "D01": dict(kind="naive"),
    "D02": dict(kind="qp", use_lcb=False, carry=False, lam=1.0, alpha="mu20"),
    "D03": dict(kind="qp", use_lcb=False, carry=False, lam=1.6),
    "D04": dict(kind="qp", use_lcb=True, carry=False, lam=2.5),
    "D05": dict(kind="qp", use_lcb=True, carry=True, lam=2.5),
    "D06": dict(kind="qp", use_lcb=True, carry=True, lam=4.0),
    "D07": dict(kind="qp", use_lcb=True, carry=True, lam=2.5, tc_mult=2.0),
    "D08": dict(kind="qp", use_lcb=True, carry=True, lam=2.5, z_lcb=1.5),
}


def main():
    t0 = time.time()
    args = sys.argv[1:]
    do_reg = "--register" in args
    only = None
    for a_ in args:
        if a_.startswith("--only="):
            only = a_.split("=", 1)[1].split(",")
    if do_reg:
        man = hashlib.sha256((V4 / "manifest.json").read_bytes()).hexdigest()
        for k, cfg in CONFIGS.items():
            RG.append({"type": "trial", "phase": "D", "trial_id": k, "model": "QP w+/w- Axe2",
                       "h": list(H_LIST), "targets": [TARGET], "cfg": cfg, "seed_set": [0],
                       "feature_schema_hash": "phase_cbis", "data_manifest_hash": man,
                       "n_cumule_before": RG.counters()["n_cumule"]})
        print("registered D01-D08", RG.counters())
    oof, sig, Rw, codes, lw = load_data()
    mus, phi = build_signals(oof, codes)
    tc, lg, sh, n_meas, med = load_costs(oof, codes, Rw)
    print("loaded: dates", Rw.index.min().date(), Rw.index.max().date(), "n", len(Rw),
          "tc measured", n_meas, "median", round(med, 3), flush=True)
    # covariance quotidienne (cov 5j bps -> /5)
    C = np.asarray(lw["cov"], float) / 5.0
    C = C + np.eye(RN) * 1e-6
    # facteurs
    fac = factor_loadings(Rw, codes)
    lab = pd.read_parquet(V4 / "labels_v4.parquet")
    lab["ts"] = pd.to_datetime(lab["ts"]).dt.tz_localize(None).dt.normalize()
    lams = {h: lcb_weights(oof, lab, codes, h) for h in H_LIST}
    lams15 = {h: lcb_weights(oof, lab, codes, h, z=1.5) for h in H_LIST}
    # alpha matrices
    idx = Rw.index
    A3 = (phi[1] + phi[2] + phi[3] + phi[4]).reindex(idx).reindex(columns=codes).fillna(0.0)
    A_lcb = sum(lams[h].reindex(idx).fillna(0.0).values[:, None] * phi[k].reindex(idx).reindex(columns=codes).fillna(0.0).values
                for k, h in zip((1, 2, 3, 4), H_LIST))
    A_lcb = pd.DataFrame(A_lcb, index=idx, columns=codes)
    A_lcb15 = pd.DataFrame(sum(lams15[h].reindex(idx).fillna(0.0).values[:, None] * phi[k].reindex(idx).reindex(columns=codes).fillna(0.0).values
                               for k, h in zip((1, 2, 3, 4), H_LIST)), index=idx, columns=codes)
    A_mu20 = (mus[20] / 20.0).reindex(idx).reindex(columns=codes).fillna(0.0)
    # facteurs de neutralite : B (n x 3) moyenne (dernière date dispo par actif)
    Bfac = np.nan_to_num(np.column_stack([fac[c][-1] for c in codes]))  # (n,3)
    print("Bfac", Bfac.shape, "lam panels", {k: round(float(v.mean()), 3) for k, v in lams.items()}, flush=True)

    (V4 / "phase_d").mkdir(parents=True, exist_ok=True)
    results = {}
    pnls = {}
    for name, cfg in CONFIGS.items():
        if only and name not in only:
            continue
        t1 = time.time()
        if cfg["kind"] == "naive":
            s20 = sig.pivot_table(index="ts", columns="code", values="sigmat_20_eps_neut").reindex(idx).reindex(columns=codes)
            st = s20 / np.sqrt(20)
            raw = (A_lcb / st.replace(0, np.nan)).fillna(0.0)
            raw = raw.sub(raw.mean(1), axis=0)
            g = raw.abs().sum(1).replace(0, np.nan)
            W = raw.div(g, axis=0).clip(-0.12, 0.12).fillna(0.0)
        else:
            A = {"mu20": A_mu20, "multi": A3, "lcb": A_lcb, "lcb15": A_lcb15}[
                "lcb15" if cfg.get("z_lcb") else ("lcb" if cfg.get("use_lcb") else
                ("mu20" if cfg.get("alpha") == "mu20" else "multi"))]
            W = solve_path(A, Rw, 1.0, C, Bfac, lam=cfg.get("lam", 1.0), tc_vec=tc * cfg.get("tc_mult", 1.0),
                           lg=lg.reindex(idx).reindex(columns=codes).fillna(0.0).to_numpy(),
                           sh=sh.reindex(idx).reindex(columns=codes).fillna(0.0).to_numpy(),
                           use_carry=cfg.get("carry", False))
        sim = simulate(W, Rw, tc, lg.reindex(idx).reindex(columns=codes).fillna(0.0),
                       sh.reindex(idx).reindex(columns=codes).fillna(0.0), tc_mult=cfg.get("tc_mult", 1.0))
        sc = {}
        for mult in (0.0, 1.0, 1.5, 2.0):
            p = sim["gross"] - sim["tc"] - (sim["carry_long"] + sim["carry_short"]) * mult
            sc[f"swap_x{mult}"] = stats(p, sim["dates"], turnover=sim["turnover"], gross=sim["gross"], tc=sim["tc"],
                                        cl=sim["carry_long"] * mult, cs=sim["carry_short"] * mult,
                                        per_phase=sim["per_phase"])
        p1 = sim["gross"] - sim["tc"] - (sim["carry_long"] + sim["carry_short"])
        pnls[name] = p1
        sc["dsr"], sc["sr_p1"] = dsr(p1, 96)
        # concentration
        conc = float(np.mean((W.abs().max(1)) / (W.abs().sum(1) + 1e-12)))
        sc["concentration"] = conc
        results[name] = sc
        print(f"{name} ({time.time()-t1:.0f}s): SR1x {sc['swap_x1.0']['sr']:.3f} SR0 {sc['swap_x0.0']['sr']:.3f} "
              f"SR1.5 {sc['swap_x1.5']['sr']:.3f} SR2 {sc['swap_x2.0']['sr']:.3f} DSR {sc['dsr']:.3f} "
              f"turn {sc['swap_x1.0']['turnover_ann']:.1f} maxdd/vol {sc['swap_x1.0']['maxdd_over_vol']:.2f}", flush=True)
        # LOYO
        yr = pd.Series(sim["dates"].year, index=range(len(sim["dates"])))
        sc["loyo"] = {int(y): float(np.mean(p1[yr.values == y]) / (np.std(p1[yr.values == y]) + 1e-12) * np.sqrt(252))
                      for y in np.unique(yr.values)}
        # per asset avg |w|
        sc["w_abs_mean"] = {c: float(np.mean(np.abs(W[c].to_numpy()))) for c in codes}
        # save weights (lightweight)
        if only is None:
            W.to_parquet(V4 / "phase_d" / f"w_{name}.parquet")
            pd.DataFrame({"pnl": p1, "gross": sim["gross"], "tc": sim["tc"],
                          "cl": sim["carry_long"], "cs": sim["carry_short"]}, index=sim["dates"]).to_parquet(
                V4 / "phase_d" / f"pnl_{name}.parquet")
    if len(pnls) >= 2 and only is None:
        P = np.column_stack([np.asarray(pnls[k], float) for k in pnls])
        results["_pbo_cscv"] = pbo_cscv(P, S=8)
        p_spa, t_spa = spa(P[:, 1:], P[:, 0])
        results["_spa"] = {"p": p_spa, "t_max": t_spa, "bench": "D01"}
        print("PBO", round(results["_pbo_cscv"], 3), "SPA p", round(p_spa, 4), flush=True)
    (V4 / "phase_d").mkdir(parents=True, exist_ok=True)
    outp = ROOT / "reports" / "v4_phase_d_results.json"
    outp.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("wrote", outp, "%.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
