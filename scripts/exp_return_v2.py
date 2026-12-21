"""Approach 4 (wave B): GARCH-retargeted return head with 7 quantile levels.

(a) Refit a real GARCH(1,1)-t per (fold, instrument) with ``arch`` (same recipe as
    ``_scratch/research_ret/s12_garch_real.py``): fit on the fold's train returns, use the
    in-sample conditional volatility for train rows and filter one-step sigma through the
    fold's test window. Cache: ``out/garch_v2/garch_sigma1_1d.parquet`` (columns fold, ts,
    code, sigma1, nu, garch_ok).
(b) Retrain the LightGBM quantile head on ``z_garch_h = r_h / (sigma_garch * sqrt(h))`` at 7
    levels [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975], with the same features (FEATURE_COLS +
    cross-sectional features), purged folds and hyper-parameters as ``scripts/run_heads.py``
    (return block, seed 0). Output: ``out/preds_v2/1d/h{h}/f{f}_s0.parquet``.
(c) Evaluate on the same rows as the phase-1 head (key fold/ts/code): exact CRPS
    (``crps_from_quantiles``), pinball per level, coverage 90/50, PIT deviation, DM tests per
    date against (i) the phase-1 head and (ii) the real GARCH(1,1)-t baseline recalibrated to
    90 % (pinball-optimal global scale). Results: ``reports/exp_return_v2.json`` + table.

Usage:
    python scripts/exp_return_v2.py --horizons 1 20 5 --workers 3 --n-jobs 5
    python scripts/exp_return_v2.py --garch-only
    python scripts/exp_return_v2.py --eval-only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.calib import apply_scale, pit_from_quantiles, scale_calibrator  # noqa: E402
from skuld.features import FEATURE_COLS  # noqa: E402
from skuld.features_cs import add_cs_features  # noqa: E402
from skuld.metrics import (  # noqa: E402
    coverage,
    crps_from_quantiles,
    crps_rows_from_quantiles,
    dm_test,
    pinball,
)
from skuld.models.common import make_X  # noqa: E402
from skuld.panel import load_panel  # noqa: E402
from skuld.splits import FOLDS, inner_val_split, split_panel  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = ROOT / "out"
GARCH_PATH = OUT_DIR / "garch_v2" / "garch_sigma1_1d.parquet"
PRED_V2_DIR = OUT_DIR / "preds_v2"
REP_DIR = ROOT / "reports"
REP_PATH = REP_DIR / "exp_return_v2.json"

LEVELS7 = [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]
QKEYS7 = [2, 5, 25, 50, 75, 95, 97]
LEVELS5 = [0.05, 0.25, 0.5, 0.75, 0.95]
QKEYS5 = [5, 25, 50, 75, 95]

PARAMS = dict(
    num_leaves=63,
    learning_rate=0.05,
    n_estimators=600,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)


# ---------------------------------------------------------------------------
# (a) GARCH(1,1)-t one-step sigma per (fold, code)
# ---------------------------------------------------------------------------


def build_garch_cache(tf: str = "1d", out_path: Path = GARCH_PATH, force: bool = False) -> pd.DataFrame:
    """Fit GARCH(1,1)-t per (fold, code); cache train cond-vol + filtered test sigma1."""
    if out_path.exists() and not force:
        print(f"garch cache exists: {out_path}")
        return pd.read_parquet(out_path)
    from arch import arch_model

    panel = load_panel(tf, columns=["ts", "code", "ix", "close"])
    frames: list[pd.DataFrame] = []
    t0 = time.time()
    n_fail = 0
    n_pair = 0
    for fold in FOLDS[tf]:
        t_end = pd.Timestamp(fold.train_end, tz="UTC")
        t0_ts = pd.Timestamp(fold.test_start, tz="UTC")
        t1_ts = pd.Timestamp(fold.test_end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        for code, g in panel.groupby("code", sort=True):
            g = g.sort_values("ix")
            ts = g["ts"]
            close = g["close"].to_numpy("float64")
            ret = np.empty(len(close))
            ret[0] = np.nan
            ret[1:] = np.diff(np.log(close))
            tr_m = (ts <= t_end).to_numpy() & np.isfinite(ret)
            te_m = ((ts >= t0_ts) & (ts <= t1_ts)).to_numpy()
            if te_m.sum() == 0:
                continue
            n_pair += 1
            rtr = ret[tr_m]
            ok = False
            if rtr.size >= 250:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        am = arch_model(rtr * 100.0, mean="Zero", vol="Garch", p=1, q=1, dist="t")
                        fit = am.fit(disp="off", show_warning=False)
                    p = fit.params
                    omega = float(p["omega"])
                    alpha = float(p["alpha[1]"])
                    beta = float(p["beta[1]"])
                    nu = float(p["nu"])
                    if not all(np.isfinite(v) for v in (omega, alpha, beta, nu)):
                        raise ValueError("non finite")
                    ok = True
                except Exception:  # noqa: BLE001
                    ok = False
            if ok:
                ab = alpha + beta
                if not (0.0 < ab < 0.9999):
                    ab = min(max(ab, 0.0), 0.9999)
                cv = np.asarray(fit.conditional_volatility, dtype=float)
                sig_tr = cv / 100.0
                var_cur = float(cv[-1]) ** 2
                prev_r = float(rtr[-1]) * 100.0
                te_idx = np.flatnonzero(te_m)
                r_te = ret[te_idx]
                sig_te = np.empty(len(te_idx))
                for i, r in enumerate(r_te):
                    var_next = omega + alpha * prev_r * prev_r + beta * var_cur
                    sig_te[i] = np.sqrt(max(var_next, 1e-12)) / 100.0
                    var_cur = var_next
                    prev_r = float(r) * 100.0 if np.isfinite(r) else 0.0
            else:
                n_fail += 1
                nu = 8.0
                s = float(np.nanstd(rtr)) if rtr.size > 0 else np.nan
                sig_tr = np.full(rtr.size, s)
                te_idx = np.flatnonzero(te_m)
                sig_te = np.full(len(te_idx), s)
            if rtr.size > 0:
                frames.append(pd.DataFrame({
                    "fold": fold.name,
                    "ts": ts.to_numpy()[tr_m],
                    "code": str(code),
                    "sigma1": sig_tr,
                    "nu": nu,
                    "garch_ok": ok,
                }))
            frames.append(pd.DataFrame({
                "fold": fold.name,
                "ts": ts.to_numpy()[te_idx],
                "code": str(code),
                "sigma1": sig_te,
                "nu": nu,
                "garch_ok": ok,
            }))
        print(f"garch fold {fold.name} done, elapsed {time.time() - t0:.0f}s, fails {n_fail}/{n_pair}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    out["ts"] = pd.to_datetime(out["ts"], utc=True).dt.as_unit("ns")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"garch cache rows={len(out)} pairs_fail={n_fail}/{n_pair} elapsed={time.time() - t0:.0f}s -> {out_path}")
    return out


# ---------------------------------------------------------------------------
# (b) Retrain the 7-level quantile head on z_garch
# ---------------------------------------------------------------------------


def _fit_reg(X, y, Xv, yv, objective, n_jobs, seed, alpha=None):
    import lightgbm as lgb

    params = dict(PARAMS, objective=objective, random_state=seed, n_jobs=n_jobs)
    if alpha is not None:
        params["alpha"] = float(alpha)
    eval_metric = "l2" if objective == "huber" else "quantile"
    m = lgb.LGBMRegressor(**params)
    m.fit(
        X, y, eval_set=[(Xv, yv)], eval_metric=eval_metric,
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    return m


def train_task(args: tuple) -> dict:
    tf, h, fold_name, seed, n_jobs, garch_path, out_dir = args
    t_start = time.time()
    fold = next(f for f in FOLDS[tf] if f.name == fold_name)
    out_path = Path(out_dir) / tf / f"h{h}" / f"{fold.name}_s{seed}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cols = ["ts", "code", "cls", "ix", "close"] + list(FEATURE_COLS) + [f"r_h{h}"]
    cols = list(dict.fromkeys(cols))
    panel = load_panel(tf, columns=cols)
    panel = add_cs_features(panel)
    train, test = split_panel(panel, fold, h)
    if len(test) == 0:
        return {"tf": tf, "h": h, "fold": fold_name, "status": "empty_test"}

    train = train.copy()
    test = test.copy()
    # same row filters as run_heads.py (rv_20 > 0 defines the phase-1 test universe)
    test = test[test["rv_20"].notna() & (test["rv_20"] > 0)].reset_index(drop=True)
    train = train[train["rv_20"].notna() & train["rv_60"].notna()].reset_index(drop=True)

    g = pd.read_parquet(garch_path)
    g = g[g["fold"] == fold.name][["ts", "code", "sigma1", "garch_ok"]].copy()
    g["ts"] = pd.to_datetime(g["ts"], utc=True).dt.as_unit("ns")
    for frame in (train, test):
        frame["code_key"] = frame["code"].astype(str)
        frame["ts"] = pd.to_datetime(frame["ts"], utc=True).dt.as_unit("ns")
    train = train.merge(g, left_on=["ts", "code_key"], right_on=["ts", "code"], how="left", suffixes=("", "_g"))
    test = test.merge(g, left_on=["ts", "code_key"], right_on=["ts", "code"], how="left", suffixes=("", "_g"))
    train = train.drop(columns=[c for c in ("code_g", "garch_ok_g") if c in train.columns])
    test = test.drop(columns=[c for c in ("code_g", "garch_ok_g") if c in test.columns])

    # train: need a GARCH-based scale (drop rows where sigma is missing)
    sig_tr = train["sigma1"].to_numpy("float64")
    ok_tr = np.isfinite(sig_tr) & (sig_tr > 0) & np.isfinite(train[f"r_h{h}"].to_numpy("float64"))
    train = train.loc[ok_tr].reset_index(drop=True)
    scale_tr = train["sigma1"].to_numpy("float64") * np.sqrt(h)
    z_tr = train[f"r_h{h}"].to_numpy("float64") / scale_tr
    ok_z = np.isfinite(z_tr)
    train = train.loc[ok_z].reset_index(drop=True)
    scale_tr = scale_tr[ok_z]
    z_tr = z_tr[ok_z]
    train["z_garch"] = z_tr

    # test: fall back to rv_20 when sigma_garch is unavailable (recent listings, <250 train returns)
    sig_te = test["sigma1"].to_numpy("float64")
    miss_te = ~np.isfinite(sig_te) | (sig_te <= 0)
    if miss_te.any():
        sig_te = np.where(miss_te, test["rv_20"].to_numpy("float64"), sig_te)
    scale_te = sig_te * np.sqrt(h)
    test["scale_garch"] = scale_te
    keep_te = np.isfinite(scale_te) & (scale_te > 0)
    test = test.loc[keep_te].reset_index(drop=True)
    scale_te = test["scale_garch"].to_numpy("float64")

    X_test = make_X(test)
    fit, val = inner_val_split(train, 0.15)
    y = fit["z_garch"].to_numpy("float64")
    yv = val["z_garch"].to_numpy("float64")
    X_fit = make_X(fit)
    X_val = make_X(val)

    out = pd.DataFrame({
        "ts": test["ts"].to_numpy(),
        "code": test["code"].astype(str).to_numpy(),
        "cls": test["cls"].astype(str).to_numpy(),
        "fold": fold.name,
        "r_h": test[f"r_h{h}"].to_numpy("float64"),
        "scale": scale_te,
        "sigma_garch": sig_te[keep_te],
        "garch_ok": test["garch_ok"].to_numpy() if "garch_ok" in test.columns else np.nan,
    })
    out["z_garch"] = out["r_h"].to_numpy("float64") / out["scale"].to_numpy("float64")
    for lvl, key in zip(LEVELS7, QKEYS7):
        q = _fit_reg(X_fit, y, X_val, yv, "quantile", n_jobs, seed, alpha=lvl)
        out[f"qz_{key:02d}"] = q.predict(X_test).astype("float64")

    out.to_parquet(out_path, index=False)
    return {
        "tf": tf, "h": h, "fold": fold_name, "seed": seed, "status": "ok",
        "n_train": int(len(train)), "n_test": int(len(out)),
        "elapsed_s": round(time.time() - t_start, 1), "path": str(out_path),
    }


def run_training(horizons: list[int], folds: list[str], seed: int, workers: int, n_jobs: int) -> dict:
    jobs = [("1d", h, fn, seed, n_jobs, str(GARCH_PATH), str(PRED_V2_DIR)) for h in horizons for fn in folds]
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(train_task, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(json.dumps(r), flush=True)
    return {"wall_s": round(time.time() - t0, 1), "tasks": results}


# ---------------------------------------------------------------------------
# (c) Evaluation on the phase-1 head rows
# ---------------------------------------------------------------------------


def _dm_on_dates(ts: pd.Series, loss_a: np.ndarray, loss_b: np.ndarray, h: int) -> tuple[float, float]:
    d = pd.DataFrame({"ts": ts.to_numpy(), "d": loss_a - loss_b}).groupby("ts")["d"].mean().to_numpy()
    if len(d) < 10:
        return (0.0, 1.0)
    stat, p = dm_test(d, np.zeros_like(d), h=h)
    return float(stat), float(p)


def _metrics(z: np.ndarray, Qz: np.ndarray, r: np.ndarray, scale: np.ndarray, levels: list[float]) -> dict:
    Qr = Qz * scale[:, None]
    lv_arr = np.asarray(levels, dtype=float)
    pit = pit_from_quantiles(z, Qz, levels)
    counts, _ = np.histogram(pit, bins=np.linspace(0.0, 1.0, 11))
    hist = counts.astype(float) / max(z.size, 1)
    keys = [f"q{int(round(lv * 1000)):03d}" for lv in levels]
    pin = {k: float(pinball(r, Qr[:, j], levels[j])) for j, k in enumerate(keys)}
    i05 = int(np.argmin(np.abs(lv_arr - 0.05)))
    i95 = int(np.argmin(np.abs(lv_arr - 0.95)))
    i25 = int(np.argmin(np.abs(lv_arr - 0.25)))
    i75 = int(np.argmin(np.abs(lv_arr - 0.75)))
    common5 = [j for j, lv in enumerate(levels) if 0.05 - 1e-9 <= lv <= 0.95 + 1e-9]
    return {
        "n": int(z.size),
        "crps_r": float(crps_from_quantiles(r, Qr, levels)),
        "pinball": pin,
        "pinball_mean": float(np.mean(list(pin.values()))),
        "pinball_mean_q05_q95": float(np.mean([list(pin.values())[j] for j in common5])),
        "coverage90": float(coverage(r, Qr[:, i05], Qr[:, i95])),
        "coverage50": float(coverage(r, Qr[:, i25], Qr[:, i75])),
        "miss_lo": float(np.mean(r < Qr[:, i05])),
        "miss_hi": float(np.mean(r > Qr[:, i95])),
        "pit_dev": 0.5 * float(np.sum(np.abs(hist - 0.1))),
        "ks_p": float(st.kstest(pit, "uniform").pvalue),
        "mean_z": float(np.mean(z)),
        "sd_z": float(np.std(z)),
    }


def _garch_quantiles(sh: np.ndarray, nu: np.ndarray, levels: list[float]) -> np.ndarray:
    lv = np.asarray(levels, dtype=float)[None, :]
    t = st.t.ppf(lv, df=nu[:, None]) * sh[:, None] / np.sqrt(nu[:, None] / (nu[:, None] - 2.0))
    return t


def load_phase1(h: int, pred_dir: Path) -> pd.DataFrame:
    frames = []
    for p in sorted((pred_dir / "1d" / f"h{h}").glob("f*_s0.parquet")):
        d = pd.read_parquet(p)
        d["fold"] = p.stem.split("_s")[0]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    m = (
        df["r_h"].notna() & df["z_h"].notna() & df["scale"].notna()
        & (df["scale"] > 0) & df["qz_50"].notna()
    )
    return df.loc[m].reset_index(drop=True)


def load_v2(h: int, pred_dir: Path) -> pd.DataFrame:
    frames = []
    for p in sorted((pred_dir / "1d" / f"h{h}").glob("f*_s0.parquet")):
        d = pd.read_parquet(p)
        d["fold"] = p.stem.split("_s")[0]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def load_garch_base(base_dir: Path) -> pd.DataFrame:
    frames = []
    for fn in ("f1", "f2", "f3", "f4", "f5"):
        p = base_dir / f"1d_{fn}_garch.parquet"
        if p.exists():
            g = pd.read_parquet(p)
            g["fold"] = fn
            frames.append(g)
    if not frames:
        return pd.DataFrame(columns=["fold", "ts", "code", "sigma1", "nu"])
    return pd.concat(frames, ignore_index=True)


def _align_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ts"] = pd.to_datetime(out["ts"], utc=True).dt.as_unit("ns")
    out["code"] = out["code"].astype(str)
    out["fold"] = out["fold"].astype(str)
    return out


def evaluate(horizons: list[int], phase1_dir: Path, base_dir: Path) -> dict:
    res: dict = {"meta": {}, "horizons": {}}
    p1_all = {h: _align_keys(load_phase1(h, phase1_dir)) for h in horizons}
    v2_all = {h: _align_keys(load_v2(h, PRED_V2_DIR)) for h in horizons}
    base = _align_keys(load_garch_base(base_dir))

    for h in horizons:
        p1 = p1_all[h]
        v2 = v2_all[h]
        p1_cols = ["fold", "ts", "code", "cls", "r_h", "z_h", "scale"] + [f"qz_{k:02d}" for k in QKEYS5]
        v2_cols = ["fold", "ts", "code", "r_h", "scale", "z_garch"] + [f"qz_{k:02d}" for k in QKEYS7]
        p1r = p1[p1_cols].rename(columns={f"qz_{k:02d}": f"qzp_{k:02d}" for k in QKEYS5})
        v2r = v2[v2_cols].rename(columns={f"qz_{k:02d}": f"qzv_{k:02d}" for k in QKEYS7})
        merged = p1r.merge(v2r, on=["fold", "ts", "code"], how="inner", suffixes=("_p1", "_v2"))
        merged = merged[np.isclose(merged["r_h_p1"], merged["r_h_v2"], rtol=0.0, atol=1e-9, equal_nan=True)]
        merged = merged.reset_index(drop=True)
        n_p1, n_v2, n_common = int(len(p1)), int(len(v2)), int(len(merged))

        y = merged["r_h_p1"].to_numpy("float64")
        sc_p1 = merged["scale_p1"].to_numpy("float64")
        sc_v2 = merged["scale_v2"].to_numpy("float64")
        z_p1 = merged["z_h"].to_numpy("float64")
        z_v2 = merged["z_garch"].to_numpy("float64")
        Qp1 = np.maximum.accumulate(merged[[f"qzp_{k:02d}" for k in QKEYS5]].to_numpy("float64"), axis=1)
        Qv2 = np.maximum.accumulate(merged[[f"qzv_{k:02d}" for k in QKEYS7]].to_numpy("float64"), axis=1)

        m_p1 = _metrics(z_p1, Qp1, y, sc_p1, LEVELS5)
        m_v2 = _metrics(z_v2, Qv2, y, sc_v2, LEVELS7)
        la = crps_rows_from_quantiles(y, Qp1 * sc_p1[:, None], LEVELS5)
        lb = crps_rows_from_quantiles(y, Qv2 * sc_v2[:, None], LEVELS7)
        dm_stat, dm_p = _dm_on_dates(merged["ts"], lb, la, h)

        entry: dict = {
            "n_phase1": n_p1, "n_v2": n_v2, "n_common": n_common,
            "phase1": m_p1,
            "v2": m_v2,
            "delta_crps_pct_vs_phase1": round(100.0 * (m_v2["crps_r"] - m_p1["crps_r"]) / m_p1["crps_r"], 4),
            "delta_cov90_vs_phase1": round(m_v2["coverage90"] - m_p1["coverage90"], 4),
            "dm_v2_vs_phase1": {"stat": dm_stat, "p": dm_p},
        }

        # ---- real GARCH(1,1)-t baseline on the rows where it is available
        gsub = merged[["fold", "ts", "code", "r_h_p1", "scale_p1", "z_h"]].copy()
        gsub = gsub.merge(base[["fold", "ts", "code", "sigma1", "nu"]], on=["fold", "ts", "code"], how="left")
        mg = np.isfinite(gsub["sigma1"].to_numpy("float64")) & (gsub["sigma1"].to_numpy("float64") > 0) \
            & np.isfinite(gsub["nu"].to_numpy("float64"))
        n_garch = int(mg.sum())
        if n_garch > 100:
            idx = np.flatnonzero(mg)
            yg = y[idx]
            sh = gsub["sigma1"].to_numpy("float64")[idx] * np.sqrt(h)
            nu = np.clip(gsub["nu"].to_numpy("float64")[idx], 2.5, 60.0)
            Qg = _garch_quantiles(sh, nu, LEVELS7)
            zg = yg / sh
            m_g = _metrics(zg, Qg, yg, np.ones(n_garch), LEVELS7)
            # recalibrate GARCH to 90%: pinball-optimal global scale around the median
            c = float(scale_calibrator(Qg, LEVELS7, yg, s_min=0.2, s_max=5.0, n_grid=61))
            Qg_rec = apply_scale(Qg, LEVELS7, c)
            m_grec = _metrics(zg, Qg_rec, yg, np.ones(n_garch), LEVELS7)
            # exact CRPS rows for DM tests on the GARCH rows
            l_v2 = crps_rows_from_quantiles(yg, Qv2[idx] * sc_v2[idx, None], LEVELS7)
            l_p1 = crps_rows_from_quantiles(yg, Qp1[idx] * sc_p1[idx, None], LEVELS5)
            l_g = crps_rows_from_quantiles(yg, Qg, LEVELS7)
            l_grec = crps_rows_from_quantiles(yg, Qg_rec, LEVELS7)
            ts_g = merged["ts"].iloc[idx].reset_index(drop=True)
            s_g, p_g = _dm_on_dates(ts_g, l_v2, l_grec, h)
            s_pg, p_pg = _dm_on_dates(ts_g, l_p1, l_grec, h)
            entry["garch"] = {
                "n": n_garch, "scale_factor": c,
                "raw": m_g,
                "recalibrated": m_grec,
                "v2_on_garch_rows": _metrics(z_v2[idx], Qv2[idx], yg, sc_v2[idx], LEVELS7),
                "phase1_on_garch_rows": _metrics(z_p1[idx], Qp1[idx], yg, sc_p1[idx], LEVELS5),
                "dm_v2_vs_garch_recal": {"stat": s_g, "p": p_g},
                "dm_phase1_vs_garch_recal": {"stat": s_pg, "p": p_pg},
            }

        # ---- by asset class
        by_cls: dict[str, dict] = {}
        for c in sorted(merged["cls"].astype(str).unique().tolist()):
            mask = merged["cls"].astype(str).to_numpy() == c
            if mask.sum() < 50:
                continue
            cm = mask
            mc_p1 = _metrics(z_p1[cm], Qp1[cm], y[cm], sc_p1[cm], LEVELS5)
            mc_v2 = _metrics(z_v2[cm], Qv2[cm], y[cm], sc_v2[cm], LEVELS7)
            l1 = crps_rows_from_quantiles(y[cm], Qp1[cm] * sc_p1[cm, None], LEVELS5)
            l2 = crps_rows_from_quantiles(y[cm], Qv2[cm] * sc_v2[cm, None], LEVELS7)
            ds, dp = _dm_on_dates(merged["ts"].iloc[cm].reset_index(drop=True), l2, l1, h)
            cd = {
                "n": int(cm.sum()),
                "phase1_crps_r": mc_p1["crps_r"], "v2_crps_r": mc_v2["crps_r"],
                "delta_crps_pct": round(100.0 * (mc_v2["crps_r"] - mc_p1["crps_r"]) / mc_p1["crps_r"], 3),
                "phase1_cov90": mc_p1["coverage90"], "v2_cov90": mc_v2["coverage90"],
                "phase1_pit_dev": mc_p1["pit_dev"], "v2_pit_dev": mc_v2["pit_dev"],
                "dm_v2_vs_phase1_stat": ds, "dm_v2_vs_phase1_p": dp,
            }
            # GARCH recalibrated on this class's GARCH rows
            mg_c = mg & (merged["cls"].astype(str).to_numpy() == c)
            if mg_c.sum() > 100:
                ii = np.flatnonzero(mg_c)
                yc = y[ii]
                shc = gsub["sigma1"].to_numpy("float64")[ii] * np.sqrt(h)
                nuc = np.clip(gsub["nu"].to_numpy("float64")[ii], 2.5, 60.0)
                Qgc = _garch_quantiles(shc, nuc, LEVELS7)
                cc_c = float(scale_calibrator(Qgc, LEVELS7, yc, s_min=0.2, s_max=5.0, n_grid=61))
                Qgc_rec = apply_scale(Qgc, LEVELS7, cc_c)
                m_gc = _metrics(yc / shc, Qgc_rec, yc, np.ones(len(yc)), LEVELS7)
                l_v2c = crps_rows_from_quantiles(yc, Qv2[ii] * sc_v2[ii, None], LEVELS7)
                l_gc = crps_rows_from_quantiles(yc, Qgc_rec, LEVELS7)
                dsc, dpc = _dm_on_dates(merged["ts"].iloc[ii].reset_index(drop=True), l_v2c, l_gc, h)
                cd.update({
                    "garch_n": int(mg_c.sum()),
                    "v2_on_garch_crps_r": float(np.mean(l_v2c)),
                    "garch_rec_crps_r": m_gc["crps_r"],
                    "garch_rec_cov90": m_gc["coverage90"],
                    "delta_crps_pct_vs_garch": round(
                        100.0 * (float(np.mean(l_v2c)) - m_gc["crps_r"]) / m_gc["crps_r"], 3
                    ),
                    "dm_v2_vs_garch_stat": dsc, "dm_v2_vs_garch_p": dpc,
                })
            by_cls[c] = cd
        entry["by_class"] = by_cls
        res["horizons"][f"h{h}"] = entry

        print(f"\n===== h={h} n_common={n_common} (phase1={n_p1}, v2={n_v2}) =====")
        print(f" phase1   CRPS_r {m_p1['crps_r']:.6f} cov90 {m_p1['coverage90']:.4f} cov50 {m_p1['coverage50']:.4f} "
              f"pitdev {m_p1['pit_dev']:.4f} | pinball_mean {m_p1['pinball_mean']:.6f}")
        print(f" v2       CRPS_r {m_v2['crps_r']:.6f} cov90 {m_v2['coverage90']:.4f} cov50 {m_v2['coverage50']:.4f} "
              f"pitdev {m_v2['pit_dev']:.4f} | pinball_mean {m_v2['pinball_mean']:.6f} "
              f"| delta {entry['delta_crps_pct_vs_phase1']:+.3f}% | DM p={dm_p:.3g}")
        if "garch" in entry:
            ge = entry["garch"]
            print(f" garch    CRPS_r {ge['raw']['crps_r']:.6f} cov90 {ge['raw']['coverage90']:.4f} -> rec(c={ge['scale_factor']:.4f}) "
                  f"CRPS_r {ge['recalibrated']['crps_r']:.6f} cov90 {ge['recalibrated']['coverage90']:.4f} "
                  f"| n={ge['n']}")
            print(f"   v2 vs garch_rec DM p={ge['dm_v2_vs_garch_recal']['p']:.3g} "
                  f"(stat {ge['dm_v2_vs_garch_recal']['stat']:.2f}) | phase1 vs garch_rec p={ge['dm_phase1_vs_garch_recal']['p']:.3g}")
        print(" by class: cls n | phase1 CRPS -> v2 CRPS (delta%) | cov90 p1->v2 | garch_rec CRPS | DM v2-garch p")
        for c, v in sorted(by_cls.items()):
            gtxt = ""
            if "garch_rec_crps_r" in v:
                gtxt = f" | {v['garch_rec_crps_r']:.6f} p={v['dm_v2_vs_garch_p']:.3g}"
            print(f"   {c:9s} {v['n']:6d} | {v['phase1_crps_r']:.6f} -> {v['v2_crps_r']:.6f} ({v['delta_crps_pct']:+.2f}%) "
                  f"| {v['phase1_cov90']:.4f} -> {v['v2_cov90']:.4f}{gtxt}")

    res["meta"] = {
        "levels_v2": LEVELS7,
        "levels_phase1": LEVELS5,
        "method": "approach 4: z_garch = r_h/(sigma_GARCH*sqrt(h)), 7-level LightGBM quantile head, same features/folds/params as run_heads return block, seed 0",
        "garch_recalibration": "global scale minimising mean pinball on the evaluation rows (skuld.calib.scale_calibrator); GARCH quantiles at 7 levels",
        "metrics": "exact CRPS via crps_from_quantiles (piecewise-linear quantile grid), pinball per level, coverage, PIT TV deviation (10 bins), DM per date with HAC lag h-1",
    }
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 20, 5])
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--garch-only", action="store_true")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--force-garch", action="store_true")
    ap.add_argument("--skip-train", action="store_true", help="reuse existing v2 preds")
    ap.add_argument("--phase1-pred-dir", default="D:/SKULD/out/preds")
    ap.add_argument("--base-dir", default="D:/SKULD/out/base")
    args = ap.parse_args()

    folds = args.folds or [f.name for f in FOLDS["1d"]]
    timing: dict = {}
    t_all = time.time()

    if not args.eval_only:
        t0 = time.time()
        build_garch_cache(force=args.force_garch)
        timing["garch_cache_s"] = round(time.time() - t0, 1)
        if args.garch_only:
            print(f"done garch-only in {timing['garch_cache_s']}s")
            return 0
        t0 = time.time()
        train_info = run_training(args.horizons, folds, args.seed, args.workers, args.n_jobs)
        timing["train"] = train_info
        if args.train_only:
            print(f"done train-only in {round(time.time() - t0, 1)}s")
            return 0

    base_dir = Path(args.base_dir)
    if not (base_dir / "1d_f1_garch.parquet").exists():
        alt = ROOT / "out" / "base"
        if (alt / "1d_f1_garch.parquet").exists():
            base_dir = alt
    t0 = time.time()
    res = evaluate(args.horizons, Path(args.phase1_pred_dir), base_dir)
    timing["eval_s"] = round(time.time() - t0, 1)
    timing["total_s"] = round(time.time() - t_all, 1)
    res["timing_s"] = timing
    REP_DIR.mkdir(exist_ok=True)
    REP_PATH.write_text(json.dumps(res, indent=1, default=float))
    print("\nwrote", REP_PATH, "| timing", timing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
