"""Tests Phase C v4 : causalité HMM (perturbation future), labels permutés → IC ≈ 0, métriques de base."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from skuld_v4 import phase_c_eval as EV  # noqa: E402
from skuld_v4 import phase_c_pipeline as PL  # noqa: E402


def _obs_frame(n=800, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.date_range("2015-01-01", periods=n, freq="B")
    vol = np.cumsum(rng.normal(0, 0.05, n)).astype(float)
    disp = np.cumsum(rng.normal(0, 0.05, n)).astype(float)
    df = pd.DataFrame({"ts": np.repeat(d, 2), "code": list("ab") * n})
    df["ts_rv_20"] = np.repeat(vol, 2)
    df["ts_ret_20"] = np.repeat(disp, 2)
    return df


def test_hmm_forward_filter_is_causal():
    df = _obs_frame()
    f0 = PL.build_hmm_features(df, train_window=300)
    cut = f0["ts"].iloc[int(len(f0) * 0.75)]
    df2 = df.copy()
    fut = df2["ts"] > cut
    df2.loc[fut, "ts_rv_20"] = df2.loc[fut, "ts_rv_20"] * 10.0 + 5.0
    f1 = PL.build_hmm_features(df2, train_window=300)
    a = f0.loc[f0["ts"] <= cut, ["hmm_p0", "hmm_p1"]].to_numpy(float)
    b = f1.loc[f1["ts"] <= cut, ["hmm_p0", "hmm_p1"]].to_numpy(float)
    assert float(np.nanmax(np.abs(a - b))) == 0.0


def test_permuted_labels_ic_near_zero():
    rng = np.random.default_rng(1)
    n_d, n_c = 200, 12
    ts = np.repeat(pd.date_range("2020-01-01", periods=n_d, freq="B"), n_c)
    code = np.tile([f"c{i}" for i in range(n_c)], n_d)
    df = pd.DataFrame({"ts": ts, "code": code,
                       "pred": rng.normal(size=n_d * n_c), "tgt": rng.normal(size=n_d * n_c)})
    ic = EV.daily_ic(df, "pred", "tgt")
    assert abs(float(ic.mean())) < 0.06


def test_crps_and_t_quantiles():
    y = np.zeros(10)
    mu = np.zeros(10)
    s = np.ones(10)
    taus, q = EV.t_quantiles(mu, s, nu=5.0, nq=41)
    c = EV.crps_from_quantiles(y, q)
    assert c.shape == (10,) and np.all(np.isfinite(c)) and float(c.mean()) > 0


def test_cs_scale_recovers_factor():
    rng = np.random.default_rng(2)
    n = 500
    g = np.repeat(np.arange(50), 10)
    x = rng.normal(size=n)
    y = 0.4 * x + 0.1 * rng.normal(size=n)
    ts = pd.to_datetime("2020-01-01") + pd.to_timedelta(g, unit="D")
    k = PL.cs_scale(x, y, ts)
    assert 0.25 < k < 0.6


def test_nw_tstat_and_ic_signs():
    rng = np.random.default_rng(3)
    x = 0.1 + 0.05 * rng.normal(size=500)
    t = EV.nw_tstat(x, lag=5)
    assert t > 2.0
    x0 = rng.normal(size=500)
    assert abs(EV.nw_tstat(x0, lag=5)) < 3.0
