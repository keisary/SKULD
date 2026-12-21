"""Unit tests for the wave-C portfolio helpers (project_weights, run_weight_portfolio)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from skuld import evalp


def test_project_weights_annihilates_constraints():
    rng = np.random.default_rng(0)
    n = 23
    w0 = rng.normal(size=n)
    beta = rng.normal(1.0, 0.5, size=n)
    cls = rng.integers(0, 3, size=n)
    cons = [np.ones(n), beta] + [(cls == c).astype(float) for c in range(3)]
    w = evalp.project_weights(w0, cons)
    X = np.column_stack(cons)
    assert np.allclose(X.T @ w, 0.0, atol=1e-9)
    # minimal adjustment: the correction (w - w0) lies in span(X)
    resid = (w - w0) - X @ np.linalg.lstsq(X, w - w0, rcond=None)[0]
    assert np.allclose(resid, 0.0, atol=1e-8)


def test_project_weights_empty_constraints_is_identity():
    w0 = np.array([0.2, -0.1, 0.4])
    assert np.allclose(evalp.project_weights(w0, []), w0)


def test_run_weight_portfolio_toy_pnl():
    t0 = pd.Timestamp("2020-01-06", tz="UTC")
    t1 = pd.Timestamp("2020-01-13", tz="UTC")
    t2 = pd.Timestamp("2020-01-20", tz="UTC")
    w = pd.DataFrame({"ts": [t0, t0, t1, t1], "code": ["A", "B", "A", "B"],
                      "w": [0.5, -0.5, 0.5, -0.5]})
    pret = pd.DataFrame({
        "ts": [t0, t0, t1, t1], "code": ["A", "B", "A", "B"],
        "ret_simple": [0.04, -0.02, 0.00, 0.00],
    })
    spreads = pd.Series({"A": 0.0, "B": 0.0})
    pnl, detail = evalp.run_weight_portfolio(w, pret, spreads=spreads, cost_mult=1.0)
    # period t0: 0.5*0.04 + (-0.5)*(-0.02) = 0.03 ; period t1: 0 with turnover cost 0 (spread 0)
    assert np.isclose(pnl.loc[t0], 0.03)
    assert np.isclose(pnl.loc[t1], 0.0)
    assert np.isclose(detail.loc[detail["ts"] == t1, "turn"].sum(), 0.0)


def test_run_weight_portfolio_cost_doubles_with_cost_mult():
    t0 = pd.Timestamp("2020-01-06", tz="UTC")
    t1 = pd.Timestamp("2020-01-13", tz="UTC")
    w = pd.DataFrame({"ts": [t0, t0], "code": ["A", "B"], "w": [0.5, -0.5]})
    pret = pd.DataFrame({"ts": [t0, t0], "code": ["A", "B"], "ret_simple": [0.0, 0.0]})
    spreads = pd.Series({"A": 2.0, "B": 2.0})  # 2 bps
    pnl1, d1 = evalp.run_weight_portfolio(w, pret, spreads=spreads, cost_mult=1.0)
    pnl2, d2 = evalp.run_weight_portfolio(w, pret, spreads=spreads, cost_mult=2.0)
    # turnover on first date = |w| = 1 -> cost = 1 * 0.5 * 2bps * 1e-4 = 1e-4
    assert np.isclose(d1["cost"].sum(), 1.0 * 0.5 * 2.0 * 1e-4)
    assert np.isclose(d2["cost"].sum(), 2.0 * d1["cost"].sum())
    assert np.isclose(pnl1.loc[t0], -d1["cost"].sum())


def test_projected_weights_constraints_and_gross():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "exp_portfolio_v2", Path(__file__).resolve().parents[1] / "scripts" / "exp_portfolio_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(1)
    n = 30
    ts = pd.Timestamp("2020-01-06", tz="UTC")
    xr = pd.DataFrame({
        "ts": ts, "code": [f"C{i}" for i in range(n)],
        "cls": ["fx"] * 10 + ["index"] * 10 + ["fx_cross"] * 10,
        "score": rng.normal(size=n), "scale": rng.uniform(0.5, 2.0, size=n),
    })
    beta_df = pd.DataFrame({"ts": ts, "code": xr["code"], "beta": rng.normal(1.0, 0.4, size=n)})
    for mode in ("proj_beta", "proj_beta_cls", "rank_beta", "rank_beta_cls"):
        w = mod.weights_projected(xr, "score", beta_df, mode, q=0.15, min_names=10)
        assert len(w) == n
        assert np.isclose(np.abs(w["w"]).sum(), 1.0)
        assert abs(w["w"].sum()) < 1e-9
        wb = w.merge(beta_df, on=["ts", "code"])
        assert abs(float((wb["w"] * wb["beta"]).sum())) < 1e-8
        if mode.endswith("_cls"):
            wc = w.merge(xr[["ts", "code", "cls"]], on=["ts", "code"])
            sums = wc.groupby("cls")["w"].sum().abs().max()
            assert sums < 1e-8
