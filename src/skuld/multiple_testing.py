"""Multiple-testing corrections for a family of cross-sectional strategies (SKULD phase 2).

White's Reality Check (White 2000, Econometrica) and Hansen's SPA test (Hansen 2005, JBES).

Input: ``perf`` is a (T x K) matrix of per-period performance of K strategies (same periods on
the rows); ``benchmark`` is an optional (T,) per-period benchmark. The difference matrix is
``d_k = perf_k - benchmark`` (or ``perf_k`` when benchmark is None). Both tests test
H0: max_k E[d_k] <= 0 (no strategy beats the benchmark / zero).

Bootstrap: stationary bootstrap (Politis & Romano 1994) -- circular blocks with geometric
lengths of mean ``block`` (default 13 periods, as evalp's block bootstrap; capped at T). The same
bootstrap row indices are used for all K columns, preserving cross-sectional dependence.
- Reality Check statistic: V = max_k sqrt(T) * mean(d_k); bootstrap draws recentered by the sample
  mean of each d_k (least favourable configuration E[d_k] = 0 for all k).
- SPA statistic: T^SPA = max_k max(0, sqrt(T) * mean(d_k) / std(d_k, ddof=1)) (omega_k = sample
  std ddof=1, a simple stand-in for the long-run variance; periods are disjoint). Bootstrap draws
  are recentered as in Hansen (2005): recentered_k = boot_mean_k - mean_k + muhat_k, with
  muhat_k = 0 if the studentised mean exceeds A_k = -std_k * sqrt(2 log log T) (centred at zero)
  and muhat_k = mean_k for clearly poor strategies (kept negative):
    - p_consistent: Hansen's threshold recentring (default, recommended);
    - p_upper: muhat_k = 0 for all k (all strategies centred at zero, conservative);
    - p_lower: muhat_k = max(mean_k, 0) (poor strategies kept negative, most powerful / lower bound).
  Pointwise p_lower <= p_consistent <= p_upper for the same draws.
Monte-Carlo p-values use (1 + #{V* >= V}) / (B + 1).
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["reality_check", "spa_test", "DEFAULT_BLOCK"]

DEFAULT_BLOCK = 13


def _as_perf(perf) -> np.ndarray:
    arr = np.asarray(perf, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError("perf must be a (T x K) matrix or a (T,) vector")
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError("perf must have at least 2 periods and 1 strategy")
    if not np.all(np.isfinite(arr)):
        raise ValueError("perf must be finite (no NaN/inf)")
    return arr


def _diff_matrix(perf, benchmark) -> np.ndarray:
    arr = _as_perf(perf)
    t_len = arr.shape[0]
    if benchmark is None:
        return arr.copy()
    bench = np.asarray(benchmark, dtype=float).ravel()
    if bench.size != t_len:
        raise ValueError(f"benchmark has length {bench.size} but perf has {t_len} periods")
    if not np.all(np.isfinite(bench)):
        raise ValueError("benchmark must be finite (no NaN/inf)")
    return arr - bench[:, None]


def _check_block(block, t_len: int) -> int:
    if block is None:
        block = DEFAULT_BLOCK
    block = int(block)
    if block < 1:
        raise ValueError("block must be >= 1")
    return min(block, t_len)


def _stationary_indices(rng: np.random.Generator, t_len: int, block: int, b_draws: int) -> np.ndarray:
    """(B x T) row indices of the circular stationary bootstrap (geometric block lengths)."""
    out = np.empty((b_draws, t_len), dtype=np.int64)
    p_new = 1.0 / float(block)
    for b in range(b_draws):
        idx = out[b]
        pos = 0
        while pos < t_len:
            start = int(rng.integers(0, t_len))
            length = int(rng.geometric(p_new))
            length = min(max(length, 1), t_len - pos)
            idx[pos:pos + length] = (start + np.arange(length)) % t_len
            pos += length
    return out


def _boot_means(d: np.ndarray, idxs: np.ndarray, chunk: int = 200) -> np.ndarray:
    """Bootstrap means of each column of d for every row of idxs (chunked to bound memory)."""
    b_draws = idxs.shape[0]
    out = np.empty((b_draws, d.shape[1]), dtype=float)
    for s in range(0, b_draws, chunk):
        e = min(b_draws, s + chunk)
        out[s:e] = d[idxs[s:e]].mean(axis=1)
    return out


def _mc_pvalue(boot_stats: np.ndarray, stat: float) -> float:
    return float((1 + int(np.sum(boot_stats >= stat))) / (boot_stats.size + 1))


def reality_check(perf, benchmark=None, block=None, B=2000, seed=0) -> dict:
    """White's Reality Check for H0: max_k E[perf_k - benchmark] <= 0.

    perf: (T x K) per-period performance matrix (1-D accepted as K=1);
    benchmark: (T,) per-period benchmark, or None for a zero benchmark.
    block: mean block length of the stationary bootstrap (default 13, capped at T);
    B: number of bootstrap draws; seed: RNG seed.
    Returns dict: stat, p, B, block, k_best, k_best_mean, n_obs, k.
    """
    d = _diff_matrix(perf, benchmark)
    t_len, k = d.shape
    block = _check_block(block, t_len)
    b_draws = int(B)
    if b_draws < 1:
        raise ValueError("B must be >= 1")
    means = d.mean(axis=0)
    stat_k = math.sqrt(t_len) * means
    stat = float(np.max(stat_k))
    k_best = int(np.argmax(stat_k))

    rng = np.random.default_rng(seed)
    idxs = _stationary_indices(rng, t_len, block, b_draws)
    boot_means = _boot_means(d, idxs)
    boot_stats = math.sqrt(t_len) * np.max(boot_means - means[None, :], axis=1)
    p = _mc_pvalue(boot_stats, stat)
    return {
        "stat": stat,
        "p": p,
        "B": b_draws,
        "block": int(block),
        "k_best": k_best,
        "k_best_mean": float(means[k_best]),
        "n_obs": int(t_len),
        "k": int(k),
    }


def spa_test(perf, benchmark=None, block=None, B=2000, seed=0) -> dict:
    """Hansen's SPA test for H0: max_k E[perf_k - benchmark] <= 0.

    Each d_k is studentised by its sample std (ddof=1); zero-variance columns contribute 0.
    Statistic T^SPA = max_k max(0, sqrt(T) * mean(d_k) / std(d_k)).
    Returns dict: stat, p_consistent, p_upper, p_lower, k_best, k_best_mean, B, block, n_obs, k.
    p_upper (all strategies centred at zero) >= p_consistent (hard-threshold recentring) >=
    p_lower (only positive means centred) for the same bootstrap draws.
    """
    d = _diff_matrix(perf, benchmark)
    t_len, k = d.shape
    block = _check_block(block, t_len)
    b_draws = int(B)
    if b_draws < 1:
        raise ValueError("B must be >= 1")
    means = d.mean(axis=0)
    sd = d.std(axis=0, ddof=1)
    inv_sd = np.where(sd > 0, 1.0 / np.where(sd > 0, sd, 1.0), 0.0)
    root_t = math.sqrt(t_len)
    student = root_t * means * inv_sd
    stat = float(max(0.0, float(np.max(student))))
    k_best = int(np.argmax(student))

    rng = np.random.default_rng(seed)
    idxs = _stationary_indices(rng, t_len, block, b_draws)
    boot_means = _boot_means(d, idxs)

    def _pvalue(g: np.ndarray) -> float:
        z = root_t * (boot_means - g[None, :]) * inv_sd[None, :]
        v = np.max(np.maximum(0.0, z), axis=1)
        return _mc_pvalue(v, stat)

    # consistent: keep clearly poor strategies (studentised mean <= A_k) negative, centre the rest
    a_k = -math.sqrt(2.0 * math.log(math.log(t_len))) if t_len > 3 else float("-inf")
    poor = student <= a_k
    g_consistent = np.where(poor, 0.0, means)
    p_consistent = _pvalue(g_consistent)
    # upper: remove the observed mean from every strategy (least favourable, conservative)
    p_upper = _pvalue(means)
    # lower: centre only strategies with a positive mean (poor ones stay negative)
    p_lower = _pvalue(np.maximum(means, 0.0))
    return {
        "stat": stat,
        "p_consistent": p_consistent,
        "p_upper": p_upper,
        "p_lower": p_lower,
        "B": b_draws,
        "block": int(block),
        "k_best": k_best,
        "k_best_mean": float(means[k_best]),
        "k_best_student": float(student[k_best]),
        "n_obs": int(t_len),
        "k": int(k),
    }
