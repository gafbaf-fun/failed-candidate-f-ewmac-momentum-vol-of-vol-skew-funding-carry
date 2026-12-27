"""Candidate F dev study runner, diagnostics, controls, and Gates 1-8 evaluator.

Implements the frozen v1.2.1 study specification (§4, §5, §6, §8.1, §8.6, §8.11-§8.13).
Strictly enforces the pre-2024 holdout firewall on every panel, control, and
diagnostic helper. Zero plain ``assert`` statements are used in runtime code.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import itertools
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
import yfinance as yf

from .candidate_f_data import (
    ALL_SYMBOLS,
    BARS_PER_YEAR,
    CRYPTO_SYMBOLS,
    DEFAULT_DATA_CACHE_DIR,
    DEV1_END,
    DEV1_EVAL_START,
    DEV2_END,
    DEV2_EVAL_START,
    HOLDOUT_CUTOFF_DATE,
    HOLDOUT_CUTOFF_TS_MS,
    MACRO_ETF_SYMBOLS,
    historical_yfinance_guard,
    load_dev_macro_2008_2016,
    load_dev_multi_2020_2023,
    validate_panel_timestamps_and_dates,
)
from .candidate_f_portfolio import (
    PortfolioArrays,
    PortfolioRunConfig,
    prepare_portfolio_arrays,
    run_eqw_bh_control,
    run_independent_circular_shift_null,
    run_joint_circular_shift_null,
    simulate_candidate_f_portfolio,
)
from .candidate_f_signals import (
    CANDIDATE_F_CONFIGS,
    CandidateFSignalConfig,
    assert_eval_day1_readiness,
    build_config_forecasts,
    compute_base_signals,
)
from .config import PROJECT_ROOT, REPORTS_DIR
from .validation import (
    FactorAlphaResult,
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
    three_factor_alpha_nw,
)

# ---------------------------------------------------------------------------
# Frozen v1.2.1 study constants
# ---------------------------------------------------------------------------

EULER_GAMMA: float = 0.5772156649015329

POLICY_ORDER: tuple[str, ...] = tuple(CANDIDATE_F_CONFIGS.keys())
if len(POLICY_ORDER) != 12:
    raise ValueError(f"Expected 12 Candidate F policies, got {len(POLICY_ORDER)}")

CONTROL_MAP: dict[str, str | None] = {
    "F1_trend_ts_only__slps": None,
    "F2_trend_ts_xs__slps": None,
    "F3_trend_vov__slps": "F2_trend_ts_xs__slps",
    "F4_trend_skew__slps": "F2_trend_ts_xs__slps",
    "F5_tri_alpha__slps": "F2_trend_ts_xs__slps",
    "F6_tri_gvol__slps": "F2_trend_ts_xs__slps",
    "F7_tri_gdd__slps": "F2_trend_ts_xs__slps",
    "F8_tri_full_gates__slps": "F2_trend_ts_xs__slps",
    "F9_trend_ts_xs__long_spot": None,
    "F10_tri_full_gates__long_spot": "F9_trend_ts_xs__long_spot",
    "F11_tri_vov_dampen__long_spot": "F9_trend_ts_xs__long_spot",
    "F12_quad_funding_carry__slps": "F2_trend_ts_xs__slps",
}

KEY_STRESS_POLICIES: tuple[str, ...] = (
    "F2_trend_ts_xs__slps",
    "F8_tri_full_gates__slps",
    "F9_trend_ts_xs__long_spot",
    "F10_tri_full_gates__long_spot",
    "F11_tri_vov_dampen__long_spot",
    "F12_quad_funding_carry__slps",
)

UNIVERSE_6ETF_POLICIES: tuple[str, ...] = (
    "F8_tri_full_gates__slps",
    "F10_tri_full_gates__long_spot",
)
UNIVERSE_6ETF_MACRO: tuple[str, ...] = ("SPY", "QQQ", "IWM", "TLT", "GLD", "USO")
DEV1_FACTORS: tuple[str, ...] = ("SPY", "TLT", "GLD")
DEV2_FACTORS: tuple[str, ...] = ("SPY", "TLT", "GLD", "BTC")
PRODUCTION_MIN_JOINT_NULL_SEEDS: int = 200

GFC_SLICE: tuple[str, str] = ("2008-06-02", "2009-03-09")
BEAR_2022_SLICE: tuple[str, str] = ("2022-01-03", "2022-12-30")


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ts_ms_to_date_str(ts_ms: int) -> str:
    return datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=UTC).strftime("%Y-%m-%d")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _is_finite_num(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return False
    if not isinstance(val, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(val))


def _is_canonical_iso_date(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    try:
        return date.fromisoformat(val).isoformat() == val
    except (TypeError, ValueError):
        return False


def _validate_panel_firewall(panel: pl.DataFrame, label: str) -> None:
    if panel.height == 0:
        raise ValueError(f"{label}: panel is empty")
    validate_panel_timestamps_and_dates(
        panel,
        label=label,
        allow_eval=False,
        require_ts_ms=True,
    )
    if "symbol" in panel.columns and "is_macro" in panel.columns:
        macro_set = set(MACRO_ETF_SYMBOLS)
        crypto_set = set(CRYPTO_SYMBOLS)
        for sym, is_m in panel.select(["symbol", "is_macro"]).iter_rows():
            if sym in macro_set and is_m is not True:
                raise ValueError(
                    f"{label}: macro symbol {sym!r} must have is_macro=True, got {is_m!r}"
                )
            if sym in crypto_set and is_m is not False:
                raise ValueError(
                    f"{label}: crypto symbol {sym!r} must have is_macro=False, got {is_m!r}"
                )


def _max_drawdown_from_returns(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=np.float64)
    if r.size == 0:
        return 0.0
    if np.any(1.0 + r <= 0.0):
        return 1.0
    equity = np.cumprod(1.0 + r)
    eq_full = np.concatenate(([1.0], equity))
    peaks = np.maximum.accumulate(eq_full)
    dd = (eq_full - peaks) / peaks
    return float(abs(dd.min()))


def _metrics_from_daily_returns(
    returns: np.ndarray,
    bars_per_year: float = BARS_PER_YEAR,
) -> dict[str, float | int]:
    r = np.asarray(returns, dtype=np.float64)
    n_eval = int(r.size)
    if n_eval == 0:
        raise ValueError("Cannot compute summary metrics from empty return series")
    if not np.all(np.isfinite(r)):
        raise ValueError("Return series contains non-finite values")
    factors = 1.0 + r
    if np.any(factors <= 0.0):
        end_eq = 0.0
        total_ret = -1.0
        cagr = -1.0
        max_dd = 1.0
    else:
        equity = np.cumprod(factors)
        end_eq = float(equity[-1])
        total_ret = end_eq - 1.0
        cagr = float(end_eq ** (bars_per_year / n_eval) - 1.0)
        eq_full = np.concatenate(([1.0], equity))
        peaks = np.maximum.accumulate(eq_full)
        dd = (eq_full - peaks) / peaks
        max_dd = float(abs(dd.min()))
    ann_ret = float(r.mean() * bars_per_year)
    ann_vol = float(r.std(ddof=1) * math.sqrt(bars_per_year)) if n_eval > 1 else 0.0
    sharpe = float(ann_ret / ann_vol) if ann_vol > 1e-12 else 0.0
    calmar = float(cagr / max_dd) if max_dd > 1e-12 else 0.0
    return {
        "cagr": cagr,
        "total_ret": total_ret,
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "n_eval_bars": n_eval,
    }


def _enrich_summary(summary: dict[str, Any], returns: np.ndarray) -> dict[str, Any]:
    out = dict(summary)
    if "total_ret" not in out:
        factors = 1.0 + np.asarray(returns, dtype=np.float64)
        out["total_ret"] = -1.0 if np.any(factors <= 0.0) else float(np.prod(factors) - 1.0)
    return out


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _find_eval_start_idx(dates: list[str], eval_start_date: str) -> int:
    for i, d in enumerate(dates):
        if d >= eval_start_date:
            if i < 1:
                raise ValueError(
                    f"eval_start_date {eval_start_date!r} resolves to index 0; "
                    "need at least 1 prior close bar"
                )
            return i
    raise ValueError(f"No date >= eval_start_date {eval_start_date!r} in arrays")


# ---------------------------------------------------------------------------
# 1. Statistical diagnostics (§8.12 exact validation.py parity)
# ---------------------------------------------------------------------------


def compute_dsr_bundle(
    returns: np.ndarray,
    n_trials_list: tuple[int, ...] = (12, 100, 300),
    bars_per_year: float = BARS_PER_YEAR,
    trial_sharpes_per_bar: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute validation.py DSRs plus supplementary measured-dispersion & Lo (2002) diagnostics."""
    r = np.asarray(returns, dtype=np.float64)
    r_clean = r[np.isfinite(r)]
    t_len = int(r_clean.size)

    dsr_by_n: dict[int, float] = {}
    dsr_details: dict[str, dict[str, Any]] = {}
    for n_raw in n_trials_list:
        n_t = max(1, int(n_raw))
        res = deflated_sharpe_ratio(r_clean, n_t, bars_per_year)
        dsr_by_n[n_t] = float(res.dsr_probability)
        dsr_details[str(n_t)] = {
            "sharpe_annualized": float(res.sharpe_annualized),
            "sharpe_per_bar": float(res.sharpe_per_bar),
            "expected_max_sr_per_bar": float(res.expected_max_sr_per_bar),
            "dsr_probability": float(res.dsr_probability),
            "skewness": float(res.skewness),
            "kurtosis": float(res.kurtosis),
            "n_obs": int(res.n_obs),
            "n_trials": int(res.n_trials),
        }

    # Supplementary non-gating: Lo (2002) autocorrelation-adjusted annualized Sharpe
    lo2002_sharpe_ann: float | None = None
    eta_lo: float | None = None
    q_lo: int = 0
    if t_len >= 5:
        sd = float(np.std(r_clean, ddof=1))
        if sd >= 1e-12:
            mu = float(np.mean(r_clean))
            sr_bar = mu / sd
            sr_ann = sr_bar * math.sqrt(bars_per_year)
            q_lo = min(10, t_len - 2)
            x = r_clean - mu
            var_sum = float(np.dot(x, x))
            eta_acc = 1.0
            if var_sum > 1e-24:
                for k in range(1, q_lo + 1):
                    rho_k = float(np.dot(x[k:], x[:-k]) / var_sum)
                    w_k = 1.0 - float(k) / float(q_lo + 1)
                    eta_acc += 2.0 * w_k * rho_k
            eta_lo = float(eta_acc)
            lo2002_sharpe_ann = float(sr_ann / math.sqrt(max(eta_lo, 1e-8)))

    # Supplementary non-gating: measured-dispersion DSR(12)
    measured_dispersion_dsr_12: float | None = None
    measured_sr_std_per_bar: float | None = None
    if trial_sharpes_per_bar is not None and t_len >= 5:
        ts_arr = np.asarray(trial_sharpes_per_bar, dtype=np.float64)
        ts_clean = ts_arr[np.isfinite(ts_arr)]
        sd_r = float(np.std(r_clean, ddof=1))
        if ts_clean.size >= 2 and sd_r >= 1e-12:
            sr_std_meas = float(np.std(ts_clean, ddof=1))
            measured_sr_std_per_bar = sr_std_meas
            if sr_std_meas > 1e-12:
                sr_bar = float(np.mean(r_clean) / sd_r)
                skew = float(stats.skew(r_clean, bias=False))
                kurt = float(stats.kurtosis(r_clean, fisher=False, bias=False))
                n_eff = 12
                z1 = float(stats.norm.ppf(1.0 - 1.0 / n_eff))
                z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_eff * math.e)))
                sr0_bar = sr_std_meas * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
                denom_sq = 1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar**2)
                denom = math.sqrt(max(1e-8, denom_sq))
                z_stat = (sr_bar - sr0_bar) * math.sqrt(max(1, t_len - 1)) / denom
                measured_dispersion_dsr_12 = float(stats.norm.cdf(z_stat))

    out: dict[str, Any] = {
        "dsr_details": dsr_details,
        "measured_dispersion_dsr_12": measured_dispersion_dsr_12,
        "measured_sr_std_per_bar": measured_sr_std_per_bar,
        "lo2002_sharpe_ann": lo2002_sharpe_ann,
        "eta_lo": eta_lo,
        "q_lo": q_lo,
    }
    for n_t, prob in dsr_by_n.items():
        out[f"dsr_{n_t}"] = prob
    return out


def deduplicate_return_columns(
    returns_dict: dict[str, np.ndarray],
    tol: float = 1e-8,
) -> tuple[np.ndarray, list[str], list[tuple[str, str]]]:
    """Drop duplicate return columns (max |r_a - r_b| < tol) preserving deterministic order."""
    if not returns_dict:
        return np.empty((0, 0), dtype=np.float64), [], []
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol}")

    ordered_keys = [k for k in POLICY_ORDER if k in returns_dict]
    for k in returns_dict:
        if k not in ordered_keys:
            ordered_keys.append(k)

    kept_names: list[str] = []
    kept_arrays: list[np.ndarray] = []
    dup_pairs: list[tuple[str, str]] = []
    expected_len: int | None = None

    for name in ordered_keys:
        arr = np.asarray(returns_dict[name], dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"Return series {name!r} must be 1D, got shape {arr.shape}")
        if expected_len is None:
            expected_len = int(arr.size)
        elif int(arr.size) != expected_len:
            raise ValueError(
                f"Return series {name!r} length {arr.size} != expected {expected_len}"
            )
        matched_kept: str | None = None
        for k_name, k_arr in zip(kept_names, kept_arrays):
            same_nan = np.array_equal(np.isnan(arr), np.isnan(k_arr))
            if not same_nan:
                continue
            finite_mask = np.isfinite(arr) & np.isfinite(k_arr)
            if not np.any(finite_mask):
                matched_kept = k_name
                break
            max_diff = float(np.max(np.abs(arr[finite_mask] - k_arr[finite_mask])))
            if max_diff < tol:
                matched_kept = k_name
                break
        if matched_kept is not None:
            dup_pairs.append((name, matched_kept))
        else:
            kept_names.append(name)
            kept_arrays.append(arr)

    if not kept_arrays:
        return np.empty((expected_len or 0, 0), dtype=np.float64), [], dup_pairs
    mat_dedup = np.column_stack(kept_arrays)
    return mat_dedup, kept_names, dup_pairs


def compute_candidate_f_pbo(
    returns_matrix: np.ndarray,
    n_splits: int = 8,
    objective: str = "sharpe",
) -> dict[str, Any]:
    """Compute CSCV PBO using validation.py directly for 'sharpe' and exact wrapper for 'log_growth'."""
    if objective not in ("sharpe", "log_growth"):
        raise ValueError(f"objective must be 'sharpe' or 'log_growth', got {objective!r}")
    if n_splits % 2 != 0 or n_splits < 4:
        raise ValueError("n_splits must be an even integer >= 4")

    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2:
        n_s = int(mat.shape[1]) if mat.ndim == 2 else 0
        return {
            "pbo": None,
            "median_oos_rank_pct": None,
            "n_combinations": 0,
            "n_strategies": n_s,
            "objective": objective,
            "pbo_evaluable": False,
            "reason": "fewer_than_2_strategies",
        }

    t_len, n_strats = mat.shape
    block_size = t_len // n_splits
    if block_size < 5:
        return {
            "pbo": None,
            "median_oos_rank_pct": None,
            "n_combinations": 0,
            "n_strategies": int(n_strats),
            "objective": objective,
            "pbo_evaluable": False,
            "reason": "insufficient_rows_for_cscv",
        }

    if objective == "sharpe":
        res = probability_of_backtest_overfitting(mat, n_splits=n_splits)
        return {
            "pbo": float(res.pbo),
            "median_oos_rank_pct": float(res.median_oos_rank_pct),
            "n_combinations": int(res.n_combinations),
            "n_strategies": int(res.n_strategies),
            "objective": "sharpe",
            "pbo_evaluable": True,
            "reason": None,
        }

    # Exact CSCV partition structure matching validation.probability_of_backtest_overfitting
    trimmed = mat[: block_size * n_splits, :]
    blocks = [trimmed[i * block_size : (i + 1) * block_size, :] for i in range(n_splits)]
    half = n_splits // 2
    all_idx = set(range(n_splits))
    logits: list[float] = []
    oos_ranks: list[float] = []

    def _col_log_growth(x: np.ndarray) -> np.ndarray:
        return np.mean(np.log1p(np.clip(x, -0.999999, None)), axis=0)

    for is_indices in itertools.combinations(range(n_splits), half):
        oos_indices = sorted(all_idx - set(is_indices))
        is_mat = np.vstack([blocks[i] for i in is_indices])
        oos_mat = np.vstack([blocks[i] for i in oos_indices])

        is_score = _col_log_growth(is_mat)
        oos_score = _col_log_growth(oos_mat)

        best_is_idx = int(np.argmax(is_score))
        rank_1_based = float(stats.rankdata(oos_score, method="average")[best_is_idx])
        omega = rank_1_based / (n_strats + 1.0)
        omega = min(max(omega, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(omega / (1.0 - omega)))
        oos_ranks.append(omega)

    logits_arr = np.asarray(logits, dtype=np.float64)
    # An in-sample winner at or below the out-of-sample median counts as overfit.
    pbo = float(np.mean(logits_arr <= 0.0))
    return {
        "pbo": pbo,
        "median_oos_rank_pct": float(np.median(oos_ranks)),
        "n_combinations": len(logits),
        "n_strategies": int(n_strats),
        "objective": "log_growth",
        "pbo_evaluable": True,
        "reason": None,
    }


def compute_factor_alpha(
    strategy_returns: np.ndarray,
    factor_returns_dict: dict[str, np.ndarray],
    bars_per_year: float = BARS_PER_YEAR,
    nw_lags: int = 10,
) -> FactorAlphaResult:
    """Delegate multi-factor NW-HAC alpha directly to validation.three_factor_alpha_nw."""
    return three_factor_alpha_nw(
        strategy_returns,
        factor_returns_dict,
        bars_per_year=bars_per_year,
        nw_lags=nw_lags,
    )


def paired_moving_block_bootstrap(
    r_a: np.ndarray,
    r_b: np.ndarray,
    block_len: int = 10,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Circular paired moving-block bootstrap for annualized Sharpe & mean log-return diffs.

    ``p_value_sharpe_diff`` and ``p_value_log_ret_diff`` are one-sided (``H1: r_a > r_b``),
    while ``p_value_sharpe_diff_two_sided`` and ``p_value_log_ret_diff_two_sided`` test
    ``r_a != r_b``.
    """
    arr_a = np.asarray(r_a, dtype=np.float64)
    arr_b = np.asarray(r_b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1:
        raise ValueError("r_a and r_b must be 1D arrays")
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"r_a shape {arr_a.shape} != r_b shape {arr_b.shape}")
    if block_len < 1:
        raise ValueError(f"block_len must be >= 1, got {block_len}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")

    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    a = arr_a[mask]
    b = arr_b[mask]
    t_len = int(a.size)
    if t_len < 2:
        raise ValueError(f"Need at least 2 finite paired observations, got {t_len}")

    sqrt_bpy = math.sqrt(BARS_PER_YEAR)
    sd_a = float(np.std(a, ddof=1))
    sd_b = float(np.std(b, ddof=1))
    sr_a = float(np.mean(a) / sd_a * sqrt_bpy) if sd_a > 1e-12 else 0.0
    sr_b = float(np.mean(b) / sd_b * sqrt_bpy) if sd_b > 1e-12 else 0.0
    obs_sr_diff = sr_a - sr_b

    log_a = np.log1p(np.clip(a, -0.999999, None))
    log_b = np.log1p(np.clip(b, -0.999999, None))
    log_diff = log_a - log_b
    obs_log_diff = float(np.mean(log_diff) * BARS_PER_YEAR)

    bl = min(int(block_len), t_len)
    n_blocks = (t_len + bl - 1) // bl
    offsets = np.arange(bl, dtype=np.int64)
    rng = np.random.default_rng(seed)

    boot_sr_diff = np.empty(n_boot, dtype=np.float64)
    boot_log_diff = np.empty(n_boot, dtype=np.float64)
    chunk_size = 500
    done = 0
    while done < n_boot:
        m = min(chunk_size, n_boot - done)
        starts = rng.integers(0, t_len, size=(m, n_blocks))
        idx = (starts[:, :, None] + offsets[None, None, :]) % t_len
        idx = idx.reshape(m, n_blocks * bl)[:, :t_len]

        a_s = a[idx]
        b_s = b[idx]
        ld_s = log_diff[idx]

        mu_a = a_s.mean(axis=1)
        mu_b = b_s.mean(axis=1)
        sa = a_s.std(axis=1, ddof=1)
        sb = b_s.std(axis=1, ddof=1)
        sr_a_b = np.where(sa > 1e-12, mu_a / np.where(sa > 1e-12, sa, 1.0) * sqrt_bpy, 0.0)
        sr_b_b = np.where(sb > 1e-12, mu_b / np.where(sb > 1e-12, sb, 1.0) * sqrt_bpy, 0.0)
        boot_sr_diff[done : done + m] = sr_a_b - sr_b_b
        boot_log_diff[done : done + m] = ld_s.mean(axis=1) * BARS_PER_YEAR
        done += m

    ci95_sr = [float(np.percentile(boot_sr_diff, 2.5)), float(np.percentile(boot_sr_diff, 97.5))]
    ci95_log = [float(np.percentile(boot_log_diff, 2.5)), float(np.percentile(boot_log_diff, 97.5))]
    centered_sr = boot_sr_diff - obs_sr_diff
    centered_log = boot_log_diff - obs_log_diff
    p_sr = float((1 + int(np.sum(centered_sr >= obs_sr_diff))) / (n_boot + 1))
    p_log = float((1 + int(np.sum(centered_log >= obs_log_diff))) / (n_boot + 1))
    p_sr_two = float((1 + int(np.sum(np.abs(centered_sr) >= abs(obs_sr_diff)))) / (n_boot + 1))
    p_log_two = float((1 + int(np.sum(np.abs(centered_log) >= abs(obs_log_diff)))) / (n_boot + 1))

    return {
        "obs_sharpe_diff": float(obs_sr_diff),
        "ci95_sharpe_diff": ci95_sr,
        "p_value_sharpe_diff": p_sr,
        "p_value_sharpe_diff_two_sided": p_sr_two,
        "obs_log_ret_diff": float(obs_log_diff),
        "ci95_log_ret_diff": ci95_log,
        "p_value_log_ret_diff": p_log,
        "p_value_log_ret_diff_two_sided": p_log_two,
        "n_obs": t_len,
        "block_len": bl,
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def _clean_pvals(pvals: list[float], m: int) -> tuple[np.ndarray, int]:
    k = len(pvals)
    if m < 1:
        raise ValueError(f"Family size m must be >= 1, got {m}")
    if m < k:
        raise ValueError(f"Family size m ({m}) cannot be smaller than len(pvals) ({k})")
    cleaned = np.empty(k, dtype=np.float64)
    for i, pv in enumerate(pvals):
        v = float(pv)
        cleaned[i] = min(max(v, 0.0), 1.0) if math.isfinite(v) else 1.0
    return cleaned, k


def adjust_pvalues_holm(pvals: list[float], m: int = 12) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving family size m."""
    if not pvals:
        if m < 1:
            raise ValueError(f"Family size m must be >= 1, got {m}")
        return []
    p, k = _clean_pvals(pvals, m)
    order = np.argsort(p, kind="mergesort")
    adj_sorted = np.empty(k, dtype=np.float64)
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, float(m - rank) * float(p[orig_idx]))
        if val > running_max:
            running_max = val
        adj_sorted[rank] = running_max
    out = np.empty(k, dtype=np.float64)
    out[order] = adj_sorted
    return [float(x) for x in out]


def adjust_pvalues_bh(pvals: list[float], m: int = 12) -> list[float]:
    """Benjamini-Hochberg FDR adjusted p-values preserving family size m."""
    if not pvals:
        if m < 1:
            raise ValueError(f"Family size m must be >= 1, got {m}")
        return []
    p, k = _clean_pvals(pvals, m)
    order = np.argsort(p, kind="mergesort")
    adj_sorted = np.empty(k, dtype=np.float64)
    running_min = 1.0
    for rank in range(k - 1, -1, -1):
        orig_idx = order[rank]
        val = min(1.0, (float(m) / float(rank + 1)) * float(p[orig_idx]))
        if val < running_min:
            running_min = val
        adj_sorted[rank] = running_min
    out = np.empty(k, dtype=np.float64)
    out[order] = adj_sorted
    return [float(x) for x in out]


# ---------------------------------------------------------------------------
# 2. Controls (§8.11)
# ---------------------------------------------------------------------------


def compute_spy_close_returns(
    arrays: PortfolioArrays,
    eval_start_date: str,
) -> dict[str, Any]:
    """Compute SPY close-to-close returns strictly on the T_eval NYSE dates."""
    if "SPY" not in arrays.symbols:
        raise ValueError("SPY symbol missing from PortfolioArrays")
    spy_idx = arrays.symbols.index("SPY")
    eval_start_idx = _find_eval_start_idx(arrays.dates, eval_start_date)
    prev_c = arrays.close_px[eval_start_idx - 1 : -1, spy_idx]
    curr_c = arrays.close_px[eval_start_idx:, spy_idx]
    if not np.all(np.isfinite(prev_c) & (prev_c > 0.0)):
        raise ValueError("SPY previous close prices contain non-finite or non-positive values")
    if not np.all(np.isfinite(curr_c) & (curr_c > 0.0)):
        raise ValueError("SPY close prices contain non-finite or non-positive values")
    returns = curr_c / prev_c - 1.0
    eval_dates = arrays.dates[eval_start_idx:]
    summary = _metrics_from_daily_returns(returns, BARS_PER_YEAR)
    return {
        "dates": eval_dates,
        "returns": returns,
        "summary": summary,
    }


def compound_calendar_returns_to_nyse(
    cal_dates: list[str],
    cal_returns: np.ndarray,
    nyse_eval_dates: list[str],
    *,
    require_complete_coverage: bool = False,
) -> np.ndarray:
    """Compound daily calendar returns into NYSE buckets: d==D_0 for k==0, (D_{k-1}, D_k] for k>=1."""
    if len(cal_dates) != len(cal_returns):
        raise ValueError(
            f"cal_dates length ({len(cal_dates)}) != cal_returns length ({len(cal_returns)})"
        )
    for i in range(1, len(cal_dates)):
        if cal_dates[i] <= cal_dates[i - 1]:
            raise ValueError("cal_dates must be strictly ascending")
    for i in range(1, len(nyse_eval_dates)):
        if nyse_eval_dates[i] <= nyse_eval_dates[i - 1]:
            raise ValueError("nyse_eval_dates must be strictly ascending")

    r_cal = np.asarray(cal_returns, dtype=np.float64)
    out = np.zeros(len(nyse_eval_dates), dtype=np.float64)
    if not nyse_eval_dates:
        return out
    if not cal_dates:
        if require_complete_coverage:
            raise ValueError("cal_dates is empty while nyse_eval_dates is non-empty")
        return out

    for k, d_curr in enumerate(nyse_eval_dates):
        if k == 0:
            lo = bisect.bisect_left(cal_dates, d_curr)
            hi = bisect.bisect_right(cal_dates, d_curr)
            if require_complete_coverage and ((hi - lo) != 1 or cal_dates[lo] != d_curr):
                raise ValueError(
                    f"Incomplete calendar coverage for initial NYSE eval date {d_curr!r}: "
                    f"found {hi - lo} row(s)"
                )
        else:
            d_prev = nyse_eval_dates[k - 1]
            lo = bisect.bisect_right(cal_dates, d_prev)
            hi = bisect.bisect_right(cal_dates, d_curr)
            if require_complete_coverage:
                expected_n = (date.fromisoformat(d_curr) - date.fromisoformat(d_prev)).days
                if (hi - lo) != expected_n:
                    raise ValueError(
                        f"Incomplete calendar coverage in NYSE bucket ({d_prev!r}, {d_curr!r}]: "
                        f"found {hi - lo} row(s), expected {expected_n}"
                    )
        if lo < hi:
            bucket = r_cal[lo:hi]
            if not np.all(np.isfinite(bucket)):
                raise ValueError(f"Non-finite calendar return in NYSE bucket {d_curr!r}")
            out[k] = float(np.prod(1.0 + bucket) - 1.0)
        else:
            out[k] = 0.0
    return out


def load_dev_irx_daily_yield(
    dates: list[str],
    *,
    cache_dir: Path | None = None,
) -> np.ndarray | None:
    """Optional non-gating %IRX T-Bill daily yield series strictly < 2024-01-01."""
    if not dates:
        return None
    for i, d in enumerate(dates):
        if not _is_canonical_iso_date(d):
            raise ValueError(f"%IRX dates must be canonical ISO YYYY-MM-DD strings, got {d!r}")
        if i > 0 and d <= dates[i - 1]:
            raise ValueError(
                f"%IRX dates must be strictly ascending: {dates[i - 1]!r} >= {d!r}"
            )
        if d >= HOLDOUT_CUTOFF_DATE:
            raise ValueError(f"%IRX firewall violation: date {d!r} >= {HOLDOUT_CUTOFF_DATE!r}")
    base_dir = cache_dir if cache_dir is not None else DEFAULT_DATA_CACHE_DIR
    cache_path = base_dir / f"tbill_irx_dev_{dates[0]}_{dates[-1]}.parquet"
    schema = {"ts_ms": pl.Int64, "tbill_ann_yield": pl.Float64}
    try:
        if cache_path.exists():
            df = pl.read_parquet(cache_path)
            if df.height == 0:
                return None
            if "ts_ms" not in df.columns or "tbill_ann_yield" not in df.columns:
                raise ValueError("%IRX isolated cache missing required columns")
            for ts in df["ts_ms"].to_list():
                if not _is_strict_int(ts):
                    raise ValueError(f"%IRX isolated cache invalid ts_ms: {ts!r}")
                ts_i = int(ts)
                if ts_i >= HOLDOUT_CUTOFF_TS_MS:
                    raise ValueError(
                        f"%IRX isolated cache firewall violation: ts_ms={ts_i} >= {HOLDOUT_CUTOFF_TS_MS}"
                    )
                d_str = _ts_ms_to_date_str(ts_i)
                if d_str >= HOLDOUT_CUTOFF_DATE:
                    raise ValueError(
                        f"%IRX isolated cache firewall violation: found date {d_str!r} >= {HOLDOUT_CUTOFF_DATE!r}"
                    )
        else:
            end_excl = min(date.fromisoformat(dates[-1]) + timedelta(days=1), date(2024, 1, 1)).isoformat()
            with historical_yfinance_guard(
                dates[-1],
                allowed_tickers={"^IRX"},
                allow_eval=False,
            ):
                raw = yf.download("^IRX", start=dates[0], end=end_excl, auto_adjust=True, progress=False)
            if raw is None or len(raw) == 0:
                return None
            # Validate EVERY raw timestamp BEFORE selecting "Close" or filtering NaNs
            for idx_ts in raw.index:
                ts_pd = pd.Timestamp(idx_ts)
                if pd.isna(ts_pd):
                    raise ValueError("%IRX download index contains NaT timestamp")
                d_iso = ts_pd.strftime("%Y-%m-%d")
                if not _is_canonical_iso_date(d_iso):
                    raise ValueError(f"%IRX download index contains non-canonical date {d_iso!r}")
                if d_iso >= HOLDOUT_CUTOFF_DATE:
                    raise ValueError(
                        f"%IRX download firewall violation: found date {d_iso!r} >= {HOLDOUT_CUTOFF_DATE!r}"
                    )
                if d_iso > dates[-1]:
                    raise ValueError(
                        f"%IRX download date {d_iso!r} exceeds requested end {dates[-1]!r}"
                    )
            if isinstance(raw.columns, pd.MultiIndex):
                if ("Close", "^IRX") in raw.columns:
                    close = raw[("Close", "^IRX")]
                elif "Close" in raw.columns.get_level_values(0):
                    close = raw["Close"].iloc[:, 0]
                else:
                    return None
            else:
                if "Close" not in raw.columns:
                    return None
                close = raw["Close"]
            rows_by_ts: dict[int, float] = {}
            for idx_ts, raw_val in close.items():
                val = float(raw_val)
                if not math.isfinite(val):
                    continue
                d_iso = pd.Timestamp(idx_ts).strftime("%Y-%m-%d")
                dt_utc = datetime.fromisoformat(d_iso).replace(tzinfo=UTC)
                ts_ms = int(dt_utc.timestamp() * 1000)
                rows_by_ts[ts_ms] = val / 100.0
            if not rows_by_ts:
                return None
            sorted_ts = sorted(rows_by_ts.keys())
            df = pl.DataFrame(
                {"ts_ms": sorted_ts, "tbill_ann_yield": [rows_by_ts[t] for t in sorted_ts]},
                schema=schema,
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(cache_path)

        irx_dates = [_ts_ms_to_date_str(int(ts)) for ts in df["ts_ms"].to_list()]
        raw_vals = df["tbill_ann_yield"].to_list()
        valid = sorted(
            (d, float(v))
            for d, v in zip(irx_dates, raw_vals)
            if d < HOLDOUT_CUTOFF_DATE and _is_finite_num(v)
        )
        if not valid:
            return None
        v_dates = [d for d, _ in valid]
        v_vals = [v for _, v in valid]
        out = np.zeros(len(dates), dtype=np.float64)
        for i, d in enumerate(dates):
            pos = bisect.bisect_right(v_dates, d) - 1
            if pos >= 0:
                out[i] = max(0.0, v_vals[pos]) / BARS_PER_YEAR
        return out
    except ValueError:
        raise
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# 3. Gates 1-8 evaluator & finalist selection (§8.1, §8.13)
# ---------------------------------------------------------------------------


def _safe_float(d: dict[str, Any], key: str) -> float | None:
    if not isinstance(d, dict) or key not in d:
        return None
    v = d[key]
    return float(v) if _is_finite_num(v) else None


def _check_factor_model_leg(
    entry: dict[str, Any],
    window_res: dict[str, Any],
    prescribed_factors: tuple[str, ...],
) -> bool:
    if not isinstance(entry, dict) or not isinstance(window_res, dict):
        return False
    prescribed_set = set(prescribed_factors)
    if not prescribed_set:
        return False
    if entry.get("factor_alpha_is_degenerate") is not False:
        return False
    alpha = _safe_float(entry, "factor_alpha_ann")
    if alpha is None or alpha <= 0.0:
        return False
    if "factor_alpha_expected_factors" in entry:
        entry_expected = entry.get("factor_alpha_expected_factors")
        if (
            not isinstance(entry_expected, (list, tuple))
            or not all(isinstance(x, str) and len(x) > 0 for x in entry_expected)
            or set(entry_expected) != prescribed_set
        ):
            return False
    if "expected_factor_symbols" in window_res:
        win_expected = window_res.get("expected_factor_symbols")
        if (
            not isinstance(win_expected, (list, tuple))
            or not all(isinstance(x, str) and len(x) > 0 for x in win_expected)
            or set(win_expected) != prescribed_set
        ):
            return False
    used = entry.get("factor_alpha_factors_used")
    if (
        not isinstance(used, (list, tuple))
        or not all(isinstance(x, str) and len(x) > 0 for x in used)
        or set(used) != prescribed_set
    ):
        return False
    n_obs = entry.get("factor_alpha_n_obs")
    if not _is_strict_int(n_obs) or int(n_obs) <= len(prescribed_set) + 2:
        return False
    if entry.get("factor_alpha_full_model_ok") is not True:
        return False
    return True


def _check_pbo_leg(pbo_obj: Any, threshold: float) -> bool:
    if not isinstance(pbo_obj, dict):
        return False
    if pbo_obj.get("pbo_evaluable") is not True:
        return False
    val = _safe_float(pbo_obj, "pbo")
    if val is None:
        return False
    return 0.0 <= val < threshold


def evaluate_gates_and_select_finalist(
    dev1_results: dict[str, Any],
    dev2_results: dict[str, Any],
    integrity_checks: dict[str, bool],
    *,
    min_joint_null_seeds: int = PRODUCTION_MIN_JOINT_NULL_SEEDS,
) -> dict[str, Any]:
    """Evaluate Gates 1-8 strictly per v1.2.1 §8.1 & §8.13 (fail-closed) and select single finalist."""
    spy1 = dev1_results.get("spy_summary") if isinstance(dev1_results.get("spy_summary"), dict) else {}
    spy2 = dev2_results.get("spy_summary") if isinstance(dev2_results.get("spy_summary"), dict) else {}
    eqw1 = dev1_results.get("eqw_summary") if isinstance(dev1_results.get("eqw_summary"), dict) else {}
    eqw2 = dev2_results.get("eqw_summary") if isinstance(dev2_results.get("eqw_summary"), dict) else {}
    p1_map = dev1_results["policies"]
    p2_map = dev2_results["policies"]

    # Gate 5 is window-level (CSCV PBO across deduplicated policy matrix)
    g5_dev1 = bool(
        _check_pbo_leg(dev1_results.get("pbo_sharpe"), 0.25)
        and _check_pbo_leg(dev1_results.get("pbo_log_growth"), 0.25)
    )
    g5_dev2 = bool(
        _check_pbo_leg(dev2_results.get("pbo_sharpe"), 0.35)
        and _check_pbo_leg(dev2_results.get("pbo_log_growth"), 0.35)
    )
    gate5_global = g5_dev1 and g5_dev2

    ic = integrity_checks if isinstance(integrity_checks, dict) else {}
    ic_normalized = {
        "firewall_ok": ic.get("firewall_ok") is True,
        "causality_ok": ic.get("causality_ok") is True,
        "caps_ok": ic.get("caps_ok") is True,
        "readiness_day1_ok": ic.get("readiness_day1_ok") is True,
    }
    global_integrity = all(ic_normalized.values())

    seed1 = dev1_results.get("joint_null_seed_count")
    seed2 = dev2_results.get("joint_null_seed_count")
    if _is_strict_int(min_joint_null_seeds):
        effective_min_seeds = max(PRODUCTION_MIN_JOINT_NULL_SEEDS, int(min_joint_null_seeds))
        seeds_ok = bool(
            _is_strict_int(seed1)
            and _is_strict_int(seed2)
            and int(seed1) >= effective_min_seeds
            and int(seed2) >= effective_min_seeds
        )
    else:
        seeds_ok = False

    spy1_cagr = _safe_float(spy1, "cagr")
    spy2_cagr = _safe_float(spy2, "cagr")
    spy1_sr = _safe_float(spy1, "sharpe")
    spy2_sr = _safe_float(spy2, "sharpe")
    eqw1_sr = _safe_float(eqw1, "sharpe")
    eqw2_sr = _safe_float(eqw2, "sharpe")
    eqw1_cal = _safe_float(eqw1, "calmar")
    eqw2_cal = _safe_float(eqw2, "calmar")

    scorecard: dict[str, dict[str, Any]] = {}
    eligible_ids: list[str] = []

    for pid in POLICY_ORDER:
        if pid not in p1_map or pid not in p2_map:
            raise ValueError(f"Policy {pid!r} missing from dev1_results or dev2_results")
        e1 = p1_map[pid]
        e2 = p2_map[pid]
        s1_raw = e1.get("summary")
        s2_raw = e2.get("summary")
        s1 = _enrich_summary(s1_raw, e1["returns"]) if isinstance(s1_raw, dict) and "returns" in e1 else (dict(s1_raw) if isinstance(s1_raw, dict) else {})
        s2 = _enrich_summary(s2_raw, e2["returns"]) if isinstance(s2_raw, dict) and "returns" in e2 else (dict(s2_raw) if isinstance(s2_raw, dict) else {})

        c2x_1_raw = e1.get("cost_2x_summary")
        c2x_2_raw = e2.get("cost_2x_summary")
        if isinstance(c2x_1_raw, dict):
            c2x_1 = dict(c2x_1_raw)
            if "total_ret" not in c2x_1 and "cost_2x_returns" in e1:
                c2x_1 = _enrich_summary(c2x_1, e1["cost_2x_returns"])
        else:
            c2x_1 = {}
        if isinstance(c2x_2_raw, dict):
            c2x_2 = dict(c2x_2_raw)
            if "total_ret" not in c2x_2 and "cost_2x_returns" in e2:
                c2x_2 = _enrich_summary(c2x_2, e2["cost_2x_returns"])
        else:
            c2x_2 = {}

        expected_tau = float(CANDIDATE_F_CONFIGS[pid].tau)
        tau1_ok = (
            "tau" in e1
            and _is_finite_num(e1["tau"])
            and math.isclose(float(e1["tau"]), expected_tau, rel_tol=0.0, abs_tol=1e-12)
        )
        tau2_ok = (
            "tau" in e2
            and _is_finite_num(e2["tau"])
            and math.isclose(float(e2["tau"]), expected_tau, rel_tol=0.0, abs_tol=1e-12)
        )
        tau_ok = bool(tau1_ok and tau2_ok)

        sr1, sr2 = _safe_float(s1, "sharpe"), _safe_float(s2, "sharpe")
        cagr1, cagr2 = _safe_float(s1, "cagr"), _safe_float(s2, "cagr")
        mdd1, mdd2 = _safe_float(s1, "max_dd"), _safe_float(s2, "max_dd")
        cal1, cal2 = _safe_float(s1, "calmar"), _safe_float(s2, "calmar")
        vol1, vol2 = _safe_float(s1, "ann_vol"), _safe_float(s2, "ann_vol")
        drag1, drag2 = _safe_float(s1, "annual_cost_drag"), _safe_float(s2, "annual_cost_drag")

        # Gate 1 (§8.1)
        g1a = bool(
            cagr1 is not None
            and cagr2 is not None
            and spy1_cagr is not None
            and spy2_cagr is not None
            and (cagr1 > spy1_cagr)
            and (cagr2 > spy2_cagr)
        )
        g1b = bool(
            sr1 is not None
            and sr2 is not None
            and spy1_sr is not None
            and spy2_sr is not None
            and (sr1 > spy1_sr)
            and (sr2 > spy2_sr)
        )
        g1c = bool(
            sr1 is not None
            and sr2 is not None
            and cal1 is not None
            and cal2 is not None
            and eqw1_sr is not None
            and eqw2_sr is not None
            and eqw1_cal is not None
            and eqw2_cal is not None
            and (sr1 > eqw1_sr)
            and (cal1 > eqw1_cal)
            and (sr2 > eqw2_sr)
            and (cal2 > eqw2_cal)
        )
        g1d = bool(
            mdd1 is not None
            and mdd2 is not None
            and (0.0 <= mdd1 <= 0.20)
            and (0.0 <= mdd2 <= 0.22)
        )
        gate1 = bool(g1a and g1b and g1c and g1d)

        # Gate 2 (§8.13)
        null_p95_1 = _safe_float(e1, "joint_null_p95_sharpe")
        null_p95_2 = _safe_float(e2, "joint_null_p95_sharpe")
        gate2 = bool(
            seeds_ok
            and sr1 is not None
            and sr2 is not None
            and null_p95_1 is not None
            and null_p95_2 is not None
            and (sr1 > null_p95_1)
            and (sr2 > null_p95_2)
        )

        # Gate 3 (§8.13): full prescribed factor model, non-degenerate, alpha_ann > 0 on both windows
        gate3 = bool(
            _check_factor_model_leg(e1, dev1_results, DEV1_FACTORS)
            and _check_factor_model_leg(e2, dev2_results, DEV2_FACTORS)
        )

        # Gate 4 (§8.13 KEEP SIMPLER selection rule)
        ctrl_id = CONTROL_MAP[pid]
        if ctrl_id is None:
            is_control = True
            gate4_pass = True
            g4_leg_a: bool | None = None
            g4_leg_b: bool | None = None
            g4_details: dict[str, Any] = {"control_id": None, "is_control": True}
        else:
            is_control = False
            ce1 = p1_map.get(ctrl_id, {})
            ce2 = p2_map.get(ctrl_id, {})
            cs1 = ce1.get("summary") if isinstance(ce1.get("summary"), dict) else {}
            cs2 = ce2.get("summary") if isinstance(ce2.get("summary"), dict) else {}
            c_sr1 = _safe_float(cs1, "sharpe")
            c_sr2 = _safe_float(cs2, "sharpe")
            c_mdd1 = _safe_float(cs1, "max_dd")
            c_mdd2 = _safe_float(cs2, "max_dd")
            c_vol1 = _safe_float(cs1, "ann_vol")
            c_vol2 = _safe_float(cs2, "ann_vol")

            if (
                sr1 is not None
                and sr2 is not None
                and c_sr1 is not None
                and c_sr2 is not None
            ):
                d1 = sr1 - c_sr1
                d2 = sr2 - c_sr2
                avg_d = 0.5 * (d1 + d2)
                g4_leg_a = bool((avg_d >= 0.05) and (d1 >= -0.03) and (d2 >= -0.03))
            else:
                d1 = None
                d2 = None
                avg_d = None
                g4_leg_a = False

            scaled_mdd1: float | None = None
            scaled_mdd2: float | None = None
            mdd_red1: float | None = None
            mdd_red2: float | None = None
            g4_leg_b = False
            if (
                sr1 is not None
                and sr2 is not None
                and c_sr1 is not None
                and c_sr2 is not None
                and c_mdd1 is not None
                and c_mdd2 is not None
                and (0.0 <= c_mdd1 <= 1.0)
                and (0.0 <= c_mdd2 <= 1.0)
                and c_vol1 is not None
                and c_vol2 is not None
                and c_vol1 >= 0.0
                and c_vol2 >= 0.0
                and "returns" in e1
                and "returns" in e2
            ):
                r1_arr = np.asarray(e1["returns"], dtype=np.float64)
                r2_arr = np.asarray(e2["returns"], dtype=np.float64)
                if (
                    r1_arr.ndim == 1
                    and r2_arr.ndim == 1
                    and r1_arr.size > 1
                    and r2_arr.size > 1
                    and np.all(np.isfinite(r1_arr))
                    and np.all(np.isfinite(r2_arr))
                ):
                    cand_vol1 = float(np.std(r1_arr, ddof=1) * math.sqrt(BARS_PER_YEAR))
                    cand_vol2 = float(np.std(r2_arr, ddof=1) * math.sqrt(BARS_PER_YEAR))
                    if cand_vol1 > 1e-12 and cand_vol2 > 1e-12:
                        r1_scaled = r1_arr * (c_vol1 / cand_vol1)
                        r2_scaled = r2_arr * (c_vol2 / cand_vol2)
                        scaled_mdd1 = _max_drawdown_from_returns(r1_scaled)
                        scaled_mdd2 = _max_drawdown_from_returns(r2_scaled)
                        mdd_red1 = c_mdd1 - scaled_mdd1
                        mdd_red2 = c_mdd2 - scaled_mdd2
                        sr_ok1 = sr1 >= (c_sr1 - 0.05 * abs(c_sr1))
                        sr_ok2 = sr2 >= (c_sr2 - 0.05 * abs(c_sr2))
                        g4_leg_b = bool(
                            (mdd_red1 >= 0.03) and (mdd_red2 >= 0.03) and sr_ok1 and sr_ok2
                        )

            gate4_pass = bool(g4_leg_a or g4_leg_b)
            g4_details = {
                "control_id": ctrl_id,
                "is_control": False,
                "sr_diff_dev1": d1,
                "sr_diff_dev2": d2,
                "sr_diff_avg": avg_d,
                "leg_a_pass": g4_leg_a,
                "leg_b_pass": g4_leg_b,
                "scaled_mdd_dev1": scaled_mdd1,
                "scaled_mdd_dev2": scaled_mdd2,
                "ctrl_mdd_dev1": c_mdd1,
                "ctrl_mdd_dev2": c_mdd2,
                "vol_matched_mdd_reduction_dev1": mdd_red1,
                "vol_matched_mdd_reduction_dev2": mdd_red2,
            }

        # Gate 6 (§8.13)
        dsr1_12 = _safe_float(e1, "dsr_12")
        dsr1_100 = _safe_float(e1, "dsr_100")
        dsr2_12 = _safe_float(e2, "dsr_12")
        gate6 = bool(
            dsr1_12 is not None
            and dsr1_100 is not None
            and dsr2_12 is not None
            and (0.80 <= dsr1_12 <= 1.0)
            and (0.50 <= dsr1_100 <= 1.0)
            and (0.50 <= dsr2_12 <= 1.0)
        )

        # Gate 7 (§8.13)
        c2x_cagr1 = _safe_float(c2x_1, "cagr")
        c2x_cagr2 = _safe_float(c2x_2, "cagr")
        c2x_sr1 = _safe_float(c2x_1, "sharpe")
        c2x_sr2 = _safe_float(c2x_2, "sharpe")
        c2x_tot1 = _safe_float(c2x_1, "total_ret")
        c2x_tot2 = _safe_float(c2x_2, "total_ret")
        cost2x_ok = bool(
            c2x_cagr1 is not None
            and c2x_cagr2 is not None
            and c2x_sr1 is not None
            and c2x_sr2 is not None
            and c2x_tot1 is not None
            and c2x_tot2 is not None
            and spy1_cagr is not None
            and spy2_cagr is not None
            and spy1_sr is not None
            and spy2_sr is not None
            and (c2x_cagr1 > spy1_cagr)
            and (c2x_sr1 > spy1_sr)
            and (c2x_tot1 > 0.0)
            and (c2x_cagr2 > spy2_cagr)
            and (c2x_sr2 > spy2_sr)
            and (c2x_tot2 > 0.0)
        )
        vol_ceil_ok = bool(
            tau_ok
            and vol1 is not None
            and vol2 is not None
            and (0.0 <= vol1 <= 1.25 * expected_tau)
            and (0.0 <= vol2 <= 1.25 * expected_tau)
        )
        cost_drag_ok = bool(
            drag1 is not None
            and drag2 is not None
            and (0.0 <= drag1 < 0.025)
            and (0.0 <= drag2 < 0.025)
        )
        gate7 = bool(cost2x_ok and vol_ceil_ok and cost_drag_ok)

        # Gate 8 (§8.13)
        liq1_raw = e1.get("liquidation_events")
        liq2_raw = e2.get("liquidation_events")
        liq_ok = bool(
            "liquidation_events" in e1
            and "liquidation_events" in e2
            and _is_strict_int(liq1_raw)
            and _is_strict_int(liq2_raw)
            and int(liq1_raw) == 0
            and int(liq2_raw) == 0
        )
        gate8 = bool(global_integrity and liq_ok)

        hard_pass = bool(gate1 and gate2 and gate3 and gate5_global and gate6 and gate7 and gate8)
        eligible = bool(hard_pass and (is_control or gate4_pass))
        if eligible:
            eligible_ids.append(pid)

        if eligible:
            selection_status = "ELIGIBLE"
        elif hard_pass and (not is_control) and (not gate4_pass):
            selection_status = "KEEP_SIMPLER_DEFER_TO_CONTROL"
        else:
            selection_status = "REJECTED"

        min_sr = (
            min(sr1, sr2)
            if (sr1 is not None and sr2 is not None)
            else None
        )
        scorecard[pid] = {
            "policy_id": pid,
            "is_control": is_control,
            "control_id": ctrl_id,
            "min_sharpe": min_sr,
            "sharpe_dev1": sr1,
            "sharpe_dev2": sr2,
            "gates": {
                "gate1_benchmarks_mdd": gate1,
                "gate1_sub": {"g1a_cagr": g1a, "g1b_sharpe": g1b, "g1c_eqw": g1c, "g1d_mdd": g1d},
                "gate2_joint_null_p95": gate2,
                "gate3_factor_alpha_pos": gate3,
                "gate4_simpler_pref": gate4_pass,
                "gate4_details": g4_details,
                "gate5_cscv_pbo": gate5_global,
                "gate5_sub": {"dev1": g5_dev1, "dev2": g5_dev2},
                "gate6_dsr": gate6,
                "gate7_friction_vol": gate7,
                "gate7_sub": {
                    "cost_2x_ok": cost2x_ok,
                    "vol_ceil_ok": vol_ceil_ok,
                    "cost_drag_ok": cost_drag_ok,
                },
                "gate8_integrity": gate8,
            },
            "hard_gates_pass": hard_pass,
            "eligible": eligible,
            "selection_status": selection_status,
        }

    # Finalist selection: max min(SR_dev1, SR_dev2), tie-break lower policy index
    finalist: str | None = None
    if eligible_ids:
        eligible_sorted = sorted(
            eligible_ids,
            key=lambda pid: (-float(scorecard[pid]["min_sharpe"]), POLICY_ORDER.index(pid)),
        )
        finalist = eligible_sorted[0]
        verdict = "PROMOTE_TO_PROPOSAL"
    else:
        verdict = "REJECT_IN_DEVELOPMENT"

    return {
        "verdict": verdict,
        "finalist": finalist,
        "eligible_policies": eligible_ids,
        "scorecard": scorecard,
        "integrity_checks": ic_normalized,
        "gate5_global": gate5_global,
    }


# ---------------------------------------------------------------------------
# 4. Window & full dev study runners
# ---------------------------------------------------------------------------


def _joint_null_worker(
    args: tuple[
        PortfolioArrays,
        np.ndarray,
        CandidateFSignalConfig,
        str,
        int,
        int,
        PortfolioRunConfig,
    ]
) -> tuple[str, dict[str, Any]]:
    arrays, fc_np, cfg, eval_start_date, n_null_seeds, seed_start, run_cfg = args
    res = run_joint_circular_shift_null(
        arrays=arrays,
        fc_smooth=fc_np,
        cfg=cfg,
        eval_start_date=eval_start_date,
        n_seeds=n_null_seeds,
        seed_start=seed_start,
        run_cfg=run_cfg,
    )
    return cfg.policy_id, res


def _compute_subperiod_slice(
    dates: list[str],
    returns: np.ndarray,
    start_date: str,
    end_date: str,
) -> dict[str, Any] | None:
    idx = [i for i, d in enumerate(dates) if start_date <= d <= end_date]
    if len(idx) < 2:
        return None
    sub_r = np.asarray(returns[idx], dtype=np.float64)
    return {
        "start": dates[idx[0]],
        "end": dates[idx[-1]],
        **_metrics_from_daily_returns(sub_r, BARS_PER_YEAR),
    }


def _compute_first_ready_dates(base: dict[str, Any]) -> dict[str, str | None]:
    dates = base["dates"]
    ready_df: pd.DataFrame = base["asset_ready"]
    out: dict[str, str | None] = {}
    for sym in base["symbols"]:
        s = ready_df[sym]
        true_dates = [d for d, flag in zip(dates, s.to_list()) if bool(flag)]
        out[sym] = true_dates[0] if true_dates else None
    return out


def _run_6etf_universe_ablation(
    panel: pl.DataFrame,
    eval_start_date: str,
    include_crypto: bool,
    run_cfg: PortfolioRunConfig,
) -> dict[str, Any]:
    allowed = set(UNIVERSE_6ETF_MACRO)
    if include_crypto:
        allowed.update(("BTC", "ETH", "SOL"))
    sub_panel = panel.filter(pl.col("symbol").is_in(sorted(allowed)))
    if sub_panel.height == 0:
        return {"error": "empty_subset", "policies": {}}
    sub_base = compute_base_signals(sub_panel)
    sub_arrays = prepare_portfolio_arrays(sub_panel, sub_base)
    out_policies: dict[str, Any] = {}
    for pid in UNIVERSE_6ETF_POLICIES:
        cfg = CANDIDATE_F_CONFIGS[pid]
        fc_bundle = build_config_forecasts(sub_base, cfg)
        sim = simulate_candidate_f_portfolio(
            sub_arrays, fc_bundle["fc_smooth"], cfg, eval_start_date, run_cfg=run_cfg
        )
        out_policies[pid] = {
            "summary": _enrich_summary(sim["summary"], sim["returns"]),
            "liquidation_events": int(sim["liquidation_events"]),
            "margin_breach_events": int(sim["margin_breach_events"]),
        }
    return {
        "symbols": sorted(sub_panel["symbol"].unique().to_list()),
        "policies": out_policies,
    }


def run_candidate_f_window(
    panel: pl.DataFrame,
    window_name: str,
    eval_start_date: str,
    factor_symbols: tuple[str, ...],
    *,
    min_ready_assets: int = 10,
    required_ready_symbols: tuple[str, ...] = (),
    n_null_seeds: int = 200,
    n_boot: int = 5000,
    n_workers: int = 1,
    include_crypto_in_6etf: bool = False,
    subperiod_slices: dict[str, tuple[str, str]] | None = None,
    run_irx_diagnostic: bool = False,
) -> dict[str, Any]:
    """Run all 12 policies, controls, nulls, diagnostics, and stress suite on one dev window."""
    _validate_panel_firewall(panel, window_name)
    if eval_start_date >= HOLDOUT_CUTOFF_DATE:
        raise ValueError(f"{window_name}: eval_start_date {eval_start_date!r} >= {HOLDOUT_CUTOFF_DATE!r}")

    base = compute_base_signals(panel)
    arrays = prepare_portfolio_arrays(panel, base)
    config_forecasts: dict[str, dict[str, Any]] = {}
    for pid in POLICY_ORDER:
        config_forecasts[pid] = build_config_forecasts(base, CANDIDATE_F_CONFIGS[pid])

    readiness_info = assert_eval_day1_readiness(
        base,
        config_forecasts,
        eval_start_date=eval_start_date,
        min_ready_assets=min_ready_assets,
        required_ready_symbols=required_ready_symbols,
    )
    first_ready_dates = _compute_first_ready_dates(base)

    # Controls
    spy_ctrl = compute_spy_close_returns(arrays, eval_start_date)
    eval_dates: list[str] = spy_ctrl["dates"]
    spy_ret: np.ndarray = spy_ctrl["returns"]
    eqw_ctrl = run_eqw_bh_control(arrays, eval_start_date, rt_bps=10.0)
    eqw_ret: np.ndarray = eqw_ctrl["returns"]
    eqw_summary = _enrich_summary(eqw_ctrl["summary"], eqw_ret)

    # Factor returns (close-to-close on identical NYSE eval dates)
    eval_start_idx = _find_eval_start_idx(arrays.dates, eval_start_date)
    factor_returns: dict[str, np.ndarray] = {}
    for fsym in factor_symbols:
        if fsym not in arrays.symbols:
            factor_returns[fsym] = np.full(len(eval_dates), np.nan, dtype=np.float64)
            continue
        j = arrays.symbols.index(fsym)
        pc = arrays.close_px[eval_start_idx - 1 : -1, j]
        cc = arrays.close_px[eval_start_idx:, j]
        with np.errstate(divide="ignore", invalid="ignore"):
            fr = np.where(
                np.isfinite(pc) & (pc > 0.0) & np.isfinite(cc) & (cc > 0.0),
                cc / pc - 1.0,
                np.nan,
            )
        factor_returns[fsym] = fr

    # Primary 1x next_open + stress runs (cost_2x, moc, all_perp_3.7pct_drag)
    cfg_1x = PortfolioRunConfig(execution_mode="next_open", cost_mult=1.0)
    cfg_2x = PortfolioRunConfig(execution_mode="next_open", cost_mult=2.0)
    cfg_moc = PortfolioRunConfig(execution_mode="moc", cost_mult=1.0)
    cfg_all_perp = PortfolioRunConfig(
        execution_mode="next_open", cost_mult=1.0, all_perp_long_drag_ann=0.037
    )

    sim_1x: dict[str, dict[str, Any]] = {}
    sim_2x: dict[str, dict[str, Any]] = {}
    sim_moc: dict[str, dict[str, Any]] = {}
    sim_all_perp: dict[str, dict[str, Any]] = {}
    returns_dict: dict[str, np.ndarray] = {}
    fc_np_map: dict[str, np.ndarray] = {}

    for pid in POLICY_ORDER:
        cfg = CANDIDATE_F_CONFIGS[pid]
        fc_df = config_forecasts[pid]["fc_smooth"]
        fc_np = fc_df.reindex(index=arrays.dates, columns=arrays.symbols).to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        fc_np_map[pid] = fc_np
        res_1x = simulate_candidate_f_portfolio(arrays, fc_np, cfg, eval_start_date, run_cfg=cfg_1x)
        res_2x = simulate_candidate_f_portfolio(arrays, fc_np, cfg, eval_start_date, run_cfg=cfg_2x)
        res_moc = simulate_candidate_f_portfolio(arrays, fc_np, cfg, eval_start_date, run_cfg=cfg_moc)
        sim_1x[pid] = res_1x
        sim_2x[pid] = res_2x
        sim_moc[pid] = res_moc
        returns_dict[pid] = res_1x["returns"]
        if pid in KEY_STRESS_POLICIES:
            sim_all_perp[pid] = simulate_candidate_f_portfolio(
                arrays, fc_np, cfg, eval_start_date, run_cfg=cfg_all_perp
            )

    # Deduplicated CSCV PBO (both sharpe & log_growth) + trial Sharpe dispersion
    mat_dedup, kept_names, dup_pairs = deduplicate_return_columns(returns_dict, tol=1e-8)
    pbo_sharpe = compute_candidate_f_pbo(mat_dedup, n_splits=8, objective="sharpe")
    pbo_log_growth = compute_candidate_f_pbo(mat_dedup, n_splits=8, objective="log_growth")
    if mat_dedup.ndim == 2 and mat_dedup.shape[1] >= 2 and mat_dedup.shape[0] >= 2:
        mu_cols = np.mean(mat_dedup, axis=0)
        sd_cols = np.std(mat_dedup, axis=0, ddof=1)
        trial_sr_per_bar = np.where(sd_cols > 1e-12, mu_cols / np.where(sd_cols > 1e-12, sd_cols, 1.0), 0.0)
    else:
        trial_sr_per_bar = None

    # Primary joint circular-shift nulls (parallelized cleanly if n_workers > 1)
    null_tasks = [
        (
            arrays,
            fc_np_map[pid],
            CANDIDATE_F_CONFIGS[pid],
            eval_start_date,
            n_null_seeds,
            42,
            cfg_1x,
        )
        for pid in POLICY_ORDER
    ]
    joint_nulls: dict[str, dict[str, Any]] = {}
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=int(n_workers)) as executor:
            for pid, n_res in executor.map(_joint_null_worker, null_tasks):
                joint_nulls[pid] = n_res
    else:
        for task in null_tasks:
            pid, n_res = _joint_null_worker(task)
            joint_nulls[pid] = n_res

    # Secondary non-gating independent circular-shift nulls on 6 key configs
    indep_nulls: dict[str, dict[str, Any]] = {}
    for pid in KEY_STRESS_POLICIES:
        indep_nulls[pid] = run_independent_circular_shift_null(
            arrays=arrays,
            fc_smooth=fc_np_map[pid],
            cfg=CANDIDATE_F_CONFIGS[pid],
            eval_start_date=eval_start_date,
            n_seeds=n_null_seeds,
            seed_start=42,
            run_cfg=cfg_1x,
        )

    # 6-ETF universe ablation on F8 & F10
    ablation_6etf = _run_6etf_universe_ablation(
        panel, eval_start_date, include_crypto=include_crypto_in_6etf, run_cfg=cfg_1x
    )

    # Optional non-gating %IRX cash yield diagnostic on key policies
    irx_daily = load_dev_irx_daily_yield(arrays.dates) if run_irx_diagnostic else None
    irx_diag: dict[str, Any] | None = None
    if irx_daily is not None:
        cfg_irx = PortfolioRunConfig(
            execution_mode="next_open", cost_mult=1.0, cash_yield_daily=irx_daily
        )
        irx_policies: dict[str, Any] = {}
        for pid in KEY_STRESS_POLICIES:
            res_irx = simulate_candidate_f_portfolio(
                arrays, fc_np_map[pid], CANDIDATE_F_CONFIGS[pid], eval_start_date, run_cfg=cfg_irx
            )
            irx_policies[pid] = _enrich_summary(res_irx["summary"], res_irx["returns"])
        irx_diag = {
            "mean_ann_yield": float(irx_daily[eval_start_idx:].mean() * BARS_PER_YEAR),
            "policies": irx_policies,
        }

    # Per-policy stats, DSR, NW factor alpha, bootstrap vs SPY / EQW / control
    policies_out: dict[str, dict[str, Any]] = {}
    raw_p_spy_sr: list[float] = []
    raw_p_spy_log: list[float] = []
    raw_p_eqw_sr: list[float] = []
    raw_p_eqw_log: list[float] = []
    ctrl_boot_pids: list[str] = []
    raw_p_ctrl_sr: list[float] = []
    raw_p_ctrl_log: list[float] = []

    for pid in POLICY_ORDER:
        r1 = sim_1x[pid]["returns"]
        s1 = _enrich_summary(sim_1x[pid]["summary"], r1)
        s2x = _enrich_summary(sim_2x[pid]["summary"], sim_2x[pid]["returns"])
        smoc = _enrich_summary(sim_moc[pid]["summary"], sim_moc[pid]["returns"])
        dsr_b = compute_dsr_bundle(
            r1,
            n_trials_list=(12, 100, 300),
            bars_per_year=BARS_PER_YEAR,
            trial_sharpes_per_bar=trial_sr_per_bar,
        )
        fa = compute_factor_alpha(r1, factor_returns, bars_per_year=BARS_PER_YEAR, nw_lags=10)
        b_spy = paired_moving_block_bootstrap(r1, spy_ret, block_len=10, n_boot=n_boot, seed=42)
        b_eqw = paired_moving_block_bootstrap(r1, eqw_ret, block_len=10, n_boot=n_boot, seed=42)
        raw_p_spy_sr.append(b_spy["p_value_sharpe_diff"])
        raw_p_spy_log.append(b_spy["p_value_log_ret_diff"])
        raw_p_eqw_sr.append(b_eqw["p_value_sharpe_diff"])
        raw_p_eqw_log.append(b_eqw["p_value_log_ret_diff"])

        ctrl_id = CONTROL_MAP[pid]
        b_ctrl: dict[str, Any] | None = None
        if ctrl_id is not None:
            b_ctrl = paired_moving_block_bootstrap(
                r1, sim_1x[ctrl_id]["returns"], block_len=10, n_boot=n_boot, seed=42
            )
            ctrl_boot_pids.append(pid)
            raw_p_ctrl_sr.append(b_ctrl["p_value_sharpe_diff"])
            raw_p_ctrl_log.append(b_ctrl["p_value_log_ret_diff"])

        # Per-asset cumulative P&L contribution
        per_asset_pnl_mat = sim_1x[pid]["per_asset_pnl"]
        per_asset_pnl_sum = {
            sym: float(per_asset_pnl_mat[:, j].sum())
            for j, sym in enumerate(arrays.symbols)
        }

        sub_stats: dict[str, Any] = {}
        if subperiod_slices:
            for sl_name, (sl_start, sl_end) in subperiod_slices.items():
                sub_stats[sl_name] = _compute_subperiod_slice(eval_dates, r1, sl_start, sl_end)

        jn = joint_nulls[pid]
        ind_n = indep_nulls.get(pid)

        policies_out[pid] = {
            "policy_id": pid,
            "tau": float(CANDIDATE_F_CONFIGS[pid].tau),
            "arm": CANDIDATE_F_CONFIGS[pid].arm,
            "returns": r1,
            "summary": s1,
            "cost_2x_summary": s2x,
            "moc_summary": smoc,
            "all_perp_3_7pct_summary": (
                _enrich_summary(sim_all_perp[pid]["summary"], sim_all_perp[pid]["returns"])
                if pid in sim_all_perp
                else None
            ),
            "joint_null_p95_sharpe": float(jn["p95_sharpe"]),
            "joint_null_median_sharpe": float(jn["median_sharpe"]),
            "joint_null_turnover_parity_ratio": float(jn["turnover_parity_ratio"]),
            "joint_null_turnover_parity_flagged": bool(jn["turnover_parity_flagged"]),
            "joint_null_zeroed_short_span_symbols": list(jn["zeroed_short_span_symbols"]),
            "indep_null_summary": (
                {
                    "p95_sharpe": float(ind_n["p95_sharpe"]),
                    "median_sharpe": float(ind_n["median_sharpe"]),
                    "turnover_parity_ratio": float(ind_n["turnover_parity_ratio"]),
                    "turnover_parity_flagged": bool(ind_n["turnover_parity_flagged"]),
                }
                if ind_n is not None
                else None
            ),
            "dsr_12": float(dsr_b["dsr_12"]),
            "dsr_100": float(dsr_b["dsr_100"]),
            "dsr_300": float(dsr_b["dsr_300"]),
            "dsr_bundle": dsr_b,
            "factor_alpha_ann": float(fa.alpha_annualized),
            "factor_alpha_nw_t_stat": float(fa.alpha_nw_t_stat),
            "factor_alpha_p_value": float(fa.alpha_p_value),
            "factor_alpha_r_squared": float(fa.r_squared),
            "factor_alpha_betas": dict(fa.betas),
            "factor_alpha_is_degenerate": bool(fa.is_degenerate),
            "factor_alpha_n_obs": int(fa.n_obs),
            "factor_alpha_factors_used": list(fa.factors_used),
            "factor_alpha_expected_factors": list(factor_symbols),
            "factor_alpha_full_model_ok": bool(
                (not fa.is_degenerate)
                and (set(fa.factors_used) == set(factor_symbols))
                and (int(fa.n_obs) > len(factor_symbols) + 2)
            ),
            "caps_invariants_ok": bool(
                sim_1x[pid].get("caps_invariants_ok") is True
                and sim_2x[pid].get("caps_invariants_ok") is True
                and sim_moc[pid].get("caps_invariants_ok") is True
            ),
            "bootstrap_vs_spy": b_spy,
            "bootstrap_vs_eqw": b_eqw,
            "bootstrap_vs_control": b_ctrl,
            "per_asset_pnl": per_asset_pnl_sum,
            "subperiods": sub_stats,
            "liquidation_events": int(sim_1x[pid]["liquidation_events"]),
            "margin_breach_events": int(sim_1x[pid]["margin_breach_events"]),
        }

    # Family-size m=12 Holm & BH adjustments (§8.12)
    h_spy_sr = adjust_pvalues_holm(raw_p_spy_sr, m=12)
    b_spy_sr = adjust_pvalues_bh(raw_p_spy_sr, m=12)
    h_spy_lg = adjust_pvalues_holm(raw_p_spy_log, m=12)
    b_spy_lg = adjust_pvalues_bh(raw_p_spy_log, m=12)
    h_eqw_sr = adjust_pvalues_holm(raw_p_eqw_sr, m=12)
    b_eqw_sr = adjust_pvalues_bh(raw_p_eqw_sr, m=12)
    h_eqw_lg = adjust_pvalues_holm(raw_p_eqw_log, m=12)
    b_eqw_lg = adjust_pvalues_bh(raw_p_eqw_log, m=12)
    for i, pid in enumerate(POLICY_ORDER):
        policies_out[pid]["bootstrap_vs_spy"]["p_holm_sharpe_m12"] = h_spy_sr[i]
        policies_out[pid]["bootstrap_vs_spy"]["p_bh_sharpe_m12"] = b_spy_sr[i]
        policies_out[pid]["bootstrap_vs_spy"]["p_holm_log_ret_m12"] = h_spy_lg[i]
        policies_out[pid]["bootstrap_vs_spy"]["p_bh_log_ret_m12"] = b_spy_lg[i]
        policies_out[pid]["bootstrap_vs_eqw"]["p_holm_sharpe_m12"] = h_eqw_sr[i]
        policies_out[pid]["bootstrap_vs_eqw"]["p_bh_sharpe_m12"] = b_eqw_sr[i]
        policies_out[pid]["bootstrap_vs_eqw"]["p_holm_log_ret_m12"] = h_eqw_lg[i]
        policies_out[pid]["bootstrap_vs_eqw"]["p_bh_log_ret_m12"] = b_eqw_lg[i]

    h_ctrl_sr = adjust_pvalues_holm(raw_p_ctrl_sr, m=12)
    b_ctrl_sr = adjust_pvalues_bh(raw_p_ctrl_sr, m=12)
    h_ctrl_lg = adjust_pvalues_holm(raw_p_ctrl_log, m=12)
    b_ctrl_lg = adjust_pvalues_bh(raw_p_ctrl_log, m=12)
    for i, pid in enumerate(ctrl_boot_pids):
        bc = policies_out[pid]["bootstrap_vs_control"]
        if bc is not None:
            bc["p_holm_sharpe_m12"] = h_ctrl_sr[i]
            bc["p_bh_sharpe_m12"] = b_ctrl_sr[i]
            bc["p_holm_log_ret_m12"] = h_ctrl_lg[i]
            bc["p_bh_log_ret_m12"] = b_ctrl_lg[i]

    # F12 carry coverage diagnostics (§8.7)
    f12_fc = config_forecasts["F12_quad_funding_carry__slps"]
    carry_mask: pd.DataFrame | None = f12_fc.get("carry_active_mask")
    carry_active_share: float = 0.0
    per_symbol_carry_share: dict[str, float] = {}
    if carry_mask is not None:
        eval_mask = carry_mask.reindex(index=eval_dates, columns=arrays.symbols).fillna(False).to_numpy(dtype=bool)
        any_carry = np.any(eval_mask, axis=1)
        carry_active_share = float(np.mean(any_carry)) if any_carry.size > 0 else 0.0
        for j, sym in enumerate(arrays.symbols):
            per_symbol_carry_share[sym] = float(np.mean(eval_mask[:, j])) if eval_mask.shape[0] > 0 else 0.0
    has_crypto = any(sym in ("BTC", "ETH", "SOL") for sym in arrays.symbols)
    carry_degenerate = bool(carry_active_share < 0.50) if has_crypto else False

    return {
        "window_name": window_name,
        "eval_start_date": eval_dates[0],
        "eval_end_date": eval_dates[-1],
        "n_eval_bars": len(eval_dates),
        "dates": eval_dates,
        "symbols": list(arrays.symbols),
        "readiness_day1": readiness_info,
        "first_ready_dates": first_ready_dates,
        "spy_summary": spy_ctrl["summary"],
        "eqw_summary": eqw_summary,
        "expected_factor_symbols": list(factor_symbols),
        "pbo_sharpe": pbo_sharpe,
        "pbo_log_growth": pbo_log_growth,
        "m_eff": len(kept_names),
        "kept_policy_names": kept_names,
        "duplicate_policy_pairs": dup_pairs,
        "policies": policies_out,
        "ablation_6etf": ablation_6etf,
        "irx_diagnostic": irx_diag,
        "f12_carry_diagnostics": {
            "carry_active_bar_share": carry_active_share,
            "carry_degenerate": carry_degenerate,
            "fdm_4_first_non_fallback_date": f12_fc.get("fdm_4_first_non_fallback_date"),
            "per_symbol_carry_share": per_symbol_carry_share,
        },
        "joint_null_seed_count": int(n_null_seeds),
        "n_workers": int(n_workers),
        "subperiod_slices_spy": (
            {
                sl_name: _compute_subperiod_slice(eval_dates, spy_ret, sl_s, sl_e)
                for sl_name, (sl_s, sl_e) in subperiod_slices.items()
            }
            if subperiod_slices
            else {}
        ),
    }


def _build_sha256_manifest(
    dev1_manifest: dict[str, Any] | None = None,
    dev2_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    src_dir = PROJECT_ROOT / "src" / "ml_bot"
    files = [
        PROJECT_ROOT / "docs" / "candidate_f_registry.md",
        src_dir / "candidate_f_funding.py",
        src_dir / "candidate_f_data.py",
        src_dir / "candidate_f_signals.py",
        src_dir / "candidate_f_portfolio.py",
        src_dir / "candidate_f_study.py",
    ]
    code_hashes: dict[str, str | None] = {}
    for fp in files:
        code_hashes[str(fp.relative_to(PROJECT_ROOT))] = _sha256_file(fp) if fp.exists() else None
    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "code_and_registry_sha256": code_hashes,
        "dev1_data_manifest": (
            {
                "max_date": dev1_manifest.get("max_date"),
                "parquet_sha256": dev1_manifest.get("parquet_sha256"),
                "row_count": dev1_manifest.get("row_count"),
            }
            if dev1_manifest
            else None
        ),
        "dev2_data_manifest": (
            {
                "max_date": dev2_manifest.get("max_date"),
                "parquet_sha256": dev2_manifest.get("parquet_sha256"),
                "row_count": dev2_manifest.get("row_count"),
            }
            if dev2_manifest
            else None
        ),
    }


def _strip_returns_for_json(window_res: dict[str, Any]) -> dict[str, Any]:
    clean = {k: v for k, v in window_res.items() if k != "dates"}
    clean_policies: dict[str, Any] = {}
    for pid, p_entry in window_res["policies"].items():
        clean_policies[pid] = {k: v for k, v in p_entry.items() if k != "returns"}
    clean["policies"] = clean_policies
    return _sanitize_json(clean)


def _fmt_pct(v: float | None, digits: int = 2) -> str:
    if v is None or not math.isfinite(v):
        return "—"
    return f"{v * 100.0:.{digits}f}%"


def _fmt_num(v: float | None, digits: int = 3) -> str:
    if v is None or not math.isfinite(v):
        return "—"
    return f"{v:.{digits}f}"


def verify_study_causality_probe(
    panel: pl.DataFrame,
    eval_start_date: str,
    policy_id: str = "F12_quad_funding_carry__slps",
    *,
    require_cross_market: bool = False,
) -> dict[str, Any]:
    """Verify runtime strict causality and Stage-1/Stage-2 cross-market isolation."""
    _validate_panel_firewall(panel, f"causality_probe:{policy_id}")
    if policy_id not in CANDIDATE_F_CONFIGS:
        raise ValueError(f"Unknown policy_id {policy_id!r}")
    cfg = CANDIDATE_F_CONFIGS[policy_id]
    dates = sorted(panel["date"].unique().to_list())
    eval_start_idx = _find_eval_start_idx(dates, eval_start_date)
    t_cut = eval_start_idx + max(1, (len(dates) - eval_start_idx) // 2)
    if t_cut + 1 >= len(dates):
        raise ValueError(
            f"Causality probe requires at least 1 bar strictly after cut index {t_cut} "
            f"(len(dates)={len(dates)})"
        )
    cut_date = dates[t_cut]
    cut_eval_i = t_cut - eval_start_idx
    run_cfg = PortfolioRunConfig(execution_mode="next_open", cost_mult=1.0)

    # Baseline full pipeline
    base0 = compute_base_signals(panel)
    fc0_df = build_config_forecasts(base0, cfg)["fc_smooth"]
    arrays0 = prepare_portfolio_arrays(panel, base0)
    fc0_np = fc0_df.reindex(index=arrays0.dates, columns=arrays0.symbols).to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    sim0 = simulate_candidate_f_portfolio(arrays0, fc0_np, cfg, eval_start_date, run_cfg=run_cfg)

    # Future perturbation strictly after cut_date
    fut_mask = pl.col("date") > cut_date
    panel_fut = panel.with_columns([
        pl.when(fut_mask).then(pl.col("open") * 2.3).otherwise(pl.col("open")).alias("open"),
        pl.when(fut_mask).then(pl.col("high") * 2.3).otherwise(pl.col("high")).alias("high"),
        pl.when(fut_mask).then(pl.col("low") * 2.3).otherwise(pl.col("low")).alias("low"),
        pl.when(fut_mask).then(pl.col("close") * 2.3).otherwise(pl.col("close")).alias("close"),
        pl.when(fut_mask)
        .then(-pl.col("funding_sum") - 0.01)
        .otherwise(pl.col("funding_sum"))
        .alias("funding_sum"),
        pl.when(fut_mask & pl.col("funding_day_mean").is_not_null())
        .then(-pl.col("funding_day_mean") - 0.005)
        .otherwise(pl.col("funding_day_mean"))
        .alias("funding_day_mean"),
    ])
    base1 = compute_base_signals(panel_fut)
    fc1_df = build_config_forecasts(base1, cfg)["fc_smooth"]
    arrays1 = prepare_portfolio_arrays(panel_fut, base1)
    fc1_np = fc1_df.reindex(index=arrays1.dates, columns=arrays1.symbols).to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    sim1 = simulate_candidate_f_portfolio(arrays1, fc1_np, cfg, eval_start_date, run_cfg=run_cfg)

    future_ok = bool(
        np.array_equal(fc0_np[: t_cut + 1], fc1_np[: t_cut + 1], equal_nan=True)
        and np.array_equal(sim0["idm"][: cut_eval_i + 1], sim1["idm"][: cut_eval_i + 1], equal_nan=True)
        and np.array_equal(sim0["returns"][: cut_eval_i + 1], sim1["returns"][: cut_eval_i + 1], equal_nan=True)
        and np.array_equal(
            sim0["per_asset_pnl"][: cut_eval_i + 1],
            sim1["per_asset_pnl"][: cut_eval_i + 1],
            equal_nan=True,
        )
        and np.array_equal(
            sim0["weights"][: cut_eval_i + 2],
            sim1["weights"][: cut_eval_i + 2],
            equal_nan=True,
        )
    )

    # H1 non-vacuous cross-market Stage-1 / Stage-2 probe when both macro & crypto exist
    cross_market_h1_executed = False
    cross_market_h1_macro_perturbed = False
    cross_market_h1_crypto_nonzero = False
    h1_bar_date: str | None = None
    has_macro = bool(np.any(arrays0.is_macro))
    has_crypto = bool(np.any(~arrays0.is_macro))
    if has_macro and has_crypto:
        cross_market_h1_ok: bool | None = False
        macro_idx = np.flatnonzero(arrays0.is_macro)
        crypto_idx = np.flatnonzero(~arrays0.is_macro)
        n_eval = int(sim0["per_asset_pnl"].shape[0])
        n_w = int(sim0["weights"].shape[0])
        candidate_t = [
            t_cut,
            *range(t_cut + 1, len(dates) - 1),
            *range(eval_start_idx - 1, t_cut),
        ]
        for t_h1 in candidate_t:
            eval_i_next = t_h1 + 1 - eval_start_idx
            if not (0 <= eval_i_next < n_eval):
                continue
            sim0_crypto_pnl = sim0["per_asset_pnl"][eval_i_next, crypto_idx]
            crypto_pnl_nonzero = bool(np.any(np.abs(sim0_crypto_pnl) > 1e-12))
            if not crypto_pnl_nonzero:
                continue
            sim0_macro_pnl = sim0["per_asset_pnl"][eval_i_next, macro_idx]
            macro_active = bool(
                np.any(np.abs(sim0_macro_pnl) > 1e-12)
                or (
                    eval_i_next < n_w
                    and np.any(np.abs(sim0["weights"][eval_i_next, macro_idx]) > 1e-12)
                )
                or (
                    eval_i_next + 1 < n_w
                    and np.any(np.abs(sim0["weights"][eval_i_next + 1, macro_idx]) > 1e-12)
                )
            )
            if not macro_active:
                continue
            bar_date = dates[t_h1 + 1]
            m_next = (pl.col("date") == bar_date) & pl.col("is_macro")
            new_open = pl.when(m_next).then(pl.col("open") * 1.15).otherwise(pl.col("open"))
            panel_h1 = panel.with_columns([new_open.alias("open")]).with_columns([
                pl.when(m_next)
                .then(pl.max_horizontal(["high", "open"]))
                .otherwise(pl.col("high"))
                .alias("high"),
                pl.when(m_next)
                .then(pl.min_horizontal(["low", "open"]))
                .otherwise(pl.col("low"))
                .alias("low"),
            ])
            arrays_h1 = prepare_portfolio_arrays(panel_h1, base0)
            sim_h1 = simulate_candidate_f_portfolio(
                arrays_h1, fc0_np, cfg, eval_start_date, run_cfg=run_cfg
            )
            sim_h1_macro_pnl = sim_h1["per_asset_pnl"][eval_i_next, macro_idx]
            sim_h1_crypto_pnl = sim_h1["per_asset_pnl"][eval_i_next, crypto_idx]
            macro_pnl_changed = not np.array_equal(
                sim0_macro_pnl, sim_h1_macro_pnl, equal_nan=True
            )
            crypto_pnl_identical = bool(
                np.array_equal(sim0_crypto_pnl, sim_h1_crypto_pnl, equal_nan=True)
            )
            if not crypto_pnl_identical:
                cross_market_h1_executed = True
                cross_market_h1_crypto_nonzero = True
                cross_market_h1_macro_perturbed = macro_pnl_changed
                cross_market_h1_ok = False
                h1_bar_date = bar_date
                break
            if macro_pnl_changed and crypto_pnl_nonzero:
                cross_market_h1_executed = True
                cross_market_h1_macro_perturbed = True
                cross_market_h1_crypto_nonzero = True
                cross_market_h1_ok = True
                h1_bar_date = bar_date
                break
    else:
        cross_market_h1_ok = False if require_cross_market else None

    passed = bool(
        future_ok
        and (
            cross_market_h1_ok is True
            if require_cross_market
            else cross_market_h1_ok is not False
        )
    )
    return {
        "passed": passed,
        "future_perturbation_ok": future_ok,
        "cross_market_h1_ok": cross_market_h1_ok,
        "cross_market_h1_executed": cross_market_h1_executed,
        "cross_market_h1_macro_perturbed": cross_market_h1_macro_perturbed,
        "cross_market_h1_crypto_nonzero": cross_market_h1_crypto_nonzero,
        "cut_date": cut_date,
        "h1_bar_date": h1_bar_date,
        "policy_id": policy_id,
    }


def _check_readiness_dict_ok(info: Any, min_ready: int) -> bool:
    if not isinstance(info, dict):
        return False
    eval_day1 = info.get("eval_day1")
    n_ready = info.get("n_ready")
    ready_syms = info.get("ready_symbols")
    if not _is_canonical_iso_date(eval_day1) or eval_day1 >= HOLDOUT_CUTOFF_DATE:
        return False
    if not _is_strict_int(n_ready) or int(n_ready) < min_ready:
        return False
    if not isinstance(ready_syms, list) or len(ready_syms) != int(n_ready):
        return False
    return True


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    verdict = report["evaluation"]["verdict"]
    finalist = report["evaluation"]["finalist"]
    lines.append("# Candidate F Development Study Report (`v1.2.1`)")
    lines.append("")
    lines.append(f"- **Verdict:** `{verdict}`")
    lines.append(f"- **Selected Finalist:** `{finalist if finalist else 'NONE'}`")
    lines.append(
        f"- **Holdout Firewall:** Strictly `< {HOLDOUT_CUTOFF_DATE}` (zero 2024+ rows touched)"
    )
    lines.append("")

    for w_key, w_label in (("dev1", "Dev 1 — Macro ETFs (2008–2016)"), ("dev2", "Dev 2 — Multi-Asset Macro + Crypto (2020–2023)")):
        w = report[w_key]
        lines.append(f"## {w_label}")
        lines.append("")
        lines.append(
            f"Eval window: `{w['eval_start_date']}` to `{w['eval_end_date']}` (`{w['n_eval_bars']}` NYSE bars). "
            f"`M_eff = {w['m_eff']}` (duplicates: `{w['duplicate_policy_pairs']}`). "
            f"CSCV PBO (`sharpe`): `{_fmt_pct(w['pbo_sharpe']['pbo'])}`, "
            f"(`log_growth`): `{_fmt_pct(w['pbo_log_growth']['pbo'])}`."
        )
        lines.append("")
        lines.append("### Controls & Primary Policy Grid (`next_open`, `1x` Cost, `0%` Cash Yield)")
        lines.append("")
        lines.append(
            "| ID | CAGR | Vol | Sharpe | MaxDD | Calmar | Cost Drag | Null P95 SR | Alpha Ann (NW t) | DSR(12) | DSR(100) | DSR(300) | Lo2002 SR | 2x CAGR / SR | MOC SR |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ctrl_label, ctrl_s in (
            ("`F_ctrl_spy`", w["spy_summary"]),
            ("`F_ctrl_eqw_bh`", w["eqw_summary"]),
        ):
            lines.append(
                f"| {ctrl_label} | {_fmt_pct(ctrl_s['cagr'])} | {_fmt_pct(ctrl_s['ann_vol'])} | "
                f"{_fmt_num(ctrl_s['sharpe'])} | {_fmt_pct(ctrl_s['max_dd'])} | {_fmt_num(ctrl_s['calmar'])} | "
                f"{_fmt_pct(ctrl_s.get('annual_cost_drag'))} | — | — | — | — | — | — | — | — |"
            )
        for pid in POLICY_ORDER:
            p = w["policies"][pid]
            s = p["summary"]
            c2x = p["cost_2x_summary"]
            moc = p["moc_summary"]
            lines.append(
                f"| `{pid}` | {_fmt_pct(s['cagr'])} | {_fmt_pct(s['ann_vol'])} | "
                f"{_fmt_num(s['sharpe'])} | {_fmt_pct(s['max_dd'])} | {_fmt_num(s['calmar'])} | "
                f"{_fmt_pct(s.get('annual_cost_drag'))} | {_fmt_num(p['joint_null_p95_sharpe'])} | "
                f"{_fmt_pct(p['factor_alpha_ann'])} ({_fmt_num(p['factor_alpha_nw_t_stat'], 2)}) | "
                f"{_fmt_pct(p['dsr_12'])} | {_fmt_pct(p['dsr_100'])} | {_fmt_pct(p['dsr_300'])} | "
                f"{_fmt_num(p['dsr_bundle'].get('lo2002_sharpe_ann'))} | "
                f"{_fmt_pct(c2x['cagr'])} / {_fmt_num(c2x['sharpe'])} | {_fmt_num(moc['sharpe'])} |"
            )
        lines.append("")

        # Failure-mode diagnostics
        f12_d = w["f12_carry_diagnostics"]
        lines.append("### Diagnostics & Failure Modes")
        lines.append("")
        lines.append(
            f"- `F12` carry-active bar share: `{_fmt_pct(f12_d['carry_active_bar_share'])}` "
            f"(degenerate: `{f12_d['carry_degenerate']}`), "
            f"`fdm_4_first_non_fallback_date`: `{f12_d['fdm_4_first_non_fallback_date']}`"
        )
        lines.append(f"- First ready dates: `{w['first_ready_dates']}`")
        if w["subperiod_slices_spy"]:
            lines.append(f"- Sub-period SPY benchmarks: `{w['subperiod_slices_spy']}`")
            f8_sub = w["policies"]["F8_tri_full_gates__slps"]["subperiods"]
            f10_sub = w["policies"]["F10_tri_full_gates__long_spot"]["subperiods"]
            lines.append(f"- Sub-period `F8`: `{f8_sub}`")
            lines.append(f"- Sub-period `F10`: `{f10_sub}`")
        f8_pnl = w["policies"]["F8_tri_full_gates__slps"]["per_asset_pnl"]
        lines.append(
            f"- Commodity roll-drag check (`F8` cum P&L): "
            f"`USO={_fmt_pct(f8_pnl.get('USO'))}`, `DBC={_fmt_pct(f8_pnl.get('DBC'))}`"
        )
        lines.append("")

        # Key stress table (all_perp_3.7pct_drag + 6-ETF ablation)
        lines.append("### Stress Suite (`all_perp_3.7pct_drag` & `universe_6etf_ablation`)")
        lines.append("")
        lines.append("| Policy | All-Perp 3.7% CAGR | All-Perp Sharpe | All-Perp MaxDD | Joint Null Turnover Ratio |")
        lines.append("|---|---:|---:|---:|---:|")
        for pid in KEY_STRESS_POLICIES:
            p = w["policies"][pid]
            ap = p["all_perp_3_7pct_summary"]
            lines.append(
                f"| `{pid}` | {_fmt_pct(ap['cagr']) if ap else '—'} | "
                f"{_fmt_num(ap['sharpe']) if ap else '—'} | "
                f"{_fmt_pct(ap['max_dd']) if ap else '—'} | "
                f"{_fmt_num(p['joint_null_turnover_parity_ratio'])} "
                f"({'FLAG' if p['joint_null_turnover_parity_flagged'] else 'ok'}) |"
            )
        lines.append("")
        lines.append(f"- `universe_6etf_ablation` symbols: `{w['ablation_6etf'].get('symbols', [])}`")
        for pid, pdata in w["ablation_6etf"].get("policies", {}).items():
            ps = pdata["summary"]
            lines.append(
                f"  - `{pid}`: CAGR `{_fmt_pct(ps['cagr'])}`, Sharpe `{_fmt_num(ps['sharpe'])}`, MaxDD `{_fmt_pct(ps['max_dd'])}`"
            )
        lines.append("")

    # Gates 1-8 Scorecard
    lines.append("## Gates 1–8 Scorecard (`v1.2.1` §8.1 & §8.13)")
    lines.append("")
    lines.append("| Policy | G1 | G2 | G3 | G4 (`KEEP SIMPLER`) | G5 | G6 | G7 | G8 | Status |")
    lines.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|")
    sc = report["evaluation"]["scorecard"]
    for pid in POLICY_ORDER:
        row = sc[pid]
        g = row["gates"]
        yn = lambda b: "PASS" if b else "FAIL"  # noqa: E731
        lines.append(
            f"| `{pid}` | {yn(g['gate1_benchmarks_mdd'])} | {yn(g['gate2_joint_null_p95'])} | "
            f"{yn(g['gate3_factor_alpha_pos'])} | {yn(g['gate4_simpler_pref'])} | "
            f"{yn(g['gate5_cscv_pbo'])} | {yn(g['gate6_dsr'])} | "
            f"{yn(g['gate7_friction_vol'])} | {yn(g['gate8_integrity'])} | "
            f"`{row['selection_status']}` |"
        )
    lines.append("")
    lines.append("## SHA-256 Manifest")
    lines.append("")
    for rel_path, digest in report["manifest"]["code_and_registry_sha256"].items():
        lines.append(f"- `{rel_path}`: `{digest}`")
    lines.append("")
    return "\n".join(lines)


def run_candidate_f_dev_study(
    *,
    dev1_panel: pl.DataFrame | None = None,
    dev2_panel: pl.DataFrame | None = None,
    dev1_manifest: dict[str, Any] | None = None,
    dev2_manifest: dict[str, Any] | None = None,
    dev1_eval_start: str = DEV1_EVAL_START,
    dev2_eval_start: str = DEV2_EVAL_START,
    dev1_min_ready_assets: int | None = None,
    dev2_min_ready_assets: int | None = None,
    min_ready_assets: int | None = None,
    n_null_seeds: int = 200,
    n_boot: int = 5000,
    n_workers: int = 1,
    output_dir: Path | None = None,
    run_irx_diagnostic: bool = True,
) -> dict[str, Any]:
    """Execute the full Candidate F v1.2.1 dev study and write JSON & Markdown reports."""
    if dev1_panel is None:
        dev1_panel, dev1_manifest = load_dev_macro_2008_2016()
    if dev2_panel is None:
        dev2_panel, dev2_manifest = load_dev_multi_2020_2023()

    _validate_panel_firewall(dev1_panel, "dev1_panel")
    _validate_panel_firewall(dev2_panel, "dev2_panel")

    # Resolve readiness thresholds cleanly
    d1_min_ready = (
        int(dev1_min_ready_assets)
        if dev1_min_ready_assets is not None
        else (int(min_ready_assets) if min_ready_assets is not None else 10)
    )
    d2_min_ready = (
        int(dev2_min_ready_assets)
        if dev2_min_ready_assets is not None
        else (int(min_ready_assets) if min_ready_assets is not None else 14)
    )
    d2_req = (
        tuple(s for s in ALL_SYMBOLS if s != "SOL")
        if (dev2_min_ready_assets is None and min_ready_assets is None)
        else ()
    )

    d1_all_dates = sorted(dev1_panel.filter(pl.col("symbol") == "SPY")["date"].unique().to_list())
    d2_all_dates = sorted(dev2_panel.filter(pl.col("symbol") == "SPY")["date"].unique().to_list())
    d1_eval_dates = [d for d in d1_all_dates if d >= dev1_eval_start]
    d2_eval_dates = [d for d in d2_all_dates if d >= dev2_eval_start]
    if not d1_eval_dates or not d2_eval_dates:
        raise ValueError("Empty evaluation date range after filtering by eval_start")

    dev1_res = run_candidate_f_window(
        dev1_panel,
        window_name="dev_macro_2008_2016",
        eval_start_date=dev1_eval_start,
        factor_symbols=DEV1_FACTORS,
        min_ready_assets=d1_min_ready,
        required_ready_symbols=(),
        n_null_seeds=n_null_seeds,
        n_boot=n_boot,
        n_workers=n_workers,
        include_crypto_in_6etf=False,
        subperiod_slices={"gfc_2008_2009": GFC_SLICE},
        run_irx_diagnostic=run_irx_diagnostic,
    )
    dev2_res = run_candidate_f_window(
        dev2_panel,
        window_name="dev_multi_2020_2023",
        eval_start_date=dev2_eval_start,
        factor_symbols=DEV2_FACTORS,
        min_ready_assets=d2_min_ready,
        required_ready_symbols=d2_req,
        n_null_seeds=n_null_seeds,
        n_boot=n_boot,
        n_workers=n_workers,
        include_crypto_in_6etf=True,
        subperiod_slices={"bear_2022": BEAR_2022_SLICE},
        run_irx_diagnostic=run_irx_diagnostic,
    )

    probe1 = verify_study_causality_probe(
        dev1_panel,
        dev1_eval_start,
        "F8_tri_full_gates__slps",
        require_cross_market=False,
    )
    probe2 = verify_study_causality_probe(
        dev2_panel,
        dev2_eval_start,
        "F12_quad_funding_carry__slps",
        require_cross_market=True,
    )
    dev1_caps_all_ok = all(
        dev1_res["policies"][pid].get("caps_invariants_ok") is True for pid in POLICY_ORDER
    )
    dev2_caps_all_ok = all(
        dev2_res["policies"][pid].get("caps_invariants_ok") is True for pid in POLICY_ORDER
    )
    d1_ready_ok = _check_readiness_dict_ok(dev1_res.get("readiness_day1"), d1_min_ready)
    d2_ready_ok = _check_readiness_dict_ok(dev2_res.get("readiness_day1"), d2_min_ready)

    integrity_checks = {
        "firewall_ok": (
            dev1_res["eval_end_date"] < HOLDOUT_CUTOFF_DATE
            and dev2_res["eval_end_date"] < HOLDOUT_CUTOFF_DATE
        ),
        "causality_ok": bool(probe1["passed"] and probe2["passed"]),
        "caps_ok": bool(dev1_caps_all_ok and dev2_caps_all_ok),
        "readiness_day1_ok": bool(d1_ready_ok and d2_ready_ok),
    }
    evaluation = evaluate_gates_and_select_finalist(dev1_res, dev2_res, integrity_checks)

    # If a finalist exists outside KEY_STRESS_POLICIES, also attach independent null
    finalist = evaluation["finalist"]
    if finalist is not None and finalist not in KEY_STRESS_POLICIES:
        for w_panel, w_start, w_res in (
            (dev1_panel, dev1_eval_start, dev1_res),
            (dev2_panel, dev2_eval_start, dev2_res),
        ):
            w_base = compute_base_signals(w_panel)
            w_arrays = prepare_portfolio_arrays(w_panel, w_base)
            w_cfg = CANDIDATE_F_CONFIGS[finalist]
            w_fc = build_config_forecasts(w_base, w_cfg)["fc_smooth"]
            ind = run_independent_circular_shift_null(
                arrays=w_arrays,
                fc_smooth=w_fc,
                cfg=w_cfg,
                eval_start_date=w_start,
                n_seeds=n_null_seeds,
                seed_start=42,
                run_cfg=PortfolioRunConfig(execution_mode="next_open", cost_mult=1.0),
            )
            w_res["policies"][finalist]["indep_null_summary"] = {
                "p95_sharpe": float(ind["p95_sharpe"]),
                "median_sharpe": float(ind["median_sharpe"]),
                "turnover_parity_ratio": float(ind["turnover_parity_ratio"]),
                "turnover_parity_flagged": bool(ind["turnover_parity_flagged"]),
            }

    manifest = _build_sha256_manifest(dev1_manifest, dev2_manifest)
    report: dict[str, Any] = {
        "study_version": "v1.2.1",
        "holdout_cutoff_date": HOLDOUT_CUTOFF_DATE,
        "dev1_target_end": DEV1_END,
        "dev2_target_end": DEV2_END,
        "integrity_evidence": _sanitize_json({
            "dev1_probe": probe1,
            "dev2_probe": probe2,
            "dev1_caps_all_ok": dev1_caps_all_ok,
            "dev2_caps_all_ok": dev2_caps_all_ok,
            "dev1_readiness_day1": dev1_res.get("readiness_day1"),
            "dev2_readiness_day1": dev2_res.get("readiness_day1"),
        }),
        "dev1": _strip_returns_for_json(dev1_res),
        "dev2": _strip_returns_for_json(dev2_res),
        "evaluation": _sanitize_json(evaluation),
        "manifest": _sanitize_json(manifest),
    }

    out_dir = output_dir if output_dir is not None else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "candidate_f_dev_v1.json"
    md_path = out_dir / "candidate_f_dev_v1.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    md_path.write_text(_render_markdown_report(report), encoding="utf-8")

    return {
        "report": report,
        "json_path": str(json_path),
        "md_path": str(md_path),
        "dev1_raw": dev1_res,
        "dev2_raw": dev2_res,
        "evaluation": evaluation,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Candidate F v1.2.1 dev-only study.")
    parser.add_argument("--n-null-seeds", type=int, default=200)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--n-workers", type=int, default=min(6, os.cpu_count() or 4))
    parser.add_argument("--output-dir", type=str, default=str(REPORTS_DIR))
    parser.add_argument("--no-irx", action="store_true")
    args = parser.parse_args(argv)

    result = run_candidate_f_dev_study(
        n_null_seeds=args.n_null_seeds,
        n_boot=args.n_boot,
        n_workers=args.n_workers,
        output_dir=Path(args.output_dir),
        run_irx_diagnostic=not args.no_irx,
    )
    ev = result["evaluation"]
    print(
        f"Candidate F dev study complete: verdict={ev['verdict']} "
        f"finalist={ev['finalist']} json={result['json_path']} md={result['md_path']}"
    )


if __name__ == "__main__":
    main()
