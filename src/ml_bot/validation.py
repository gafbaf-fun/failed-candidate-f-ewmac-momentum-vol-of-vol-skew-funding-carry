"""Purged & embargoed walk-forward CV, factor IC diagnostics, and DSR/PBO overfitting gates."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy import stats


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_ts: np.ndarray
    test_ts: np.ndarray


def generate_purged_walk_forward_folds(
    unique_ts: np.ndarray,
    train_min_bars: int,
    test_fold_bars: int,
    purge_bars: int,
    max_train_bars: int | None = None,
) -> list[WalkForwardFold]:
    """Generate expanding (or rolling) walk-forward folds with a strict purge gap.

    Guarantee: every training timestamp satisfies
        idx(train_t) <= idx(test_start) - 1 - purge_bars
    so a training sample whose label looks forward `purge_bars` steps NEVER overlaps
    with any timestamp in the test fold.
    """
    ts = np.sort(np.unique(unique_ts))
    n = len(ts)
    if n < train_min_bars + purge_bars + test_fold_bars:
        raise ValueError(
            f"Not enough timestamps ({n}) for train_min={train_min_bars}, "
            f"purge={purge_bars}, test_fold={test_fold_bars}"
        )

    folds: list[WalkForwardFold] = []
    fold_id = 0
    test_start = train_min_bars + purge_bars

    while test_start < n:
        test_end = min(n, test_start + test_fold_bars)
        if test_end - test_start < max(5, test_fold_bars // 4):
            break

        train_end = test_start - purge_bars  # exclusive upper bound
        train_start = 0 if max_train_bars is None else max(0, train_end - max_train_bars)

        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                train_ts=ts[train_start:train_end],
                test_ts=ts[test_start:test_end],
            )
        )
        fold_id += 1
        test_start = test_end

    return folds


@dataclass(frozen=True)
class FactorDiagnostics:
    mean_rank_ic: float
    icir: float
    ic_t_stat: float
    ic_nw_t_stat: float
    ic_hit_rate: float
    top_minus_bottom_spread: float
    n_timestamps: int


def compute_factor_diagnostics(
    df: pl.DataFrame,
    pred_col: str,
    target_col: str,
    n_quantiles: int = 5,
    nw_lags: int = 10,
) -> FactorDiagnostics:
    """Evaluate cross-sectional Spearman Rank IC, ICIR, and top-minus-bottom quantile spread."""
    clean = df.select(["ts_ms", pred_col, target_col]).drop_nulls()
    ics: list[float] = []
    spreads: list[float] = []

    for _, group in clean.group_by("ts_ms", maintain_order=True):
        if group.height < 3:
            continue
        p = group[pred_col].to_numpy()
        y = group[target_col].to_numpy()
        if np.std(p) < 1e-12 or np.std(y) < 1e-12:
            continue
        corr, _ = stats.spearmanr(p, y)
        if np.isfinite(corr):
            ics.append(float(corr))

        order = np.argsort(p)
        eff_q = min(n_quantiles, len(order))
        bucket = max(1, len(order) // eff_q)
        bottom_ret = float(np.mean(y[order[:bucket]]))
        top_ret = float(np.mean(y[order[-bucket:]]))
        spreads.append(top_ret - bottom_ret)

    if not ics:
        return FactorDiagnostics(
            mean_rank_ic=float("nan"),
            icir=float("nan"),
            ic_t_stat=float("nan"),
            ic_nw_t_stat=float("nan"),
            ic_hit_rate=float("nan"),
            top_minus_bottom_spread=float("nan"),
            n_timestamps=0,
        )

    arr = np.asarray(ics, dtype=np.float64)
    mean_ic = float(np.mean(arr))
    std_ic = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    icir = mean_ic / std_ic if std_ic > 1e-12 else 0.0
    t_stat = mean_ic / (std_ic / math.sqrt(len(arr))) if std_ic > 1e-12 else 0.0
    hit_rate = float(np.mean(arr > 0.0))
    spread = float(np.mean(spreads)) if spreads else float("nan")

    # Newey-West HAC standard error for the daily IC series (robust to serial correlation)
    x = arr - mean_ic
    n_ic = len(arr)
    l_max = min(max(0, int(nw_lags)), max(0, n_ic - 1))
    hac_var = float(np.dot(x, x) / n_ic)
    for lag in range(1, l_max + 1):
        w = 1.0 - lag / (l_max + 1.0)
        hac_var += 2.0 * w * float(np.dot(x[lag:], x[:-lag]) / n_ic)
    nw_se = math.sqrt(max(1e-16, hac_var / n_ic))
    nw_t_stat = mean_ic / nw_se if hac_var > 1e-16 else 0.0

    return FactorDiagnostics(
        mean_rank_ic=mean_ic,
        icir=icir,
        ic_t_stat=t_stat,
        ic_nw_t_stat=nw_t_stat,
        ic_hit_rate=hit_rate,
        top_minus_bottom_spread=spread,
        n_timestamps=len(arr),
    )


@dataclass(frozen=True)
class DSRResult:
    sharpe_annualized: float
    sharpe_per_bar: float
    expected_max_sr_per_bar: float
    dsr_probability: float
    skewness: float
    kurtosis: float
    n_obs: int
    n_trials: int


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    bars_per_year: float,
) -> DSRResult:
    """Compute Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR).

    Adjusts the observed Sharpe ratio for non-normality (skewness, kurtosis),
    finite sample length T, and selection bias across `n_trials` tested strategies.
    Returns the probability that the true Sharpe ratio > 0 (threshold >= 0.95 ideal).
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 5 or np.std(r, ddof=1) < 1e-12:
        return DSRResult(0.0, 0.0, 0.0, 0.0, 0.0, 3.0, t, max(1, n_trials))

    n_trials = max(1, int(n_trials))
    sr_bar = float(np.mean(r) / np.std(r, ddof=1))
    sr_ann = sr_bar * math.sqrt(bars_per_year)
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))  # Pearson kurtosis (Normal = 3.0)

    # Expected maximum Sharpe ratio under null (Euler-Mascheroni approximation)
    if n_trials <= 1:
        sr0_bar = 0.0
    else:
        euler_gamma = 0.5772156649015329
        sr_std = math.sqrt(1.0 / max(1, t - 1))
        z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        sr0_bar = sr_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom_sq = 1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar**2)
    denom = math.sqrt(max(1e-8, denom_sq))
    z_stat = (sr_bar - sr0_bar) * math.sqrt(max(1, t - 1)) / denom
    dsr_prob = float(stats.norm.cdf(z_stat))

    return DSRResult(
        sharpe_annualized=sr_ann,
        sharpe_per_bar=sr_bar,
        expected_max_sr_per_bar=sr0_bar,
        dsr_probability=dsr_prob,
        skewness=skew,
        kurtosis=kurt,
        n_obs=t,
        n_trials=n_trials,
    )


@dataclass(frozen=True)
class PBOResult:
    pbo: float
    median_oos_rank_pct: float
    n_combinations: int
    n_strategies: int


def probability_of_backtest_overfitting(
    returns_matrix: np.ndarray,
    n_splits: int = 8,
) -> PBOResult:
    """Compute Bailey et al. (2015) Probability of Backtest Overfitting (PBO) via CSCV.

    `returns_matrix` has shape (T, M) where T is number of bars and M is number of
    tested strategy variants / hyperparameter configs. Splits T into `n_splits`
    (even) contiguous blocks and evaluates all C(S, S/2) IS/OOS partitions.
    """
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError("returns_matrix must be 2D with at least 2 strategy columns")
    if n_splits % 2 != 0 or n_splits < 4:
        raise ValueError("n_splits must be an even integer >= 4")

    t_len, n_strats = mat.shape
    block_size = t_len // n_splits
    if block_size < 5:
        raise ValueError(f"Not enough rows ({t_len}) for {n_splits} CSCV blocks")

    trimmed = mat[: block_size * n_splits, :]
    blocks = [trimmed[i * block_size : (i + 1) * block_size, :] for i in range(n_splits)]

    half = n_splits // 2
    all_idx = set(range(n_splits))
    logits: list[float] = []
    oos_ranks: list[float] = []

    def _col_sharpe(x: np.ndarray) -> np.ndarray:
        mu = np.mean(x, axis=0)
        sd = np.std(x, axis=0, ddof=1)
        return np.where(sd > 1e-12, mu / sd, 0.0)

    for is_indices in itertools.combinations(range(n_splits), half):
        oos_indices = sorted(all_idx - set(is_indices))
        is_mat = np.vstack([blocks[i] for i in is_indices])
        oos_mat = np.vstack([blocks[i] for i in oos_indices])

        is_sr = _col_sharpe(is_mat)
        oos_sr = _col_sharpe(oos_mat)

        best_is_idx = int(np.argmax(is_sr))
        # Relative rank of IS-winner in OOS (in (0, 1))
        rank_1_based = float(stats.rankdata(oos_sr, method="average")[best_is_idx])
        omega = rank_1_based / (n_strats + 1.0)
        omega = min(max(omega, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(omega / (1.0 - omega)))
        oos_ranks.append(omega)

    logits_arr = np.asarray(logits, dtype=np.float64)
    # An in-sample winner at or below the out-of-sample median counts as overfit.
    pbo = float(np.mean(logits_arr <= 0.0))
    return PBOResult(
        pbo=pbo,
        median_oos_rank_pct=float(np.median(oos_ranks)),
        n_combinations=len(logits),
        n_strategies=n_strats,
    )


@dataclass(frozen=True)
class FactorAlphaResult:
    alpha_per_bar: float
    alpha_annualized: float
    alpha_nw_se_per_bar: float
    alpha_nw_t_stat: float
    alpha_p_value: float
    betas: dict[str, float]
    beta_nw_t_stats: dict[str, float]
    r_squared: float
    n_obs: int
    nw_lags: int
    factors_used: tuple[str, ...]
    condition_number: float = float("nan")
    is_degenerate: bool = False


def three_factor_alpha_nw(
    strategy_returns: np.ndarray,
    factor_returns: dict[str, np.ndarray],
    bars_per_year: float = 252.0,
    nw_lags: int | None = None,
) -> FactorAlphaResult:
    """Compute multi-factor OLS alpha and betas with Bartlett-kernel Newey-West HAC SEs.

    Aligns 1D return arrays, filters to rows where strategy and all factors are finite,
    drops degenerate zero-variance factors (e.g., all-zero BTC in pre-crypto windows),
    guards against collinear or exact-fit / zero-variance degeneracies, and returns
    HAC standard errors, t-statistics, two-sided alpha p-value, and R^2.

    Note on ``bars_per_year``: defaults to ``252.0`` for weekday-only macro panels, but
    callers MUST pass the observed/appropriate annualization factor (e.g., ``365.0`` for
    7-day multi-asset crypto/macro panels) so ``alpha_annualized`` matches the bar grid.
    """
    y_raw = np.asarray(strategy_returns, dtype=np.float64)
    if y_raw.ndim != 1:
        raise ValueError(f"strategy_returns must be 1D, got shape {y_raw.shape}")

    t_raw = len(y_raw)
    factor_arrays: dict[str, np.ndarray] = {}
    valid_mask = np.isfinite(y_raw)

    for name, arr in factor_returns.items():
        f_arr = np.asarray(arr, dtype=np.float64)
        if f_arr.ndim != 1:
            raise ValueError(f"Factor {name!r} must be 1D, got shape {f_arr.shape}")
        if len(f_arr) != t_raw:
            raise ValueError(
                f"Factor {name!r} length ({len(f_arr)}) does not match strategy_returns length ({t_raw})"
            )
        factor_arrays[name] = f_arr
        valid_mask &= np.isfinite(f_arr)

    y = y_raw[valid_mask]
    t_obs = len(y)

    active_names: list[str] = []
    active_cols: list[np.ndarray] = []
    for name, f_arr in factor_arrays.items():
        f_valid = f_arr[valid_mask]
        if t_obs > 0 and float(np.std(f_valid)) >= 1e-12:
            active_names.append(name)
            active_cols.append(f_valid)

    k = len(active_names)
    p = k + 1
    factors_used = tuple(active_names)
    nan = float("nan")

    if t_obs <= k + 2:
        return FactorAlphaResult(
            alpha_per_bar=nan,
            alpha_annualized=nan,
            alpha_nw_se_per_bar=nan,
            alpha_nw_t_stat=nan,
            alpha_p_value=nan,
            betas={name: nan for name in active_names},
            beta_nw_t_stats={name: nan for name in active_names},
            r_squared=nan,
            n_obs=t_obs,
            nw_lags=0,
            factors_used=factors_used,
            condition_number=nan,
            is_degenerate=True,
        )

    ones = np.ones(t_obs, dtype=np.float64)
    x_mat = np.column_stack([ones, *active_cols]) if k > 0 else ones[:, None]
    cond = 1.0 if k == 0 else float(np.linalg.cond(x_mat))

    beta_hat, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=1e-10)
    resid = y - x_mat @ beta_hat

    ss_res = float(np.dot(resid, resid))
    y_centered = y - float(np.mean(y))
    ss_tot = float(np.dot(y_centered, y_centered))
    if ss_tot <= 1e-16:
        r_squared = 0.0
    else:
        r_squared = min(1.0, max(0.0, 1.0 - ss_res / ss_tot))

    if nw_lags is not None:
        l_lags = max(0, min(t_obs - 2, int(nw_lags)))
    else:
        l_lags = max(1, min(t_obs - 2, int(math.floor(4.0 * ((t_obs / 100.0) ** (2.0 / 9.0))))))

    alpha_per_bar = float(beta_hat[0])
    alpha_annualized = float(alpha_per_bar * bars_per_year)
    betas = {name: float(beta_hat[idx + 1]) for idx, name in enumerate(active_names)}

    is_degenerate = (
        ss_tot <= 1e-16
        or ss_res <= 1e-15 * max(ss_tot, 1.0)
        or not math.isfinite(cond)
        or cond > 1e10
    )
    se_vals = np.full(p, nan, dtype=np.float64)
    t_vals = np.full(p, nan, dtype=np.float64)
    if not is_degenerate:
        xe = x_mat * resid[:, None]
        s_mat = xe.T @ xe
        for lag in range(1, l_lags + 1):
            w = 1.0 - lag / (l_lags + 1.0)
            gamma = xe[lag:].T @ xe[:-lag]
            s_mat += w * (gamma + gamma.T)

        xtx_inv = np.linalg.pinv(x_mat.T @ x_mat, rcond=1e-10)
        dof = max(1, t_obs - p)
        dof_scale = t_obs / dof
        v_nw = dof_scale * (xtx_inv @ s_mat @ xtx_inv)
        for j in range(p):
            diag_val = float(v_nw[j, j])
            if math.isfinite(diag_val) and diag_val > 1e-24:
                se_j = math.sqrt(diag_val)
                se_vals[j] = se_j
                t_vals[j] = float(beta_hat[j]) / se_j

    alpha_nw_se_per_bar = float(se_vals[0])
    alpha_nw_t_stat = float(t_vals[0])
    alpha_p_value = (
        float(2.0 * stats.t.sf(abs(alpha_nw_t_stat), df=dof))
        if math.isfinite(alpha_nw_t_stat)
        else nan
    )
    beta_nw_t_stats = {name: float(t_vals[idx + 1]) for idx, name in enumerate(active_names)}

    return FactorAlphaResult(
        alpha_per_bar=alpha_per_bar,
        alpha_annualized=alpha_annualized,
        alpha_nw_se_per_bar=alpha_nw_se_per_bar,
        alpha_nw_t_stat=alpha_nw_t_stat,
        alpha_p_value=alpha_p_value,
        betas=betas,
        beta_nw_t_stats=beta_nw_t_stats,
        r_squared=r_squared,
        n_obs=t_obs,
        nw_lags=l_lags,
        factors_used=factors_used,
        condition_number=cond,
        is_degenerate=is_degenerate,
    )


def _compute_perf_metrics(
    r: np.ndarray,
    bars_per_year: float,
) -> dict[str, float]:
    n_b = len(r)
    if n_b == 0:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "annual_vol": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
        }
    eq = np.cumprod(1.0 + r)
    years = n_b / bars_per_year
    tot_ret = float(eq[-1] - 1.0)
    cagr = float(eq[-1] ** (1.0 / years) - 1.0) if years > 0 and eq[-1] > 0 else -1.0
    sd = float(np.std(r, ddof=1)) if n_b > 1 else 0.0
    ann_vol = sd * math.sqrt(bars_per_year)
    sr = (float(np.mean(r)) / sd) * math.sqrt(bars_per_year) if sd > 1e-12 else 0.0
    down = r[r < 0.0]
    down_sd = float(np.std(down, ddof=1)) if len(down) > 1 else sd
    sortino = (float(np.mean(r)) / down_sd) * math.sqrt(bars_per_year) if down_sd > 1e-12 else 0.0
    peak = np.maximum.accumulate(eq)
    mdd = float(np.max((peak - eq) / peak))
    calmar = cagr / mdd if mdd > 1e-8 else 0.0
    return {
        "total_return": tot_ret,
        "cagr": cagr,
        "annual_vol": ann_vol,
        "sharpe": sr,
        "sortino": sortino,
        "max_drawdown": mdd,
        "calmar": calmar,
    }
