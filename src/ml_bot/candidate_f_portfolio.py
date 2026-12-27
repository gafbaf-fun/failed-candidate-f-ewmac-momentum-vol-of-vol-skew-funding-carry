"""Candidate F walk-forward portfolio simulator, controls, and circular-shift nulls.

Implements the frozen v1.2 portfolio specification (§3.4, §4.1, §8.2, §8.5, §8.6,
§8.8–§8.11) using pre-extracted NumPy arrays and vectorized causal EWM correlations
so 200-seed circular-shift nulls execute in seconds with zero per-bar Polars/pandas
lookups.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy.signal import lfilter

from .candidate_f_signals import BARS_PER_YEAR, G_DD_NEUTRAL, CandidateFSignalConfig

_CAP_TOL: float = 1e-9
_CONSERVATION_TOL: float = 1e-11
_MIN_NULL_EVAL_BARS: int = 253
_NULL_SHIFT_MARGIN: int = 126


@dataclass(frozen=True)
class PortfolioRunConfig:
    """Configuration for a Candidate F portfolio simulation run."""

    execution_mode: str = "next_open"
    cost_mult: float = 1.0
    all_perp_long_drag_ann: float = 0.0
    cash_yield_daily: np.ndarray | None = None
    vol_floor_ann: float = 0.04
    buffer_frac: float = 0.10
    min_trade_weight: float = 0.01
    idm_cap: float = 2.5
    idm_span: int = 512
    idm_min_periods: int = 128

    def __post_init__(self) -> None:
        if self.execution_mode not in ("next_open", "moc"):
            raise ValueError(
                f"execution_mode must be 'next_open' or 'moc', got {self.execution_mode!r}"
            )
        if not math.isfinite(self.cost_mult) or self.cost_mult < 0.0:
            raise ValueError(f"cost_mult must be finite and >= 0, got {self.cost_mult}")
        if (
            not math.isfinite(self.all_perp_long_drag_ann)
            or self.all_perp_long_drag_ann < 0.0
        ):
            raise ValueError(
                "all_perp_long_drag_ann must be finite and >= 0, "
                f"got {self.all_perp_long_drag_ann}"
            )
        if not math.isfinite(self.vol_floor_ann) or self.vol_floor_ann <= 0.0:
            raise ValueError(
                f"vol_floor_ann must be finite and > 0, got {self.vol_floor_ann}"
            )
        if not math.isfinite(self.buffer_frac) or self.buffer_frac < 0.0:
            raise ValueError(f"buffer_frac must be finite and >= 0, got {self.buffer_frac}")
        if not math.isfinite(self.min_trade_weight) or self.min_trade_weight < 0.0:
            raise ValueError(
                f"min_trade_weight must be finite and >= 0, got {self.min_trade_weight}"
            )
        if not math.isfinite(self.idm_cap) or self.idm_cap < 1.0:
            raise ValueError(f"idm_cap must be finite and >= 1.0, got {self.idm_cap}")
        if self.idm_span < 1:
            raise ValueError(f"idm_span must be >= 1, got {self.idm_span}")
        if self.idm_min_periods < 2:
            raise ValueError(
                f"idm_min_periods must be >= 2, got {self.idm_min_periods}"
            )

    @property
    def spot_rt_bps(self) -> float:
        return 10.0 * self.cost_mult

    @property
    def perp_rt_bps(self) -> float:
        return 20.0 * self.cost_mult

    @property
    def macro_short_borrow_ann(self) -> float:
        return 0.02 * self.cost_mult


@dataclass(frozen=True)
class PortfolioArrays:
    """Pre-extracted aligned (T, N) NumPy arrays for fast simulation."""

    dates: list[str]
    symbols: list[str]
    open_px: np.ndarray
    close_px: np.ndarray
    log_ret: np.ndarray
    sigma: np.ndarray
    sigma_ann: np.ndarray
    g_vol_star: np.ndarray
    asset_ready: np.ndarray
    funding_sum: np.ndarray
    has_real_funding_8h: np.ndarray
    is_macro: np.ndarray
    crypto_open_valid: np.ndarray | None = None


def _find_eval_start_idx(dates: list[str], eval_start_date: str) -> int:
    for i, d in enumerate(dates):
        if d >= eval_start_date:
            if i < 1:
                raise ValueError(
                    f"eval_start_date {eval_start_date!r} resolves to index 0; "
                    "need at least 1 prior close bar"
                )
            return i
    raise ValueError(f"No date >= eval_start_date {eval_start_date!r} in panel")


def _coerce_fc_matrix(
    fc_smooth: np.ndarray | pd.DataFrame,
    dates: list[str],
    symbols: list[str],
) -> np.ndarray:
    expected_shape = (len(dates), len(symbols))
    if isinstance(fc_smooth, pd.DataFrame):
        mat = fc_smooth.reindex(index=dates, columns=symbols).to_numpy(
            dtype=np.float64, na_value=np.nan
        )
    else:
        mat = np.asarray(fc_smooth, dtype=np.float64)
    if mat.shape != expected_shape:
        raise ValueError(
            f"fc_smooth shape {mat.shape} does not match expected {expected_shape}"
        )
    return mat


def _extract_signal_frame(
    frame: pd.DataFrame | np.ndarray,
    dates: list[str],
    symbols: list[str],
    dtype: Any,
    na_value: Any,
) -> np.ndarray:
    if isinstance(frame, pd.DataFrame):
        arr = frame.reindex(index=dates, columns=symbols).to_numpy(
            dtype=dtype, na_value=na_value
        )
    else:
        arr = np.asarray(frame, dtype=dtype)
    if arr.shape != (len(dates), len(symbols)):
        raise ValueError(
            f"Signal frame shape {arr.shape} does not match ({len(dates)}, {len(symbols)})"
        )
    return arr


def prepare_portfolio_arrays(
    panel: pl.DataFrame, base_signals: dict[str, Any]
) -> PortfolioArrays:
    """Extract aligned (T, N) float64/bool NumPy arrays once from panel & base signals."""
    if panel.height == 0:
        raise ValueError("Cannot prepare portfolio arrays from empty panel")

    dates = [str(d) for d in base_signals["dates"]]
    symbols = [str(s) for s in base_signals["symbols"]]
    t_len = len(dates)
    n_sym = len(symbols)
    if t_len == 0 or n_sym == 0:
        raise ValueError("base_signals must contain non-empty dates and symbols")
    for i in range(1, t_len):
        if dates[i] <= dates[i - 1]:
            raise ValueError("base_signals['dates'] must be strictly ascending")
    if len(set(symbols)) != n_sym:
        raise ValueError("base_signals['symbols'] must contain unique symbols")

    required_cols = (
        "symbol",
        "date",
        "open",
        "close",
        "funding_sum",
        "has_real_funding_8h",
        "is_macro",
    )
    missing = [c for c in required_cols if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing required columns: {missing}")

    has_exp_days = "expected_days" in panel.columns
    has_n_cov = "n_days_covered" in panel.columns
    has_first_open = "has_expected_first_open" in panel.columns
    opt_cols = [
        c
        for c, present in (
            ("expected_days", has_exp_days),
            ("n_days_covered", has_n_cov),
            ("has_expected_first_open", has_first_open),
        )
        if present
    ]
    select_cols = list(required_cols) + opt_cols
    col_idx = {c: i for i, c in enumerate(select_cols)}

    date_to_idx = {d: i for i, d in enumerate(dates)}
    sym_to_idx = {s: j for j, s in enumerate(symbols)}

    open_px = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    close_px = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    funding_sum = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    has_real_funding_8h = np.zeros((t_len, n_sym), dtype=bool)
    crypto_open_valid = np.ones((t_len, n_sym), dtype=bool)
    is_macro_seen: list[bool | None] = [None] * n_sym

    sub = panel.select(select_cols)
    for row in sub.iter_rows():
        sym, d, o, c, fs, hrf, ism = row[:7]
        d_str = str(d)
        s_str = str(sym)
        if d_str not in date_to_idx or s_str not in sym_to_idx:
            continue
        ti = date_to_idx[d_str]
        sj = sym_to_idx[s_str]
        if o is not None:
            open_px[ti, sj] = float(o)
        if c is not None:
            close_px[ti, sj] = float(c)
        if fs is not None:
            funding_sum[ti, sj] = float(fs)
        has_real_funding_8h[ti, sj] = bool(hrf) if hrf is not None else False
        if ism is None:
            raise ValueError(f"is_macro is null for symbol {s_str!r} on {d_str!r}")
        ism_b = bool(ism)
        if is_macro_seen[sj] is None:
            is_macro_seen[sj] = ism_b
        elif is_macro_seen[sj] is not ism_b:
            raise ValueError(f"Inconsistent is_macro flag for symbol {s_str!r}")
        if not ism_b:
            ok = True
            if has_first_open:
                first_open_val = row[col_idx["has_expected_first_open"]]
                if first_open_val is None or not bool(first_open_val):
                    ok = False
            if has_exp_days and has_n_cov:
                exp_d = row[col_idx["expected_days"]]
                n_cov = row[col_idx["n_days_covered"]]
                if exp_d is None or n_cov is None or int(n_cov) < int(exp_d):
                    ok = False
            crypto_open_valid[ti, sj] = ok

    for sj, val in enumerate(is_macro_seen):
        if val is None:
            raise ValueError(f"Missing is_macro flag for symbol {symbols[sj]!r}")
    is_macro = np.array([bool(v) for v in is_macro_seen], dtype=bool)

    log_ret = _extract_signal_frame(
        base_signals["log_ret"], dates, symbols, np.float64, np.nan
    )
    sigma = _extract_signal_frame(
        base_signals["sigma"], dates, symbols, np.float64, np.nan
    )
    sigma_ann = _extract_signal_frame(
        base_signals["sigma_ann"], dates, symbols, np.float64, np.nan
    )
    g_vol_star = _extract_signal_frame(
        base_signals["g_vol_star"], dates, symbols, np.float64, np.nan
    )
    asset_ready_raw = base_signals["asset_ready"]
    if isinstance(asset_ready_raw, pd.DataFrame):
        asset_ready = (
            asset_ready_raw.reindex(index=dates, columns=symbols)
            .astype("boolean")
            .fillna(False)
            .to_numpy(dtype=bool)
        )
    else:
        asset_ready = np.asarray(asset_ready_raw, dtype=bool)
        if asset_ready.shape != (t_len, n_sym):
            raise ValueError(
                f"asset_ready shape {asset_ready.shape} does not match ({t_len}, {n_sym})"
            )

    return PortfolioArrays(
        dates=dates,
        symbols=symbols,
        open_px=open_px,
        close_px=close_px,
        log_ret=log_ret,
        sigma=sigma,
        sigma_ann=sigma_ann,
        g_vol_star=g_vol_star,
        asset_ready=asset_ready,
        funding_sum=funding_sum,
        has_real_funding_8h=has_real_funding_8h,
        is_macro=is_macro,
        crypto_open_valid=crypto_open_valid,
    )


def compute_dynamic_idm(
    arrays: PortfolioArrays,
    fc_smooth: np.ndarray | pd.DataFrame,
    span: int = 512,
    min_periods: int = 128,
    idm_cap: float = 2.5,
) -> np.ndarray:
    """Compute causal dynamic IDM (§8.5) via vectorized lfilter pairwise EWM corr.

    Matches ``pd.DataFrame(s).ewm(span=span, min_periods=min_periods, adjust=True).corr()``
    with off-diagonals floored at 0.0, diagonal = 1.0, and missing/undefined pairs
    conservatively set to +1.0.
    """
    if span < 1:
        raise ValueError(f"span must be >= 1, got {span}")
    if min_periods < 2:
        raise ValueError(f"min_periods must be >= 2, got {min_periods}")
    if not math.isfinite(idm_cap) or idm_cap < 1.0:
        raise ValueError(f"idm_cap must be finite and >= 1.0, got {idm_cap}")

    fc = _coerce_fc_matrix(fc_smooth, arrays.dates, arrays.symbols)
    t_len, n_sym = fc.shape
    if t_len == 0 or n_sym <= 1:
        return np.ones(t_len, dtype=np.float64)

    s = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    if t_len > 1:
        fc_prev = fc[:-1]
        sig_prev = arrays.sigma[:-1]
        r_curr = arrays.log_ret[1:]
        valid = np.isfinite(fc_prev) & np.isfinite(sig_prev) & np.isfinite(r_curr)
        with np.errstate(divide="ignore", invalid="ignore"):
            s[1:] = np.where(
                valid,
                (fc_prev / 10.0) * (r_curr / np.maximum(sig_prev, 1e-8)),
                np.nan,
            )

    # Strictly causal shift per column by its first finite observation to eliminate
    # catastrophic cancellation on constant or offset series while keeping exact parity.
    finite_s = np.isfinite(s)
    s_shifted = np.full_like(s, np.nan)
    for j in range(n_sym):
        idx_fin = np.flatnonzero(finite_s[:, j])
        if idx_fin.size > 0:
            x0 = s[idx_fin[0], j]
            s_shifted[finite_s[:, j], j] = s[finite_s[:, j], j] - x0

    ii, jj = np.triu_indices(n_sym, k=1)
    both = finite_s[:, ii] & finite_s[:, jj]
    n_obs = np.cumsum(both, axis=0)
    m = both.astype(np.float64)
    x = np.where(both, s_shifted[:, ii], 0.0)
    y = np.where(both, s_shifted[:, jj], 0.0)

    alpha = 2.0 / (float(span) + 1.0)
    lam = 1.0 - alpha
    b = np.array([1.0], dtype=np.float64)
    a1 = np.array([1.0, -lam], dtype=np.float64)
    a2 = np.array([1.0, -(lam * lam)], dtype=np.float64)

    sw = lfilter(b, a1, m, axis=0)
    sw2 = lfilter(b, a2, m, axis=0)
    sx = lfilter(b, a1, x, axis=0)
    sy = lfilter(b, a1, y, axis=0)
    sxx = lfilter(b, a1, x * x, axis=0)
    syy = lfilter(b, a1, y * y, axis=0)
    sxy = lfilter(b, a1, x * y, axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        mx = sx / sw
        my = sy / sw
        denom_bias = sw * sw - sw2
        bias_scale = (sw * sw) / denom_bias
        cov = (sxy / sw - mx * my) * bias_scale
        vx = (sxx / sw - mx * mx) * bias_scale
        vy = (syy / sw - my * my) * bias_scale
        denom_corr = np.sqrt(vx * vy)
        valid_corr = (
            (n_obs >= min_periods)
            & (sw > 0.0)
            & (denom_bias > 0.0)
            & (vx > 0.0)
            & (vy > 0.0)
            & np.isfinite(denom_corr)
            & (denom_corr > 0.0)
        )
        rho = np.where(valid_corr, cov / denom_corr, np.nan)

    # Off-diagonals floored at 0.0; missing/undefined pairs conservatively set to +1.0.
    rho_eff = np.where(np.isfinite(rho), np.maximum(rho, 0.0), 1.0)
    pair_ready = arrays.asset_ready[:, ii] & arrays.asset_ready[:, jj]
    ready_f = arrays.asset_ready.astype(np.float64)
    n_ready = ready_f.sum(axis=1)
    quad_sum = n_ready + 2.0 * np.sum(np.where(pair_ready, rho_eff, 0.0), axis=1)

    idm = np.ones(t_len, dtype=np.float64)
    active = n_ready > 1.0
    if np.any(active):
        nr = n_ready[active]
        avg_corr = quad_sum[active] / (nr * nr)
        cap_t = np.minimum(idm_cap, np.sqrt(nr))
        idm[active] = np.clip(1.0 / np.sqrt(avg_corr), 1.0, cap_t)
    return idm


def _apply_caps(
    w_raw: np.ndarray,
    is_long_only: bool,
    single_long_cap: float,
    single_short_cap: float,
    sleeve_long_cap: float,
    eff_short_cap: float,
    gross_cap: float,
) -> np.ndarray:
    w = w_raw.copy()
    if is_long_only:
        np.maximum(w, 0.0, out=w)
        np.minimum(w, single_long_cap, out=w)
        sum_l = float(w.sum())
        if sum_l > sleeve_long_cap:
            w *= sleeve_long_cap / sum_l
        gross = float(np.abs(w).sum())
        if gross > gross_cap:
            w *= gross_cap / gross
        return w

    np.clip(w, -single_short_cap, single_long_cap, out=w)
    long_mask = w > 0.0
    short_mask = w < 0.0
    sum_l = float(w[long_mask].sum()) if np.any(long_mask) else 0.0
    if sum_l > sleeve_long_cap:
        w[long_mask] *= sleeve_long_cap / sum_l
    sum_s = float(-w[short_mask].sum()) if np.any(short_mask) else 0.0
    if sum_s > eff_short_cap:
        if eff_short_cap <= 0.0:
            w[short_mask] = 0.0
        else:
            w[short_mask] *= eff_short_cap / sum_s
    gross = float(np.abs(w).sum())
    if gross > gross_cap:
        w *= gross_cap / gross
    return w


def _split_venue_cost(
    w_before: np.ndarray,
    w_after: np.ndarray,
    trade_mask: np.ndarray,
    long_side_rate: float,
    perp_side_rate: float,
) -> np.ndarray:
    wb = np.where(trade_mask, w_before, 0.0)
    wa = np.where(trade_mask, w_after, 0.0)
    flip = (wb * wa) < 0.0
    exit_rate = np.where(wb > 0.0, long_side_rate, perp_side_rate)
    entry_rate = np.where(wa > 0.0, long_side_rate, perp_side_rate)
    same_rate = np.where(
        (wa > 0.0) | ((wa == 0.0) & (wb > 0.0)), long_side_rate, perp_side_rate
    )
    return np.where(
        trade_mask,
        np.where(
            flip,
            np.abs(wb) * exit_rate + np.abs(wa) * entry_rate,
            np.abs(wa - wb) * same_rate,
        ),
        0.0,
    )


def _compute_summary(
    returns: np.ndarray,
    equity: np.ndarray,
    weights: np.ndarray,
    comm_slip_cost_daily: np.ndarray,
    turnover_daily: np.ndarray,
) -> dict[str, float | int]:
    n_eval = int(returns.shape[0])
    if n_eval == 0:
        raise ValueError("Cannot summarize empty evaluation window")

    end_eq = float(equity[-1])
    cagr = float(end_eq ** (BARS_PER_YEAR / n_eval) - 1.0) if end_eq > 0.0 else -1.0
    ann_ret = float(returns.mean() * BARS_PER_YEAR)
    ann_vol = float(returns.std(ddof=1) * math.sqrt(BARS_PER_YEAR)) if n_eval > 1 else 0.0
    sharpe = float(ann_ret / ann_vol) if ann_vol > 1e-12 else 0.0

    eq_full = np.concatenate(([1.0], equity))
    peaks = np.maximum.accumulate(eq_full)
    dd = (eq_full - peaks) / peaks
    max_dd = float(abs(dd.min()))
    calmar = float(cagr / max_dd) if max_dd > 1e-12 else 0.0

    gross_ts = np.abs(weights).sum(axis=1)
    long_ts = np.maximum(weights, 0.0).sum(axis=1)
    short_ts = np.maximum(-weights, 0.0).sum(axis=1)

    return {
        "cagr": cagr,
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "annual_cost_drag": float(comm_slip_cost_daily.mean() * BARS_PER_YEAR),
        "annual_turnover": float(turnover_daily.mean() * BARS_PER_YEAR),
        "avg_gross": float(gross_ts.mean()),
        "avg_long": float(long_ts.mean()),
        "avg_short": float(short_ts.mean()),
        "max_gross": float(gross_ts.max()),
        "n_eval_bars": n_eval,
    }


def _check_caps_invariants(
    w_dec: np.ndarray,
    is_long_only: bool,
    single_long_cap: float,
    single_short_cap: float,
    sleeve_long_cap: float,
    eff_short_cap: float,
    gross_cap: float,
    date_label: str,
) -> None:
    if is_long_only and np.any(w_dec < -_CAP_TOL):
        raise ValueError(f"LONG_SPOT negative weight violation on {date_label}")
    if np.any(w_dec > single_long_cap + _CAP_TOL):
        raise ValueError(f"Single-asset long cap violation on {date_label}")
    if np.any(w_dec < -single_short_cap - _CAP_TOL):
        raise ValueError(f"Single-asset short cap violation on {date_label}")
    if float(w_dec[w_dec > 0.0].sum()) > sleeve_long_cap + _CAP_TOL:
        raise ValueError(f"Long sleeve cap violation on {date_label}")
    if float(-w_dec[w_dec < 0.0].sum()) > eff_short_cap + _CAP_TOL:
        raise ValueError(f"Short sleeve cap violation on {date_label}")
    if float(np.abs(w_dec).sum()) > gross_cap + _CAP_TOL:
        raise ValueError(f"Gross cap violation on {date_label}")


def simulate_candidate_f_portfolio(
    arrays: PortfolioArrays,
    fc_smooth: np.ndarray | pd.DataFrame,
    cfg: CandidateFSignalConfig,
    eval_start_date: str,
    run_cfg: PortfolioRunConfig | None = None,
    precomputed_idm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run causal walk-forward portfolio simulation per Candidate F v1.2 spec."""
    if cfg.arm not in ("LONG_SPOT", "SLPS"):
        raise ValueError(f"Unknown arm {cfg.arm!r}; expected 'LONG_SPOT' or 'SLPS'")
    rc = run_cfg if run_cfg is not None else PortfolioRunConfig()
    fc = _coerce_fc_matrix(fc_smooth, arrays.dates, arrays.symbols)
    t_len, n_sym = fc.shape
    eval_start_idx = _find_eval_start_idx(arrays.dates, eval_start_date)
    t_eval = t_len - eval_start_idx

    cash_yield: np.ndarray | None = None
    if rc.cash_yield_daily is not None:
        cash_yield = np.asarray(rc.cash_yield_daily, dtype=np.float64)
        if cash_yield.shape != (t_len,):
            raise ValueError(
                f"cash_yield_daily shape {cash_yield.shape} does not match ({t_len},)"
            )

    if precomputed_idm is not None:
        idm = np.asarray(precomputed_idm, dtype=np.float64)
        if idm.shape != (t_len,):
            raise ValueError(
                f"precomputed_idm shape {idm.shape} does not match ({t_len},)"
            )
        if not np.all(np.isfinite(idm)) or np.any(idm < 1.0 - 1e-12):
            raise ValueError("precomputed_idm must be finite and >= 1.0")
    else:
        idm = compute_dynamic_idm(
            arrays,
            fc,
            span=rc.idm_span,
            min_periods=rc.idm_min_periods,
            idm_cap=rc.idm_cap,
        )

    is_long_only = cfg.arm == "LONG_SPOT"
    single_long_cap = 0.25
    single_short_cap = 0.0 if is_long_only else 0.20
    sleeve_long_cap = 1.00 if is_long_only else 0.80
    sleeve_short_cap_base = 0.0 if is_long_only else 0.70
    gross_cap = 1.00 if is_long_only else 1.50

    long_side_rate = (
        rc.perp_rt_bps if rc.all_perp_long_drag_ann > 0.0 else rc.spot_rt_bps
    ) / 20_000.0
    perp_side_rate = rc.perp_rt_bps / 20_000.0
    macro_borrow_daily = rc.macro_short_borrow_ann / BARS_PER_YEAR
    all_perp_long_drag_daily = rc.all_perp_long_drag_ann / BARS_PER_YEAR

    e_close = 1.0
    units = np.zeros(n_sym, dtype=np.float64)
    pnl_hist = np.zeros((t_len, n_sym), dtype=np.float64)
    prev_perp_sleeve_loss = 0.0
    margin_breach_active = False
    margin_breach_events = 0
    liquidation_events = 0

    returns = np.zeros(t_eval, dtype=np.float64)
    equity = np.zeros(t_eval, dtype=np.float64)
    weights_out = np.zeros((t_eval, n_sym), dtype=np.float64)
    comm_slip_cost_daily = np.zeros(t_eval, dtype=np.float64)
    turnover_daily = np.zeros(t_eval, dtype=np.float64)
    is_macro = arrays.is_macro
    use_next_open = rc.execution_mode == "next_open"
    k_dd = 2.0 / cfg.tau
    dd_center = -cfg.tau / 2.0

    for t in range(eval_start_idx - 1, t_len - 1):
        eval_i = t + 1 - eval_start_idx
        ready_t = arrays.asset_ready[t]
        n_ready = int(ready_t.sum())
        w_eq = 1.0 / n_ready if n_ready > 0 else 0.0
        idm_t = float(idm[t])

        # Strategy-P&L drawdown gate g_dd* (§8.2): strictly causal s = t-64 .. t-1
        if cfg.use_g_dd:
            lo = 0 if t < 64 else t - 64
            span_pnl = pnl_hist[lo:t].sum(axis=0)
            denom_dd = w_eq * idm_t
            if denom_dd < 1e-8:
                denom_dd = 1e-8
            dd = span_pnl / denom_dd
            z_dd = np.clip(-k_dd * (dd_center - dd), -50.0, 50.0)
            g_dd = (1.0 - 0.50 / (1.0 + np.exp(z_dd))) / G_DD_NEUTRAL
        else:
            g_dd = None

        if cfg.use_g_vol:
            gv_raw = arrays.g_vol_star[t]
            g_vol = np.where(np.isfinite(gv_raw), gv_raw, 1.0)
        else:
            g_vol = None

        w_raw = np.zeros(n_sym, dtype=np.float64)
        if n_ready > 0:
            fc_t = fc[t]
            sig_ann_t = arrays.sigma_ann[t]
            valid_w = ready_t & np.isfinite(fc_t) & np.isfinite(sig_ann_t)
            if np.any(valid_w):
                scale = cfg.tau * w_eq * idm_t
                denom_vol = np.maximum(sig_ann_t[valid_w], rc.vol_floor_ann)
                wr = (fc_t[valid_w] / 10.0) * (scale / denom_vol)
                if g_vol is not None:
                    wr = wr * g_vol[valid_w]
                if g_dd is not None:
                    wr = wr * g_dd[valid_w]
                w_raw[valid_w] = wr

        eff_short_cap = (
            0.0
            if is_long_only
            else (
                min(sleeve_short_cap_base, 3.5 * max(0.0, 0.20 - prev_perp_sleeve_loss))
                if margin_breach_active
                else sleeve_short_cap_base
            )
        )

        w_target = _apply_caps(
            w_raw,
            is_long_only,
            single_long_cap,
            single_short_cap,
            sleeve_long_cap,
            eff_short_cap,
            gross_cap,
        )

        close_t = arrays.close_px[t]
        nonzero_units = units != 0.0
        w_curr = np.zeros(n_sym, dtype=np.float64)
        if np.any(nonzero_units):
            if not np.all(
                np.isfinite(close_t[nonzero_units]) & (close_t[nonzero_units] > 0.0)
            ):
                raise ValueError(
                    f"Non-finite or non-positive close price for held asset on {arrays.dates[t]}"
                )
            w_curr[nonzero_units] = units[nonzero_units] * close_t[nonzero_units] / e_close

        threshold = np.maximum(rc.buffer_frac * np.abs(w_curr), rc.min_trade_weight)
        trade_mask = (np.abs(w_target - w_curr) > threshold) | (
            (w_target == 0.0) & (np.abs(w_curr) > 0.0)
        )

        w_dec = np.where(trade_mask, w_target, w_curr)
        # Iterate at most 2 passes so a sign-flip leg forced by one sleeve's cap
        # re-check cannot silently push the opposite sleeve over its cap.
        for _ in range(2):
            long_viol = bool(
                np.any(w_dec > single_long_cap + _CAP_TOL)
                or float(w_dec[w_dec > 0.0].sum()) > sleeve_long_cap + _CAP_TOL
            )
            short_viol = bool(
                np.any(w_dec < -single_short_cap - _CAP_TOL)
                or float(-w_dec[w_dec < 0.0].sum()) > eff_short_cap + _CAP_TOL
            )
            gross_viol = bool(float(np.abs(w_dec).sum()) > gross_cap + _CAP_TOL)
            if not (long_viol or short_viol or gross_viol):
                break
            if long_viol or gross_viol:
                trade_mask = trade_mask | (w_dec > 0.0) | (w_target > 0.0)
            if short_viol or gross_viol:
                trade_mask = trade_mask | (w_dec < 0.0) | (w_target < 0.0)
            w_dec = np.where(trade_mask, w_target, w_curr)

        w_dec[w_dec == 0.0] = 0.0
        _check_caps_invariants(
            w_dec,
            is_long_only,
            single_long_cap,
            single_short_cap,
            sleeve_long_cap,
            eff_short_cap,
            gross_cap,
            arrays.dates[t],
        )

        weights_out[eval_i] = w_dec
        close_next = arrays.close_px[t + 1]
        active_leg = nonzero_units | trade_mask | (w_dec != 0.0)
        cy = float(cash_yield[t + 1]) if cash_yield is not None else 0.0
        if not math.isfinite(cy):
            raise ValueError(f"Non-finite cash_yield_daily on {arrays.dates[t + 1]}")

        c_open_ok = (
            arrays.crypto_open_valid[t + 1]
            if arrays.crypto_open_valid is not None
            else np.ones(n_sym, dtype=bool)
        )
        if use_next_open:
            crypto_mask = ~is_macro
            macro_mask = is_macro
            # A later replacement open is unknown at both sizing stages (§8.14).
            deferred = crypto_mask & ~c_open_ok
            open_next = np.where(deferred, close_t, arrays.open_px[t + 1])
            trade_exec = trade_mask & (macro_mask | c_open_ok)
            active_leg = nonzero_units | trade_exec
            if np.any(active_leg):
                if not np.all(
                    np.isfinite(open_next[active_leg]) & (open_next[active_leg] > 0.0)
                ):
                    raise ValueError(
                        f"Non-finite or non-positive open price on {arrays.dates[t + 1]}"
                    )
                if not np.all(
                    np.isfinite(close_next[active_leg]) & (close_next[active_leg] > 0.0)
                ):
                    raise ValueError(
                        f"Non-finite or non-positive close price on {arrays.dates[t + 1]}"
                    )

            # Stage 1: Crypto open (D_t+1) 00:00:00 UTC
            c_nz = crypto_mask & nonzero_units
            ov_pnl_c = np.zeros(n_sym, dtype=np.float64)
            if np.any(c_nz):
                ov_pnl_c[c_nz] = w_curr[c_nz] * (open_next[c_nz] / close_t[c_nz] - 1.0)
            e_s1_ratio = 1.0 + float(ov_pnl_c.sum())
            if not math.isfinite(e_s1_ratio) or e_s1_ratio <= 0.0:
                raise ValueError(
                    f"Non-positive or non-finite e_s1_ratio={e_s1_ratio} "
                    f"on {arrays.dates[t + 1]}"
                )
            e_s1 = e_close * e_s1_ratio
            w_drift_s1 = np.zeros(n_sym, dtype=np.float64)
            w_drift_s1[crypto_mask] = (
                w_curr[crypto_mask] + ov_pnl_c[crypto_mask]
            ) / e_s1_ratio
            trade_c = trade_mask & crypto_mask & c_open_ok
            w_post_s1 = np.where(crypto_mask, np.where(trade_c, w_target, w_drift_s1), 0.0)
            cost_s1 = _split_venue_cost(
                w_drift_s1, w_post_s1, trade_c, long_side_rate, perp_side_rate
            )

            # Stage 2: Macro ETF open D_{t+1} 09:30 ET
            m_nz = macro_mask & nonzero_units
            ov_pnl_m = np.zeros(n_sym, dtype=np.float64)
            if np.any(m_nz):
                ov_pnl_m[m_nz] = w_curr[m_nz] * (open_next[m_nz] / close_t[m_nz] - 1.0)
            e_s2_ratio = (
                1.0
                + float(ov_pnl_c.sum())
                - e_s1_ratio * float(cost_s1.sum())
                + float(ov_pnl_m.sum())
            )
            if not math.isfinite(e_s2_ratio) or e_s2_ratio <= 0.0:
                raise ValueError(
                    f"Non-positive or non-finite e_s2_ratio={e_s2_ratio} "
                    f"on {arrays.dates[t + 1]}"
                )
            e_s2 = e_close * e_s2_ratio
            w_drift_s2 = np.zeros(n_sym, dtype=np.float64)
            w_drift_s2[macro_mask] = (
                w_curr[macro_mask] + ov_pnl_m[macro_mask]
            ) / e_s2_ratio
            trade_m = trade_mask & macro_mask
            w_post_s2 = np.where(macro_mask, np.where(trade_m, w_target, w_drift_s2), 0.0)
            cost_s2 = _split_venue_cost(
                w_drift_s2, w_post_s2, trade_m, long_side_rate, perp_side_rate
            )

            # Close D_{t+1} & exact conservation
            c_post_nz = crypto_mask & (w_post_s1 != 0.0)
            intra_s1 = np.zeros(n_sym, dtype=np.float64)
            if np.any(c_post_nz):
                intra_s1[c_post_nz] = w_post_s1[c_post_nz] * (
                    close_next[c_post_nz] / open_next[c_post_nz] - 1.0
                )

            m_post_nz = macro_mask & (w_post_s2 != 0.0)
            intra_s2 = np.zeros(n_sym, dtype=np.float64)
            if np.any(m_post_nz):
                intra_s2[m_post_nz] = w_post_s2[m_post_nz] * (
                    close_next[m_post_nz] / open_next[m_post_nz] - 1.0
                )

            # 100% of verified funding_sum_{i,t+1} accrues to post-Stage-1 crypto short w_post_s1 (§8.14)
            fund_s1 = np.zeros(n_sym, dtype=np.float64)
            fs_next = arrays.funding_sum[t + 1]
            hrf_next = arrays.has_real_funding_8h[t + 1]
            crypto_short_fund = (
                crypto_mask
                & (w_post_s1 < 0.0)
                & hrf_next
                & np.isfinite(fs_next)
                & c_open_ok
            )
            if np.any(crypto_short_fund):
                fund_s1[crypto_short_fund] = (
                    np.abs(w_post_s1[crypto_short_fund]) * fs_next[crypto_short_fund]
                )
            borrow_s2 = np.where(
                macro_mask & (w_post_s2 < 0.0),
                -np.abs(w_post_s2) * macro_borrow_daily,
                0.0,
            )
            long_drag_s1 = (
                np.where(
                    crypto_mask & (w_post_s1 > 0.0),
                    -w_post_s1 * all_perp_long_drag_daily,
                    0.0,
                )
                if all_perp_long_drag_daily > 0.0
                else 0.0
            )
            long_drag_s2 = (
                np.where(
                    macro_mask & (w_post_s2 > 0.0),
                    -w_post_s2 * all_perp_long_drag_daily,
                    0.0,
                )
                if all_perp_long_drag_daily > 0.0
                else 0.0
            )

            pnl_i = np.where(
                crypto_mask,
                ov_pnl_c + e_s1_ratio * (intra_s1 - cost_s1 + fund_s1 + long_drag_s1),
                ov_pnl_m + e_s2_ratio * (intra_s2 - cost_s2 + borrow_s2 + long_drag_s2),
            )
            r_port = float(pnl_i.sum()) + cy
            e_close_new = e_close * (1.0 + r_port)
            if not math.isfinite(e_close_new) or e_close_new <= 0.0:
                raise ValueError(
                    f"Non-positive or non-finite equity on {arrays.dates[t + 1]}"
                )
            if abs(float(pnl_i.sum()) + cy - (e_close_new / e_close - 1.0)) >= _CONSERVATION_TOL:
                raise ValueError(
                    f"P&L conservation violated on {arrays.dates[t + 1]}"
                )

            units_new = np.zeros(n_sym, dtype=np.float64)
            if np.any(c_post_nz):
                units_new[c_post_nz] = (w_post_s1[c_post_nz] * e_s1) / open_next[c_post_nz]
            if np.any(m_post_nz):
                units_new[m_post_nz] = (w_post_s2[m_post_nz] * e_s2) / open_next[m_post_nz]
            units_new[deferred] = units[deferred]
            units = units_new

            comm_slip_cost_daily[eval_i] = (
                e_s1_ratio * float(cost_s1.sum()) + e_s2_ratio * float(cost_s2.sum())
            )
            turnover_daily[eval_i] = (
                e_s1_ratio * float(np.where(trade_c, np.abs(w_post_s1 - w_drift_s1), 0.0).sum())
                + e_s2_ratio * float(np.where(trade_m, np.abs(w_post_s2 - w_drift_s2), 0.0).sum())
            )

            if not is_long_only:
                short_ov_c = np.where(crypto_mask & (w_curr < 0.0), ov_pnl_c, 0.0)
                short_post_c = np.where(
                    crypto_mask & (w_post_s1 < 0.0), intra_s1 + fund_s1, 0.0
                )
                short_flip_entry_c = trade_c & (w_drift_s1 > 0.0) & (w_post_s1 < 0.0)
                short_flip_exit_c = trade_c & (w_drift_s1 < 0.0) & (w_post_s1 > 0.0)
                pure_short_trade_c = crypto_mask & (
                    (w_post_s1 < 0.0) | ((w_post_s1 == 0.0) & (w_drift_s1 < 0.0))
                )
                short_cost_c = np.where(
                    short_flip_entry_c,
                    np.abs(w_post_s1) * perp_side_rate,
                    np.where(
                        short_flip_exit_c,
                        np.abs(w_drift_s1) * perp_side_rate,
                        np.where(pure_short_trade_c, cost_s1, 0.0),
                    ),
                )

                short_ov_m = np.where(macro_mask & (w_curr < 0.0), ov_pnl_m, 0.0)
                short_post_m = np.where(
                    macro_mask & (w_post_s2 < 0.0), intra_s2 + borrow_s2, 0.0
                )
                short_flip_entry_m = trade_m & (w_drift_s2 > 0.0) & (w_post_s2 < 0.0)
                short_flip_exit_m = trade_m & (w_drift_s2 < 0.0) & (w_post_s2 > 0.0)
                pure_short_trade_m = macro_mask & (
                    (w_post_s2 < 0.0) | ((w_post_s2 == 0.0) & (w_drift_s2 < 0.0))
                )
                short_cost_m = np.where(
                    short_flip_entry_m,
                    np.abs(w_post_s2) * perp_side_rate,
                    np.where(
                        short_flip_exit_m,
                        np.abs(w_drift_s2) * perp_side_rate,
                        np.where(pure_short_trade_m, cost_s2, 0.0),
                    ),
                )

                sum_short_pnl = (
                    float(short_ov_c.sum())
                    + e_s1_ratio * float((short_post_c - short_cost_c).sum())
                    + float(short_ov_m.sum())
                    + e_s2_ratio * float((short_post_m - short_cost_m).sum())
                )
                perp_loss = max(0.0, -sum_short_pnl)
                if perp_loss >= 0.20:
                    liquidation_events += 1
                if perp_loss >= 0.10:
                    margin_breach_events += 1
                    prev_perp_sleeve_loss = perp_loss
                    margin_breach_active = True
                else:
                    prev_perp_sleeve_loss = 0.0
                    margin_breach_active = False
        else:
            # MOC execution at close_t
            if np.any(active_leg):
                if not np.all(
                    np.isfinite(close_t[active_leg]) & (close_t[active_leg] > 0.0)
                ):
                    raise ValueError(
                        f"Non-finite or non-positive close_t on {arrays.dates[t]}"
                    )
            w_post = w_dec
            nz_post = w_post != 0.0
            if np.any(nz_post):
                if not np.all(
                    np.isfinite(close_next[nz_post]) & (close_next[nz_post] > 0.0)
                ):
                    raise ValueError(
                        f"Non-finite or non-positive close_next on {arrays.dates[t + 1]}"
                    )

            cost_i = _split_venue_cost(
                w_curr, w_post, trade_mask, long_side_rate, perp_side_rate
            )
            ret_i = np.zeros(n_sym, dtype=np.float64)
            if np.any(nz_post):
                ret_i[nz_post] = w_post[nz_post] * (
                    close_next[nz_post] / close_t[nz_post] - 1.0
                )

            fund_i = np.zeros(n_sym, dtype=np.float64)
            fs_next = arrays.funding_sum[t + 1]
            hrf_next = arrays.has_real_funding_8h[t + 1]
            crypto_short_fund = (
                (~is_macro) & c_open_ok & (w_post < 0.0) & hrf_next & np.isfinite(fs_next)
            )
            if np.any(crypto_short_fund):
                fund_i[crypto_short_fund] = (
                    np.abs(w_post[crypto_short_fund]) * fs_next[crypto_short_fund]
                )
            borrow_i = np.where(
                is_macro & (w_post < 0.0),
                -np.abs(w_post) * macro_borrow_daily,
                0.0,
            )
            long_drag_i = (
                np.where(w_post > 0.0, -w_post * all_perp_long_drag_daily, 0.0)
                if all_perp_long_drag_daily > 0.0
                else 0.0
            )

            pnl_i = ret_i - cost_i + fund_i + borrow_i + long_drag_i
            r_port = float(pnl_i.sum()) + cy
            e_close_new = e_close * (1.0 + r_port)
            if not math.isfinite(e_close_new) or e_close_new <= 0.0:
                raise ValueError(
                    f"Non-positive or non-finite equity on {arrays.dates[t + 1]}"
                )
            if abs(float(pnl_i.sum()) + cy - (e_close_new / e_close - 1.0)) >= _CONSERVATION_TOL:
                raise ValueError(
                    f"P&L conservation violated on {arrays.dates[t + 1]}"
                )

            units_new = np.zeros(n_sym, dtype=np.float64)
            if np.any(nz_post):
                units_new[nz_post] = (w_post[nz_post] * e_close) / close_t[nz_post]
            units = units_new

            comm_slip_cost_daily[eval_i] = float(cost_i.sum())
            turnover_daily[eval_i] = float(
                np.where(trade_mask, np.abs(w_post - w_curr), 0.0).sum()
            )

            if not is_long_only:
                short_flip_entry = trade_mask & (w_curr > 0.0) & (w_post < 0.0)
                short_flip_exit = trade_mask & (w_curr < 0.0) & (w_post > 0.0)
                pure_short_trade = (w_post < 0.0) | (
                    (w_post == 0.0) & (w_curr < 0.0)
                )
                short_cost = np.where(
                    short_flip_entry,
                    np.abs(w_post) * perp_side_rate,
                    np.where(
                        short_flip_exit,
                        np.abs(w_curr) * perp_side_rate,
                        np.where(pure_short_trade, cost_i, 0.0),
                    ),
                )
                short_pnl = (
                    np.where(w_post < 0.0, ret_i + fund_i + borrow_i, 0.0) - short_cost
                )
                perp_loss = max(0.0, -float(short_pnl.sum()))
                if perp_loss >= 0.20:
                    liquidation_events += 1
                if perp_loss >= 0.10:
                    margin_breach_events += 1
                    prev_perp_sleeve_loss = perp_loss
                    margin_breach_active = True
                else:
                    prev_perp_sleeve_loss = 0.0
                    margin_breach_active = False

        pnl_hist[t + 1] = pnl_i
        returns[eval_i] = r_port
        e_close = e_close_new
        equity[eval_i] = e_close

    eval_dates = arrays.dates[eval_start_idx:]
    summary = _compute_summary(
        returns, equity, weights_out, comm_slip_cost_daily, turnover_daily
    )
    return {
        "dates": eval_dates,
        "returns": returns,
        "equity": equity,
        "per_asset_pnl": pnl_hist[eval_start_idx:].copy(),
        "weights": weights_out,
        "idm": idm[eval_start_idx:].copy(),
        "commission_slip_cost_daily": comm_slip_cost_daily,
        "turnover_daily": turnover_daily,
        "margin_breach_events": margin_breach_events,
        "liquidation_events": liquidation_events,
        "caps_invariants_ok": True,
        "summary": summary,
    }


def run_eqw_bh_control(
    arrays: PortfolioArrays,
    eval_start_date: str,
    rt_bps: float = 10.0,
) -> dict[str, Any]:
    """Run equal-weight buy-and-hold control rebalanced at monthly open (§8.11)."""
    if not math.isfinite(rt_bps) or rt_bps < 0.0:
        raise ValueError(f"rt_bps must be finite and >= 0, got {rt_bps}")
    t_len = len(arrays.dates)
    n_sym = len(arrays.symbols)
    eval_start_idx = _find_eval_start_idx(arrays.dates, eval_start_date)
    t_eval = t_len - eval_start_idx
    side_rate = rt_bps / 20_000.0

    e_close = 1.0
    units = np.zeros(n_sym, dtype=np.float64)
    pnl_hist = np.zeros((t_eval, n_sym), dtype=np.float64)
    returns = np.zeros(t_eval, dtype=np.float64)
    equity = np.zeros(t_eval, dtype=np.float64)
    weights_out = np.zeros((t_eval, n_sym), dtype=np.float64)
    comm_slip_cost_daily = np.zeros(t_eval, dtype=np.float64)
    turnover_daily = np.zeros(t_eval, dtype=np.float64)
    rebalance_dates: list[str] = []
    macro_mask = arrays.is_macro
    crypto_mask = ~macro_mask

    for t in range(eval_start_idx - 1, t_len - 1):
        eval_i = t + 1 - eval_start_idx
        close_t = arrays.close_px[t]
        close_next = arrays.close_px[t + 1]
        nonzero_units = units != 0.0

        w_curr = np.zeros(n_sym, dtype=np.float64)
        if np.any(nonzero_units):
            if not np.all(
                np.isfinite(close_t[nonzero_units]) & (close_t[nonzero_units] > 0.0)
            ):
                raise ValueError(
                    f"Non-finite or non-positive close price on {arrays.dates[t]}"
                )
            w_curr[nonzero_units] = units[nonzero_units] * close_t[nonzero_units] / e_close

        is_rebal = arrays.dates[t + 1][:7] != arrays.dates[t][:7]
        ready_t = arrays.asset_ready[t]
        c_open_ok = (
            arrays.crypto_open_valid[t + 1]
            if arrays.crypto_open_valid is not None
            else np.ones(n_sym, dtype=bool)
        )
        # A later replacement open is unknown at both sizing stages (§8.14).
        deferred = crypto_mask & ~c_open_ok
        open_next = np.where(deferred, close_t, arrays.open_px[t + 1])
        trade_c = is_rebal & crypto_mask & c_open_ok
        trade_m = is_rebal & macro_mask
        if is_rebal:
            rebalance_dates.append(arrays.dates[t + 1])
            n_ready = int(ready_t.sum())
            w_target = (
                np.where(ready_t, 1.0 / n_ready, 0.0)
                if n_ready > 0
                else np.zeros(n_sym, dtype=np.float64)
            )
            active_leg = nonzero_units | ((w_target != 0.0) & (trade_c | trade_m))
        else:
            w_target = None
            active_leg = nonzero_units

        if np.any(active_leg):
            if not np.all(
                np.isfinite(open_next[active_leg]) & (open_next[active_leg] > 0.0)
            ):
                raise ValueError(
                    f"Non-finite or non-positive open price on {arrays.dates[t + 1]}"
                )
            if not np.all(
                np.isfinite(close_next[active_leg]) & (close_next[active_leg] > 0.0)
            ):
                raise ValueError(
                    f"Non-finite or non-positive close price on {arrays.dates[t + 1]}"
                )

        # Stage 1: Crypto open (D_t+1) 00:00:00 UTC
        c_nz = crypto_mask & nonzero_units
        ov_pnl_c = np.zeros(n_sym, dtype=np.float64)
        if np.any(c_nz):
            ov_pnl_c[c_nz] = w_curr[c_nz] * (open_next[c_nz] / close_t[c_nz] - 1.0)
        e_s1_ratio = 1.0 + float(ov_pnl_c.sum())
        if not math.isfinite(e_s1_ratio) or e_s1_ratio <= 0.0:
            raise ValueError(
                f"Non-positive or non-finite e_s1_ratio on {arrays.dates[t + 1]}"
            )
        e_s1 = e_close * e_s1_ratio
        w_drift_s1 = np.zeros(n_sym, dtype=np.float64)
        w_drift_s1[crypto_mask] = (
            w_curr[crypto_mask] + ov_pnl_c[crypto_mask]
        ) / e_s1_ratio

        if is_rebal and w_target is not None:
            w_post_s1 = np.where(
                crypto_mask, np.where(trade_c, w_target, w_drift_s1), 0.0
            )
            delta_w_c = np.where(trade_c, np.abs(w_post_s1 - w_drift_s1), 0.0)
            cost_s1 = delta_w_c * side_rate
            turnover_s1 = e_s1_ratio * float(delta_w_c.sum())
        else:
            w_post_s1 = w_drift_s1
            cost_s1 = np.zeros(n_sym, dtype=np.float64)
            turnover_s1 = 0.0

        # Stage 2: Macro ETF open D_{t+1} 09:30 ET
        m_nz = macro_mask & nonzero_units
        ov_pnl_m = np.zeros(n_sym, dtype=np.float64)
        if np.any(m_nz):
            ov_pnl_m[m_nz] = w_curr[m_nz] * (open_next[m_nz] / close_t[m_nz] - 1.0)
        e_s2_ratio = (
            1.0
            + float(ov_pnl_c.sum())
            - e_s1_ratio * float(cost_s1.sum())
            + float(ov_pnl_m.sum())
        )
        if not math.isfinite(e_s2_ratio) or e_s2_ratio <= 0.0:
            raise ValueError(
                f"Non-positive or non-finite e_s2_ratio on {arrays.dates[t + 1]}"
            )
        e_s2 = e_close * e_s2_ratio
        w_drift_s2 = np.zeros(n_sym, dtype=np.float64)
        w_drift_s2[macro_mask] = (
            w_curr[macro_mask] + ov_pnl_m[macro_mask]
        ) / e_s2_ratio

        if is_rebal and w_target is not None:
            w_post_s2 = np.where(macro_mask, w_target, 0.0)
            delta_w_m = np.where(macro_mask, np.abs(w_post_s2 - w_drift_s2), 0.0)
            cost_s2 = delta_w_m * side_rate
            turnover_s2 = e_s2_ratio * float(delta_w_m.sum())
        else:
            w_post_s2 = w_drift_s2
            cost_s2 = np.zeros(n_sym, dtype=np.float64)
            turnover_s2 = 0.0

        c_post_nz = crypto_mask & (w_post_s1 != 0.0)
        intra_s1 = np.zeros(n_sym, dtype=np.float64)
        if np.any(c_post_nz):
            intra_s1[c_post_nz] = w_post_s1[c_post_nz] * (
                close_next[c_post_nz] / open_next[c_post_nz] - 1.0
            )
        m_post_nz = macro_mask & (w_post_s2 != 0.0)
        intra_s2 = np.zeros(n_sym, dtype=np.float64)
        if np.any(m_post_nz):
            intra_s2[m_post_nz] = w_post_s2[m_post_nz] * (
                close_next[m_post_nz] / open_next[m_post_nz] - 1.0
            )

        pnl_i = np.where(
            crypto_mask,
            ov_pnl_c + e_s1_ratio * (intra_s1 - cost_s1),
            ov_pnl_m + e_s2_ratio * (intra_s2 - cost_s2),
        )
        r_port = float(pnl_i.sum())
        e_close_new = e_close * (1.0 + r_port)
        if not math.isfinite(e_close_new) or e_close_new <= 0.0:
            raise ValueError(
                f"Non-positive or non-finite equity on {arrays.dates[t + 1]}"
            )
        if abs(r_port - (e_close_new / e_close - 1.0)) >= _CONSERVATION_TOL:
            raise ValueError(f"EQW conservation violated on {arrays.dates[t + 1]}")

        units_new = np.zeros(n_sym, dtype=np.float64)
        if np.any(c_post_nz):
            units_new[c_post_nz] = (w_post_s1[c_post_nz] * e_s1) / open_next[c_post_nz]
        if np.any(m_post_nz):
            units_new[m_post_nz] = (w_post_s2[m_post_nz] * e_s2) / open_next[m_post_nz]
        units_new[deferred] = units[deferred]
        units = units_new

        pnl_hist[eval_i] = pnl_i
        returns[eval_i] = r_port
        e_close = e_close_new
        equity[eval_i] = e_close
        weights_out[eval_i] = np.where(crypto_mask, w_post_s1, w_post_s2)
        comm_slip_cost_daily[eval_i] = (
            e_s1_ratio * float(cost_s1.sum()) + e_s2_ratio * float(cost_s2.sum())
        )
        turnover_daily[eval_i] = turnover_s1 + turnover_s2

    eval_dates = arrays.dates[eval_start_idx:]
    summary = _compute_summary(
        returns, equity, weights_out, comm_slip_cost_daily, turnover_daily
    )
    return {
        "dates": eval_dates,
        "returns": returns,
        "equity": equity,
        "per_asset_pnl": pnl_hist,
        "weights": weights_out,
        "commission_slip_cost_daily": comm_slip_cost_daily,
        "turnover_daily": turnover_daily,
        "rebalance_dates": rebalance_dates,
        "summary": summary,
    }


def build_shifted_fc_smooth(
    fc_smooth: np.ndarray,
    asset_ready: np.ndarray,
    eval_start_idx: int,
    k: int | np.ndarray,
) -> tuple[np.ndarray, list[int]]:
    """Circularly shift ``fc_smooth`` within each asset's ready eval span (§8.6).

    Warmup rows ``[:eval_start_idx]`` are preserved untouched so causal IDM warms up
    identically and adapts to the null sub-systems during evaluation.
    """
    fc = np.asarray(fc_smooth, dtype=np.float64)
    ready = np.asarray(asset_ready, dtype=bool)
    if fc.ndim != 2 or fc.shape != ready.shape:
        raise ValueError(
            f"fc_smooth shape {fc.shape} must match 2D asset_ready shape {ready.shape}"
        )
    t_len, n_sym = fc.shape
    if eval_start_idx < 0 or eval_start_idx >= t_len:
        raise ValueError(
            f"eval_start_idx {eval_start_idx} out of range for T={t_len}"
        )
    t_eval = t_len - eval_start_idx
    if t_eval < _MIN_NULL_EVAL_BARS:
        raise ValueError(
            f"T_eval must be >= {_MIN_NULL_EVAL_BARS} for circular shift null, "
            f"got {t_eval}"
        )

    k_arr = np.asarray(k)
    if k_arr.ndim == 0:
        k_vec = np.full(n_sym, int(k_arr.item()), dtype=np.int64)
    elif k_arr.shape == (n_sym,):
        k_vec = k_arr.astype(np.int64)
    else:
        raise ValueError(
            f"k must be scalar or shape ({n_sym},), got {k_arr.shape}"
        )
    max_k = t_eval - _NULL_SHIFT_MARGIN
    if np.any((k_vec < _NULL_SHIFT_MARGIN) | (k_vec > max_k)):
        raise ValueError(
            f"All shift offsets k must lie in [{_NULL_SHIFT_MARGIN}, {max_k}]"
        )

    out = fc.copy()
    out[eval_start_idx:] = np.nan
    zeroed_indices: list[int] = []

    for i in range(n_sym):
        rel_ready = np.flatnonzero(ready[eval_start_idx:, i])
        if rel_ready.size == 0:
            continue
        first_r = eval_start_idx + int(rel_ready[0])
        r_idx = np.arange(first_r, t_len, dtype=np.int64)
        l_i = int(r_idx.size)
        if l_i < _MIN_NULL_EVAL_BARS:
            out[r_idx, i] = np.where(ready[r_idx, i], 0.0, np.nan)
            zeroed_indices.append(i)
            continue
        k_raw = int(k_vec[i])
        k_i = (
            k_raw
            if k_raw <= l_i - _NULL_SHIFT_MARGIN
            else _NULL_SHIFT_MARGIN
            + ((k_raw - _NULL_SHIFT_MARGIN) % (l_i - 251))
        )
        src_idx = r_idx[(np.arange(l_i, dtype=np.int64) - k_i) % l_i]
        out[r_idx, i] = np.where(ready[r_idx, i], fc[src_idx, i], np.nan)

    return out, zeroed_indices


def _run_circular_shift_null(
    arrays: PortfolioArrays,
    fc_smooth: np.ndarray | pd.DataFrame,
    cfg: CandidateFSignalConfig,
    eval_start_date: str,
    n_seeds: int,
    seed_start: int,
    run_cfg: PortfolioRunConfig | None,
    independent: bool,
) -> dict[str, Any]:
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")
    fc = _coerce_fc_matrix(fc_smooth, arrays.dates, arrays.symbols)
    eval_start_idx = _find_eval_start_idx(arrays.dates, eval_start_date)
    t_eval = len(arrays.dates) - eval_start_idx
    if t_eval < _MIN_NULL_EVAL_BARS:
        raise ValueError(
            f"T_eval must be >= {_MIN_NULL_EVAL_BARS} for circular shift null, "
            f"got {t_eval}"
        )

    rc = run_cfg if run_cfg is not None else PortfolioRunConfig()
    real_res = simulate_candidate_f_portfolio(
        arrays, fc, cfg, eval_start_date, run_cfg=rc
    )
    real_sharpe = float(real_res["summary"]["sharpe"])
    real_turnover = float(real_res["summary"]["annual_turnover"])

    n_sym = len(arrays.symbols)
    sharpes = np.zeros(n_seeds, dtype=np.float64)
    null_turnovers = np.zeros(n_seeds, dtype=np.float64)
    seed_offsets = (
        np.zeros((n_seeds, n_sym), dtype=np.int64)
        if independent
        else np.zeros(n_seeds, dtype=np.int64)
    )
    zeroed_indices: list[int] = []
    max_k = t_eval - _NULL_SHIFT_MARGIN

    for idx in range(n_seeds):
        seed = seed_start + idx
        rng = np.random.default_rng(seed)
        if independent:
            k_val: int | np.ndarray = rng.integers(
                _NULL_SHIFT_MARGIN, max_k, size=n_sym, endpoint=True
            )
            seed_offsets[idx] = k_val
        else:
            k_int = int(rng.integers(_NULL_SHIFT_MARGIN, max_k, endpoint=True))
            k_val = k_int
            seed_offsets[idx] = k_int
        null_fc, z_idx = build_shifted_fc_smooth(
            fc, arrays.asset_ready, eval_start_idx, k_val
        )
        if idx == 0:
            zeroed_indices = z_idx
        res = simulate_candidate_f_portfolio(
            arrays, null_fc, cfg, eval_start_date, run_cfg=rc
        )
        sharpes[idx] = float(res["summary"]["sharpe"])
        null_turnovers[idx] = float(res["summary"]["annual_turnover"])

    p95_sharpe = float(np.percentile(sharpes, 95))
    median_sharpe = float(np.median(sharpes))
    median_null_turnover = float(np.median(null_turnovers))
    turnover_parity_ratio = (
        float(median_null_turnover / real_turnover)
        if real_turnover > 1e-12
        else float("nan")
    )
    turnover_parity_flagged = bool(
        (not math.isfinite(turnover_parity_ratio))
        or turnover_parity_ratio < 0.80
        or turnover_parity_ratio > 1.25
    )

    return {
        "sharpes": sharpes,
        "p95_sharpe": p95_sharpe,
        "median_sharpe": median_sharpe,
        "null_turnovers": null_turnovers,
        "real_sharpe": real_sharpe,
        "real_turnover": real_turnover,
        "median_null_turnover": median_null_turnover,
        "turnover_parity_ratio": turnover_parity_ratio,
        "turnover_parity_flagged": turnover_parity_flagged,
        "zeroed_short_span_symbols": [arrays.symbols[i] for i in zeroed_indices],
        "seed_offsets": seed_offsets,
        "n_seeds": n_seeds,
        "seed_start": seed_start,
    }


def run_joint_circular_shift_null(
    arrays: PortfolioArrays,
    fc_smooth: np.ndarray | pd.DataFrame,
    cfg: CandidateFSignalConfig,
    eval_start_date: str,
    n_seeds: int = 200,
    seed_start: int = 42,
    run_cfg: PortfolioRunConfig | None = None,
) -> dict[str, Any]:
    """Primary §8.6 joint circular-shift null across all assets."""
    return _run_circular_shift_null(
        arrays=arrays,
        fc_smooth=fc_smooth,
        cfg=cfg,
        eval_start_date=eval_start_date,
        n_seeds=n_seeds,
        seed_start=seed_start,
        run_cfg=run_cfg,
        independent=False,
    )


def run_independent_circular_shift_null(
    arrays: PortfolioArrays,
    fc_smooth: np.ndarray | pd.DataFrame,
    cfg: CandidateFSignalConfig,
    eval_start_date: str,
    n_seeds: int = 200,
    seed_start: int = 42,
    run_cfg: PortfolioRunConfig | None = None,
) -> dict[str, Any]:
    """Secondary non-gating §8.6 independent per-asset circular-shift null."""
    return _run_circular_shift_null(
        arrays=arrays,
        fc_smooth=fc_smooth,
        cfg=cfg,
        eval_start_date=eval_start_date,
        n_seeds=n_seeds,
        seed_start=seed_start,
        run_cfg=run_cfg,
        independent=True,
    )
