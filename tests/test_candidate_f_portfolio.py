"""Strictly offline unit tests for ml_bot.candidate_f_portfolio.

All datasets are synthetic and deterministic; zero network calls, zero real market
data, zero 2024+ dates.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import polars as pl
import pytest

import ml_bot.candidate_f_portfolio as cfp
from ml_bot.candidate_f_signals import (
    BARS_PER_YEAR,
    G_DD_NEUTRAL,
    CandidateFSignalConfig,
)


# ---------------------------------------------------------------------------
# Synthetic builders
# ---------------------------------------------------------------------------


def _make_arrays(
    n_days: int,
    n_assets: int,
    *,
    symbols: list[str] | None = None,
    is_macro: list[bool] | None = None,
    start: str = "2018-01-01",
    seed: int = 1,
    vol_ann: float = 0.20,
    open_close_gap: bool = True,
) -> tuple[cfp.PortfolioArrays, np.ndarray]:
    dates = [str(d.date()) for d in pd.date_range(start, periods=n_days, freq="B")]
    if symbols is None:
        symbols = [f"A{i}" for i in range(n_assets)]
    if is_macro is None:
        is_macro = [True] * n_assets

    rng = np.random.default_rng(seed)
    daily_vol = vol_ann / math.sqrt(BARS_PER_YEAR)
    close_px = np.zeros((n_days, n_assets), dtype=np.float64)
    open_px = np.zeros((n_days, n_assets), dtype=np.float64)
    close_px[0] = 100.0
    open_px[0] = 100.0
    for t in range(1, n_days):
        if open_close_gap:
            ov = rng.normal(0.0, daily_vol * 0.4, n_assets)
            intra = rng.normal(0.0, daily_vol * 0.9, n_assets)
        else:
            ov = np.zeros(n_assets)
            intra = rng.normal(0.0, daily_vol, n_assets)
        open_px[t] = close_px[t - 1] * np.exp(ov)
        close_px[t] = open_px[t] * np.exp(intra)

    log_ret = np.full((n_days, n_assets), np.nan, dtype=np.float64)
    log_ret[1:] = np.log(close_px[1:] / close_px[:-1])

    sigma = np.full((n_days, n_assets), daily_vol, dtype=np.float64)
    sigma_ann = np.full((n_days, n_assets), vol_ann, dtype=np.float64)
    g_vol_star = np.ones((n_days, n_assets), dtype=np.float64)
    asset_ready = np.ones((n_days, n_assets), dtype=bool)
    funding_sum = np.zeros((n_days, n_assets), dtype=np.float64)
    has_real_funding_8h = np.zeros((n_days, n_assets), dtype=bool)

    # Smooth autocorrelated synthetic forecast in [-20, 20]
    raw = rng.normal(0.0, 1.0, (n_days, n_assets))
    fc = np.zeros((n_days, n_assets), dtype=np.float64)
    fc[0] = raw[0] * 10.0
    for t in range(1, n_days):
        fc[t] = 0.90 * fc[t - 1] + math.sqrt(1.0 - 0.81) * raw[t] * 10.0
    fc = np.clip(fc, -20.0, 20.0)

    arrays = cfp.PortfolioArrays(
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
        is_macro=np.array(is_macro, dtype=bool),
    )
    return arrays, fc


def _naive_pandas_idm(
    arrays: cfp.PortfolioArrays,
    fc: np.ndarray,
    span: int = 512,
    min_periods: int = 128,
    idm_cap: float = 2.5,
) -> np.ndarray:
    t_len, n_sym = fc.shape
    if n_sym <= 1:
        return np.ones(t_len, dtype=np.float64)
    s = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    for t in range(1, t_len):
        for i in range(n_sym):
            if (
                np.isfinite(fc[t - 1, i])
                and np.isfinite(arrays.sigma[t - 1, i])
                and np.isfinite(arrays.log_ret[t, i])
            ):
                s[t, i] = (fc[t - 1, i] / 10.0) * (
                    arrays.log_ret[t, i] / max(arrays.sigma[t - 1, i], 1e-8)
                )
    corr_df = (
        pd.DataFrame(s)
        .ewm(span=span, min_periods=min_periods, adjust=True)
        .corr()
    )
    idm = np.ones(t_len, dtype=np.float64)
    for t in range(t_len):
        ready = np.flatnonzero(arrays.asset_ready[t])
        n_r = len(ready)
        if n_r <= 1:
            idm[t] = 1.0
            continue
        r_mat = np.ones((n_r, n_r), dtype=np.float64)
        for a in range(n_r):
            ia = ready[a]
            for b in range(a + 1, n_r):
                ib = ready[b]
                val = corr_df.loc[(t, ia), ib]
                rho = max(float(val), 0.0) if np.isfinite(val) else 1.0
                r_mat[a, b] = rho
                r_mat[b, a] = rho
        avg_r = float(r_mat.sum()) / float(n_r * n_r)
        idm[t] = float(np.clip(1.0 / math.sqrt(avg_r), 1.0, min(idm_cap, math.sqrt(n_r))))
    return idm


# ---------------------------------------------------------------------------
# Test 0: prepare_portfolio_arrays round-trip & config validation
# ---------------------------------------------------------------------------


def test_prepare_portfolio_arrays_and_config_validation():
    dates = [str(d.date()) for d in pd.date_range("2020-01-01", periods=5, freq="B")]
    rows = []
    for d in dates:
        rows.append(("SPY", d, 100.0, 101.0, 0.0, False, True))
        rows.append(("BTC", d, 50.0, 51.0, 0.001, True, False))
    panel = pl.DataFrame(
        {
            "symbol": [r[0] for r in rows],
            "date": [r[1] for r in rows],
            "open": [r[2] for r in rows],
            "close": [r[3] for r in rows],
            "funding_sum": [r[4] for r in rows],
            "has_real_funding_8h": [r[5] for r in rows],
            "is_macro": [r[6] for r in rows],
        }
    )
    syms = ["BTC", "SPY"]
    base = {
        "dates": dates,
        "symbols": syms,
        "log_ret": pd.DataFrame(0.01, index=dates, columns=syms),
        "sigma": pd.DataFrame(0.02, index=dates, columns=syms),
        "sigma_ann": pd.DataFrame(0.30, index=dates, columns=syms),
        "g_vol_star": pd.DataFrame(1.0, index=dates, columns=syms),
        "asset_ready": pd.DataFrame(True, index=dates, columns=syms),
    }
    arr = cfp.prepare_portfolio_arrays(panel, base)
    assert arr.open_px.shape == (5, 2)
    assert list(arr.is_macro) == [False, True]
    assert bool(arr.has_real_funding_8h[0, 0]) is True
    assert bool(arr.has_real_funding_8h[0, 1]) is False
    assert arr.funding_sum[0, 0] == pytest.approx(0.001)

    with pytest.raises(ValueError):
        cfp.PortfolioRunConfig(execution_mode="invalid")


# ---------------------------------------------------------------------------
# Test 1: Dynamic IDM matches pandas reference
# ---------------------------------------------------------------------------


def test_dynamic_idm_matches_pandas_reference():
    arrays, fc = _make_arrays(n_days=320, n_assets=5, seed=11)
    # Introduce NaN gaps, staggered readiness, and a constant-return asset
    fc[:30, 0] = np.nan
    fc[150:170, 2] = np.nan
    asset_ready = arrays.asset_ready.copy()
    asset_ready[:180, 4] = False
    arrays_gap = cfp.PortfolioArrays(
        dates=arrays.dates,
        symbols=arrays.symbols,
        open_px=arrays.open_px,
        close_px=arrays.close_px,
        log_ret=arrays.log_ret,
        sigma=arrays.sigma,
        sigma_ann=arrays.sigma_ann,
        g_vol_star=arrays.g_vol_star,
        asset_ready=asset_ready,
        funding_sum=arrays.funding_sum,
        has_real_funding_8h=arrays.has_real_funding_8h,
        is_macro=arrays.is_macro,
    )
    # Make asset 3 constant log_ret so variance == 0 (undefined pair -> +1.0 fallback)
    log_ret = arrays_gap.log_ret.copy()
    log_ret[1:, 3] = 0.005
    arrays_gap = cfp.PortfolioArrays(
        dates=arrays_gap.dates,
        symbols=arrays_gap.symbols,
        open_px=arrays_gap.open_px,
        close_px=arrays_gap.close_px,
        log_ret=log_ret,
        sigma=arrays_gap.sigma,
        sigma_ann=arrays_gap.sigma_ann,
        g_vol_star=arrays_gap.g_vol_star,
        asset_ready=arrays_gap.asset_ready,
        funding_sum=arrays_gap.funding_sum,
        has_real_funding_8h=arrays_gap.has_real_funding_8h,
        is_macro=arrays_gap.is_macro,
    )

    got = cfp.compute_dynamic_idm(arrays_gap, fc, span=512, min_periods=128, idm_cap=2.5)
    ref = _naive_pandas_idm(arrays_gap, fc, span=512, min_periods=128, idm_cap=2.5)
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-9)

    n_ready = arrays_gap.asset_ready.sum(axis=1)
    upper = np.minimum(2.5, np.sqrt(np.maximum(n_ready, 1)))
    assert np.all(got >= 1.0 - 1e-12)
    assert np.all(got <= upper + 1e-12)

    # N == 1 -> identically 1.0
    arr1, fc1 = _make_arrays(n_days=200, n_assets=1, seed=12)
    idm1 = cfp.compute_dynamic_idm(arr1, fc1, span=512, min_periods=128, idm_cap=2.5)
    np.testing.assert_array_equal(idm1, np.ones(200, dtype=np.float64))


# ---------------------------------------------------------------------------
# Test 2: Exact P&L conservation & split-venue / stress cost accounting
# ---------------------------------------------------------------------------


def test_pnl_conservation_and_cost_accounting():
    arrays, fc = _make_arrays(n_days=120, n_assets=6, seed=21)
    eval_start = arrays.dates[10]

    for arm, tau in (("LONG_SPOT", 0.15), ("SLPS", 0.20)):
        cfg = CandidateFSignalConfig(
            policy_id=f"test_{arm}",
            arm=arm,
            tau=tau,
            alphas=("trend",),
            use_fdm=False,
            use_g_vol=True,
            use_g_dd=True,
        )
        for mode in ("next_open", "moc"):
            res = cfp.simulate_candidate_f_portfolio(
                arrays,
                fc,
                cfg,
                eval_start,
                run_cfg=cfp.PortfolioRunConfig(execution_mode=mode, cost_mult=1.0),
            )
            sum_pnl = res["per_asset_pnl"].sum(axis=1)
            max_err = float(np.max(np.abs(sum_pnl - res["returns"])))
            assert max_err < 1e-11
            eq_ret = np.empty_like(res["returns"])
            eq_ret[0] = res["equity"][0] - 1.0
            eq_ret[1:] = res["equity"][1:] / res["equity"][:-1] - 1.0
            assert float(np.max(np.abs(eq_ret - res["returns"]))) < 1e-11

    # Exact sign-flip cost check (1 macro asset, SLPS, flat prices so cost == -return)
    arr_flat, _ = _make_arrays(n_days=5, n_assets=1, is_macro=[True], seed=22)
    arr_flat = cfp.PortfolioArrays(
        dates=arr_flat.dates,
        symbols=arr_flat.symbols,
        open_px=np.full((5, 1), 100.0),
        close_px=np.full((5, 1), 100.0),
        log_ret=np.zeros((5, 1)),
        sigma=np.full((5, 1), 0.20 / math.sqrt(BARS_PER_YEAR)),
        sigma_ann=np.full((5, 1), 0.20),
        g_vol_star=np.ones((5, 1)),
        asset_ready=np.ones((5, 1), dtype=bool),
        funding_sum=np.zeros((5, 1)),
        has_real_funding_8h=np.zeros((5, 1), dtype=bool),
        is_macro=np.array([True]),
    )
    # Day 0: target +0.20 (long capped at 0.25 -> raw = (10/10)*0.20/0.20 = 1.0 -> capped +0.25)
    # Day 1: target -0.20 (short capped at -0.20 -> sign flip +0.25 -> -0.20!)
    # Day 2: hold -0.20
    fc_flip = np.array([[10.0], [-10.0], [-10.0], [-10.0], [-10.0]])
    cfg_slps = CandidateFSignalConfig(
        policy_id="flip", arm="SLPS", tau=0.20, alphas=("trend",),
        use_fdm=False, use_g_vol=False, use_g_dd=False,
    )
    res_1x = cfp.simulate_candidate_f_portfolio(
        arr_flat, fc_flip, cfg_slps, arr_flat.dates[1],
        run_cfg=cfp.PortfolioRunConfig(cost_mult=1.0),
        precomputed_idm=np.ones(5),
    )
    res_2x = cfp.simulate_candidate_f_portfolio(
        arr_flat, fc_flip, cfg_slps, arr_flat.dates[1],
        run_cfg=cfp.PortfolioRunConfig(cost_mult=2.0),
        precomputed_idm=np.ones(5),
    )
    # Entry long +0.25 at 5 bps/side
    expected_cost_d0 = 0.25 * (10.0 / 20_000.0)
    # After day-0 cost, E_close = 1 - expected_cost_d0 so drifted weight is 0.25 / E_close
    w_drift_d1 = 0.25 / (1.0 - expected_cost_d0)
    # Sign flip w_drift_d1 -> -0.20: exit long 5 bps + enter short 10 bps
    expected_cost_d1 = w_drift_d1 * (10.0 / 20_000.0) + 0.20 * (20.0 / 20_000.0)
    expected_borrow_d1 = 0.20 * (0.02 / BARS_PER_YEAR)
    assert res_1x["commission_slip_cost_daily"][0] == pytest.approx(expected_cost_d0, abs=1e-13)
    assert res_1x["commission_slip_cost_daily"][1] == pytest.approx(expected_cost_d1, abs=1e-13)
    assert res_1x["returns"][1] == pytest.approx(-(expected_cost_d1 + expected_borrow_d1), abs=1e-13)
    # cost_2x doubles RT rates and macro short borrow (2% -> 4%); account for day-0 2x cost drift
    w_drift_d1_2x = 0.25 / (1.0 - 2.0 * expected_cost_d0)
    expected_cost_d1_2x = w_drift_d1_2x * (20.0 / 20_000.0) + 0.20 * (40.0 / 20_000.0)
    assert res_2x["commission_slip_cost_daily"][1] == pytest.approx(expected_cost_d1_2x, abs=1e-13)
    assert res_2x["returns"][1] == pytest.approx(-(expected_cost_d1_2x + 2.0 * expected_borrow_d1), abs=1e-13)
    # Day 2: post-buffer cap re-check trims the tiny -0.200136 short drift back to -0.20;
    # net return ex-commission/slippage equals pure 4%/yr macro short borrow drag.
    assert (res_2x["returns"][2] + res_2x["commission_slip_cost_daily"][2]) == pytest.approx(
        -2.0 * expected_borrow_d1, abs=1e-13
    )

    # all_perp_3.7pct_drag: longs pay 20 bps RT (10 bps/side) + 3.7%/yr drag
    fc_long = np.array([[10.0], [10.0], [10.0], [10.0], [10.0]])
    res_spot = cfp.simulate_candidate_f_portfolio(
        arr_flat, fc_long, cfg_slps, arr_flat.dates[1],
        run_cfg=cfp.PortfolioRunConfig(cost_mult=1.0, all_perp_long_drag_ann=0.0),
        precomputed_idm=np.ones(5),
    )
    res_perp_long = cfp.simulate_candidate_f_portfolio(
        arr_flat, fc_long, cfg_slps, arr_flat.dates[1],
        run_cfg=cfp.PortfolioRunConfig(cost_mult=1.0, all_perp_long_drag_ann=0.037),
        precomputed_idm=np.ones(5),
    )
    assert res_spot["commission_slip_cost_daily"][0] == pytest.approx(0.25 * 5e-4, abs=1e-13)
    assert res_perp_long["commission_slip_cost_daily"][0] == pytest.approx(0.25 * 10e-4, abs=1e-13)
    expected_long_drag = 0.25 * (0.037 / BARS_PER_YEAR)
    assert res_perp_long["returns"][0] == pytest.approx(-(0.25 * 10e-4 + expected_long_drag), abs=1e-13)
    assert (
        res_perp_long["returns"][1] + res_perp_long["commission_slip_cost_daily"][1]
    ) == pytest.approx(-expected_long_drag, abs=1e-13)


# ---------------------------------------------------------------------------
# Test 3: Cap invariants & post-buffer re-check
# ---------------------------------------------------------------------------


def test_cap_invariants_and_post_buffer_recheck():
    arrays, fc = _make_arrays(n_days=100, n_assets=8, seed=31, vol_ann=0.08)
    # Extreme forecasts push all caps simultaneously
    fc_big = np.sign(fc) * 20.0
    eval_start = arrays.dates[10]

    cfg_spot = CandidateFSignalConfig(
        policy_id="spot", arm="LONG_SPOT", tau=0.15, alphas=("trend",),
        use_fdm=False, use_g_vol=False, use_g_dd=False,
    )
    res_spot = cfp.simulate_candidate_f_portfolio(
        arrays, fc_big, cfg_spot, eval_start, run_cfg=cfp.PortfolioRunConfig()
    )
    w_spot = res_spot["weights"]
    assert np.all(w_spot >= -1e-9)
    assert np.all(w_spot <= 0.25 + 1e-9)
    assert np.all(np.abs(w_spot).sum(axis=1) <= 1.00 + 1e-9)

    cfg_slps = CandidateFSignalConfig(
        policy_id="slps", arm="SLPS", tau=0.20, alphas=("trend",),
        use_fdm=False, use_g_vol=False, use_g_dd=False,
    )
    res_slps = cfp.simulate_candidate_f_portfolio(
        arrays, fc_big, cfg_slps, eval_start, run_cfg=cfp.PortfolioRunConfig()
    )
    w_slps = res_slps["weights"]
    assert np.all(w_slps <= 0.25 + 1e-9)
    assert np.all(w_slps >= -0.20 - 1e-9)
    assert np.all(np.maximum(w_slps, 0.0).sum(axis=1) <= 0.80 + 1e-9)
    assert np.all(np.maximum(-w_slps, 0.0).sum(axis=1) <= 0.70 + 1e-9)
    assert np.all(np.abs(w_slps).sum(axis=1) <= 1.50 + 1e-9)

    # Constructed drift scenario: 4 long legs enter at +0.20 each (sum = 0.80 = SLPS long cap).
    # Asset 0 rallies +10% intraday on eval day 0, so w_curr[0] drifts above 0.20 ->
    # sum(w_curr) > 0.80, yet |0.20 - w_curr[i]| < 0.10 * w_curr[i] (inside buffer!).
    # Post-buffer re-check MUST force sleeve rebalance back to sum_long <= 0.80.
    n_days, n_assets = 5, 4
    dates = [str(d.date()) for d in pd.date_range("2020-01-01", periods=n_days, freq="B")]
    open_px = np.full((n_days, n_assets), 100.0)
    close_px = np.full((n_days, n_assets), 100.0)
    # Day 1 (eval day 0): asset 0 rises +10% intraday and holds at 110.0 into next open
    # -> drifted weight ~ 0.2157 > 0.20, sum ~ 0.8039 > 0.80
    close_px[1:, 0] = 110.0
    open_px[2:, 0] = 110.0
    arr_drift = cfp.PortfolioArrays(
        dates=dates,
        symbols=["A0", "A1", "A2", "A3"],
        open_px=open_px,
        close_px=close_px,
        log_ret=np.zeros((n_days, n_assets)),
        sigma=np.full((n_days, n_assets), 0.05 / math.sqrt(BARS_PER_YEAR)),
        sigma_ann=np.full((n_days, n_assets), 0.05),
        g_vol_star=np.ones((n_days, n_assets)),
        asset_ready=np.ones((n_days, n_assets), dtype=bool),
        funding_sum=np.zeros((n_days, n_assets)),
        has_real_funding_8h=np.zeros((n_days, n_assets), dtype=bool),
        is_macro=np.array([True] * n_assets),
    )
    fc_drift = np.full((n_days, n_assets), 20.0)
    res_drift = cfp.simulate_candidate_f_portfolio(
        arr_drift, fc_drift, cfg_slps, dates[1],
        run_cfg=cfp.PortfolioRunConfig(buffer_frac=0.10, min_trade_weight=0.01, cost_mult=0.0),
        precomputed_idm=np.ones(n_days),
    )
    # Day 0 decision (index 0): 4 * 0.20 = 0.80
    np.testing.assert_allclose(res_drift["weights"][0], [0.20, 0.20, 0.20, 0.20], atol=1e-12)
    # Day 1 decision (index 1): post-buffer re-check forced sleeve rebalance to [0.20]*4
    np.testing.assert_allclose(res_drift["weights"][1], [0.20, 0.20, 0.20, 0.20], atol=1e-12)
    assert res_drift["turnover_daily"][1] > 0.0


# ---------------------------------------------------------------------------
# Test 4: g_dd* profitable short vs losing short
# ---------------------------------------------------------------------------


def test_g_dd_star_profitable_short_vs_losing_short():
    # Single asset, SLPS, tau=0.20, sigma_ann=0.40, fc=-10 -> base weight (no g_dd) = -0.50 -> capped -0.20.
    # Use sigma_ann=1.50 so raw weight stays inside (-0.20, 0) and directly reveals g_dd* scaling!
    n_days = 6
    dates = [str(d.date()) for d in pd.date_range("2020-01-01", periods=n_days, freq="B")]
    sig_ann = 1.50
    base_w = -0.20 / sig_ann  # -0.133333..., strictly inside [-0.20, 0]

    def _run_scenario(day1_mult: float) -> dict:
        op = np.full((n_days, 1), 100.0)
        cl = np.full((n_days, 1), 100.0)
        cl[1] = 100.0 * day1_mult
        op[2:] = cl[1]
        cl[2:] = cl[1]
        arr = cfp.PortfolioArrays(
            dates=dates, symbols=["S0"], open_px=op, close_px=cl,
            log_ret=np.zeros((n_days, 1)),
            sigma=np.full((n_days, 1), sig_ann / math.sqrt(BARS_PER_YEAR)),
            sigma_ann=np.full((n_days, 1), sig_ann),
            g_vol_star=np.ones((n_days, 1)),
            asset_ready=np.ones((n_days, 1), dtype=bool),
            funding_sum=np.zeros((n_days, 1)),
            has_real_funding_8h=np.zeros((n_days, 1), dtype=bool),
            is_macro=np.array([True]),
        )
        cfg = CandidateFSignalConfig(
            policy_id="gdd", arm="SLPS", tau=0.20, alphas=("trend",),
            use_fdm=False, use_g_vol=False, use_g_dd=True,
        )
        fc = np.full((n_days, 1), -10.0)
        return cfp.simulate_candidate_f_portfolio(
            arr, fc, cfg, dates[1],
            run_cfg=cfp.PortfolioRunConfig(buffer_frac=0.0, min_trade_weight=0.0, cost_mult=0.0),
            precomputed_idm=np.ones(n_days),
        )

    res_neutral = _run_scenario(1.0)
    res_profit = _run_scenario(0.50)  # Asset drops -50% while SHORT -> positive strategy P&L!
    res_loss = _run_scenario(2.00)    # Asset jumps +100% while SHORT -> negative strategy P&L!

    # Day 0: pre-eval pnl_hist is all 0.0 -> g_dd* == 1.0 identically
    assert res_neutral["weights"][0, 0] == pytest.approx(base_w, abs=1e-12)
    # Day 1 decision (eval_i=1, close t=1) uses s = t-64..t-1 = {0} -> still 0.0 per §8.2
    assert res_profit["weights"][1, 0] == pytest.approx(base_w, abs=1e-12)
    # Day 2 decision (eval_i=2, close t=2) includes day-1 strategy P&L (pnl_hist[1]):
    # Profitable short -> positive strategy P&L -> g_dd* > 1.0 (NOT damped!)
    assert res_profit["weights"][2, 0] < base_w
    g_dd_profit = res_profit["weights"][2, 0] / base_w
    assert g_dd_profit > 1.0
    assert g_dd_profit <= 1.0 / G_DD_NEUTRAL + 1e-9
    # Losing short -> negative strategy P&L -> g_dd* < 1.0 (damped toward 0.5777!)
    assert res_loss["weights"][2, 0] > base_w
    g_dd_loss = res_loss["weights"][2, 0] / base_w
    assert g_dd_loss < 1.0
    assert g_dd_loss >= 0.50 / G_DD_NEUTRAL - 1e-9


# ---------------------------------------------------------------------------
# Test 5: Crypto funding credit gating & macro short borrow
# ---------------------------------------------------------------------------


def test_crypto_funding_credit_gating():
    n_days, n_assets = 5, 3
    dates = [str(d.date()) for d in pd.date_range("2020-01-01", periods=n_days, freq="B")]
    # Symbols: C_REAL (crypto, real funding), C_FAKE (crypto, no real funding), M_ETF (macro)
    funding_sum = np.full((n_days, n_assets), 0.005, dtype=np.float64)
    has_real = np.array(
        [[True, False, True]] * n_days, dtype=bool
    )
    arr = cfp.PortfolioArrays(
        dates=dates,
        symbols=["C_REAL", "C_FAKE", "M_ETF"],
        open_px=np.full((n_days, n_assets), 100.0),
        close_px=np.full((n_days, n_assets), 100.0),
        log_ret=np.zeros((n_days, n_assets)),
        sigma=np.full((n_days, n_assets), 0.20 / math.sqrt(BARS_PER_YEAR)),
        sigma_ann=np.full((n_days, n_assets), 0.20),
        g_vol_star=np.ones((n_days, n_assets)),
        asset_ready=np.ones((n_days, n_assets), dtype=bool),
        funding_sum=funding_sum,
        has_real_funding_8h=has_real,
        is_macro=np.array([False, False, True]),
    )
    fc = np.full((n_days, n_assets), -20.0)
    cfg = CandidateFSignalConfig(
        policy_id="fund", arm="SLPS", tau=0.20, alphas=("trend",),
        use_fdm=False, use_g_vol=False, use_g_dd=False,
    )
    res = cfp.simulate_candidate_f_portfolio(
        arr, fc, cfg, dates[1],
        run_cfg=cfp.PortfolioRunConfig(cost_mult=1.0),
        precomputed_idm=np.ones(n_days),
    )
    # Day 1 (eval_i == 1): no trades, flat prices -> pure funding/borrow!
    w1 = res["weights"][1]
    assert np.all(w1 < 0.0)
    pnl1 = res["per_asset_pnl"][1]
    # C_REAL receives +|w| * 0.005
    assert pnl1[0] == pytest.approx(abs(w1[0]) * 0.005, abs=1e-13)
    # C_FAKE has has_real_funding_8h == False -> 0.0 credit!
    assert pnl1[1] == pytest.approx(0.0, abs=1e-13)
    # M_ETF is macro -> NEVER receives funding credit, ALWAYS pays 2%/yr borrow drag
    assert pnl1[2] == pytest.approx(-abs(w1[2]) * (0.02 / BARS_PER_YEAR), abs=1e-13)


# ---------------------------------------------------------------------------
# Test 6: SLPS margin breach & liquidation monitor
# ---------------------------------------------------------------------------


def test_slps_margin_breach_and_liquidation_monitor():
    def _run_shock(shock_mult: float) -> dict:
        n_days, n_assets = 5, 4
        dates = [str(d.date()) for d in pd.date_range("2020-01-01", periods=n_days, freq="B")]
        op = np.full((n_days, n_assets), 100.0)
        cl = np.full((n_days, n_assets), 100.0)
        # Eval day 0 (index 1): intraday jump hits shorted sleeve
        cl[1] = 100.0 * shock_mult
        op[2:] = cl[1]
        cl[2:] = cl[1]
        arr = cfp.PortfolioArrays(
            dates=dates,
            symbols=["S0", "S1", "S2", "S3"],
            open_px=op,
            close_px=cl,
            log_ret=np.zeros((n_days, n_assets)),
            sigma=np.full((n_days, n_assets), 0.05 / math.sqrt(BARS_PER_YEAR)),
            sigma_ann=np.full((n_days, n_assets), 0.05),
            g_vol_star=np.ones((n_days, n_assets)),
            asset_ready=np.ones((n_days, n_assets), dtype=bool),
            funding_sum=np.zeros((n_days, n_assets)),
            has_real_funding_8h=np.zeros((n_days, n_assets), dtype=bool),
            is_macro=np.array([True] * n_assets),
        )
        fc = np.full((n_days, n_assets), -20.0)
        cfg = CandidateFSignalConfig(
            policy_id="shock", arm="SLPS", tau=0.20, alphas=("trend",),
            use_fdm=False, use_g_vol=False, use_g_dd=False,
        )
        return cfp.simulate_candidate_f_portfolio(
            arr, fc, cfg, dates[1],
            run_cfg=cfp.PortfolioRunConfig(cost_mult=0.0),
            precomputed_idm=np.ones(n_days),
        )

    # -12% single-day short-sleeve loss: 0.70 * (12/70) = 0.12
    loss_12_pct = 0.12
    res_breach = _run_shock(1.0 + loss_12_pct / 0.70)
    assert res_breach["margin_breach_events"] == 1
    assert res_breach["liquidation_events"] == 0
    expected_cap = 3.5 * (0.20 - loss_12_pct)
    short_exposure_next = float(-res_breach["weights"][1].sum())
    assert short_exposure_next <= expected_cap + 1e-9
    assert short_exposure_next == pytest.approx(expected_cap, abs=1e-9)

    # -22% single-day short-sleeve loss
    res_liq = _run_shock(1.0 + 0.22 / 0.70)
    assert res_liq["liquidation_events"] >= 1
    assert float(-res_liq["weights"][1].sum()) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Test 7: Future perturbation causality invariance
# ---------------------------------------------------------------------------


def test_future_perturbation_causality_invariance():
    arrays, fc = _make_arrays(n_days=220, n_assets=6, seed=71, is_macro=[True, True, True, False, False, False])
    eval_start_idx = 20
    eval_start = arrays.dates[eval_start_idx]
    t_cut = 150
    cut_eval_i = t_cut - eval_start_idx  # last completed bar at close t_cut

    open_p = arrays.open_px.copy()
    close_p = arrays.close_px.copy()
    log_ret_p = arrays.log_ret.copy()
    fund_p = arrays.funding_sum.copy()
    fc_p = fc.copy()

    open_p[t_cut + 1 :] *= 3.7
    close_p[t_cut + 1 :] *= 4.1
    log_ret_p[t_cut + 1 :] = 0.15
    fund_p[t_cut + 1 :] = -0.05
    fc_p[t_cut + 1 :] *= -1.0

    arrays_p = cfp.PortfolioArrays(
        dates=arrays.dates,
        symbols=arrays.symbols,
        open_px=open_p,
        close_px=close_p,
        log_ret=log_ret_p,
        sigma=arrays.sigma,
        sigma_ann=arrays.sigma_ann,
        g_vol_star=arrays.g_vol_star,
        asset_ready=arrays.asset_ready,
        funding_sum=fund_p,
        has_real_funding_8h=arrays.has_real_funding_8h,
        is_macro=arrays.is_macro,
    )
    cfg = CandidateFSignalConfig(
        policy_id="causal", arm="SLPS", tau=0.20, alphas=("trend",),
        use_fdm=False, use_g_vol=True, use_g_dd=True,
    )
    res0 = cfp.simulate_candidate_f_portfolio(arrays, fc, cfg, eval_start)
    res1 = cfp.simulate_candidate_f_portfolio(arrays_p, fc_p, cfg, eval_start)

    np.testing.assert_array_equal(res0["idm"][: cut_eval_i + 1], res1["idm"][: cut_eval_i + 1])
    np.testing.assert_array_equal(res0["returns"][: cut_eval_i + 1], res1["returns"][: cut_eval_i + 1])
    np.testing.assert_array_equal(res0["per_asset_pnl"][: cut_eval_i + 1], res1["per_asset_pnl"][: cut_eval_i + 1])
    # Include the decision vector formed at close t_cut (executed at open t_cut + 1)
    np.testing.assert_array_equal(res0["weights"][: cut_eval_i + 2], res1["weights"][: cut_eval_i + 2])


# ---------------------------------------------------------------------------
# Test 8: EQW B&H monthly open rebalance control
# ---------------------------------------------------------------------------


def test_eqw_bh_monthly_open_rebalance():
    # Build 2020-01-01 through 2020-04-30 business days; eval starts 2020-02-03 (first session of Feb).
    # Asset 2 becomes ready mid-February (2020-02-14); it MUST NOT join until 2020-03-02 open!
    dates = [str(d.date()) for d in pd.date_range("2020-01-01", "2020-04-30", freq="B")]
    n_days, n_assets = len(dates), 3
    asset_ready = np.ones((n_days, n_assets), dtype=bool)
    feb_mid_idx = dates.index("2020-02-14")
    asset_ready[:feb_mid_idx, 2] = False

    arr = cfp.PortfolioArrays(
        dates=dates,
        symbols=["E0", "E1", "E2"],
        open_px=np.full((n_days, n_assets), 100.0),
        close_px=np.full((n_days, n_assets), 100.0),
        log_ret=np.zeros((n_days, n_assets)),
        sigma=np.full((n_days, n_assets), 0.01),
        sigma_ann=np.full((n_days, n_assets), 0.16),
        g_vol_star=np.ones((n_days, n_assets)),
        asset_ready=asset_ready,
        funding_sum=np.zeros((n_days, n_assets)),
        has_real_funding_8h=np.zeros((n_days, n_assets), dtype=bool),
        is_macro=np.array([True, True, True]),
    )
    res = cfp.run_eqw_bh_control(arr, eval_start_date="2020-02-03", rt_bps=10.0)
    assert res["rebalance_dates"] == ["2020-02-03", "2020-03-02", "2020-04-01"]

    eval_dates = res["dates"]
    idx_feb = eval_dates.index("2020-02-03")
    idx_feb_mid = eval_dates.index("2020-02-14")
    idx_feb_end = eval_dates.index("2020-02-28")
    idx_mar = eval_dates.index("2020-03-02")
    idx_apr = eval_dates.index("2020-04-01")

    # Feb: only E0 & E1 held (drifted by 5 bps entry cost -> 0.5 / 0.9995);
    # E2 stays 0.0 even after becoming ready mid-Feb
    w_feb_drifted = 0.5 / (1.0 - 5e-4)
    np.testing.assert_allclose(res["weights"][idx_feb], [0.5, 0.5, 0.0], atol=1e-12)
    np.testing.assert_allclose(res["weights"][idx_feb_mid], [w_feb_drifted, w_feb_drifted, 0.0], atol=1e-12)
    np.testing.assert_allclose(res["weights"][idx_feb_end], [w_feb_drifted, w_feb_drifted, 0.0], atol=1e-12)
    # Mar 2 open: E2 joins at 1/3 each
    np.testing.assert_allclose(res["weights"][idx_mar], [1 / 3, 1 / 3, 1 / 3], atol=1e-12)

    # 10 bps RT = 5 bps/side deducted on rebalance days only, 0% cash yield on flat days
    assert res["commission_slip_cost_daily"][idx_feb] == pytest.approx(1.0 * 5e-4, abs=1e-13)
    assert res["returns"][idx_feb] == pytest.approx(-5e-4, abs=1e-13)
    expected_mar_turn = abs(1 / 3 - w_feb_drifted) * 2.0 + abs(1 / 3 - 0.0)
    assert res["commission_slip_cost_daily"][idx_mar] == pytest.approx(expected_mar_turn * 5e-4, abs=1e-13)
    # Non-rebalance days have 0 cost and 0 return (0% cash yield)
    non_rebal = [i for i in range(len(eval_dates)) if i not in (idx_feb, idx_mar, idx_apr)]
    assert np.all(res["commission_slip_cost_daily"][non_rebal] == 0.0)
    assert np.all(res["returns"][non_rebal] == 0.0)


# ---------------------------------------------------------------------------
# Test 9: Joint circular-shift null clamping, determinism, turnover parity & speed
# ---------------------------------------------------------------------------


def test_joint_circular_shift_null_clamping_and_determinism():
    # Direct test of short-span R_i clamping (L_i = 300, k = 200) and L_i < 253 zeroing
    t_eval = 500
    eval_start_idx = 20
    t_len = eval_start_idx + t_eval
    fc_syn = np.arange(t_len * 3, dtype=np.float64).reshape(t_len, 3)
    ready_syn = np.ones((t_len, 3), dtype=bool)
    # Asset 1 ready only for last 300 eval bars (L_1 = 300)
    ready_syn[eval_start_idx : t_len - 300, 1] = False
    # Asset 2 ready only for last 252 eval bars (L_2 = 252 < 253 -> zeroed!)
    ready_syn[eval_start_idx : t_len - 252, 2] = False

    shifted, zeroed = cfp.build_shifted_fc_smooth(fc_syn, ready_syn, eval_start_idx, k=200)
    assert zeroed == [2]
    # Warmup rows preserved untouched
    np.testing.assert_array_equal(shifted[:eval_start_idx], fc_syn[:eval_start_idx])
    # Asset 0 full-span rotation by k=200
    r0 = np.arange(eval_start_idx, t_len)
    np.testing.assert_array_equal(shifted[r0, 0], fc_syn[r0[(np.arange(t_eval) - 200) % t_eval], 0])
    # Asset 1 short-span clamp: k_1 = 126 + ((200 - 126) % (300 - 251)) = 126 + (74 % 49) = 151
    expected_k1 = 126 + ((200 - 126) % (300 - 251))
    assert expected_k1 == 151
    r1 = np.arange(t_len - 300, t_len)
    assert np.all(np.isnan(shifted[eval_start_idx : t_len - 300, 1]))
    np.testing.assert_array_equal(shifted[r1, 1], fc_syn[r1[(np.arange(300) - expected_k1) % 300], 1])
    # Asset 2 zeroed where ready and NaN before entry
    assert np.all(np.isnan(shifted[eval_start_idx : t_len - 252, 2]))
    assert np.all(shifted[t_len - 252 :, 2] == 0.0)

    # T_eval < 253 raises ValueError
    with pytest.raises(ValueError):
        cfp.build_shifted_fc_smooth(fc_syn[: eval_start_idx + 252], ready_syn[: eval_start_idx + 252], eval_start_idx, k=126)

    # Determinism across seeds 42..46 + turnover parity
    arrays, fc = _make_arrays(n_days=600, n_assets=8, seed=91)
    asset_ready = arrays.asset_ready.copy()
    asset_ready[:450, 7] = False  # Only 150 eval bars left for asset 7 -> zeroed!
    arrays_short = cfp.PortfolioArrays(
        dates=arrays.dates,
        symbols=arrays.symbols,
        open_px=arrays.open_px,
        close_px=arrays.close_px,
        log_ret=arrays.log_ret,
        sigma=arrays.sigma,
        sigma_ann=arrays.sigma_ann,
        g_vol_star=arrays.g_vol_star,
        asset_ready=asset_ready,
        funding_sum=arrays.funding_sum,
        has_real_funding_8h=arrays.has_real_funding_8h,
        is_macro=arrays.is_macro,
    )
    cfg = CandidateFSignalConfig(
        policy_id="null_test", arm="SLPS", tau=0.20, alphas=("trend",),
        use_fdm=False, use_g_vol=True, use_g_dd=True,
    )
    eval_start = arrays.dates[40]
    res_a = cfp.run_joint_circular_shift_null(
        arrays_short, fc, cfg, eval_start, n_seeds=5, seed_start=42
    )
    res_b = cfp.run_joint_circular_shift_null(
        arrays_short, fc, cfg, eval_start, n_seeds=5, seed_start=42
    )
    np.testing.assert_array_equal(res_a["sharpes"], res_b["sharpes"])
    np.testing.assert_array_equal(res_a["seed_offsets"], res_b["seed_offsets"])
    assert res_a["zeroed_short_span_symbols"] == ["A7"]
    expected_ratio = float(np.median(res_a["null_turnovers"]) / res_a["real_turnover"])
    assert res_a["turnover_parity_ratio"] == pytest.approx(expected_ratio, rel=1e-12)
    assert res_a["turnover_parity_flagged"] is (expected_ratio < 0.80 or expected_ratio > 1.25)

    res_20 = cfp.run_joint_circular_shift_null(
        arrays_short, fc, cfg, eval_start, n_seeds=20, seed_start=42
    )
    assert res_20["sharpes"].shape == (20,)

    # Secondary independent null sanity
    res_ind = cfp.run_independent_circular_shift_null(
        arrays_short, fc, cfg, eval_start, n_seeds=3, seed_start=42
    )
    assert res_ind["seed_offsets"].shape == (3, 8)
    assert res_ind["sharpes"].shape == (3,)


# ---------------------------------------------------------------------------
# Test 10: Strict two-stage causal next_open (H1: crypto 00:00 UTC -> ETF 09:30 ET)
# ---------------------------------------------------------------------------


def test_two_stage_causal_next_open_crypto_independent_of_future_etf_open():
    # Thu 2020-01-02 (t=0), Fri 2020-01-03 (t=1), Mon 2020-01-06 (t=2).
    # Held long SPY (macro) and BTC (crypto) entering Friday close;
    # at Friday close target BTC = -0.20 (rebalance at Monday 00:00 UTC open).
    # Perturbing Monday SPY 09:30 ET open (100 -> 110) must NOT change Stage-1 BTC.
    dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    symbols = ["SPY", "BTC"]
    is_macro = np.array([True, False], dtype=bool)
    n_days, n_assets = len(dates), len(symbols)

    def _build(spy_open_mon: float) -> cfp.PortfolioArrays:
        op = np.full((n_days, n_assets), 100.0, dtype=np.float64)
        cl = np.full((n_days, n_assets), 100.0, dtype=np.float64)
        op[2, 0] = spy_open_mon  # Monday SPY open: 100.0 vs 110.0
        cl[2, 0] = 110.0         # Monday SPY close fixed
        cl[2, 1] = 105.0         # Monday BTC close moved so intraday P&L reveals notional
        return cfp.PortfolioArrays(
            dates=dates,
            symbols=symbols,
            open_px=op,
            close_px=cl,
            log_ret=np.zeros((n_days, n_assets), dtype=np.float64),
            sigma=np.full((n_days, n_assets), 0.20 / math.sqrt(BARS_PER_YEAR)),
            sigma_ann=np.full((n_days, n_assets), 0.20),
            g_vol_star=np.ones((n_days, n_assets), dtype=np.float64),
            asset_ready=np.ones((n_days, n_assets), dtype=bool),
            funding_sum=np.zeros((n_days, n_assets), dtype=np.float64),
            has_real_funding_8h=np.zeros((n_days, n_assets), dtype=bool),
            is_macro=is_macro,
        )

    # SLPS, tau=0.20, n_ready=2, idm=1.0, sigma_ann=0.20 -> w_raw = fc / 20.
    # fc=+4.0 -> +0.20; fc=-4.0 -> -0.20.
    fc = np.array(
        [
            [4.0, 4.0],    # Thu close -> hold SPY +0.20, BTC +0.20 on Fri
            [4.0, -4.0],   # Fri close -> keep SPY +0.20 (no trade), flip BTC -> -0.20 on Mon
            [4.0, -4.0],
        ],
        dtype=np.float64,
    )
    cfg = CandidateFSignalConfig(
        policy_id="h1_crypto", arm="SLPS", tau=0.20, alphas=("trend",),
        use_fdm=False, use_g_vol=False, use_g_dd=False,
    )

    # Zero-cost check: Friday close equity is exactly 1.0, BTC flat -> exact 0.20 short notional
    arr_100 = _build(100.0)
    arr_110 = _build(110.0)
    z0 = cfp.simulate_candidate_f_portfolio(
        arr_100, fc, cfg, "2020-01-03",
        run_cfg=cfp.PortfolioRunConfig(execution_mode="next_open", cost_mult=0.0),
        precomputed_idm=np.ones(n_days),
    )
    z1 = cfp.simulate_candidate_f_portfolio(
        arr_110, fc, cfg, "2020-01-03",
        run_cfg=cfp.PortfolioRunConfig(execution_mode="next_open", cost_mult=0.0),
        precomputed_idm=np.ones(n_days),
    )
    assert z0["caps_invariants_ok"] is True
    assert z1["caps_invariants_ok"] is True
    # BTC Monday intraday move is +5% (100 -> 105) with Friday close equity == 1.0 and BTC flat
    btc_notional_z0 = abs(float(z0["per_asset_pnl"][1, 1])) / 0.05
    btc_notional_z1 = abs(float(z1["per_asset_pnl"][1, 1])) / 0.05
    assert btc_notional_z0 == pytest.approx(0.20, abs=1e-14)
    assert btc_notional_z0 == btc_notional_z1
    assert z0["per_asset_pnl"][1, 1] == z1["per_asset_pnl"][1, 1]
    assert z0["turnover_daily"][1] == z1["turnover_daily"][1]
    assert z0["turnover_daily"][1] == pytest.approx(0.40, abs=1e-14)
    assert z0["commission_slip_cost_daily"][1] == z1["commission_slip_cost_daily"][1]
    assert float(np.max(np.abs(z0["per_asset_pnl"].sum(axis=1) - z0["returns"]))) < 1e-12
    assert float(np.max(np.abs(z1["per_asset_pnl"].sum(axis=1) - z1["returns"]))) < 1e-12

    # Non-zero cost check (SPY held, no Stage-2 trade): Monday cost/turnover are
    # purely Stage-1 crypto and must remain bit-for-bit identical.
    r0 = cfp.simulate_candidate_f_portfolio(
        arr_100, fc, cfg, "2020-01-03",
        run_cfg=cfp.PortfolioRunConfig(execution_mode="next_open", cost_mult=1.0),
        precomputed_idm=np.ones(n_days),
    )
    r1 = cfp.simulate_candidate_f_portfolio(
        arr_110, fc, cfg, "2020-01-03",
        run_cfg=cfp.PortfolioRunConfig(execution_mode="next_open", cost_mult=1.0),
        precomputed_idm=np.ones(n_days),
    )
    # Recover Monday BTC short notional: pnl_btc = -notional/E_fri * 0.05 - cost_s1
    # (BTC flat Thu/Fri so e_s1_ratio == 1.0 and cost_s1 is exact).
    btc_cost_mon_0 = float(r0["commission_slip_cost_daily"][1])
    btc_cost_mon_1 = float(r1["commission_slip_cost_daily"][1])
    assert btc_cost_mon_0 > 0.0
    assert btc_cost_mon_0 == btc_cost_mon_1
    assert r0["turnover_daily"][1] > 0.0
    assert r0["turnover_daily"][1] == r1["turnover_daily"][1]
    assert r0["per_asset_pnl"][1, 1] == r1["per_asset_pnl"][1, 1]
    e_fri = float(r0["equity"][0])
    btc_short_notional_0 = (-(float(r0["per_asset_pnl"][1, 1]) + btc_cost_mon_0)) * e_fri / 0.05
    btc_short_notional_1 = (-(float(r1["per_asset_pnl"][1, 1]) + btc_cost_mon_1)) * e_fri / 0.05
    assert btc_short_notional_0 == btc_short_notional_1
    assert btc_short_notional_0 == pytest.approx(0.20 * e_fri, abs=1e-14)
    assert float(np.max(np.abs(r0["per_asset_pnl"].sum(axis=1) - r0["returns"]))) < 1e-12
    assert float(np.max(np.abs(r1["per_asset_pnl"].sum(axis=1) - r1["returns"]))) < 1e-12

    # Active Stage-2 SPY rebalance confirms the Monday SPY open perturbation moves
    # Stage-2 SPY P&L while Stage-1 BTC P&L remains bit-for-bit identical.
    fc_both = np.array([[4.0, 4.0], [-4.0, -4.0], [-4.0, -4.0]], dtype=np.float64)
    b0 = cfp.simulate_candidate_f_portfolio(
        arr_100, fc_both, cfg, "2020-01-03",
        run_cfg=cfp.PortfolioRunConfig(execution_mode="next_open", cost_mult=1.0),
        precomputed_idm=np.ones(n_days),
    )
    b1 = cfp.simulate_candidate_f_portfolio(
        arr_110, fc_both, cfg, "2020-01-03",
        run_cfg=cfp.PortfolioRunConfig(execution_mode="next_open", cost_mult=1.0),
        precomputed_idm=np.ones(n_days),
    )
    assert b0["per_asset_pnl"][1, 1] == b1["per_asset_pnl"][1, 1]
    assert b0["per_asset_pnl"][1, 1] == r0["per_asset_pnl"][1, 1]
    assert b0["per_asset_pnl"][1, 0] != b1["per_asset_pnl"][1, 0]
    assert float(np.max(np.abs(b0["per_asset_pnl"].sum(axis=1) - b0["returns"]))) < 1e-12
    assert float(np.max(np.abs(b1["per_asset_pnl"].sum(axis=1) - b1["returns"]))) < 1e-12


def test_two_stage_causal_next_open_etf_independent_of_future_crypto_close():
    # Perturbing Monday BTC close (C_{BTC,t+1}: 100 -> 125) must NOT affect
    # Monday SPY Stage-2 open sizing, units, cost, turnover, or SPY per_asset_pnl.
    dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    symbols = ["SPY", "BTC"]
    is_macro = np.array([True, False], dtype=bool)
    n_days, n_assets = len(dates), len(symbols)

    def _build(btc_close_mon: float) -> cfp.PortfolioArrays:
        op = np.full((n_days, n_assets), 100.0, dtype=np.float64)
        cl = np.full((n_days, n_assets), 100.0, dtype=np.float64)
        op[2, 0] = 102.0          # Monday SPY open fixed
        cl[2, 0] = 106.0          # Monday SPY close fixed (intraday move != 0)
        op[2, 1] = 101.0          # Monday BTC open fixed
        cl[2, 1] = btc_close_mon  # Monday BTC close perturbed: 100 vs 125
        return cfp.PortfolioArrays(
            dates=dates,
            symbols=symbols,
            open_px=op,
            close_px=cl,
            log_ret=np.zeros((n_days, n_assets), dtype=np.float64),
            sigma=np.full((n_days, n_assets), 0.20 / math.sqrt(BARS_PER_YEAR)),
            sigma_ann=np.full((n_days, n_assets), 0.20),
            g_vol_star=np.ones((n_days, n_assets), dtype=np.float64),
            asset_ready=np.ones((n_days, n_assets), dtype=bool),
            funding_sum=np.zeros((n_days, n_assets), dtype=np.float64),
            has_real_funding_8h=np.zeros((n_days, n_assets), dtype=bool),
            is_macro=is_macro,
        )

    fc = np.array(
        [
            [4.0, 4.0],    # Thu close -> hold SPY +0.20, BTC +0.20 on Fri
            [-4.0, -4.0],  # Fri close -> flip both SPY and BTC to -0.20 on Mon
            [-4.0, -4.0],
        ],
        dtype=np.float64,
    )
    cfg = CandidateFSignalConfig(
        policy_id="h1_etf", arm="SLPS", tau=0.20, alphas=("trend",),
        use_fdm=False, use_g_vol=False, use_g_dd=False,
    )
    r0 = cfp.simulate_candidate_f_portfolio(
        _build(100.0), fc, cfg, "2020-01-03",
        run_cfg=cfp.PortfolioRunConfig(execution_mode="next_open", cost_mult=1.0),
        precomputed_idm=np.ones(n_days),
    )
    r1 = cfp.simulate_candidate_f_portfolio(
        _build(125.0), fc, cfg, "2020-01-03",
        run_cfg=cfp.PortfolioRunConfig(execution_mode="next_open", cost_mult=1.0),
        precomputed_idm=np.ones(n_days),
    )
    assert r0["caps_invariants_ok"] is True
    assert r1["caps_invariants_ok"] is True
    # SPY Monday P&L, combined open-stage cost/turnover, and Monday target weights are bit-for-bit identical
    assert r0["per_asset_pnl"][1, 0] == r1["per_asset_pnl"][1, 0]
    assert r0["commission_slip_cost_daily"][1] == r1["commission_slip_cost_daily"][1]
    assert r0["turnover_daily"][1] == r1["turnover_daily"][1]
    np.testing.assert_array_equal(r0["weights"][1], r1["weights"][1])
    # Sanity: BTC Monday P&L actually changed
    assert r0["per_asset_pnl"][1, 1] != r1["per_asset_pnl"][1, 1]
    assert float(np.max(np.abs(r0["per_asset_pnl"].sum(axis=1) - r0["returns"]))) < 1e-12
    assert float(np.max(np.abs(r1["per_asset_pnl"].sum(axis=1) - r1["returns"]))) < 1e-12


def test_eqw_bh_two_stage_causal_next_open():
    # Monthly rebalance crossing Fri 2020-01-31 -> Mon 2020-02-03 with mixed macro (SPY)
    # and crypto (BTC). Start in Dec 2019 so the Jan rebalance enters both positions before Feb.
    dates = ["2019-12-31", "2020-01-02", "2020-01-30", "2020-01-31", "2020-02-03"]
    symbols = ["SPY", "BTC"]
    is_macro = np.array([True, False], dtype=bool)
    n_days, n_assets = len(dates), len(symbols)

    def _build(spy_open_feb: float) -> cfp.PortfolioArrays:
        op = np.full((n_days, n_assets), 100.0, dtype=np.float64)
        cl = np.full((n_days, n_assets), 100.0, dtype=np.float64)
        # Drift BTC up at Jan 31 close so Feb 3 rebalance has non-zero Stage-1 crypto trade
        cl[3, 1] = 110.0
        op[4, 1] = 112.0
        cl[4, 1] = 115.0
        op[4, 0] = spy_open_feb  # Perturbed Monday SPY open: 100 vs 110
        cl[4, 0] = 105.0
        return cfp.PortfolioArrays(
            dates=dates,
            symbols=symbols,
            open_px=op,
            close_px=cl,
            log_ret=np.zeros((n_days, n_assets), dtype=np.float64),
            sigma=np.full((n_days, n_assets), 0.01),
            sigma_ann=np.full((n_days, n_assets), 0.16),
            g_vol_star=np.ones((n_days, n_assets), dtype=np.float64),
            asset_ready=np.ones((n_days, n_assets), dtype=bool),
            funding_sum=np.zeros((n_days, n_assets), dtype=np.float64),
            has_real_funding_8h=np.zeros((n_days, n_assets), dtype=bool),
            is_macro=is_macro,
        )

    r0 = cfp.run_eqw_bh_control(_build(100.0), eval_start_date="2020-01-02", rt_bps=10.0)
    r1 = cfp.run_eqw_bh_control(_build(110.0), eval_start_date="2020-01-02", rt_bps=10.0)
    assert r0["rebalance_dates"] == ["2020-01-02", "2020-02-03"]
    feb_i = r0["dates"].index("2020-02-03")
    # BTC Stage-1 P&L on 2020-02-03 must be bit-for-bit identical across SPY open 100 vs 110
    assert r0["per_asset_pnl"][feb_i, 1] == r1["per_asset_pnl"][feb_i, 1]
    assert r0["per_asset_pnl"][feb_i, 0] != r1["per_asset_pnl"][feb_i, 0]
    assert r0["commission_slip_cost_daily"][feb_i] > 0.0
    assert float(np.max(np.abs(r0["per_asset_pnl"].sum(axis=1) - r0["returns"]))) < 1e-12
    assert float(np.max(np.abs(r1["per_asset_pnl"].sum(axis=1) - r1["returns"]))) < 1e-12


# ---------------------------------------------------------------------------
# Test 11: Incomplete crypto bucket defers rebalance & blocks pre-fill funding
# ---------------------------------------------------------------------------


def test_incomplete_crypto_bucket_blocks_rebalance_and_prefill_funding():
    # Thu 2020-01-02 (t=0), Fri 2020-01-03 (t=1), Mon 2020-01-06 (t=2), Tue 2020-01-07 (t=3).
    dates = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]
    syms = ["SPY", "BTC"]

    def _build_panel(*, include_first_open: bool) -> pl.DataFrame:
        rows = []
        for d in dates:
            # SPY (macro)
            rows.append(
                {
                    "symbol": "SPY",
                    "date": d,
                    "open": 100.0,
                    "close": 100.0,
                    "funding_sum": 0.0,
                    "has_real_funding_8h": False,
                    "is_macro": True,
                    "expected_days": 1,
                    "n_days_covered": 1,
                    "has_expected_first_open": True,
                }
            )
            # BTC (crypto)
            if d == "2020-01-06":
                rows.append(
                    {
                        "symbol": "BTC",
                        "date": d,
                        "open": 107.0,
                        "close": 107.0,
                        "funding_sum": 0.01,
                        "has_real_funding_8h": True,
                        "is_macro": False,
                        "expected_days": 3,
                        "n_days_covered": 2,
                        "has_expected_first_open": False,
                    }
                )
            elif d == "2020-01-07":
                rows.append(
                    {
                        "symbol": "BTC",
                        "date": d,
                        "open": 107.0,
                        "close": 107.0,
                        "funding_sum": 0.002,
                        "has_real_funding_8h": True,
                        "is_macro": False,
                        "expected_days": 1,
                        "n_days_covered": 1,
                        "has_expected_first_open": True,
                    }
                )
            else:
                rows.append(
                    {
                        "symbol": "BTC",
                        "date": d,
                        "open": 100.0,
                        "close": 100.0,
                        "funding_sum": 0.0,
                        "has_real_funding_8h": False,
                        "is_macro": False,
                        "expected_days": 1,
                        "n_days_covered": 1,
                        "has_expected_first_open": True,
                    }
                )
        df = pl.DataFrame(rows)
        if not include_first_open:
            df = df.drop("has_expected_first_open")
        return df

    base = {
        "dates": dates,
        "symbols": syms,
        "log_ret": pd.DataFrame(0.0, index=dates, columns=syms),
        "sigma": pd.DataFrame(0.20 / math.sqrt(BARS_PER_YEAR), index=dates, columns=syms),
        "sigma_ann": pd.DataFrame(0.20, index=dates, columns=syms),
        "g_vol_star": pd.DataFrame(1.0, index=dates, columns=syms),
        "asset_ready": pd.DataFrame(True, index=dates, columns=syms),
    }

    # SLPS, tau=0.20, n_ready=2, idm=1.0, sigma_ann=0.20 -> fc=-10.0 hits single_short_cap -0.20
    fc = np.array(
        [
            [0.0, 0.0],    # Thu close -> flat on Fri
            [0.0, -10.0],  # Fri close -> target BTC -0.20 on Mon (deferred!)
            [0.0, -10.0],  # Mon close -> target BTC -0.20 on Tue (executed!)
            [0.0, -10.0],
        ],
        dtype=np.float64,
    )
    cfg = CandidateFSignalConfig(
        policy_id="h1_incomplete",
        arm="SLPS",
        tau=0.20,
        alphas=("trend",),
        use_fdm=False,
        use_g_vol=False,
        use_g_dd=False,
    )
    run_cfg = cfp.PortfolioRunConfig(
        execution_mode="next_open",
        cost_mult=0.0,
        buffer_frac=0.0,
        min_trade_weight=0.0,
    )

    for include_first_open in (True, False):
        arr = cfp.prepare_portfolio_arrays(_build_panel(include_first_open=include_first_open), base)
        assert arr.crypto_open_valid is not None
        assert bool(arr.crypto_open_valid[2, 1]) is False  # Mon BTC incomplete
        assert bool(arr.crypto_open_valid[3, 1]) is True   # Tue BTC complete
        assert bool(arr.crypto_open_valid[2, 0]) is True   # Mon SPY unaffected

        res = cfp.simulate_candidate_f_portfolio(
            arr,
            fc,
            cfg,
            eval_start_date="2020-01-03",
            run_cfg=run_cfg,
            precomputed_idm=np.ones(len(dates)),
        )
        mon_i = res["dates"].index("2020-01-06")
        tue_i = res["dates"].index("2020-01-07")
        # Monday: BTC short rebalance deferred -> zero P&L, zero pre-fill funding, zero return/turnover
        assert res["per_asset_pnl"][mon_i, 1] == 0.0
        assert res["returns"][mon_i] == 0.0
        assert res["turnover_daily"][mon_i] == 0.0
        # Tuesday: BTC executes short -0.20 and receives verified Tuesday funding only
        assert res["per_asset_pnl"][tue_i, 1] == pytest.approx(0.20 * 0.002, abs=1e-13)
        assert float(np.max(np.abs(res["per_asset_pnl"].sum(axis=1) - res["returns"]))) < 1e-12

    # EQW B&H crossing Fri 2020-01-31 -> Mon 2020-02-03 with incomplete Monday BTC bucket:
    # BTC rebalance is deferred while SPY still rebalances.
    eqw_dates = ["2020-01-30", "2020-01-31", "2020-02-03"]
    eqw_rows = []
    for d in eqw_dates:
        eqw_rows.append(
            {
                "symbol": "SPY",
                "date": d,
                "open": 100.0,
                "close": 100.0,
                "funding_sum": 0.0,
                "has_real_funding_8h": False,
                "is_macro": True,
                "expected_days": 1,
                "n_days_covered": 1,
                "has_expected_first_open": True,
            }
        )
        is_mon = d == "2020-02-03"
        eqw_rows.append(
            {
                "symbol": "BTC",
                "date": d,
                "open": 100.0,
                "close": 100.0,
                "funding_sum": 0.0,
                "has_real_funding_8h": False,
                "is_macro": False,
                "expected_days": 3 if is_mon else 1,
                "n_days_covered": 2 if is_mon else 1,
                "has_expected_first_open": not is_mon,
            }
        )
    eqw_base = {
        "dates": eqw_dates,
        "symbols": syms,
        "log_ret": pd.DataFrame(0.0, index=eqw_dates, columns=syms),
        "sigma": pd.DataFrame(0.01, index=eqw_dates, columns=syms),
        "sigma_ann": pd.DataFrame(0.16, index=eqw_dates, columns=syms),
        "g_vol_star": pd.DataFrame(1.0, index=eqw_dates, columns=syms),
        "asset_ready": pd.DataFrame(True, index=eqw_dates, columns=syms),
    }
    eqw_arr = cfp.prepare_portfolio_arrays(pl.DataFrame(eqw_rows), eqw_base)
    eqw_res = cfp.run_eqw_bh_control(eqw_arr, eval_start_date="2020-02-03", rt_bps=10.0)
    feb_i = eqw_res["dates"].index("2020-02-03")
    assert eqw_res["per_asset_pnl"][feb_i, 1] == 0.0
    assert eqw_res["weights"][feb_i, 1] == 0.0
    assert eqw_res["weights"][feb_i, 0] == pytest.approx(0.5, abs=1e-12)
    assert eqw_res["per_asset_pnl"][feb_i, 0] == pytest.approx(-0.5 * 5e-4, abs=1e-13)
    assert float(np.max(np.abs(eqw_res["per_asset_pnl"].sum(axis=1) - eqw_res["returns"]))) < 1e-12


@pytest.mark.parametrize(
    "mode,btc_signal",
    [("next_open", 20.0), ("next_open", -20.0), ("moc", -20.0), ("eqw", 20.0)],
)
def test_held_incomplete_bucket_uses_prior_close_and_blocks_stale_funding(mode, btc_signal):
    arr, fc = _make_arrays(
        4, 3, symbols=["BTC", "ETH", "SPY"], is_macro=[False, False, True]
    )
    valid = np.ones_like(arr.asset_ready)
    valid[2, 0] = False
    arr = replace(
        arr, dates=["2020-12-31", "2021-01-29", "2021-02-01", "2021-02-02"],
        crypto_open_valid=valid,
    )
    arr.open_px[:] = arr.close_px[:] = 100.0
    arr.close_px[2:] = [110.0, 110.0, 105.0]
    arr.open_px[3] = arr.close_px[2]
    arr.asset_ready[0, 1:] = False  # ETH and SPY enter at the February rebalance.
    fc[:] = [btc_signal, 20.0, 20.0]
    if mode == "next_open":
        fc[1:, 0] = 0.0  # Defer Friday's exit until Tuesday's valid open.
    cfg = CandidateFSignalConfig(
        policy_id="held_h1", arm="SLPS", tau=0.20, alphas=("trend",),
        use_fdm=False, use_g_vol=False, use_g_dd=False,
    )

    def run():
        if mode == "eqw":
            return cfp.run_eqw_bh_control(arr, eval_start_date=arr.dates[1], rt_bps=10.0)
        return cfp.simulate_candidate_f_portfolio(
            arr, fc, cfg, arr.dates[1], run_cfg=cfp.PortfolioRunConfig(execution_mode=mode),
            precomputed_idm=np.ones(4),
        )

    base = run()
    held = base["weights"][0, 0]
    assert held * btc_signal > 0
    assert np.all(base["per_asset_pnl"][1, 1:] > 0)
    if mode != "moc":
        assert base["per_asset_pnl"][1, 0] == pytest.approx(
            held * 0.10 / base["equity"][0], abs=1e-13
        )
    np.testing.assert_allclose(base["per_asset_pnl"].sum(axis=1), base["returns"], atol=1e-13)
    arr.has_real_funding_8h[2, 0] = True
    arr.funding_sum[2, 0] = 0.05
    for replacement in (100.0, 120.0, np.nan, np.inf):
        arr.open_px[2, 0] = replacement
        result = run()
        for key in ("per_asset_pnl", "equity", "weights", "turnover_daily",
                    "commission_slip_cost_daily", "returns"):
            np.testing.assert_array_equal(result[key], base[key])
