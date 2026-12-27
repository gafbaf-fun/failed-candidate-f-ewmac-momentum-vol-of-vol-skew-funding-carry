"""Strictly offline unit tests for ml_bot.candidate_f_signals.

All panels are synthetic and deterministic; no network calls, no real data reads.
"""

import math

import numpy as np
import pandas as pd
import polars as pl
import pytest

import ml_bot.candidate_f_signals as cfs


# ---------------------------------------------------------------------------
# Synthetic deterministic panel builders
# ---------------------------------------------------------------------------


def _make_panel(n_days=680, symbols=None, funding_mask=None,
                late_start_symbol=None, late_start_day=120, seed=7):
    """Build a deterministic synthetic panel.

    symbols: list of symbols. funding_mask: callable(sym, i) -> bool or None.
    late_start_symbol: symbol that starts at late_start_day (NaN close before).
    """
    if symbols is None:
        symbols = ["BTC", "ETH", "SOL", "XRP", "ADA"]
    dates = pd.date_range("2018-01-01", periods=n_days, freq="B")
    close = np.zeros((n_days, len(symbols)), dtype=np.float64)
    for j, sym in enumerate(symbols):
        rng = np.random.default_rng(seed + j)
        vals = 100.0 + np.cumsum(rng.normal(0.0, 0.5, n_days))
        close[:, j] = vals
    if late_start_symbol is not None:
        j = symbols.index(late_start_symbol)
        close[:late_start_day, j] = np.nan
    rows = []
    for i in range(n_days):
        for j, sym in enumerate(symbols):
            has_real = True
            if funding_mask is not None:
                has_real = funding_mask(sym, i)
            if late_start_symbol is not None and sym == late_start_symbol and i < late_start_day:
                has_real = False
            funding = np.nan
            if has_real:
                rng = np.random.default_rng(seed + 100 + i + j)
                funding = 0.0005 + rng.normal(0.0, 0.0002)
            rows.append((sym, str(dates[i].date()), close[i, j], has_real, funding))
    df = pl.DataFrame({
        "symbol": pl.Series([r[0] for r in rows]),
        "date": pl.Series([r[1] for r in rows]),
        "close": pl.Series([r[2] for r in rows]),
        "has_real_funding_8h": pl.Series([r[3] for r in rows]),
        "funding_day_mean": pl.Series([r[4] for r in rows]),
    })
    return df


def _make_etf_panel(n_days=680, symbols=None, seed=7):
    if symbols is None:
        symbols = ["ETF1", "ETF2", "ETF3", "ETF4", "ETF5"]
    return _make_panel(n_days=n_days, symbols=symbols,
                       funding_mask=lambda sym, i: False, seed=seed)


def _make_mixed_panel(n_days=680, seed=7):
    symbols = ["ETF1", "ETF2", "ETF3", "CRYPTO_LATE", "CRYPTO_A", "CRYPTO_B"]
    late_start = "CRYPTO_LATE"
    def funding_mask(sym, i):
        if sym.startswith("ETF"):
            return False
        if sym == "CRYPTO_LATE":
            return i >= 120
        return True
    return _make_panel(n_days=n_days, symbols=symbols,
                       funding_mask=funding_mask,
                       late_start_symbol=late_start,
                       late_start_day=120,
                       seed=seed)


def _make_gap_panel(n_days=680, seed=7):
    symbols = ["BTC", "ETH", "SOL", "XRP", "ADA"]
    def funding_mask(sym, i):
        if sym == "XRP":
            return i < 200 or i >= 210
        return True
    return _make_panel(n_days=n_days, symbols=symbols,
                       funding_mask=funding_mask, seed=seed)


# ---------------------------------------------------------------------------
# Test 1
# ---------------------------------------------------------------------------


def test_all_12_configs_exact_fields():
    assert len(cfs.CANDIDATE_F_CONFIGS) == 12
    expected = {
        "F1_trend_ts_only__slps": ("SLPS", 0.20, ("ts_only",), False, False, False, False),
        "F2_trend_ts_xs__slps": ("SLPS", 0.20, ("trend",), False, False, False, False),
        "F3_trend_vov__slps": ("SLPS", 0.20, ("trend", "vov"), True, False, False, False),
        "F4_trend_skew__slps": ("SLPS", 0.20, ("trend", "skew"), True, False, False, False),
        "F5_tri_alpha__slps": ("SLPS", 0.20, ("trend", "vov", "skew"), True, False, False, False),
        "F6_tri_gvol__slps": ("SLPS", 0.20, ("trend", "vov", "skew"), True, True, False, False),
        "F7_tri_gdd__slps": ("SLPS", 0.20, ("trend", "vov", "skew"), True, False, True, False),
        "F8_tri_full_gates__slps": ("SLPS", 0.20, ("trend", "vov", "skew"), True, True, True, False),
        "F9_trend_ts_xs__long_spot": ("LONG_SPOT", 0.15, ("trend",), False, False, False, False),
        "F10_tri_full_gates__long_spot": ("LONG_SPOT", 0.15, ("trend", "vov", "skew"), True, True, True, False),
        "F11_tri_vov_dampen__long_spot": ("LONG_SPOT", 0.15, ("trend", "skew"), True, True, True, True),
        "F12_quad_funding_carry__slps": ("SLPS", 0.20, ("trend", "vov", "skew", "carry"), True, True, True, False),
    }
    assert set(cfs.CANDIDATE_F_CONFIGS.keys()) == set(expected.keys())
    for key, (arm, tau, alphas, use_fdm, use_g_vol, use_g_dd, vov_dampen_only) in expected.items():
        cfg = cfs.CANDIDATE_F_CONFIGS[key]
        assert isinstance(cfg, cfs.CandidateFSignalConfig)
        assert cfg.policy_id == key
        assert cfg.arm == arm
        assert cfg.tau == tau
        assert cfg.alphas == alphas
        assert cfg.use_fdm is use_fdm
        assert cfg.use_g_vol is use_g_vol
        assert cfg.use_g_dd is use_g_dd
        assert cfg.vov_dampen_only is vov_dampen_only


# ---------------------------------------------------------------------------
# Test 2
# ---------------------------------------------------------------------------


def test_normalise_signal_series_warmup_zero_and_clip():
    # warmup: first 63 finite obs -> NaN
    s = pd.Series([1.0] * 63 + [0.0] * 100, index=range(163))
    out = cfs.normalise_signal_series(s, window=256, min_obs=64)
    assert out.isna().iloc[:63].all()
    assert not out.isna().iloc[63]

    # missing x_t after warmup stays NaN
    s2 = pd.Series([1.0] * 64 + [np.nan] * 10, index=range(74))
    out2 = cfs.normalise_signal_series(s2, window=256, min_obs=64)
    assert out2.isna().iloc[64:].all()

    # constant all-zero series -> 0.0 once cnt >= 64
    s3 = pd.Series([0.0] * 100, index=range(100))
    out3 = cfs.normalise_signal_series(s3, window=256, min_obs=64)
    assert (out3.iloc[63:] == 0.0).all()

    # extreme spike clips to [-20, 20]
    s4 = pd.Series([0.0] * 100 + [1e6] * 10, index=range(110))
    out4 = cfs.normalise_signal_series(s4, window=256, min_obs=64)
    assert out4.max() <= 20.0
    assert out4.min() >= -20.0


def test_normalise_signal_series_interior_nan_and_inf():
    vals = [1.0] * 60 + [np.nan, np.inf, -np.inf] + [1.0] * 10
    s = pd.Series(vals, index=range(len(vals)))
    out = cfs.normalise_signal_series(s, window=256, min_obs=64)
    # Interior NaN/+inf/-inf rows output NaN
    assert out.iloc[60:63].isna().all()
    # Non-finite rows are excluded from count n_t, so warmup completes at index 66 (64th finite obs)
    assert out.iloc[:66].isna().all()
    assert out.iloc[66] == pytest.approx(10.0, rel=1e-9)
    # All finite values are 1.0, so mean(|x|) == 1.0 -> scaled == 10.0 (not distorted by inf)
    np.testing.assert_allclose(out.iloc[66:].to_numpy(dtype=float), 10.0, rtol=1e-9)


# ---------------------------------------------------------------------------
# Test 3
# ---------------------------------------------------------------------------


def test_empty_panel_raises():
    empty = pl.DataFrame({
        "symbol": pl.Series([], dtype=pl.Utf8),
        "date": pl.Series([], dtype=pl.Utf8),
        "close": pl.Series([], dtype=pl.Float64),
        "has_real_funding_8h": pl.Series([], dtype=pl.Boolean),
        "funding_day_mean": pl.Series([], dtype=pl.Float64),
    })
    with pytest.raises(ValueError):
        cfs.compute_base_signals(empty)


# ---------------------------------------------------------------------------
# Test 4
# ---------------------------------------------------------------------------


def test_xs_trend_min_assets_and_lagged_sigma():
    panel2 = _make_panel(n_days=680, symbols=["BTC", "ETH"], seed=1)
    base2 = cfs.compute_base_signals(panel2)
    assert base2["xs_trend"].isna().all().all()
    assert not base2["asset_ready"].any().any()

    panel5 = _make_panel(n_days=680, symbols=["BTC", "ETH", "SOL", "XRP", "ADA"], seed=1)
    base5 = cfs.compute_base_signals(panel5)
    xs5 = base5["xs_trend"]
    # xs_trend should remain NaN for the first ~256 finite u_term terms + 64 obs
    assert xs5.isna().iloc[:256].all().all()

    # Manual recomputation verifying lagged sigma_{t-1} in u_{i,t} and ddof=1 z-score
    dates = base5["dates"]
    symbols = base5["symbols"]
    r_df = base5["log_ret"]
    sig_df = base5["sigma"]
    u_manual = pd.DataFrame(np.nan, index=dates, columns=symbols)
    for sym in symbols:
        r = r_df[sym]
        sig_lag = sig_df[sym].shift(1)
        u_term = pd.Series(
            np.where(
                r.notna() & sig_lag.notna() & np.isfinite(sig_lag),
                r / np.maximum(sig_lag, 1e-8),
                np.nan,
            ),
            index=dates,
        )
        u_manual[sym] = u_term.rolling(256, min_periods=256).sum()
    z_manual = pd.DataFrame(np.nan, index=dates, columns=symbols)
    for t in range(len(dates)):
        vals = u_manual.iloc[t].to_numpy(dtype=float)
        mask = np.isfinite(vals)
        if mask.sum() < 3:
            continue
        mu = vals[mask].mean()
        sd = vals[mask].std(ddof=1)
        if sd >= 1e-12:
            z_manual.iloc[t] = np.where(mask, (vals - mu) / sd, np.nan)
    for sym in symbols:
        xs_manual = cfs.normalise_signal_series(z_manual[sym])
        np.testing.assert_allclose(
            xs5[sym].to_numpy(dtype=float),
            xs_manual.to_numpy(dtype=float),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


# ---------------------------------------------------------------------------
# Test 5
# ---------------------------------------------------------------------------


def test_g_vol_star_neutral_and_bounds():
    assert cfs.G_VOL_NEUTRAL == 0.75
    assert cfs.G_VOL_K == 10.0
    panel = _make_panel(n_days=680, symbols=["BTC", "ETH", "SOL", "XRP", "ADA"], seed=2)
    base = cfs.compute_base_signals(panel)
    g_vol = base["g_vol_star"]
    finite = g_vol.dropna()
    assert finite.min().min() >= 2.0 / 3.0 - 1e-9
    assert finite.max().max() <= 4.0 / 3.0 + 1e-9

    # Constant-vol synthetic series -> g_vol_star near 1.0
    n_days = 400
    dates = pd.date_range("2018-01-01", periods=n_days, freq="B")
    alt_returns = np.array([0.01 if i % 2 == 0 else -0.01 for i in range(n_days)])
    closes_const = 100.0 * np.exp(np.cumsum(alt_returns))

    # Vol spike: calm then large alternating swings
    spike_returns = np.array([0.002 if i % 2 == 0 else -0.002 for i in range(300)] +
                             [0.03 if i % 2 == 0 else -0.03 for i in range(100)])
    closes_spike = 100.0 * np.exp(np.cumsum(spike_returns))

    # Vol drop: volatile then calm
    drop_returns = np.array([0.03 if i % 2 == 0 else -0.03 for i in range(300)] +
                            [0.002 if i % 2 == 0 else -0.002 for i in range(100)])
    closes_drop = 100.0 * np.exp(np.cumsum(drop_returns))

    rows = []
    for i in range(n_days):
        d = str(dates[i].date())
        rows.append(("CONST", d, closes_const[i], False, None))
        rows.append(("SPIKE", d, closes_spike[i], False, None))
        rows.append(("DROP", d, closes_drop[i], False, None))
    syn_panel = pl.DataFrame({
        "symbol": pl.Series([r[0] for r in rows]),
        "date": pl.Series([r[1] for r in rows]),
        "close": pl.Series([r[2] for r in rows]),
        "has_real_funding_8h": pl.Series([r[3] for r in rows]),
        "funding_day_mean": pl.Series([r[4] for r in rows], dtype=pl.Float64),
    })
    syn_base = cfs.compute_base_signals(syn_panel)
    gv = syn_base["g_vol_star"]
    assert abs(gv["CONST"].iloc[-1] - 1.0) < 0.05
    assert gv["SPIKE"].iloc[-1] < 1.0
    assert gv["DROP"].iloc[-1] > 1.0


# ---------------------------------------------------------------------------
# Test 6
# ---------------------------------------------------------------------------


def test_m_vov_bounds_and_f11_dampen_placement():
    panel = _make_panel(n_days=680, symbols=["BTC", "ETH", "SOL", "XRP", "ADA"], seed=3)
    base = cfs.compute_base_signals(panel)
    m_vov = base["m_vov"]
    finite = m_vov.dropna()
    assert finite.min().min() >= 0.25
    assert finite.max().max() <= 1.0

    cfg = cfs.CANDIDATE_F_CONFIGS["F11_tri_vov_dampen__long_spot"]
    fc = cfs.build_config_forecasts(base, cfg)
    ready = base["asset_ready"]
    fdm = fc["fdm"]
    fdm_df = pd.DataFrame({sym: fdm.reindex(m_vov.index) for sym in m_vov.columns})
    expected = np.clip(m_vov * fdm_df * 0.5 * (base["trend_sign"] + base["skew_sign"]), -20.0, 20.0)
    mask = ready
    diff = (fc["fc_raw"][mask] - expected[mask]).abs()
    assert diff.max().max() <= 1e-10


# ---------------------------------------------------------------------------
# Test 7
# ---------------------------------------------------------------------------


def test_carry_masking_and_etf_nulls():
    etf_panel = _make_etf_panel(n_days=680, seed=4)
    base_etf = cfs.compute_base_signals(etf_panel)
    assert base_etf["carry_sign"].isna().all().all()

    gap_panel = _make_gap_panel(n_days=680, seed=5)
    base_gap = cfs.compute_base_signals(gap_panel)
    carry = base_gap["carry_sign"]
    # gap days for XRP: indices 200-209
    dates = base_gap["dates"]
    pre_gap_dates = dates[:200]
    gap_dates = dates[200:210]
    post_gap_dates = dates[210:]
    assert carry.loc[gap_dates, "XRP"].isna().all()
    assert carry.loc[pre_gap_dates, "XRP"].notna().any()
    assert carry.loc[post_gap_dates, "XRP"].notna().any()

    # Carry sign direction, non-decaying EWM across gap (ignore_na=True),
    # and null funding_day_mean with has_real_funding_8h=True -> NaN (MEDIUM #3).
    n_days = 300
    d_idx = pd.date_range("2018-01-01", periods=n_days, freq="B")
    rows = []
    for i in range(n_days):
        d = str(d_idx[i].date())
        rng = np.random.default_rng(42 + i)
        px = 100.0 * math.exp(0.01 * math.sin(i / 5.0) + rng.normal(0.0, 0.002))
        # Constant positive funding, no gap
        rows.append(("POS", d, px, True, 0.001))
        # Constant negative funding, no gap
        rows.append(("NEG", d, px, True, -0.001))
        # Constant positive funding with interior has_real_funding_8h=False gap (150..169)
        in_gap = 150 <= i < 170
        rows.append(("GAP", d, px, not in_gap, None if in_gap else 0.001))
        # has_real_funding_8h=True with funding_day_mean=None at i=250
        null_fund_day = i == 250
        rows.append(("NULL_TRUE", d, px, True, None if null_fund_day else 0.001))
    dir_panel = pl.DataFrame({
        "symbol": pl.Series([r[0] for r in rows]),
        "date": pl.Series([r[1] for r in rows]),
        "close": pl.Series([r[2] for r in rows]),
        "has_real_funding_8h": pl.Series([r[3] for r in rows]),
        "funding_day_mean": pl.Series([r[4] for r in rows], dtype=pl.Float64),
    })
    dir_base = cfs.compute_base_signals(dir_panel)
    dir_carry = dir_base["carry_sign"]
    dir_dates = dir_base["dates"]
    # Positive funding -> negative carry_sign; negative funding -> positive carry_sign
    assert dir_carry.loc[dir_dates[200:], "POS"].dropna().lt(0.0).all()
    assert dir_carry.loc[dir_dates[200:], "NEG"].dropna().gt(0.0).all()
    # Gap days are NaN
    assert dir_carry.loc[dir_dates[150:170], "GAP"].isna().all()
    # Non-decaying EWM across gap: compare constant funding with and without an interior
    # has_real_funding_8h=False gap -> identical EWM value after gap (ignore_na=True).
    s_no_gap = pd.Series([0.001] * 200)
    s_gap = pd.Series([0.001] * 150 + [np.nan] * 20 + [0.001] * 30)
    ewm_no_gap = s_no_gap.ewm(span=21, min_periods=1, adjust=True, ignore_na=True).mean()
    ewm_gap = s_gap.ewm(span=21, min_periods=1, adjust=True, ignore_na=True).mean()
    assert ewm_gap.iloc[170] == pytest.approx(ewm_no_gap.iloc[170], abs=1e-12)
    # In dir_base, GAP's rolling 256 mean(|carry_raw|) omits the 20 gap days (so normalised
    # carry_sign shifts slightly), but GAP carry_sign stays strongly negative and finite
    # immediately after the gap with no EWM decay toward zero.
    assert np.isfinite(dir_carry.loc[dir_dates[170], "GAP"])
    assert dir_carry.loc[dir_dates[170], "GAP"] < -5.0
    # MEDIUM #3: has_real_funding_8h=True with funding_day_mean=None -> NaN
    assert pd.isna(dir_carry.loc[dir_dates[250], "NULL_TRUE"])


# ---------------------------------------------------------------------------
# Test 8
# ---------------------------------------------------------------------------


def test_pooled_fdm_no_nan_poisoning_and_fallbacks():
    panel = _make_mixed_panel(n_days=680, seed=6)
    base = cfs.compute_base_signals(panel)
    cfg = cfs.CANDIDATE_F_CONFIGS["F12_quad_funding_carry__slps"]
    fc = cfs.build_config_forecasts(base, cfg)
    fdm_3 = fc["fdm_3"]
    fdm_4 = fc["fdm_4"]
    assert not fc["fdm_3_is_fallback"].tail(100).any()
    assert not fc["fdm_4_is_fallback"].tail(100).any()
    finite_3 = fdm_3[fdm_3.notna()]
    finite_4 = fdm_4[fdm_4.notna()]
    assert finite_3.min() >= 1.0 - 1e-9
    assert finite_3.max() <= np.sqrt(3.0) + 1e-9
    assert finite_4.min() >= 1.0 - 1e-9
    assert finite_4.max() <= 2.0 + 1e-9
    # fdm_4 on carry-active crypto rows, fdm_3 on ETF rows
    carry_active = fc["carry_active_mask"]
    assert isinstance(carry_active, pd.DataFrame)
    assert (carry_active.dtypes == bool).all()
    ready = base["asset_ready"]
    avg_3 = (base["trend_sign"] + base["vov_sign"] + base["skew_sign"]) / 3.0
    avg_4 = (base["trend_sign"] + base["vov_sign"] + base["skew_sign"] + base["carry_sign"]) / 4.0
    expected_3 = avg_3.mul(fdm_3, axis=0).clip(-20.0, 20.0)
    expected_4 = avg_4.mul(fdm_4, axis=0).clip(-20.0, 20.0)
    crypto_cols = [c for c in carry_active.columns if not c.startswith("ETF")]
    etf_cols = [c for c in carry_active.columns if c.startswith("ETF")]
    assert not carry_active[etf_cols].any().any()
    crypto_mask = carry_active[crypto_cols]
    etf_mask = ready[etf_cols]
    assert crypto_mask.any().any()
    assert etf_mask.any().any()
    assert (fc["fc_raw"][crypto_cols][crypto_mask] - expected_4[crypto_cols][crypto_mask]).abs().max().max() <= 1e-10
    assert (fc["fc_raw"][etf_cols][etf_mask] - expected_3[etf_cols][etf_mask]).abs().max().max() <= 1e-10

    # Direct unit test on compute_pooled_fdm: zero/all-zero alpha -> diag <= 1e-12 fallback after warmup
    idx30 = pd.date_range("2018-01-01", periods=30)
    ready_mask30 = pd.DataFrame({"sym1": [True] * 30, "sym2": [True] * 30}, index=idx30)
    alpha_frames = {
        "a": pd.DataFrame({"sym1": [0.0] * 30, "sym2": [0.0] * 30}, index=idx30),
        "b": pd.DataFrame({"sym1": [0.0] * 30, "sym2": [0.0] * 30}, index=idx30),
    }
    fdm, is_fallback = cfs.compute_pooled_fdm(alpha_frames, ready_mask30, span=512, min_periods=10)
    assert is_fallback.iloc[9:].all()
    assert np.allclose(fdm.iloc[9:], 1.0, atol=1e-9)

    # perfectly anti-correlated 2-alpha pair -> quad == 0.0 <= 0.01 fallback after warmup
    alpha_frames2 = {
        "a": pd.DataFrame({"sym1": [1.0] * 30, "sym2": [1.0] * 30}, index=idx30),
        "b": pd.DataFrame({"sym1": [-1.0] * 30, "sym2": [-1.0] * 30}, index=idx30),
    }
    fdm2, fallback2 = cfs.compute_pooled_fdm(alpha_frames2, ready_mask30, span=512, min_periods=10)
    assert fallback2.iloc[9:].all()
    assert np.allclose(fdm2.iloc[9:], 1.0, atol=1e-9)

    # MEDIUM #1 regression: swapped column order in alpha_frames produces identical FDM
    rng_fdm = np.random.default_rng(123)
    a_df = pd.DataFrame(rng_fdm.normal(0.0, 1.0, (40, 2)), index=pd.date_range("2018-01-01", periods=40), columns=["sym1", "sym2"])
    b_df = pd.DataFrame(rng_fdm.normal(0.0, 1.0, (40, 2)), index=pd.date_range("2018-01-01", periods=40), columns=["sym1", "sym2"])
    ready40 = pd.DataFrame({"sym1": [True] * 40, "sym2": [True] * 40}, index=a_df.index)
    fdm_orig, fb_orig = cfs.compute_pooled_fdm({"a": a_df, "b": b_df}, ready40, span=32, min_periods=10)
    fdm_swap, fb_swap = cfs.compute_pooled_fdm(
        {"a": a_df[["sym2", "sym1"]], "b": b_df[["sym2", "sym1"]]}, ready40, span=32, min_periods=10
    )
    np.testing.assert_allclose(fdm_orig.to_numpy(), fdm_swap.to_numpy(), rtol=1e-12, atol=1e-12)
    assert (fb_orig == fb_swap).all()

    # Non-PSD quad < 0 fallback -> 1.0 (is_fallback=True)
    # 3 alphas where pairwise EWM-weighted correlations yield negative mean(C)
    # Construct row_means directly via partial missingness:
    # a,b active & opposite on t=0..14; a,c active & opposite on t=15..29; b,c active & opposite on t=30..44
    idx45 = pd.date_range("2018-01-01", periods=45)
    ready45 = pd.DataFrame({"sym1": [True] * 45}, index=idx45)
    a45 = pd.DataFrame({"sym1": [1.0] * 30 + [np.nan] * 15}, index=idx45)
    b45 = pd.DataFrame({"sym1": [-1.0] * 15 + [np.nan] * 15 + [1.0] * 15}, index=idx45)
    c45 = pd.DataFrame({"sym1": [np.nan] * 15 + [-1.0] * 30}, index=idx45)
    fdm_npsd, fb_npsd = cfs.compute_pooled_fdm({"a": a45, "b": b45, "c": c45}, ready45, span=512, min_periods=5)
    assert bool(fb_npsd.iloc[-1]) is True
    assert fdm_npsd.iloc[-1] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Test 9
# ---------------------------------------------------------------------------


def test_future_perturbation_causality_invariance():
    panel = _make_panel(n_days=680, symbols=["BTC", "ETH", "SOL", "XRP", "ADA"], seed=8)
    base = cfs.compute_base_signals(panel)
    dates = base["dates"]
    t_cut = 620
    cut_date = dates[t_cut]

    # perturb rows with date > cut_date (preserving funding_day_mean nulls)
    # and mutate has_real_funding_8h after cut_date
    rng = np.random.default_rng(9)
    noise = rng.normal(0.0, 0.1, panel.height)
    perturbed = panel.with_columns(
        pl.when(pl.col("date") > cut_date)
        .then(pl.col("close") * 5.0 + pl.Series(noise))
        .otherwise(pl.col("close"))
        .alias("close"),
        pl.when((pl.col("date") > cut_date) & pl.col("funding_day_mean").is_not_null())
        .then(pl.col("funding_day_mean") * -10.0)
        .otherwise(pl.col("funding_day_mean"))
        .alias("funding_day_mean"),
        pl.when(pl.col("date") > cut_date)
        .then(~pl.col("has_real_funding_8h"))
        .otherwise(pl.col("has_real_funding_8h"))
        .alias("has_real_funding_8h"),
    )
    # Append a future-only symbol strictly after cut_date
    future_dates = [d for d in dates if d > cut_date]
    future_sym = pl.DataFrame({
        "symbol": pl.Series(["FUTURE_ONLY"] * len(future_dates)),
        "date": pl.Series(future_dates),
        "close": pl.Series([50.0 + i for i in range(len(future_dates))], dtype=pl.Float64),
        "has_real_funding_8h": pl.Series([True] * len(future_dates)),
        "funding_day_mean": pl.Series([0.002] * len(future_dates), dtype=pl.Float64),
    })
    perturbed = pl.concat([perturbed, future_sym])

    base_pert = cfs.compute_base_signals(perturbed)

    # compare outputs at <= cut_date across original symbols
    mask_le = np.array([d <= cut_date for d in base["dates"]], dtype=bool)
    orig_syms = base["symbols"]
    for key in ["sigma", "ts_trend", "xs_trend", "trend_sign", "vov_sign", "m_vov", "skew_sign", "carry_sign", "g_vol_star", "asset_ready"]:
        orig = base[key][orig_syms]
        pert = base_pert[key][orig_syms]
        assert np.array_equal(np.asarray(orig[mask_le]), np.asarray(pert[mask_le]), equal_nan=True)

    for pid, cfg in cfs.CANDIDATE_F_CONFIGS.items():
        fc = cfs.build_config_forecasts(base, cfg)
        fc_pert = cfs.build_config_forecasts(base_pert, cfg)
        assert np.array_equal(np.asarray(fc["fdm"][mask_le]), np.asarray(fc_pert["fdm"][mask_le]), equal_nan=True)
        for out_key in ["fc_raw", "fc_smooth"]:
            assert np.array_equal(
                np.asarray(fc[out_key][orig_syms][mask_le]),
                np.asarray(fc_pert[out_key][orig_syms][mask_le]),
                equal_nan=True,
            )
        if pid == "F12_quad_funding_carry__slps":
            for out_key in ["fdm_3", "fdm_4"]:
                assert np.array_equal(np.asarray(fc[out_key][mask_le]), np.asarray(fc_pert[out_key][mask_le]), equal_nan=True)


# ---------------------------------------------------------------------------
# Test 10
# ---------------------------------------------------------------------------


def test_signals_df_polars_nulls_zero_ieee_nan():
    panel = _make_panel(n_days=680, symbols=["BTC", "ETH", "SOL", "XRP", "ADA"], seed=10)
    base = cfs.compute_base_signals(panel)
    df = base["signals_df"]
    assert isinstance(df, pl.DataFrame)
    expected_schema = {
        "date": pl.Utf8,
        "symbol": pl.Utf8,
        "close": pl.Float64,
        "log_ret": pl.Float64,
        "sigma": pl.Float64,
        "sigma_ann": pl.Float64,
        "ts_trend": pl.Float64,
        "xs_trend": pl.Float64,
        "trend_sign": pl.Float64,
        "vov_sign": pl.Float64,
        "m_vov": pl.Float64,
        "skew_sign": pl.Float64,
        "carry_sign": pl.Float64,
        "g_vol_star": pl.Float64,
        "asset_ready": pl.Boolean,
    }
    assert list(df.columns) == list(expected_schema.keys())
    for col, dtype in expected_schema.items():
        assert df[col].dtype == dtype
    float_dtypes = (pl.Float16, pl.Float32, pl.Float64)
    for col in df.columns:
        if df[col].dtype in float_dtypes:
            assert df[col].is_nan().sum() == 0
            assert df[col].is_infinite().sum() == 0
            if col != "close":
                assert df[col].null_count() > 0


# ---------------------------------------------------------------------------
# Test 12: Interior missing close bar (MEDIUM #2 regression)
# ---------------------------------------------------------------------------


def test_interior_missing_close_preserves_spacing():
    panel = _make_panel(n_days=800, symbols=["BTC", "ETH", "SOL", "XRP", "ADA"], seed=20)
    dates = sorted(panel["date"].unique().to_list())
    gap_date = dates[450]
    gap_next_date = dates[451]
    panel_gap = panel.with_columns(
        pl.when((pl.col("symbol") == "BTC") & (pl.col("date") == gap_date))
        .then(None)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    base = cfs.compute_base_signals(panel_gap)
    lr = base["log_ret"]["BTC"]
    # log_ret at bar 450 and bar 451 must both be NaN (no 2-day return across 449 -> 451)
    assert pd.isna(lr.loc[gap_date])
    assert pd.isna(lr.loc[gap_next_date])
    # Rolling 256-day u / xs_trend must be NaN for the affected window
    xs = base["xs_trend"]["BTC"]
    assert xs.loc[dates[450:707]].isna().all()
    # After the 256-bar window + 64-obs normaliser warmup clear, xs_trend recovers
    assert xs.loc[dates[770:]].notna().any()


# ---------------------------------------------------------------------------
# Test 13: Formula parity across F1-F10
# ---------------------------------------------------------------------------


def test_formula_parity_f1_to_f10_no_post_fdm_norm():
    panel = _make_panel(n_days=680, symbols=["BTC", "ETH", "SOL", "XRP", "ADA"], seed=21)
    base = cfs.compute_base_signals(panel)
    alpha_map = {
        "ts_only": base["ts_trend"],
        "trend": base["trend_sign"],
        "vov": base["vov_sign"],
        "skew": base["skew_sign"],
    }
    ready = base["asset_ready"]
    for pid, cfg in cfs.CANDIDATE_F_CONFIGS.items():
        if not pid.startswith(("F1_", "F2_", "F3_", "F4_", "F5_", "F6_", "F7_", "F8_", "F9_", "F10_")):
            continue
        fc = cfs.build_config_forecasts(base, cfg)
        avg = sum(alpha_map[a] for a in cfg.alphas) / float(len(cfg.alphas))
        expected = avg.mul(fc["fdm"], axis=0).clip(-20.0, 20.0).where(ready, np.nan)
        np.testing.assert_allclose(
            fc["fc_raw"].to_numpy(dtype=float),
            expected.to_numpy(dtype=float),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


# ---------------------------------------------------------------------------
# Test 14: fc_smooth interior ~ready gap behavior (ignore_na=True)
# ---------------------------------------------------------------------------


def test_fc_smooth_interior_gap_ignore_na():
    panel = _make_panel(n_days=680, symbols=["BTC", "ETH", "SOL", "XRP", "ADA"], seed=22)
    base = cfs.compute_base_signals(panel)
    dates = base["dates"]
    # Punch an interior ~ready gap on BTC after warmup
    base_mod = dict(base)
    ready_mod = base["asset_ready"].copy()
    ready_mod.loc[dates[600:605], "BTC"] = False
    base_mod["asset_ready"] = ready_mod

    cfg = cfs.CANDIDATE_F_CONFIGS["F2_trend_ts_xs__slps"]
    fc = cfs.build_config_forecasts(base_mod, cfg)
    sm = fc["fc_smooth"]["BTC"]
    raw = fc["fc_raw"]["BTC"]
    assert sm.loc[dates[600:605]].isna().all()
    # Immediately after gap, ignore_na=True uses last valid pre-gap value (day 599) with alpha=0.5
    expected_605 = np.clip(0.5 * raw.loc[dates[605]] + 0.5 * sm.loc[dates[599]], -20.0, 20.0)
    assert sm.loc[dates[605]] == pytest.approx(expected_605, rel=1e-12)


# ---------------------------------------------------------------------------
# Test 11
# ---------------------------------------------------------------------------


def test_assert_eval_day1_readiness_and_f12_exemption():
    panel = _make_panel(n_days=680, symbols=["BTC", "ETH", "SOL", "XRP", "ADA"], seed=11)
    base = cfs.compute_base_signals(panel)
    cfg = cfs.CANDIDATE_F_CONFIGS["F12_quad_funding_carry__slps"]
    fc = cfs.build_config_forecasts(base, cfg)
    dates = base["dates"]
    late_date = dates[-1]

    # force fdm_4_is_fallback True (exemption check)
    fc_forced = dict(fc)
    fc_forced["fdm_4_is_fallback"] = pd.Series([True] * len(dates), index=dates)

    # should pass: ready assets >= min_ready_assets, required symbols ready, fdm_3 non-fallback
    result = cfs.assert_eval_day1_readiness(
        base,
        {"F12_quad_funding_carry__slps": fc_forced},
        late_date,
        min_ready_assets=1,
        required_ready_symbols=("BTC",),
    )
    assert result is not None

    # raises when n_ready < min_ready_assets
    with pytest.raises(ValueError):
        cfs.assert_eval_day1_readiness(
            base,
            {"F12_quad_funding_carry__slps": fc},
            late_date,
            min_ready_assets=6,
            required_ready_symbols=("BTC",),
        )

    # raises when required symbol not ready
    with pytest.raises(ValueError):
        cfs.assert_eval_day1_readiness(
            base,
            {"F12_quad_funding_carry__slps": fc},
            late_date,
            min_ready_assets=1,
            required_ready_symbols=("NONEXISTENT",),
        )

    # raises when fdm_is_fallback True on a non-carry FDM config (F5_tri_alpha__slps)
    cfg_f5 = cfs.CANDIDATE_F_CONFIGS["F5_tri_alpha__slps"]
    fc_f5 = cfs.build_config_forecasts(base, cfg_f5)
    fc_f5_fallback = dict(fc_f5)
    fc_f5_fallback["fdm_is_fallback"] = pd.Series([True] * len(dates), index=dates)
    with pytest.raises(ValueError):
        cfs.assert_eval_day1_readiness(
            base,
            {"F5_tri_alpha__slps": fc_f5_fallback},
            late_date,
            min_ready_assets=1,
            required_ready_symbols=("BTC",),
        )

    # raises when fdm_3_is_fallback True on F12_quad_funding_carry__slps
    fc_fallback3 = dict(fc)
    fc_fallback3["fdm_3_is_fallback"] = pd.Series([True] * len(dates), index=dates)
    with pytest.raises(ValueError):
        cfs.assert_eval_day1_readiness(
            base,
            {"F12_quad_funding_carry__slps": fc_fallback3},
            late_date,
            min_ready_assets=1,
            required_ready_symbols=("BTC",),
        )
