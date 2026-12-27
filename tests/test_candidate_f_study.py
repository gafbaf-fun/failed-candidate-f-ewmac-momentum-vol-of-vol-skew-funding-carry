import copy
from datetime import UTC, datetime
import json
import re
import numpy as np
import pandas as pd
import polars as pl
import pytest

from ml_bot import candidate_f_study as study
from ml_bot.candidate_f_study import (
    BARS_PER_YEAR,
    CONTROL_MAP,
    DEV1_FACTORS,
    DEV2_FACTORS,
    POLICY_ORDER,
    _validate_panel_firewall,
    adjust_pvalues_bh,
    adjust_pvalues_holm,
    compound_calendar_returns_to_nyse,
    compute_candidate_f_pbo,
    compute_dsr_bundle,
    compute_factor_alpha,
    deduplicate_return_columns,
    evaluate_gates_and_select_finalist,
    load_dev_irx_daily_yield,
    paired_moving_block_bootstrap,
    run_candidate_f_dev_study,
    run_candidate_f_window,
    verify_study_causality_probe,
)
from ml_bot.candidate_f_data import CANDIDATE_F_PANEL_SCHEMA
from ml_bot.validation import (
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
    three_factor_alpha_nw,
)


def test_dsr_bundle_and_deduplication():
    rng = np.random.default_rng(7)
    r = rng.normal(0.0005, 0.01, size=500)
    trial_sharpes_per_bar = np.linspace(0.01, 0.08, 12)
    bundle = compute_dsr_bundle(r, trial_sharpes_per_bar=trial_sharpes_per_bar)

    for n in (12, 100, 300):
        expected = deflated_sharpe_ratio(r, n, BARS_PER_YEAR).dsr_probability
        assert bundle[f"dsr_{n}"] == pytest.approx(expected, abs=1e-12)

    assert np.isfinite(bundle["lo2002_sharpe_ann"])
    assert np.isfinite(bundle["measured_dispersion_dsr_12"])
    assert np.isfinite(bundle["measured_sr_std_per_bar"])
    assert 0.0 <= bundle["measured_dispersion_dsr_12"] <= 1.0

    # deduplication
    cols = {}
    cols[POLICY_ORDER[2]] = rng.normal(0.0005, 0.01, size=500)
    cols[POLICY_ORDER[0]] = rng.normal(0.0005, 0.01, size=500)
    cols[POLICY_ORDER[1]] = cols[POLICY_ORDER[0]] + 1e-10
    cols["EXTRA"] = rng.normal(0.001, 0.02, size=500)

    mat_dedup, kept_names, dup_pairs = deduplicate_return_columns(cols)
    assert kept_names == [POLICY_ORDER[0], POLICY_ORDER[2], "EXTRA"]
    assert dup_pairs == [(POLICY_ORDER[1], POLICY_ORDER[0])]
    assert mat_dedup.shape == (500, 3)


def test_pbo_sharpe_and_log_growth():
    rng = np.random.default_rng(11)
    mat = rng.normal(0.0003, 0.01, size=(400, 6))
    for i in range(6):
        mat[:, i] += i * 0.0001

    res_sharpe = compute_candidate_f_pbo(mat, n_splits=8, objective="sharpe")
    ref = probability_of_backtest_overfitting(mat, n_splits=8)
    assert res_sharpe["pbo"] == pytest.approx(ref.pbo, abs=1e-12)
    assert res_sharpe["median_oos_rank_pct"] == pytest.approx(ref.median_oos_rank_pct, abs=1e-12)
    assert res_sharpe["n_combinations"] == ref.n_combinations
    assert res_sharpe["n_strategies"] == ref.n_strategies
    assert res_sharpe["pbo_evaluable"] is True

    res_lg = compute_candidate_f_pbo(mat, n_splits=8, objective="log_growth")
    assert res_lg["pbo_evaluable"] is True
    assert res_lg["n_combinations"] == 70
    assert res_lg["n_strategies"] == 6
    assert 0.0 <= res_lg["pbo"] <= 1.0
    assert 0.0 <= res_lg["median_oos_rank_pct"] <= 1.0

    single = rng.normal(0.0003, 0.01, size=(400, 1))
    res_single = compute_candidate_f_pbo(single, n_splits=8, objective="sharpe")
    assert res_single["pbo_evaluable"] is False
    assert res_single["pbo"] is None


def test_factor_alpha_bootstrap_and_p_adjustments():
    rng = np.random.default_rng(3)
    strat = rng.normal(0.0005, 0.01, size=400)
    spy = rng.normal(0.0003, 0.008, size=400)
    tlt = rng.normal(0.0002, 0.012, size=400)
    gld = rng.normal(0.0004, 0.006, size=400)

    factors = {"SPY": spy, "TLT": tlt, "GLD": gld}
    alpha = compute_factor_alpha(strat, factors)
    ref = three_factor_alpha_nw(strat, factors, nw_lags=10)
    assert alpha.alpha_annualized == pytest.approx(ref.alpha_annualized, abs=1e-12)
    assert alpha.alpha_nw_t_stat == pytest.approx(ref.alpha_nw_t_stat, abs=1e-12)
    assert alpha.alpha_p_value == pytest.approx(ref.alpha_p_value, abs=1e-12)
    assert alpha.r_squared == pytest.approx(ref.r_squared, abs=1e-12)
    assert alpha.betas == pytest.approx(ref.betas, abs=1e-12)
    assert alpha.is_degenerate == ref.is_degenerate

    r_bad = rng.normal(0.0003, 0.01, size=400)
    r_good = r_bad + 0.003
    boot1 = paired_moving_block_bootstrap(r_good, r_bad, block_len=10, n_boot=500, seed=42)
    boot2 = paired_moving_block_bootstrap(r_good, r_bad, block_len=10, n_boot=500, seed=42)
    assert boot1 == boot2
    for k in ("obs_sharpe_diff", "ci95_sharpe_diff", "p_value_sharpe_diff",
              "obs_log_ret_diff", "ci95_log_ret_diff", "p_value_log_ret_diff",
              "n_obs", "block_len", "n_boot", "seed"):
        assert k in boot1
    assert boot1["p_value_sharpe_diff"] < 0.05
    assert boot1["p_value_log_ret_diff"] < 0.05

    assert [CONTROL_MAP[p] is not None for p in POLICY_ORDER].count(True) == 9

    pvals = [0.004, 0.005, 0.02, 0.03, 0.04, 0.05, 0.10, 0.20, 0.50]
    holm = adjust_pvalues_holm(pvals, m=12)
    assert holm == pytest.approx([0.048, 0.055, 0.20, 0.27, 0.32, 0.35, 0.60, 1.0, 1.0], abs=1e-12)

    bh = adjust_pvalues_bh(pvals, m=12)
    assert all(0.0 <= x <= 1.0 for x in bh)
    order = np.argsort(pvals)
    bh_by_p = [bh[i] for i in order]
    assert all(bh_by_p[i] <= bh_by_p[i + 1] + 1e-12 for i in range(len(bh_by_p) - 1))
    assert bh_by_p[0] == pytest.approx(0.030, abs=1e-12)
    assert bh_by_p[1] == pytest.approx(0.030, abs=1e-12)

    # verify specific ranks: rank 0 (smallest p): min(1, 12*0.004) = 0.048; rank 1: min(1, 6*0.005)=0.030, running min makes rank 0 0.030
    sorted_p = sorted(pvals)
    sorted_bh = sorted(bh)
    # rank 0 corresponds to smallest p (0.004): min(1, 12*0.004)=0.048, running min from right
    # rank 1: min(1, 6*0.005)=0.030; running min from right: rank0 = min(0.048, rank1_running) = 0.030
    assert sorted_bh[0] == pytest.approx(0.030, abs=1e-12)
    assert sorted_bh[1] == pytest.approx(0.030, abs=1e-12)


def test_calendar_to_nyse_compounding():
    cal_dates = ["2022-01-06", "2022-01-07", "2022-01-08", "2022-01-09", "2022-01-10"]
    cal_returns = np.array([0.10, 0.01, 0.02, -0.01, 0.03])
    nyse_eval_dates = ["2022-01-07", "2022-01-10"]
    out = compound_calendar_returns_to_nyse(cal_dates, cal_returns, nyse_eval_dates)
    assert out[0] == pytest.approx(0.01)
    assert out[1] == pytest.approx((1.02 * 0.99 * 1.03) - 1.0)

    with pytest.raises(ValueError):
        compound_calendar_returns_to_nyse(
            ["2022-01-08", "2022-01-06", "2022-01-07", "2022-01-09", "2022-01-10"],
            cal_returns,
            nyse_eval_dates,
        )
    with pytest.raises(ValueError):
        compound_calendar_returns_to_nyse(
            cal_dates,
            cal_returns,
            ["2022-01-10", "2022-01-07"],
        )
    with pytest.raises(ValueError):
        compound_calendar_returns_to_nyse(
            cal_dates,
            cal_returns[:3],
            nyse_eval_dates,
        )


def _make_gate_window(default_sr=1.0, pbo=0.10, pbo_eval=True, factors=DEV1_FACTORS):
    expected_factors = list(factors)
    policies = {}
    for pid in POLICY_ORDER:
        is_ctrl = CONTROL_MAP[pid] is None
        sr = default_sr if is_ctrl else 0.90
        tau = 0.15 if "long_spot" in pid else 0.20
        flat_r = np.full(252, 0.0005, dtype=np.float64) + np.where(np.arange(252) % 2 == 0, 0.0001, -0.0001)
        summary = {"cagr": 0.14, "sharpe": sr, "calmar": 1.40, "max_dd": 0.10, "ann_vol": 0.10, "annual_cost_drag": 0.005, "total_ret": 0.14}
        cost_2x_summary = {"cagr": 0.11, "sharpe": 0.80, "total_ret": 0.11}
        policies[pid] = {
            "summary": summary,
            "cost_2x_summary": cost_2x_summary,
            "joint_null_p95_sharpe": 0.40,
            "factor_alpha_ann": 0.03,
            "factor_alpha_is_degenerate": False,
            "factor_alpha_n_obs": 252,
            "factor_alpha_factors_used": list(expected_factors),
            "factor_alpha_expected_factors": list(expected_factors),
            "factor_alpha_full_model_ok": True,
            "dsr_12": 0.90,
            "dsr_100": 0.70,
            "liquidation_events": 0,
            "tau": tau,
            "returns": flat_r.copy(),
        }
    return {
        "spy_summary": {"cagr": 0.08, "sharpe": 0.60, "calmar": 0.50, "max_dd": 0.16, "ann_vol": 0.13, "total_ret": 0.08},
        "eqw_summary": {"cagr": 0.09, "sharpe": 0.70, "calmar": 0.80, "max_dd": 0.11, "ann_vol": 0.12, "total_ret": 0.09},
        "pbo_sharpe": {"pbo": pbo, "pbo_evaluable": pbo_eval},
        "pbo_log_growth": {"pbo": pbo, "pbo_evaluable": pbo_eval},
        "joint_null_seed_count": 200,
        "expected_factor_symbols": list(expected_factors),
        "policies": policies,
    }


def _make_synthetic_study_panel(dates, macro_syms, crypto_syms=(), seed_base=100):
    ts_list = [int(pd.Timestamp(d, tz="UTC").timestamp() * 1000) for d in dates]
    rows = []
    for idx, sym in enumerate(list(macro_syms) + list(crypto_syms)):
        rng = np.random.default_rng(seed_base + idx)
        prev = 100.0
        for i, d in enumerate(dates):
            c = prev * (1.0 + 0.0004 + (0.012 if sym in macro_syms else 0.03) * rng.normal())
            o = prev
            h = max(o, c) * 1.005
            l = min(o, c) * 0.995
            if sym in macro_syms:
                rows.append({"symbol": sym, "asset_class": "Equity", "date": d, "ts_ms": ts_list[i], "open": o, "high": h, "low": l, "close": c, "volume": 1e6, "expected_days": 1, "n_days_covered": 1, "has_expected_first_open": True, "n_funding_slots": 0, "has_real_funding_8h": False, "funding_sum": 0.0, "funding_day_mean": None, "is_macro": True})
            else:
                rows.append({"symbol": sym, "asset_class": "Crypto", "date": d, "ts_ms": ts_list[i], "open": o, "high": h, "low": l, "close": c, "volume": 1e6, "expected_days": 1, "n_days_covered": 1, "has_expected_first_open": True, "n_funding_slots": 3, "has_real_funding_8h": True, "funding_sum": 0.0003, "funding_day_mean": 0.0001, "is_macro": False})
            prev = c
    df = pd.DataFrame(rows)
    return pl.DataFrame(df, schema=CANDIDATE_F_PANEL_SCHEMA)


def test_gates_1_to_8_finalist_selection_and_keep_simpler():
    integrity = {"firewall_ok": True, "causality_ok": True, "caps_ok": True, "readiness_day1_ok": True}

    def _make(default_sr=1.0, pbo=0.10, pbo_eval=True, factors=DEV1_FACTORS):
        return _make_gate_window(default_sr=default_sr, pbo=pbo, pbo_eval=pbo_eval, factors=factors)

    def _eval(d1, d2, integ=integrity):
        return evaluate_gates_and_select_finalist(d1, d2, integ)

    # (a) Leg A beat
    d1 = _make(default_sr=1.0, factors=DEV1_FACTORS)
    d2 = _make(default_sr=1.0, factors=DEV2_FACTORS)
    for d in (d1, d2):
        d["policies"]["F8_tri_full_gates__slps"]["summary"]["sharpe"] = 1.15
    res = _eval(d1, d2)
    assert res["verdict"] == "PROMOTE_TO_PROPOSAL"
    assert res["finalist"] == "F8_tri_full_gates__slps"
    assert res["scorecard"]["F8_tri_full_gates__slps"]["selection_status"] == "ELIGIBLE"

    # (b) Gate 4 fail
    d1 = _make(default_sr=1.0, factors=DEV1_FACTORS)
    d2 = _make(default_sr=1.0, factors=DEV2_FACTORS)
    for d in (d1, d2):
        d["policies"]["F1_trend_ts_only__slps"]["summary"]["sharpe"] = 0.95
        d["policies"]["F9_trend_ts_xs__long_spot"]["summary"]["sharpe"] = 0.95
        d["policies"]["F2_trend_ts_xs__slps"]["summary"]["sharpe"] = 1.00
        d["policies"]["F2_trend_ts_xs__slps"]["summary"]["max_dd"] = 0.02
        d["policies"]["F8_tri_full_gates__slps"]["summary"]["sharpe"] = 1.02
        d["policies"]["F8_tri_full_gates__slps"]["returns"] = np.full(252, 0.0005, dtype=np.float64)
        d["policies"]["F8_tri_full_gates__slps"]["returns"][100:110] = -0.05
    res = _eval(d1, d2)
    assert res["scorecard"]["F8_tri_full_gates__slps"]["selection_status"] == "KEEP_SIMPLER_DEFER_TO_CONTROL"
    assert res["finalist"] == "F2_trend_ts_xs__slps"

    # (c) Gate 4 Leg B rescue
    d1 = _make(default_sr=1.0, factors=DEV1_FACTORS)
    d2 = _make(default_sr=1.0, factors=DEV2_FACTORS)
    for d in (d1, d2):
        d["policies"]["F1_trend_ts_only__slps"]["summary"]["sharpe"] = 0.90
        d["policies"]["F9_trend_ts_xs__long_spot"]["summary"]["sharpe"] = 0.90
        d["policies"]["F8_tri_full_gates__slps"]["summary"]["sharpe"] = 1.04
    r_ctrl = np.full(252, 0.001, dtype=np.float64)
    r_ctrl[100:108] = -0.02
    d1["policies"]["F2_trend_ts_xs__slps"]["returns"] = r_ctrl
    d2["policies"]["F2_trend_ts_xs__slps"]["returns"] = r_ctrl
    for d in (d1, d2):
        d["policies"]["F2_trend_ts_xs__slps"]["summary"]["max_dd"] = 0.15
        d["policies"]["F2_trend_ts_xs__slps"]["summary"]["ann_vol"] = float(np.std(r_ctrl, ddof=1) * np.sqrt(252.0))
        d["policies"]["F2_trend_ts_xs__slps"]["summary"]["sharpe"] = 1.00
    res = _eval(d1, d2)
    assert res["finalist"] == "F8_tri_full_gates__slps"
    assert res["scorecard"]["F8_tri_full_gates__slps"]["gates"]["gate4_details"]["leg_a_pass"] is False
    assert res["scorecard"]["F8_tri_full_gates__slps"]["gates"]["gate4_details"]["leg_b_pass"] is True

    # (d) Tie-break
    d1 = _make(default_sr=1.0, factors=DEV1_FACTORS)
    d2 = _make(default_sr=1.0, factors=DEV2_FACTORS)
    for d in (d1, d2):
        d["policies"]["F1_trend_ts_only__slps"]["summary"]["sharpe"] = 1.20
        d["policies"]["F2_trend_ts_xs__slps"]["summary"]["sharpe"] = 1.20
        d["policies"]["F9_trend_ts_xs__long_spot"]["summary"]["sharpe"] = 1.00
        for pid in ("F3_trend_vov__slps", "F4_trend_skew__slps", "F5_tri_alpha__slps", "F6_tri_gvol__slps", "F7_tri_gdd__slps", "F8_tri_full_gates__slps", "F10_tri_full_gates__long_spot", "F11_tri_vov_dampen__long_spot", "F12_quad_funding_carry__slps"):
            d["policies"][pid]["summary"]["sharpe"] = 0.50
    res = _eval(d1, d2)
    assert res["finalist"] == "F1_trend_ts_only__slps"

    # (e) Fail-closed rejections
    base1 = _make(default_sr=1.0, factors=DEV1_FACTORS)
    base2 = _make(default_sr=1.0, factors=DEV2_FACTORS)
    for d in (base1, base2):
        d["policies"]["F1_trend_ts_only__slps"]["summary"]["sharpe"] = 0.50
        d["policies"]["F9_trend_ts_xs__long_spot"]["summary"]["sharpe"] = 0.50
        d["policies"]["F2_trend_ts_xs__slps"]["summary"]["sharpe"] = 1.00
        for pid in ("F3_trend_vov__slps", "F4_trend_skew__slps", "F5_tri_alpha__slps", "F6_tri_gvol__slps", "F7_tri_gdd__slps", "F8_tri_full_gates__slps", "F10_tri_full_gates__long_spot", "F11_tri_vov_dampen__long_spot", "F12_quad_funding_carry__slps"):
            d["policies"][pid]["summary"]["sharpe"] = 0.50

    def _base_copy1():
        return copy.deepcopy(base1)

    def _base_copy2():
        return copy.deepcopy(base2)

    def _muts(d):
        d["pbo_sharpe"]["pbo"] = 0.25
    def _muts2(d):
        d["pbo_sharpe"]["pbo_evaluable"] = False
    def _muts3(d):
        d["policies"]["F2_trend_ts_xs__slps"]["dsr_12"] = 0.79
    def _muts4(d):
        d["policies"]["F2_trend_ts_xs__slps"]["cost_2x_summary"]["sharpe"] = 0.59
    def _muts5(d):
        d["policies"]["F2_trend_ts_xs__slps"]["summary"]["ann_vol"] = 0.26
    def _muts6(d):
        d["policies"]["F2_trend_ts_xs__slps"]["summary"]["annual_cost_drag"] = 0.025
    def _muts7(d):
        d["policies"]["F2_trend_ts_xs__slps"]["liquidation_events"] = 1
    def _muts8(d):
        d["integrity"] = {"firewall_ok": False, "causality_ok": True, "caps_ok": True, "readiness_day1_ok": True}

    for mut in [_muts, _muts2, _muts3, _muts4, _muts5, _muts6, _muts7, _muts8]:
        d1 = _base_copy1()
        d2 = _base_copy2()
        mut(d1)
        integ = {"firewall_ok": True, "causality_ok": True, "caps_ok": True, "readiness_day1_ok": True}
        if "integrity" in d1:
            integ = d1["integrity"]
        res = evaluate_gates_and_select_finalist(d1, d2, integ)
        assert res["verdict"] == "REJECT_IN_DEVELOPMENT"
        assert res["finalist"] is None


def test_holdout_firewall_rejects_2024_dates(tmp_path):
    dates = pd.bdate_range("2023-01-02", periods=10).strftime("%Y-%m-%d").tolist()
    clean = _make_synthetic_study_panel(dates, ("SPY", "QQQ"))
    poisoned = _make_synthetic_study_panel(dates + ["2024-01-02"], ("SPY", "QQQ"))
    with pytest.raises(ValueError):
        run_candidate_f_dev_study(dev1_panel=poisoned, dev2_panel=clean, output_dir=tmp_path, run_irx_diagnostic=False)
    with pytest.raises(ValueError):
        run_candidate_f_dev_study(dev1_panel=clean, dev2_panel=poisoned, output_dir=tmp_path, run_irx_diagnostic=False)
    with pytest.raises(ValueError):
        run_candidate_f_window(clean, "w", "2024-01-02", ("SPY",))

def _run_synthetic_study(tmp_path, *, n_null_seeds=4, n_boot=200):
    dates = pd.bdate_range("2018-01-02", periods=860).strftime("%Y-%m-%d").tolist()
    assert max(dates) < "2024-01-01"
    macro = ("SPY", "QQQ", "IWM", "TLT", "GLD", "USO")
    dev1_panel = _make_synthetic_study_panel(dates, macro, (), seed_base=100)
    dev2_panel = _make_synthetic_study_panel(dates, macro, ("BTC", "ETH"), seed_base=200)
    eval_start = dates[590]

    run_candidate_f_dev_study(
        dev1_panel=dev1_panel,
        dev2_panel=dev2_panel,
        dev1_eval_start=eval_start,
        dev2_eval_start=eval_start,
        min_ready_assets=6,
        n_null_seeds=n_null_seeds,
        n_boot=n_boot,
        n_workers=1,
        output_dir=tmp_path,
        run_irx_diagnostic=False,
    )


def test_nonfinal_policy_cap_failure_breaks_study_integrity(tmp_path, monkeypatch):
    failed_pid = "F2_trend_ts_xs__slps"
    simulate = study.simulate_candidate_f_portfolio

    def fail_f2_double_cost(arrays, forecasts, cfg, *args, **kwargs):
        result = simulate(arrays, forecasts, cfg, *args, **kwargs)
        if cfg is study.CANDIDATE_F_CONFIGS[failed_pid] and kwargs["run_cfg"].cost_mult == 2.0:
            result["caps_invariants_ok"] = False
        return result

    monkeypatch.setattr(study, "simulate_candidate_f_portfolio", fail_f2_double_cost)
    _run_synthetic_study(tmp_path, n_null_seeds=1, n_boot=10)
    report = json.loads((tmp_path / "candidate_f_dev_v1.json").read_text(encoding="utf-8"))
    for window in ("dev1", "dev2"):
        policies = report[window]["policies"]
        assert policies[failed_pid]["caps_invariants_ok"] is False
        assert policies["F12_quad_funding_carry__slps"]["caps_invariants_ok"] is True
        assert report["integrity_evidence"][f"{window}_caps_all_ok"] is False
    assert report["evaluation"]["integrity_checks"]["caps_ok"] is False


def test_mini_end_to_end_synthetic_study_report_and_manifest(tmp_path):
    _run_synthetic_study(tmp_path)
    json_path = tmp_path / "candidate_f_dev_v1.json"
    md_path = tmp_path / "candidate_f_dev_v1.md"
    assert json_path.exists()
    assert md_path.exists()

    def _reject_const(c):
        raise ValueError(f"Non-finite JSON constant: {c}")

    report = json.loads(json_path.read_text(encoding="utf-8"), parse_constant=_reject_const)
    assert report["study_version"] == "v1.2.1"
    assert report["evaluation"]["verdict"] == "REJECT_IN_DEVELOPMENT"
    ev_info = report["integrity_evidence"]
    assert ev_info["dev1_probe"]["passed"] is True
    assert ev_info["dev1_probe"]["future_perturbation_ok"] is True
    assert ev_info["dev1_probe"]["cross_market_h1_ok"] is None
    assert ev_info["dev2_probe"]["passed"] is True
    assert ev_info["dev2_probe"]["future_perturbation_ok"] is True
    assert ev_info["dev2_probe"]["cross_market_h1_ok"] is True
    assert ev_info["dev1_caps_all_ok"] is True
    assert ev_info["dev2_caps_all_ok"] is True
    assert ev_info["dev1_readiness_day1"]["n_ready"] >= 6
    assert ev_info["dev2_readiness_day1"]["n_ready"] >= 6
    assert report["evaluation"]["integrity_checks"] == {
        "firewall_ok": True,
        "causality_ok": True,
        "caps_ok": True,
        "readiness_day1_ok": True,
    }
    for w in ("dev1", "dev2"):
        assert set(report[w]["policies"].keys()) == set(POLICY_ORDER)
        for pid in POLICY_ORDER:
            p = report[w]["policies"][pid]
            for key in (
                "dsr_12",
                "joint_null_p95_sharpe",
                "factor_alpha_ann",
                "factor_alpha_n_obs",
                "factor_alpha_factors_used",
                "factor_alpha_expected_factors",
                "factor_alpha_full_model_ok",
                "caps_invariants_ok",
                "cost_2x_summary",
                "moc_summary",
            ):
                assert key in p
            assert "p_holm_sharpe_m12" in p["bootstrap_vs_spy"]

    hashes = report["manifest"]["code_and_registry_sha256"]
    assert len(hashes) == 6
    assert all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in hashes.values())

    md_text = md_path.read_text(encoding="utf-8")
    for header in (
        "# Candidate F Development Study Report",
        "## Dev 1 — Macro ETFs (2008–2016)",
        "## Dev 2 — Multi-Asset Macro + Crypto (2020–2023)",
        "## Gates 1–8 Scorecard",
        "## SHA-256 Manifest",
    ):
        assert header in md_text


def test_stage7_hardening_irx_isolation_and_fail_closed(tmp_path, monkeypatch):
    # 1. Requesting >= 2024-01-01 dates raises ValueError immediately
    with pytest.raises(ValueError):
        load_dev_irx_daily_yield(["2023-12-29", "2024-01-02"], cache_dir=tmp_path)

    # 2. Poisoned isolated cache file containing a 2024-01-02 ts_ms raises ValueError (never swallowed)
    ts_2023 = int(datetime(2023, 1, 3, tzinfo=UTC).timestamp() * 1000)
    ts_2024 = int(datetime(2024, 1, 2, tzinfo=UTC).timestamp() * 1000)
    poisoned_path = tmp_path / "tbill_irx_dev_2023-01-02_2023-01-05.parquet"
    pl.DataFrame(
        {"ts_ms": [ts_2023, ts_2024], "tbill_ann_yield": [0.04, 0.05]},
        schema={"ts_ms": pl.Int64, "tbill_ann_yield": pl.Float64},
    ).write_parquet(poisoned_path)
    with pytest.raises(ValueError):
        load_dev_irx_daily_yield(["2023-01-02", "2023-01-05"], cache_dir=tmp_path)

    # 3. Valid pre-2024 isolated cache loads cleanly without calling yf.download
    valid_path = tmp_path / "tbill_irx_dev_2023-01-02_2023-01-04.parquet"
    ts_jan2 = int(datetime(2023, 1, 2, tzinfo=UTC).timestamp() * 1000)
    ts_jan3 = int(datetime(2023, 1, 3, tzinfo=UTC).timestamp() * 1000)
    pl.DataFrame(
        {"ts_ms": [ts_jan2, ts_jan3], "tbill_ann_yield": [0.045, 0.050]},
        schema={"ts_ms": pl.Int64, "tbill_ann_yield": pl.Float64},
    ).write_parquet(valid_path)

    def _must_not_download(*args, **kwargs):
        raise AssertionError("must not download")

    monkeypatch.setattr("ml_bot.candidate_f_study.yf.download", _must_not_download)
    out = load_dev_irx_daily_yield(["2023-01-02", "2023-01-03", "2023-01-04"], cache_dir=tmp_path)
    assert out is not None
    assert out == pytest.approx(
        np.array([0.045, 0.050, 0.050], dtype=np.float64) / BARS_PER_YEAR,
        abs=1e-15,
    )

    # 5. Missing annual_cost_drag fails Gate 7 closed (isolated from all other gates)
    d1 = _make_gate_window(default_sr=1.0, factors=DEV1_FACTORS)
    d2 = _make_gate_window(default_sr=1.0, factors=DEV2_FACTORS)
    for d in (d1, d2):
        d["policies"]["F1_trend_ts_only__slps"]["summary"]["sharpe"] = 0.50
        d["policies"]["F9_trend_ts_xs__long_spot"]["summary"]["sharpe"] = 0.50
        d["policies"]["F2_trend_ts_xs__slps"]["summary"]["sharpe"] = 1.00
        for pid in (
            "F3_trend_vov__slps",
            "F4_trend_skew__slps",
            "F5_tri_alpha__slps",
            "F6_tri_gvol__slps",
            "F7_tri_gdd__slps",
            "F8_tri_full_gates__slps",
            "F10_tri_full_gates__long_spot",
            "F11_tri_vov_dampen__long_spot",
            "F12_quad_funding_carry__slps",
        ):
            d["policies"][pid]["summary"]["sharpe"] = 0.50
    integrity = {"firewall_ok": True, "causality_ok": True, "caps_ok": True, "readiness_day1_ok": True}
    baseline_res = evaluate_gates_and_select_finalist(d1, d2, integrity)
    assert baseline_res["verdict"] == "PROMOTE_TO_PROPOSAL"
    assert baseline_res["finalist"] == "F2_trend_ts_xs__slps"

    del d1["policies"]["F2_trend_ts_xs__slps"]["summary"]["annual_cost_drag"]
    res = evaluate_gates_and_select_finalist(d1, d2, integrity)
    assert res["verdict"] == "REJECT_IN_DEVELOPMENT"
    assert res["finalist"] is None
    f2_gates = res["scorecard"]["F2_trend_ts_xs__slps"]["gates"]
    assert f2_gates["gate7_friction_vol"] is False
    assert f2_gates["gate7_sub"]["cost_drag_ok"] is False
    assert f2_gates["gate7_sub"]["cost_2x_ok"] is True
    assert f2_gates["gate7_sub"]["vol_ceil_ok"] is True
    assert f2_gates["gate1_benchmarks_mdd"] is True
    assert f2_gates["gate2_joint_null_p95"] is True
    assert f2_gates["gate3_factor_alpha_pos"] is True
    assert f2_gates["gate5_cscv_pbo"] is True
    assert f2_gates["gate6_dsr"] is True
    assert f2_gates["gate8_integrity"] is True

    # 6. Bootstrap one-sided vs two-sided p-values when r_a < r_b
    rng = np.random.default_rng(123)
    r_bad = rng.normal(0.0003, 0.01, size=400)
    r_good = r_bad + 0.003
    boot = paired_moving_block_bootstrap(r_bad, r_good, block_len=10, n_boot=500, seed=42)
    assert "p_value_sharpe_diff_two_sided" in boot
    assert "p_value_log_ret_diff_two_sided" in boot
    assert boot["p_value_sharpe_diff"] > 0.95
    assert boot["p_value_log_ret_diff"] > 0.95
    assert boot["p_value_sharpe_diff_two_sided"] < 0.05
    assert boot["p_value_log_ret_diff_two_sided"] < 0.05


def _make_passing_f2_pair():
    d1 = _make_gate_window(default_sr=1.0, factors=DEV1_FACTORS)
    d2 = _make_gate_window(default_sr=1.0, factors=DEV2_FACTORS)
    for base in (d1, d2):
        base["policies"]["F1_trend_ts_only__slps"]["summary"]["sharpe"] = 0.50
        base["policies"]["F9_trend_ts_xs__long_spot"]["summary"]["sharpe"] = 0.50
        base["policies"]["F2_trend_ts_xs__slps"]["summary"]["sharpe"] = 1.00
        for pid in (
            "F3_trend_vov__slps",
            "F4_trend_skew__slps",
            "F5_tri_alpha__slps",
            "F6_tri_gvol__slps",
            "F7_tri_gdd__slps",
            "F8_tri_full_gates__slps",
            "F10_tri_full_gates__long_spot",
            "F11_tri_vov_dampen__long_spot",
            "F12_quad_funding_carry__slps",
        ):
            base["policies"][pid]["summary"]["sharpe"] = 0.50
    return d1, d2


def test_m2_fail_closed_gate_mutations():
    clean_integ = {
        "firewall_ok": True,
        "causality_ok": True,
        "caps_ok": True,
        "readiness_day1_ok": True,
    }
    d1_ok, d2_ok = _make_passing_f2_pair()
    ok_res = evaluate_gates_and_select_finalist(d1_ok, d2_ok, clean_integ)
    assert ok_res["verdict"] == "PROMOTE_TO_PROPOSAL"
    assert ok_res["finalist"] == "F2_trend_ts_xs__slps"

    mutations = [
        ("missing_liq", lambda d1, d2, ic: d1["policies"]["F2_trend_ts_xs__slps"].pop("liquidation_events")),
        ("missing_degen", lambda d1, d2, ic: d1["policies"]["F2_trend_ts_xs__slps"].pop("factor_alpha_is_degenerate")),
        ("inf_sharpe", lambda d1, d2, ic: d1["policies"]["F2_trend_ts_xs__slps"]["summary"].__setitem__("sharpe", float("inf"))),
        ("neg_pbo", lambda d1, d2, ic: d1["pbo_sharpe"].__setitem__("pbo", -0.1)),
        ("dsr_gt_1", lambda d1, d2, ic: d1["policies"]["F2_trend_ts_xs__slps"].__setitem__("dsr_12", 1.5)),
        ("neg_inf_drag", lambda d1, d2, ic: d1["policies"]["F2_trend_ts_xs__slps"]["summary"].__setitem__("annual_cost_drag", float("-inf"))),
        ("neg_drag", lambda d1, d2, ic: d1["policies"]["F2_trend_ts_xs__slps"]["summary"].__setitem__("annual_cost_drag", -0.01)),
        ("low_null_seeds", lambda d1, d2, ic: d1.__setitem__("joint_null_seed_count", 2)),
        ("missing_integ_key", lambda d1, d2, ic: ic.pop("causality_ok")),
        ("non_bool_integ_val", lambda d1, d2, ic: ic.__setitem__("caps_ok", "true")),
    ]
    for label, mutate in mutations:
        d1, d2 = _make_passing_f2_pair()
        ic = dict(clean_integ)
        mutate(d1, d2, ic)
        res = evaluate_gates_and_select_finalist(d1, d2, ic)
        assert res["verdict"] == "REJECT_IN_DEVELOPMENT", f"mutation {label} did not reject"
        assert res["finalist"] is None, f"mutation {label} selected finalist"


def test_m3_gate3_full_factor_model_enforcement():
    clean_integ = {
        "firewall_ok": True,
        "causality_ok": True,
        "caps_ok": True,
        "readiness_day1_ok": True,
    }
    # 1. Reduced factor_alpha_factors_used fails Gate 3 closed
    d1, d2 = _make_passing_f2_pair()
    d1["policies"]["F2_trend_ts_xs__slps"]["factor_alpha_factors_used"] = ["SPY", "TLT"]
    res = evaluate_gates_and_select_finalist(d1, d2, clean_integ)
    assert res["verdict"] == "REJECT_IN_DEVELOPMENT"
    assert res["scorecard"]["F2_trend_ts_xs__slps"]["gates"]["gate3_factor_alpha_pos"] is False

    # 2. Missing factor column in run_candidate_f_window -> full_model_ok is False & Gate 3 fails
    dates = pd.bdate_range("2018-01-02", periods=860).strftime("%Y-%m-%d").tolist()
    macro = ("SPY", "QQQ", "IWM", "TLT", "GLD", "USO")
    panel = _make_synthetic_study_panel(dates, macro, (), seed_base=404)
    eval_start = dates[590]
    w_missing = run_candidate_f_window(
        panel,
        window_name="missing_factor",
        eval_start_date=eval_start,
        factor_symbols=("SPY", "TLT", "MISSING_FACTOR"),
        min_ready_assets=6,
        n_null_seeds=2,
        n_boot=50,
        n_workers=1,
        run_irx_diagnostic=False,
    )
    f2_m = w_missing["policies"]["F2_trend_ts_xs__slps"]
    assert f2_m["factor_alpha_expected_factors"] == ["SPY", "TLT", "MISSING_FACTOR"]
    assert f2_m["factor_alpha_full_model_ok"] is False
    assert "MISSING_FACTOR" not in f2_m["factor_alpha_factors_used"]
    d1_m, d2_m = _make_passing_f2_pair()
    for k in (
        "factor_alpha_ann",
        "factor_alpha_is_degenerate",
        "factor_alpha_n_obs",
        "factor_alpha_factors_used",
        "factor_alpha_expected_factors",
        "factor_alpha_full_model_ok",
    ):
        d1_m["policies"]["F2_trend_ts_xs__slps"][k] = f2_m[k]
    res_m = evaluate_gates_and_select_finalist(d1_m, d2_m, clean_integ)
    assert res_m["scorecard"]["F2_trend_ts_xs__slps"]["gates"]["gate3_factor_alpha_pos"] is False
    assert res_m["verdict"] == "REJECT_IN_DEVELOPMENT"

    # 3. Constant factor column (zero variance) drops from factors_used -> full_model_ok False
    panel_const = panel.with_columns([
        pl.when(pl.col("symbol") == "GLD")
        .then(pl.lit(100.0))
        .otherwise(pl.col("open"))
        .alias("open"),
        pl.when(pl.col("symbol") == "GLD")
        .then(pl.lit(100.0))
        .otherwise(pl.col("high"))
        .alias("high"),
        pl.when(pl.col("symbol") == "GLD")
        .then(pl.lit(100.0))
        .otherwise(pl.col("low"))
        .alias("low"),
        pl.when(pl.col("symbol") == "GLD")
        .then(pl.lit(100.0))
        .otherwise(pl.col("close"))
        .alias("close"),
    ])
    w_const = run_candidate_f_window(
        panel_const,
        window_name="const_factor",
        eval_start_date=eval_start,
        factor_symbols=("SPY", "TLT", "GLD"),
        min_ready_assets=5,
        n_null_seeds=2,
        n_boot=50,
        n_workers=1,
        run_irx_diagnostic=False,
    )
    f2_c = w_const["policies"]["F2_trend_ts_xs__slps"]
    assert f2_c["factor_alpha_factors_used"] != f2_c["factor_alpha_expected_factors"]
    assert f2_c["factor_alpha_full_model_ok"] is False

    # Plugging w_const's factor fields into a passing fixture must fail Gate 3
    d1, d2 = _make_passing_f2_pair()
    for k in (
        "factor_alpha_ann",
        "factor_alpha_is_degenerate",
        "factor_alpha_n_obs",
        "factor_alpha_factors_used",
        "factor_alpha_expected_factors",
        "factor_alpha_full_model_ok",
    ):
        d1["policies"]["F2_trend_ts_xs__slps"][k] = f2_c[k]
    res_c = evaluate_gates_and_select_finalist(d1, d2, clean_integ)
    assert res_c["scorecard"]["F2_trend_ts_xs__slps"]["gates"]["gate3_factor_alpha_pos"] is False
    assert res_c["verdict"] == "REJECT_IN_DEVELOPMENT"


def test_m4_and_c1_irx_validation_and_offline_transport(tmp_path, monkeypatch):
    # 1. Reject unsorted & non-canonical dates
    with pytest.raises(ValueError):
        load_dev_irx_daily_yield(["2023-01-03", "2023-01-02"], cache_dir=tmp_path)
    with pytest.raises(ValueError):
        load_dev_irx_daily_yield(["2023-1-2", "2023-01-03"], cache_dir=tmp_path)

    # 2. Reject MultiIndex response containing valid dev yield AND future-dated NaN row
    #    WITHOUT writing the isolated cache file
    cache_dir_nan = tmp_path / "irx_nan"
    idx_bad = pd.to_datetime(["2023-01-02", "2024-01-02"])
    raw_bad = pd.DataFrame(
        {
            ("Close", "^IRX"): [4.5, float("nan")],
            ("Open", "^IRX"): [4.5, float("nan")],
        },
        index=idx_bad,
    )
    monkeypatch.setattr("ml_bot.candidate_f_study.yf.download", lambda *a, **k: raw_bad)
    with pytest.raises(ValueError):
        load_dev_irx_daily_yield(["2023-01-02", "2023-01-03"], cache_dir=cache_dir_nan)
    assert not (cache_dir_nan / "tbill_irx_dev_2023-01-02_2023-01-03.parquet").exists()

    # Restore real yf.download and run offline through historical_yfinance_guard
    import threading
    import requests
    import yfinance as yf
    import yfinance.cache as yf_cache
    import yfinance.data as yf_data
    import yfinance.multi as yf_multi

    monkeypatch.undo()
    recorded: list[tuple[str, dict]] = []
    lock = threading.Lock()

    class _FakeResponse:
        def __init__(self, url: str, payload: dict, status_code: int = 200, text: str | None = None):
            self.url = url
            self._payload = payload
            self.status_code = status_code
            self.text = text if text is not None else json.dumps(payload)
            self.content = self.text.encode("utf-8")
            self.cookies = {}
            self.headers = {"content-type": "application/json"}
            self.ok = 200 <= status_code < 400

        def json(self):
            return self._payload

        def raise_for_status(self):
            if not self.ok:
                raise requests.HTTPError(f"HTTP {self.status_code}")

    def _fake_get(url, params=None, **kwargs):
        url_str = str(url)
        param_dict = dict(params) if params else {}
        with lock:
            recorded.append((url_str, param_dict))
        if "getcrumb" in url_str:
            return _FakeResponse(url_str, {}, text="dummycrumb")
        if "fc.yahoo.com" in url_str:
            return _FakeResponse(url_str, {}, text="ok")
        if "/v8/finance/chart/" in url_str:
            ts = [
                int(pd.Timestamp("2023-01-03 14:20:00", tz="America/Chicago").timestamp()),
                int(pd.Timestamp("2023-01-04 14:20:00", tz="America/Chicago").timestamp()),
            ]
            payload = {
                "chart": {
                    "result": [{
                        "meta": {
                            "symbol": "^IRX",
                            "exchangeTimezoneName": "America/Chicago",
                            "timezone": "CST",
                            "currency": "USD",
                            "instrumentType": "INDEX",
                            "priceHint": 2,
                            "validRanges": ["1d", "5d", "1mo"],
                        },
                        "timestamp": ts,
                        "indicators": {
                            "quote": [{
                                "open": [4.50, 4.60],
                                "high": [4.55, 4.65],
                                "low": [4.45, 4.55],
                                "close": [4.50, 4.60],
                                "volume": [0, 0],
                            }],
                            "adjclose": [{"adjclose": [4.50, 4.60]}],
                        },
                    }],
                    "error": None,
                }
            }
            return _FakeResponse(url_str, payload)
        raise AssertionError(f"Unexpected Yahoo URL requested: {url_str}")

    class _FakeSession(requests.Session):
        def get(self, url, params=None, **kwargs):
            return _fake_get(url, params=params, **kwargs)

    fake_session = _FakeSession()
    yd = yf_data.YfData()
    orig_session = yd._session
    orig_cookie = yd._cookie
    orig_crumb = yd._crumb
    monkeypatch.setattr(yf_cache, "get_tz_cache", lambda: yf_cache._TzCacheDummy())
    monkeypatch.setattr(yf_multi, "new_session", lambda: fake_session)
    monkeypatch.setattr(yf_data, "new_session", lambda: fake_session)
    monkeypatch.setattr(yd, "_session", fake_session)
    monkeypatch.setattr(yd, "_cookie", None)
    monkeypatch.setattr(yd, "_crumb", "dummycrumb")
    try:
        cache_dir_ok = tmp_path / "irx_ok"
        out = load_dev_irx_daily_yield(
            ["2023-01-03", "2023-01-04"], cache_dir=cache_dir_ok
        )
    finally:
        yd._session = orig_session
        yd._cookie = orig_cookie
        yd._crumb = orig_crumb

    assert out is not None
    assert out == pytest.approx(np.array([0.045, 0.046], dtype=np.float64) / BARS_PER_YEAR, abs=1e-12)
    chart_calls = []
    for url_str, params in recorded:
        low_url = url_str.lower()
        assert "quotesummary" not in low_url
        assert "/info" not in low_url
        lower_keys = {str(k).lower() for k in params.keys()}
        assert "range" not in lower_keys
        assert "period" not in lower_keys
        if "/v8/finance/chart/" in url_str:
            chart_calls.append((url_str, params))
    assert len(chart_calls) == 1
    url_str, params = chart_calls[0]
    assert "%5EIRX" in url_str.upper() or "^IRX" in url_str.upper()
    max_p2 = int(pd.Timestamp("2023-01-05", tz="America/Chicago").timestamp())
    assert isinstance(params["period1"], int) and not isinstance(params["period1"], bool)
    assert isinstance(params["period2"], int) and not isinstance(params["period2"], bool)
    assert params["period1"] < params["period2"] <= max_p2
    assert str(params.get("interval", "")).lower() == "1d"
    assert (cache_dir_ok / "tbill_irx_dev_2023-01-03_2023-01-04.parquet").exists()


def test_h3_validate_panel_firewall_rejects_ts_date_mismatch():
    mismatched = pl.DataFrame(
        {
            "symbol": ["SPY"],
            "date": ["2023-12-29"],
            "ts_ms": pl.Series([1704067200000], dtype=pl.Int64),
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
        }
    )
    with pytest.raises(ValueError):
        _validate_panel_firewall(mismatched, "mismatch_panel")


def test_l1_complete_calendar_coverage_guard():
    with pytest.raises(ValueError):
        compound_calendar_returns_to_nyse(
            [],
            np.array([], dtype=np.float64),
            ["2022-01-07", "2022-01-10"],
            require_complete_coverage=True,
        )
    # Missing Sunday 2022-01-09 inside bucket (2022-01-07, 2022-01-10]
    with pytest.raises(ValueError):
        compound_calendar_returns_to_nyse(
            ["2022-01-07", "2022-01-08", "2022-01-10"],
            np.array([0.01, 0.02, 0.03]),
            ["2022-01-07", "2022-01-10"],
            require_complete_coverage=True,
        )


def test_verify_study_causality_probe_mixed_panel():
    dates = pd.bdate_range("2018-01-02", periods=700).strftime("%Y-%m-%d").tolist()
    panel = _make_synthetic_study_panel(
        dates, ("SPY", "QQQ", "IWM", "TLT", "GLD", "USO"), ("BTC", "ETH"), seed_base=303
    )
    eval_start = dates[590]
    probe = verify_study_causality_probe(
        panel,
        eval_start,
        "F12_quad_funding_carry__slps",
        require_cross_market=True,
    )
    assert probe["passed"] is True
    assert probe["future_perturbation_ok"] is True
    assert probe["cross_market_h1_executed"] is True
    assert probe["cross_market_h1_macro_perturbed"] is True
    assert probe["cross_market_h1_crypto_nonzero"] is True
    assert probe["cross_market_h1_ok"] is True
    assert probe["h1_bar_date"] is not None
    assert probe["policy_id"] == "F12_quad_funding_carry__slps"
    assert probe["cut_date"] >= eval_start


def test_m2_symbol_classification_and_nonvacuous_cross_market_probe():
    dates = pd.bdate_range("2018-01-02", periods=700).strftime("%Y-%m-%d").tolist()
    macro = ("SPY", "QQQ", "IWM", "TLT", "GLD", "USO")
    eval_start = dates[590]

    # 1. Misclassified BTC (is_macro=True) and SPY (is_macro=False) and null is_macro rejected
    mixed = _make_synthetic_study_panel(dates[:20], macro, ("BTC",), seed_base=501)
    bad_btc = mixed.with_columns(
        pl.when(pl.col("symbol") == "BTC")
        .then(pl.lit(True))
        .otherwise(pl.col("is_macro"))
        .alias("is_macro")
    )
    with pytest.raises(ValueError):
        _validate_panel_firewall(bad_btc, "bad_btc")

    bad_spy = mixed.with_columns(
        pl.when(pl.col("symbol") == "SPY")
        .then(pl.lit(False))
        .otherwise(pl.col("is_macro"))
        .alias("is_macro")
    )
    with pytest.raises(ValueError):
        _validate_panel_firewall(bad_spy, "bad_spy")

    null_is_macro = mixed.with_columns(
        pl.when(pl.col("symbol") == "BTC")
        .then(pl.lit(None, dtype=pl.Boolean))
        .otherwise(pl.col("is_macro"))
        .alias("is_macro")
    )
    with pytest.raises(ValueError):
        _validate_panel_firewall(null_is_macro, "null_is_macro")

    # 2. Macro-only panel fails when require_cross_market=True
    macro_only = _make_synthetic_study_panel(dates, macro, (), seed_base=502)
    probe_macro = verify_study_causality_probe(
        macro_only,
        eval_start,
        "F12_quad_funding_carry__slps",
        require_cross_market=True,
    )
    assert probe_macro["passed"] is False
    assert probe_macro["cross_market_h1_ok"] is False
    assert probe_macro["cross_market_h1_executed"] is False

    # 3. Mixed panel with zero active crypto exposure (crypto only on last 10 bars, never ready)
    macro_full = _make_synthetic_study_panel(dates, macro, (), seed_base=503)
    crypto_short = _make_synthetic_study_panel(dates[-10:], (), ("BTC",), seed_base=504)
    mixed_zero_crypto = pl.concat([macro_full, crypto_short], how="vertical")
    probe_zero_crypto = verify_study_causality_probe(
        mixed_zero_crypto,
        eval_start,
        "F12_quad_funding_carry__slps",
        require_cross_market=True,
    )
    assert probe_zero_crypto["passed"] is False
    assert probe_zero_crypto["cross_market_h1_ok"] is False
    assert probe_zero_crypto["cross_market_h1_crypto_nonzero"] is False


def test_m2_gate7_strict_frozen_tau_mutations():
    clean_integ = {
        "firewall_ok": True,
        "causality_ok": True,
        "caps_ok": True,
        "readiness_day1_ok": True,
    }
    mutations = [
        ("dev2_tau_inf", lambda d1, d2: d2["policies"]["F2_trend_ts_xs__slps"].__setitem__("tau", float("inf"))),
        ("dev2_tau_false", lambda d1, d2: d2["policies"]["F2_trend_ts_xs__slps"].__setitem__("tau", False)),
        ("dev2_tau_zero", lambda d1, d2: d2["policies"]["F2_trend_ts_xs__slps"].__setitem__("tau", 0.0)),
        (
            "dev1_tau_1_vol_090",
            lambda d1, d2: (
                d1["policies"]["F2_trend_ts_xs__slps"].__setitem__("tau", 1.0),
                d1["policies"]["F2_trend_ts_xs__slps"]["summary"].__setitem__("ann_vol", 0.90),
            ),
        ),
        ("dev1_tau_missing", lambda d1, d2: d1["policies"]["F2_trend_ts_xs__slps"].pop("tau")),
    ]
    for label, mutate in mutations:
        d1, d2 = _make_passing_f2_pair()
        mutate(d1, d2)
        res = evaluate_gates_and_select_finalist(d1, d2, clean_integ)
        assert res["verdict"] == "REJECT_IN_DEVELOPMENT", f"{label} did not reject"
        assert res["finalist"] is None, f"{label} selected finalist"
        assert res["scorecard"]["F2_trend_ts_xs__slps"]["gates"]["gate7_friction_vol"] is False, (
            f"{label} passed gate7"
        )


def test_m2_unbypassable_production_seed_floor():
    clean_integ = {
        "firewall_ok": True,
        "causality_ok": True,
        "caps_ok": True,
        "readiness_day1_ok": True,
    }
    d1, d2 = _make_passing_f2_pair()
    d1["joint_null_seed_count"] = 2
    d2["joint_null_seed_count"] = 2
    res = evaluate_gates_and_select_finalist(d1, d2, clean_integ, min_joint_null_seeds=2)
    assert res["verdict"] == "REJECT_IN_DEVELOPMENT"
    assert res["finalist"] is None
    assert res["scorecard"]["F2_trend_ts_xs__slps"]["gates"]["gate2_joint_null_p95"] is False


def test_m3_frozen_dev2_factors_enforced():
    clean_integ = {
        "firewall_ok": True,
        "causality_ok": True,
        "caps_ok": True,
        "readiness_day1_ok": True,
    }
    d1, d2 = _make_passing_f2_pair()
    d2["expected_factor_symbols"] = ["SPY", "TLT", "GLD"]
    f2_d2 = d2["policies"]["F2_trend_ts_xs__slps"]
    f2_d2["factor_alpha_expected_factors"] = ["SPY", "TLT", "GLD"]
    f2_d2["factor_alpha_factors_used"] = ["SPY", "TLT", "GLD"]
    f2_d2["factor_alpha_full_model_ok"] = True
    res = evaluate_gates_and_select_finalist(d1, d2, clean_integ)
    assert res["verdict"] == "REJECT_IN_DEVELOPMENT"
    assert res["finalist"] is None
    assert res["scorecard"]["F2_trend_ts_xs__slps"]["gates"]["gate3_factor_alpha_pos"] is False


