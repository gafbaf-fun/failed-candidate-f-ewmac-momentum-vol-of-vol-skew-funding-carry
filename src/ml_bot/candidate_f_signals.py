"""Candidate F signals module.

Computes per-symbol technical/funding signals and cross-sectional transforms,
builds pooled FDM (factor-model de-correlation), and produces per-policy
smoothed forecasts.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

BARS_PER_YEAR: float = 252.0
G_VOL_NEUTRAL: float = 0.75
G_VOL_K: float = 10.0
G_DD_NEUTRAL: float = 1.0 - 0.5 / (1.0 + math.exp(1.0))  # 0.8655292893150025


@dataclass(frozen=True)
class CandidateFSignalConfig:
    policy_id: str
    arm: str
    tau: float
    alphas: tuple[str, ...]
    use_fdm: bool
    use_g_vol: bool
    use_g_dd: bool
    vov_dampen_only: bool = False


CANDIDATE_F_CONFIGS: dict[str, CandidateFSignalConfig] = {
    "F1_trend_ts_only__slps": CandidateFSignalConfig(
        policy_id="F1_trend_ts_only__slps", arm="SLPS", tau=0.20,
        alphas=("ts_only",), use_fdm=False, use_g_vol=False, use_g_dd=False,
    ),
    "F2_trend_ts_xs__slps": CandidateFSignalConfig(
        policy_id="F2_trend_ts_xs__slps", arm="SLPS", tau=0.20,
        alphas=("trend",), use_fdm=False, use_g_vol=False, use_g_dd=False,
    ),
    "F3_trend_vov__slps": CandidateFSignalConfig(
        policy_id="F3_trend_vov__slps", arm="SLPS", tau=0.20,
        alphas=("trend", "vov"), use_fdm=True, use_g_vol=False, use_g_dd=False,
    ),
    "F4_trend_skew__slps": CandidateFSignalConfig(
        policy_id="F4_trend_skew__slps", arm="SLPS", tau=0.20,
        alphas=("trend", "skew"), use_fdm=True, use_g_vol=False, use_g_dd=False,
    ),
    "F5_tri_alpha__slps": CandidateFSignalConfig(
        policy_id="F5_tri_alpha__slps", arm="SLPS", tau=0.20,
        alphas=("trend", "vov", "skew"), use_fdm=True, use_g_vol=False, use_g_dd=False,
    ),
    "F6_tri_gvol__slps": CandidateFSignalConfig(
        policy_id="F6_tri_gvol__slps", arm="SLPS", tau=0.20,
        alphas=("trend", "vov", "skew"), use_fdm=True, use_g_vol=True, use_g_dd=False,
    ),
    "F7_tri_gdd__slps": CandidateFSignalConfig(
        policy_id="F7_tri_gdd__slps", arm="SLPS", tau=0.20,
        alphas=("trend", "vov", "skew"), use_fdm=True, use_g_vol=False, use_g_dd=True,
    ),
    "F8_tri_full_gates__slps": CandidateFSignalConfig(
        policy_id="F8_tri_full_gates__slps", arm="SLPS", tau=0.20,
        alphas=("trend", "vov", "skew"), use_fdm=True, use_g_vol=True, use_g_dd=True,
    ),
    "F9_trend_ts_xs__long_spot": CandidateFSignalConfig(
        policy_id="F9_trend_ts_xs__long_spot", arm="LONG_SPOT", tau=0.15,
        alphas=("trend",), use_fdm=False, use_g_vol=False, use_g_dd=False,
    ),
    "F10_tri_full_gates__long_spot": CandidateFSignalConfig(
        policy_id="F10_tri_full_gates__long_spot", arm="LONG_SPOT", tau=0.15,
        alphas=("trend", "vov", "skew"), use_fdm=True, use_g_vol=True, use_g_dd=True,
    ),
    "F11_tri_vov_dampen__long_spot": CandidateFSignalConfig(
        policy_id="F11_tri_vov_dampen__long_spot", arm="LONG_SPOT", tau=0.15,
        alphas=("trend", "skew"), use_fdm=True, use_g_vol=True, use_g_dd=True,
        vov_dampen_only=True,
    ),
    "F12_quad_funding_carry__slps": CandidateFSignalConfig(
        policy_id="F12_quad_funding_carry__slps", arm="SLPS", tau=0.20,
        alphas=("trend", "vov", "skew", "carry"), use_fdm=True, use_g_vol=True, use_g_dd=True,
    ),
}


def normalise_signal_series(s: pd.Series, window: int = 256, min_obs: int = 64) -> pd.Series:
    arr = s.to_numpy(dtype=float, na_value=np.nan)
    x = pd.Series(np.where(np.isfinite(arr), arr, np.nan), index=s.index, dtype=float)
    abs_x = x.abs()
    cnt = abs_x.rolling(window, min_periods=1).count()
    mean_abs = abs_x.rolling(window, min_periods=min_obs).mean()
    valid = x.notna() & (cnt >= min_obs) & mean_abs.notna()
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(mean_abs < 1e-12, 0.0, np.clip(x * (10.0 / mean_abs), -20.0, 20.0))
    return pd.Series(np.where(valid, scaled, np.nan), index=s.index, dtype=float)


def compute_base_signals(panel: pl.DataFrame) -> dict[str, Any]:
    if panel.height == 0:
        raise ValueError("Empty panel")
    cols = ["symbol", "date", "close", "has_real_funding_8h", "funding_day_mean"]
    df = panel.select(cols).to_pandas()
    df = df.sort_values(["date", "symbol"])
    dates = sorted(df["date"].unique())
    symbols = sorted(df["symbol"].unique())

    close_df = df.pivot(index="date", columns="symbol", values="close")
    close_df = close_df.reindex(index=dates, columns=symbols)

    funding_df = df.pivot(index="date", columns="symbol", values="funding_day_mean")
    funding_df = funding_df.reindex(index=dates, columns=symbols)

    has_real_funding_df = (
        df.pivot(index="date", columns="symbol", values="has_real_funding_8h")
        .reindex(index=dates, columns=symbols)
        .astype("boolean")
        .fillna(False)
        .astype(bool)
    )

    log_ret_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    sigma_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    sigma_ann_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    ts_trend_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    xs_trend_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    trend_sign_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    vov_sign_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    m_vov_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    skew_sign_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    carry_sign_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    g_vol_star_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    u_df = pd.DataFrame(np.nan, index=dates, columns=symbols)

    for sym in symbols:
        first = close_df[sym].first_valid_index()
        if first is None:
            continue
        c = close_df[sym].loc[first:]
        idx = c.index
        c_prev = c.shift(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            log_r = np.log(c / c_prev)
        r = pd.Series(
            np.where(
                np.isfinite(c) & (c > 0.0) & np.isfinite(c_prev) & (c_prev > 0.0),
                log_r,
                np.nan,
            ),
            index=idx,
            dtype=float,
        )
        log_ret_df.loc[idx, sym] = r
        ewm32 = r.ewm(span=32, min_periods=32, adjust=True).std(bias=False)
        roll256 = r.rolling(256, min_periods=64).std(ddof=1)
        sig = 0.70 * ewm32 + 0.30 * roll256
        sig_ann = sig * math.sqrt(BARS_PER_YEAR)
        sigma_df.loc[idx, sym] = sig
        sigma_ann_df.loc[idx, sym] = sig_ann

        # 3-speed EWMAC (TS_trend)
        norm_ks = []
        for f, s in ((16, 64), (32, 128), (64, 256)):
            ema_f = c.ewm(span=f, min_periods=f, adjust=True).mean()
            ema_s = c.ewm(span=s, min_periods=s, adjust=True).mean()
            denom = c * sig
            raw_k = pd.Series(
                np.where((denom > 1e-12) & np.isfinite(denom), (ema_f - ema_s) / denom, np.nan),
                index=idx,
            )
            norm_ks.append(normalise_signal_series(raw_k))
        raw_ts_avg = (norm_ks[0] + norm_ks[1] + norm_ks[2]) / 3.0
        ts_t = normalise_signal_series(raw_ts_avg)
        ts_trend_df.loc[idx, sym] = ts_t

        # XS momentum raw u
        sig_lag = sig.shift(1)
        u_term = pd.Series(
            np.where(
                r.notna() & sig_lag.notna() & np.isfinite(sig_lag),
                r / np.maximum(sig_lag, 1e-8),
                np.nan,
            ),
            index=idx,
        )
        u_s = u_term.rolling(256, min_periods=256).sum()
        u_df.loc[idx, sym] = u_s

        # VoV_sign & m_vov
        v = r.rolling(21, min_periods=10).std(ddof=1)
        vov = v.rolling(64, min_periods=21).std(ddof=1)
        avg_vov = vov.rolling(256, min_periods=64).mean()
        ratio = pd.Series(
            np.where(vov.notna() & avg_vov.notna() & (avg_vov > 1e-12), vov / avg_vov, np.nan),
            index=idx,
        )
        q = -(ratio - 1.0)
        c64 = c.shift(64)
        with np.errstate(invalid="ignore", divide="ignore"):
            log_c_ratio = np.log(c / c64)
        d = pd.Series(
            np.where(
                np.isfinite(c) & (c > 0.0) & np.isfinite(c64) & (c64 > 0.0),
                np.where(log_c_ratio >= 0.0, 1.0, -1.0),
                np.nan,
            ),
            index=idx,
            dtype=float,
        )
        vov_t = normalise_signal_series(pd.Series(d * q, index=idx))
        vov_sign_df.loc[idx, sym] = vov_t
        m_vov_s = pd.Series(
            np.where(np.isfinite(ratio), np.clip(1.0 - np.maximum(0.0, ratio - 1.0), 0.25, 1.0), np.nan),
            index=idx,
        )
        m_vov_df.loc[idx, sym] = m_vov_s

        # Skew_sign
        skew_256 = r.rolling(256, min_periods=128).skew()
        skew_t = normalise_signal_series(-skew_256)
        skew_sign_df.loc[idx, sym] = skew_t

        # Carry_sign
        fund_s = funding_df[sym].reindex(idx).astype(float)
        real_s = has_real_funding_df[sym].reindex(idx).fillna(False).astype(bool)
        valid_fund = real_s & np.isfinite(fund_s)
        fund_masked = fund_s.where(valid_fund, np.nan)
        ewm_fund = fund_masked.ewm(span=21, min_periods=1, adjust=True, ignore_na=True).mean()
        carry_raw = pd.Series(
            np.where(
                valid_fund & sig.notna() & np.isfinite(sig) & ewm_fund.notna(),
                -ewm_fund / np.maximum(sig, 1e-8),
                np.nan,
            ),
            index=idx,
        )
        carry_t = normalise_signal_series(carry_raw).where(
            valid_fund & sig.notna() & np.isfinite(sig), np.nan
        )
        carry_sign_df.loc[idx, sym] = carry_t

        # g_vol_star
        ewm64 = r.ewm(span=64, min_periods=32, adjust=True).std(bias=False)
        rho_vol = pd.Series(
            np.where(
                ewm64.notna() & sig.notna() & (sig > 1e-12),
                ewm64 / sig,
                np.nan,
            ),
            index=idx,
        )
        g_vol_s = pd.Series(
            np.where(
                np.isfinite(rho_vol),
                (1.0 - 0.50 / (1.0 + np.exp(np.clip(-G_VOL_K * (rho_vol - 1.0), -50.0, 50.0)))) / G_VOL_NEUTRAL,
                np.nan,
            ),
            index=idx,
        )
        g_vol_star_df.loc[idx, sym] = g_vol_s

    # Cross-sectional XS_trend
    z_xs_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    for t in range(len(dates)):
        vals = u_df.iloc[t].to_numpy(dtype=float)
        mask = np.isfinite(vals)
        if mask.sum() < 3:
            continue
        mu = vals[mask].mean()
        sd = vals[mask].std(ddof=1)
        if sd < 1e-12:
            continue
        z = np.where(mask, (vals - mu) / sd, np.nan)
        z_xs_df.iloc[t] = z

    xs_trend_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    trend_sign_df = pd.DataFrame(np.nan, index=dates, columns=symbols)
    for sym in symbols:
        first = close_df[sym].first_valid_index()
        if first is None:
            continue
        idx = close_df[sym].loc[first:].index
        xs_t = normalise_signal_series(z_xs_df[sym].reindex(idx))
        trend_t = normalise_signal_series(0.50 * ts_trend_df[sym].reindex(idx) + 0.50 * xs_t)
        xs_trend_df.loc[idx, sym] = xs_t
        trend_sign_df.loc[idx, sym] = trend_t

    asset_ready_df = (
        np.isfinite(sigma_df)
        & np.isfinite(ts_trend_df)
        & np.isfinite(xs_trend_df)
        & np.isfinite(trend_sign_df)
        & np.isfinite(vov_sign_df)
        & np.isfinite(skew_sign_df)
    ).astype(bool)

    # Tidy signals_df
    tidy = pd.DataFrame({
        "date": np.repeat(dates, len(symbols)),
        "symbol": np.tile(symbols, len(dates)),
        "close": close_df.to_numpy(dtype=float).flatten(),
        "log_ret": log_ret_df.to_numpy(dtype=float).flatten(),
        "sigma": sigma_df.to_numpy(dtype=float).flatten(),
        "sigma_ann": sigma_ann_df.to_numpy(dtype=float).flatten(),
        "ts_trend": ts_trend_df.to_numpy(dtype=float).flatten(),
        "xs_trend": xs_trend_df.to_numpy(dtype=float).flatten(),
        "trend_sign": trend_sign_df.to_numpy(dtype=float).flatten(),
        "vov_sign": vov_sign_df.to_numpy(dtype=float).flatten(),
        "m_vov": m_vov_df.to_numpy(dtype=float).flatten(),
        "skew_sign": skew_sign_df.to_numpy(dtype=float).flatten(),
        "carry_sign": carry_sign_df.to_numpy(dtype=float).flatten(),
        "g_vol_star": g_vol_star_df.to_numpy(dtype=float).flatten(),
        "asset_ready": asset_ready_df.to_numpy(dtype=bool).flatten(),
    })
    # Reorder to match date-major ordering
    tidy = tidy.sort_values(["date", "symbol"]).reset_index(drop=True)

    signals_df = pl.DataFrame(tidy)
    _float_cols = [
        "close", "log_ret", "sigma", "sigma_ann", "ts_trend", "xs_trend",
        "trend_sign", "vov_sign", "m_vov", "skew_sign", "carry_sign", "g_vol_star",
    ]
    signals_df = signals_df.with_columns(
        [pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c) for c in _float_cols]
    )
    signals_df = signals_df.sort(["date", "symbol"])

    return {
        "dates": dates,
        "symbols": symbols,
        "close": close_df,
        "log_ret": log_ret_df,
        "sigma": sigma_df,
        "sigma_ann": sigma_ann_df,
        "ts_trend": ts_trend_df,
        "xs_trend": xs_trend_df,
        "trend_sign": trend_sign_df,
        "vov_sign": vov_sign_df,
        "m_vov": m_vov_df,
        "skew_sign": skew_sign_df,
        "carry_sign": carry_sign_df,
        "g_vol_star": g_vol_star_df,
        "asset_ready": asset_ready_df,
        "signals_df": signals_df,
    }


def compute_pooled_fdm(alpha_frames: dict[str, pd.DataFrame], ready_mask: pd.DataFrame, span: int = 512, min_periods: int = 128) -> tuple[pd.Series, pd.Series]:
    keys = list(alpha_frames.keys())
    K = len(keys)
    dates = ready_mask.index
    if K < 2:
        return pd.Series(1.0, index=dates), pd.Series(False, index=dates, dtype=bool)

    ready = ready_mask.to_numpy(dtype=bool)
    mats = [
        alpha_frames[k].reindex(index=ready_mask.index, columns=ready_mask.columns).to_numpy(dtype=float)
        for k in keys
    ]

    S = {}
    for a in range(K):
        for b in range(a, K):
            valid = ready & np.isfinite(mats[a]) & np.isfinite(mats[b])
            with np.errstate(invalid="ignore"):
                safe_prod = np.where(valid, mats[a] * mats[b], 0.0)
            counts = valid.sum(axis=1)
            row_mean = np.where(counts == 0, np.nan, safe_prod.sum(axis=1) / np.where(counts == 0, 1, counts))
            S[(a, b)] = (
                pd.Series(row_mean, index=dates)
                .ewm(span=span, min_periods=min_periods, adjust=True, ignore_na=True)
                .mean()
                .to_numpy(dtype=float)
            )
            S[(b, a)] = S[(a, b)]

    fdm = np.zeros(len(dates), dtype=float)
    is_fb = np.zeros(len(dates), dtype=bool)
    for t in range(len(dates)):
        S_mat = np.zeros((K, K), dtype=float)
        for a in range(K):
            for b in range(K):
                S_mat[a, b] = S[(a, b)][t]
        if not np.all(np.isfinite(S_mat)) or np.any(np.diag(S_mat) <= 1e-12):
            fdm[t] = 1.0
            is_fb[t] = True
            continue
        d = np.sqrt(np.diag(S_mat))
        C = S_mat / np.outer(d, d)
        quad = float(np.mean(C))
        if not math.isfinite(quad) or quad <= 0.01:
            fdm[t] = 1.0
            is_fb[t] = True
            continue
        fdm[t] = float(np.clip(1.0 / math.sqrt(quad), 1.0, math.sqrt(K)))
        is_fb[t] = False

    return pd.Series(fdm, index=dates), pd.Series(is_fb, index=dates, dtype=bool)


def build_config_forecasts(base: dict[str, Any], cfg: CandidateFSignalConfig) -> dict[str, Any]:
    dates = base["dates"]
    symbols = base["symbols"]
    ready = base["asset_ready"]
    alpha_map = {
        "ts_only": base["ts_trend"],
        "trend": base["trend_sign"],
        "vov": base["vov_sign"],
        "skew": base["skew_sign"],
        "carry": base["carry_sign"],
    }

    fdm = None
    fdm_is_fallback = None
    fdm_3 = None
    fdm_3_is_fallback = None
    fdm_4 = None
    fdm_4_is_fallback = None
    fdm_4_first_non_fallback_date = None
    carry_active_mask = None

    if cfg.vov_dampen_only:
        if cfg.use_fdm:
            fdm, fdm_fb = compute_pooled_fdm(
                {"trend": alpha_map["trend"], "skew": alpha_map["skew"]}, ready
            )
        else:
            fdm = pd.Series(1.0, index=dates)
            fdm_fb = pd.Series(False, index=dates, dtype=bool)
        blend = 0.50 * (alpha_map["trend"] + alpha_map["skew"])
        fc_raw = (base["m_vov"] * blend).mul(fdm, axis=0).clip(-20.0, 20.0)
        fdm_is_fallback = fdm_fb
    elif "carry" in cfg.alphas:
        if cfg.use_fdm:
            fdm_3, fdm_3_fb = compute_pooled_fdm(
                {"trend": alpha_map["trend"], "vov": alpha_map["vov"], "skew": alpha_map["skew"]}, ready
            )
            fdm_4, fdm_4_fb = compute_pooled_fdm(
                {"trend": alpha_map["trend"], "vov": alpha_map["vov"], "skew": alpha_map["skew"], "carry": alpha_map["carry"]}, ready
            )
        else:
            fdm_3 = pd.Series(1.0, index=dates)
            fdm_3_fb = pd.Series(False, index=dates, dtype=bool)
            fdm_4 = pd.Series(1.0, index=dates)
            fdm_4_fb = pd.Series(False, index=dates, dtype=bool)
        carry_active = ready & np.isfinite(alpha_map["carry"])
        avg_3 = (alpha_map["trend"] + alpha_map["vov"] + alpha_map["skew"]) / 3.0
        avg_4 = (alpha_map["trend"] + alpha_map["vov"] + alpha_map["skew"] + alpha_map["carry"]) / 4.0
        fc_3 = avg_3.mul(fdm_3, axis=0).clip(-20.0, 20.0)
        fc_4 = avg_4.mul(fdm_4, axis=0).clip(-20.0, 20.0)
        fc_raw = fc_4.where(carry_active, fc_3)
        fdm = fdm_3
        fdm_is_fallback = fdm_3_fb
        fdm_3 = fdm_3
        fdm_3_is_fallback = fdm_3_fb
        fdm_4 = fdm_4
        fdm_4_is_fallback = fdm_4_fb
        non_fallback_dates = fdm_4_fb.index[~fdm_4_fb]
        fdm_4_first_non_fallback_date = non_fallback_dates[0] if len(non_fallback_dates) > 0 else None
        carry_active_mask = carry_active
    else:
        if cfg.use_fdm and len(cfg.alphas) >= 2:
            fdm, fdm_fb = compute_pooled_fdm(
                {a: alpha_map[a] for a in cfg.alphas}, ready
            )
        else:
            fdm = pd.Series(1.0, index=dates)
            fdm_fb = pd.Series(False, index=dates, dtype=bool)
        avg = sum(alpha_map[a] for a in cfg.alphas) / float(len(cfg.alphas))
        fc_raw = avg.mul(fdm, axis=0).clip(-20.0, 20.0)
        fdm_is_fallback = fdm_fb

    fc_raw = fc_raw.where(ready, np.nan)

    fc_smooth = pd.DataFrame(np.nan, index=dates, columns=symbols)
    for sym in symbols:
        s = fc_raw[sym]
        if not s.notna().any():
            continue
        sm = s.ewm(alpha=0.5, adjust=False, ignore_na=True, min_periods=1).mean().clip(-20.0, 20.0)
        fc_smooth.loc[dates, sym] = sm.where(ready[sym], np.nan)

    return {
        "policy_id": cfg.policy_id,
        "cfg": cfg,
        "fc_raw": fc_raw,
        "fc_smooth": fc_smooth,
        "fdm": fdm,
        "fdm_is_fallback": fdm_is_fallback,
        "fdm_3": fdm_3,
        "fdm_3_is_fallback": fdm_3_is_fallback,
        "fdm_4": fdm_4,
        "fdm_4_is_fallback": fdm_4_is_fallback,
        "fdm_4_first_non_fallback_date": fdm_4_first_non_fallback_date,
        "carry_active_mask": carry_active_mask,
    }


def assert_eval_day1_readiness(base: dict[str, Any], config_forecasts: dict[str, dict[str, Any]], eval_start_date: str, min_ready_assets: int, required_ready_symbols: tuple[str, ...] = ()) -> dict[str, Any]:
    dates = base["dates"]
    if any(dates[i] > dates[i + 1] for i in range(len(dates) - 1)):
        raise ValueError("dates must be sorted ascending")
    d = None
    for x in dates:
        if x >= eval_start_date:
            d = x
            break
    if d is None:
        raise ValueError("No date >= eval_start_date")

    ready_syms = [s for s in base["symbols"] if bool(base["asset_ready"].loc[d, s])]
    if len(ready_syms) < min_ready_assets:
        raise ValueError(f"Only {len(ready_syms)} ready assets (< {min_ready_assets})")
    for s in required_ready_symbols:
        if s not in ready_syms:
            raise ValueError(f"Required symbol {s} not ready")

    for pid, res in config_forecasts.items():
        if res["cfg"].use_fdm:
            if "carry" in res["cfg"].alphas:
                if bool(res["fdm_3_is_fallback"].loc[d]):
                    raise ValueError(f"{pid}: FDM_3 fallback active on eval day 1 ({d})")
            else:
                if bool(res["fdm_is_fallback"].loc[d]):
                    raise ValueError(f"{pid}: FDM fallback active on eval day 1 ({d})")

    return {
        "eval_day1": d,
        "n_ready": len(ready_syms),
        "ready_symbols": ready_syms,
        "fdm_4_first_non_fallback_date": next(
            (res["fdm_4_first_non_fallback_date"] for res in config_forecasts.values() if res.get("fdm_4_first_non_fallback_date") is not None),
            None,
        ),
    }
