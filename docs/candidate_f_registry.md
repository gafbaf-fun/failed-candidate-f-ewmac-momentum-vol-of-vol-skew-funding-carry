# Candidate F Development Registry — Multi-Asset Carver Trend, VoV, Skew & Smooth Logistic Gates (`v1.2.1`)

> **Status:** FROZEN PRE-REGISTRATION v1.2.1 (Post-Opus 5.5 + Sonnet 5.6 + Codex gpt-6.3-astra Stage 7 Pre-Run Audits — Zero Study Runs or Dev Returns Computed, Zero `2024+` Holdout Data Requested; One Brief `2020-01-02..2020-01-03` Dev Probe Disclosed in §8.14; Full-Universe SLPS Confirmed; Primary Objective = Beating SPY on Net Profitability; N_F = 12 Unchanged; see §8 for all superseding amendments)
> **Source Inspiration:** Forensic audit of `Lucas-Joly-GH/trends-research` (`flagship_S183` + rewritten `Live/2_Engine/trading_book.py` & `Live/3_Portfolio/portfolio.py`), adapted for fractional Spot ETFs + Liquid/Hyperliquid Perpetuals and hardened against all failure modes documented in [candidate_c_closeout.md](https://github.com/gafbaf-fun/failed-candidate-c-ridge-ml-momentum-volatility-vix-regime/blob/main/docs/candidate_c_closeout.md), an unpublished stop-loss ablation, and [candidate_e_dev_v1.md](https://github.com/gafbaf-fun/failed-candidate-e-ema-trend-funding-open-interest-atr-cascade/blob/main/reports/candidate_e_dev_v1.md).
> **Holdout Firewall:** Development is strictly restricted to **`end < 2024-01-01`** (`dev_macro_2008_2016` and `dev_multi_2020_2023`). Zero `2024-01-01+` bars, prices, funding rates, or benchmarks may be fetched, read, computed, or inspected during development.

---

## 1. Executive Thesis & Architectural Motivation

Candidate F tests whether four portable, parameter-free building blocks from institutional Carver-style multi-alpha CTAs (specifically the upgraded `Live/` engine of `trends-research`) deliver genuine risk-adjusted alpha and cross-asset diversification on a **retail-scalable, fractional-sizing universe** (Alpaca zero-financing spot ETFs + Liquid/Hyperliquid perpetuals):

1. **Cross-Asset Breadth Beyond Equities & Gold:** Expanding to **12 liquid spot ETFs across 5 distinct asset classes** (Equities, Treasuries/Rates, Precious Metals, Energy/Broad Commodities, G10 FX) plus **3 major cryptos** (`BTC`, `ETH`, `SOL`) tests whether multi-asset trend breadth creates a low-correlation portfolio sleeve (`corr` vs. `SPY`).
2. **Orthogonal Non-Trend Alphas (`VoV × Direction` + Inverted `Skew` + Optional Perp Funding Carry):** Candidate F isolates whether **Vol-of-Vol × 64d Direction** (ride trends in calm vol-of-vol regimes, fade/dampen when vol-of-vol spikes) and **Inverted 256d Skewness** (`-skew`, long crash-risk premia) — combined via a causal **Universe-Pooled Forecast Diversification Multiplier (FDM)** — improve Sharpe and Calmar over pure trend.
3. **Smooth Logistic Gates (`Live/` `s_g_vol` & Strategy-P&L `s_g_dd`) Instead of Hard Stops:** An earlier unpublished ablation found that hard trailing stops lowered Sharpe through whipsaw stop-outs. Candidate F tests `Live/`'s continuous logistic dampers (`fast_vol / blended_vol` and per-asset 64d *strategy* P&L drawdown) scaled cleanly to the portfolio volatility target `tau` plus a `10%` Carver no-trade buffer. Note: `g_vol*` uses fixed `k_vol = 10.0` (per §8.2) while `g_dd*` scales to `tau` (per §8.2).
4. **Zero ML Fitting (Candidate C Anti-Overfitting Firewall):** Candidate C failed in evaluation (`PBO 33%–54%`, `DSR(100) 6%–33%`) because Ridge regression over 40 features learned bull-market intercepts and disabled shorts. Candidate F has **zero trained weights, zero regression intercepts, and zero in-sample parameter sweeps** — every weight is uniform (`1/N`), and every lookback is a pre-committed base-2 canonical calendar constant.

### Explicitly Forbidden Anti-Patterns (Hard Specification Exclusions)

| Excluded Pattern | Prior Falsification / Audit Finding | Candidate F Guardrail |
|---|---|---|
| Integer full-size futures truncation across 61 markets | `trends-research` audit: at `$100K–$1M` NAV only `1–18/61` contracts survive `np.trunc()` | Fractional ETF/perp weight sizing with explicit `min_trade_weight = 0.01` floor |
| Thesis `ig_strategy_183.py` overlay bugs (`vol / 0.20`, asset price-drop `dd_gate`, Panama `pct_change`) | Audit caught thesis `vol_gate` permanently halving >20% vol assets and `dd_gate` cutting *profitable shorts* | Strictly implement `Live/`'s fixed definitions (`ewm64_vol / blended_vol` and *strategy* P&L `s_g_dd`) |
| I.i.d. daily forecast shuffle null (`T17` in `trends-research`) | Shuffling daily signals destroys autocorrelation, blowing up turnover/costs (`null SR = -2.44`) | Mandatory joint circular-shift null (200 seeds) per §8.6 |
| ML meta-labeling / regression intercepts | Candidate C closeout: learned long-only bias, killed 60–83% of shorts | Zero ML layers; strictly rule-based `1/N` Carver forecast architecture |
| Unverified positive macro perp funding credit or uncharged spot leverage | Earlier internal finding: uncharged spot leverage inflates returns | Spot sleeve strictly `<= 1.0x` zero-borrow; macro shorts pay conservative `2.0%/yr` borrow/div drag with `0%` assumed funding credit |
| T-Bill cash yield mixed into trading Sharpe | Conflates risk-free carry (`+4.1%/yr`) with strategy skill | Primary simulation uses **`0%` cash yield**; T-Bill collateral yield (`%IRX`) reported strictly as a separate diagnostic appendix |
| Fabricating futures roll-yield carry on spot ETFs | Spot ETFs lack multi-month futures curves in free OHLCV | No fake ETF carry; Carry is restricted strictly to **real Binance 8h crypto perp funding** in Block D (`F12`) |

---

## 2. Universe, Windows, Data Oracles & Holdout Firewall

### 2.1 Frozen Development Universe (`15` Fractional Assets Across `6` Asset Classes)

All macro instruments are liquid, US-listed, zero-financing spot ETFs available on Alpaca (for spot longs), with liquid Liquid/Hyperliquid HIP-3 perp equivalents or ETF short proxies noted for the dual-venue arm:

| # | Asset Class | Symbol | ETF / Dev Oracle (`yfinance`, `auto_adjust=True`) | Earliest Live Date | Live Execution Venue (`LONG_SPOT` / `SLPS`) |
|---:|---|---|---|---|---|
| 1 | Equity | `SPY` | `SPY` (S&P 500) | `1993-01-29` | Alpaca Spot / Liquid `SP500` Perp Short |
| 2 | Equity | `QQQ` | `QQQ` (Nasdaq 100) | `1999-03-10` | Alpaca Spot / Liquid `NASDAQ100` Perp Short |
| 3 | Equity | `IWM` | `IWM` (Russell 2000) | `2000-05-26` | Alpaca Spot / Margin-Short ETF Proxy (`*`) |
| 4 | Bond (Long) | `TLT` | `TLT` (20+ Yr UST) | `2002-07-30` | Alpaca Spot / Liquid `TLT` Perp Short (`*`) |
| 5 | Bond (Mid) | `IEF` | `IEF` (7–10 Yr UST) | `2002-07-30` | Alpaca Spot / Margin-Short ETF Proxy (`*`) |
| 6 | Metals | `GLD` | `GLD` (Gold) | `2004-11-18` | Alpaca Spot / Liquid `GOLD` Perp Short |
| 7 | Metals | `SLV` | `SLV` (Silver) | `2006-04-28` | Alpaca Spot / Liquid `SILVER` Perp Short |
| 8 | Energy | `USO` | `USO` (WTI Crude) | `2006-04-10` | Alpaca Spot / Liquid `CL` Perp Short |
| 9 | Broad Cmdty | `DBC` | `DBC` (Commodities Basket) | `2006-02-06` | Alpaca Spot / Margin-Short ETF Proxy (`*`) |
| 10 | FX (USD) | `UUP` | `UUP` (US Dollar Index) | `2007-02-20` | Alpaca Spot / Margin-Short ETF Proxy (`*`) |
| 11 | FX (EUR) | `FXE` | `FXE` (Euro) | `2005-12-12` | Alpaca Spot / Margin-Short ETF Proxy (`*`) |
| 12 | FX (JPY) | `FXY` | `FXY` (Japanese Yen) | `2007-02-13` | Alpaca Spot / Margin-Short ETF Proxy (`*`) |
| 13 | Crypto | `BTC` | `BTC-USD` (Dev 2 OHLCV) + Binance `BTCUSDT` 8h funding | `2014-09-17` | Hyperliquid `UBTC` Spot / `BTC` Perp Short |
| 14 | Crypto | `ETH` | `ETH-USD` (Dev 2 OHLCV) + Binance `ETHUSDT` 8h funding | `2017-11-09` | Hyperliquid `UETH` Spot / `ETH` Perp Short |
| 15 | Crypto | `SOL` | `SOL-USD` (Dev 2 OHLCV) + Binance `SOLUSDT` 8h funding | `2020-04-10` | Hyperliquid `USOL` Spot / `SOL` Perp Short |

> **(`*`) Venue Liquidity Honesty Note:** Liquid HIP-3 FX perps (`EUR`, `JPY`, `GBP`) and rates (`2Y`/`10Y`) currently have thin OI (`$718K–$36M`, `< 5` whale positions) and fail workspace liquidity rules (`OI >= $10M`, `positions >= 100`). Therefore, any future **live** deployment of `SLPS` on symbols without deep Liquid perps MUST either route shorts via an equity/ETF margin brokerage (Alpaca/IBKR) with explicit borrow + dividend costs, OR deploy the **zero-borrow `LONG_SPOT` arm** (`F9–F11`), which is 100% executable on Alpaca + Hyperliquid Spot today with zero thin-venue exposure.

### 2.2 Strict Development Windows & Holdout Governance

1. **Dev 1 — Broad Macro ETFs (`dev_macro_2008_2016`, 12 ETFs):**
   - **Warmup:** `2007-03-01` through `2008-05-30` (`~315` NYSE trading days; all 12 ETFs are live on day 1 — zero backfilling or survivorship leakage).
   - **Evaluation Window:** **`2008-06-02` through `2016-12-30`** (`~2,163` NYSE trading days, `8.58` years). Spans the 2008 GFC crash, 2009 V-bottom, 2011 Euro/Gold/Bond crisis, 2013 taper tantrum, 2014–2015 oil/USD trend, and 2016 choppy range.
2. **Dev 2 — Full Multi-Asset Macro + Crypto (`dev_multi_2020_2023`, 15 Assets):**
   - **Warmup:** `2018-06-01` through `2020-08-31` (`~566` NYSE trading days; all 12 ETFs + `BTC` + `ETH` are 100% warmed up by evaluation day 1).
   - **Evaluation Window:** **`2020-09-01` through `2023-12-29`** (`839` NYSE trading days, `3.33` years). Spans the 2020–2021 bull mania, 2022 inflation/rate-hike bear market across stocks+bonds+crypto, and 2023 choppy recovery.
   - **Causal Dynamic Entry for `SOL`:** `SOL` (`2020-04-10` inception) enters the active universe **causally** on the first bar where `bars_seen >= MIN_WARMUP_BARS (256)` (~April 2021) — never backfilled before inception.
3. **Canonical Calendar & Execution Causality (Reusing `candidate_c_data.py` Convention):**
   - Master grid = completed **NYSE trading days** (`BARS_PER_YEAR = 252.0`, stamped `21:00:00 UTC`).
   - Weekend/holiday crypto bars (`BTC`, `ETH`, `SOL`) and 8h funding slots in `(D_{k-1}, D_k]` aggregate causally into NYSE session `D_k` (exact `candidate_c_data.py` bucketing).
   - **Primary Execution Timing (`next_open`):** Signals computed from completed close `t` execute strictly at **`open_{t+1}`** (zero same-bar close look-ahead; overnight close-to-open return accrues to prior weight `w_{t-1}`, intraday `open_{t+1} -> close_{t+1}` accrues to new weight `w_t`). MOC is reported only as a secondary diagnostic.
4. **Hard Holdout & Honesty Firewall:**
   - Every Candidate F data loader MUST enforce `end_date < date(2024, 1, 1)` by default (`allow_eval: bool = False`, raising `ValueError` otherwise).
   - **Honesty Disclosure on Post-Dev Evaluation:** `SPY, QQQ, IWM, TLT, GLD, USO, BTC, ETH, SOL` over `2017–2026` were previously inspected during earlier research, including Candidate C, whereas the 6 newly added ETFs (`IEF, SLV, DBC, UUP, FXE, FXY`) and Candidate F's Carver VoV/Skew/Gates signals have never been evaluated on `2024+`. Even so, any future post-dev `2024+` evaluation MUST be labeled honestly as a *previously-partially-inspected multi-regime benchmark*, and **true locked validation requires prospective forward paper trading (`>= 60` sessions) with zero re-tuning**.

---

## 3. Exact Mathematical Specification (Zero Free Parameters)

All lookbacks derive from the base-2 canonical trading calendar (`TRADING_DAYS_YEAR = 256`, `HALF = 128`, `QUARTER = 64`), matching `Live/2_Engine/trading_book.py`. All operations are strictly causal (using data `<= t` only).

### 3.1 Volatility Estimator & Forecast Normalization

- **Daily Log Return:** `r_{i,t} = ln(C_{i,t} / C_{i,t-1})`.
- **Carver Blended Daily Return Volatility (`sigma_{i,t}`):**
  $$\sigma_{i,t} = 0.70 \cdot \operatorname{EWMStd}_{32}(r_{i, \le t}) + 0.30 \cdot \operatorname{RollStd}_{256}(r_{i, \le t})$$
  (`min_periods = 32` for EWM, `min_periods = 64` for rolling std; using `256` instead of futures' `2560` so 2007 ETFs and 2017–2020 cryptos initialize cleanly with zero NaN gaps).
  Annualized volatility: $\sigma^{\text{ann}}_{i,t} = \sigma_{i,t} \cdot \sqrt{252}$.
- **Causal Forecast Scalar (`normalise_signal`):**
  For any raw alpha series $x_{i,t}$, scale causally to target average absolute forecast $\phi = 10.0$ and cap at $[-20, +20]$:
  $$\tilde{x}_{i,t} = \operatorname{clip}\!\left(x_{i,t} \cdot \frac{10.0}{\operatorname{RollMean}_{256,\;\text{min}=64}(|x_{i,\le t}|)},\; -20.0,\; +20.0\right)$$
  *(If rolling mean abs $< 10^{-12}$, emit `0.0`.)*

### 3.2 Per-Instrument Raw Alphas

1. **Alpha 1 — Trend (`Trend_sign`, 50% TS + 50% XS):**
   - **Time-Series EWMAC (`TS_trend`):** Canonical Levine & Pedersen (2016) 3-speed ensemble `{(16, 64), (32, 128), (64, 256)}`:
     $$\text{EWMAC}^{(f,s)}_{i,t} = \frac{\operatorname{EMA}_f(C_{i,t}) - \operatorname{EMA}_s(C_{i,t})}{C_{i,t} \cdot \sigma_{i,t}}$$
     Normalize each speed individually via `normalise_signal(..., cap=20.0)`, average equally (`1/3` each), and clip to `[-20, +20]`.
   - **Cross-Sectional Momentum (`XS_trend`):** Cumulative vol-normalized 256-day return:
     $$u_{i,t} = \sum_{\tau=t-255}^{t} \frac{r_{i,\tau}}{\max(\sigma_{i,\tau},\; 10^{-8})}, \qquad z^{\text{XS}}_{i,t} = \frac{u_{i,t} - \bar{u}_t}{\operatorname{std}_{\text{ddof}=1}(u_t)}$$
     Computed cross-sectionally across all active assets with valid $u_{i,t}$ when `n_valid >= 3`, then normalized via `normalise_signal(..., cap=20.0)`.
   - **Trend Sub-Blend:** `Trend_sign = clip(0.50 * TS_trend + 0.50 * XS_trend, -20.0, +20.0)`.
2. **Alpha 2 — Vol-of-Vol × 64d Direction (`VoV_sign` — Load-Bearing Alpha):**
   - Inner monthly vol: $v_{i,t} = \operatorname{RollStd}_{21,\;\text{min}=10}(r_{i,\le t})$.
   - Quarterly vol-of-vol: $\text{VoV}_{i,t} = \operatorname{RollStd}_{64,\;\text{min}=21}(v_{i,\le t})$.
   - Baseline 1-year vol-of-vol: $\overline{\text{VoV}}_{i,t} = \operatorname{RollMean}_{256,\;\text{min}=64}(\text{VoV}_{i,\le t})$.
   - Normalized stability ratio: $q_{i,t} = -\!\left(\frac{\text{VoV}_{i,t}}{\overline{\text{VoV}}_{i,t}} - 1.0\right)$ (positive when calm, negative when spiking).
   - 64-day trend direction: $d_{i,t} = +1$ if $\ln(C_{i,t} / C_{i,t-64}) \ge 0$ else $-1$.
   - **Bidirectional Variant (default `F3, F5–F8, F10, F12`):** `VoV_raw = d_{i,t} * q_{i,t}` → `VoV_sign = normalise_signal(VoV_raw)`.
   - **Dampen-Only Variant (`F11` long-spot only):** Instead of adding `VoV_sign` as an additive alpha that can flip negative and clip at zero, apply a bounded regime multiplier `m_vov = clip(1.0 - max(0.0, VoV / avg_VoV - 1.0), 0.25, 1.0)` directly to the `Trend + -Skew` composite.
3. **Alpha 3 — Inverted 256-Day Skewness (`Skew_sign`):**
   - `Skew_raw = -RollSkew_{256, min=128}(r_{i, <= t})` → `Skew_sign = normalise_signal(Skew_raw)`.
4. **Alpha 4 — Perp Funding Carry (`Carry_sign`, Block D `F12` Crypto Only):**
   - Strictly on crypto assets with verified historical 8h Binance funding (`has_real_funding == True`, coverage `>= 95%`, zero fabrication):
     `Carry_raw = -EWMMean_21(funding_daily_sum_{i, <= t}) / max(sigma_{i,t}, 1e-8)`
     *(Negative funding = shorts pay longs = positive carry for longs; positive funding = longs pay shorts = positive carry for shorts.)*
   - Normalized via `normalise_signal(Carry_raw)`. For ETFs (where perp funding carry is undefined), `Carry_sign` is absent and the ETF blends strictly its `3` active OHLCV alphas (`1/3` each).

### 3.3 Causal Pooled FDM, Smoothing & `Live/` Smooth Risk Gates

1. **Equal-Weight Alpha Blend & Universe-Pooled FDM:**
   - For the $K_i \in \{1, 2, 3, 4\}$ active alphas on asset $i$, compute raw equal-weight blend $b_{i,t} = \frac{1}{K_i}\sum_{a=1}^{K_i} f^{(a)}_{i,t}$.
   - Compute cross-sectional mean per alpha $\bar{f}^{(a)}_t = \operatorname{nanmean}_i(f^{(a)}_{i,t})$, causal `EWM(span=512, min_periods=128)` correlation matrix $C^{(\alpha)}_t$ across active alphas, and:
     $$\text{FDM}_t = \operatorname{clip}\!\left(\frac{1}{\sqrt{\mathbf{w}^\top C^{(\alpha)}_t \mathbf{w}}},\; 1.0,\; \sqrt{K}\right), \quad \mathbf{w} = \frac{1}{K}\mathbf{1}$$
     *(Falls back to `1.0` if `w^T C w <= 0.01` or during initial warmup.)*
   - Rescale `fdm_scaled = b_{i,t} * FDM_t` via `normalise_signal` and apply daily rebalance-cadence EWMA smoothing: `fc_smooth = clip(ewm(fdm_scaled, alpha=0.5), -20.0, +20.0)`.
2. **Fixed `Live/` Volatility Gate (`s_g_vol`, from `Live/2_Engine/trading_book.py:150`):**
   - Fast 64-day vol vs. own blended baseline vol (NEVER divided by portfolio `tau`!):
     $$\rho^{\text{vol}}_{i,t} = \frac{\operatorname{EWMStd}_{64,\;\text{min}=32}(r_{i,\le t})}{\sigma_{i,t}}, \qquad g^{\text{vol}}_{i,t} = 1 - 0.50 \cdot \sigma_{\text{logistic}}\!\left(\frac{2}{\tau}\left(\rho^{\text{vol}}_{i,t} - 1.0\right)\right)$$
3. **Fixed `Live/` Per-Asset Strategy-P&L Drawdown Gate (`s_g_dd`, from `Live/3_Portfolio/portfolio.py:213`):**
   - Trailing 64-day **strategy** cumulative P&L on asset $i$ (`cum_pnl_{i,t-1} - cum_pnl_{i,t-65}`, strictly causal up to prior close) normalized by asset $i$'s risk-budgeted equity share $E_{t-1} \cdot w^{\text{eq}}_t \cdot \text{IDM}_t$:
     $$dd_{i,t} = \frac{\text{cum\_pnl}_{i,t-1} - \text{cum\_pnl}_{i,t-65}}{\max(E_{t-1} \cdot w^{\text{eq}}_t \cdot \text{IDM}_t,\; 10^{-8})}, \qquad g^{\text{dd}}_{i,t} = 1 - 0.50 \cdot \sigma_{\text{logistic}}\!\left(\frac{2}{\tau}\left(-\frac{\tau}{2} - dd_{i,t}\right)\right)$$
   - Scales cleanly with $\tau$ (fixing Candidate C Lesson #6) and protects profitable shorts (fixing thesis S183's price-drop bug).

### 3.4 Dynamic `IDM`, Position Sizing, Leverage Caps, Buffer & Costs

- **Dynamic Causal `IDM_t` (from `Live/3_Portfolio/portfolio.py:163`):**
  Using causal `EWM(span=512, min_periods=128)` pairwise return correlation matrix $R_t$ across the $N_t$ active instruments (`bars_seen >= 256`), with missing pairs conservatively set to `+1.0`:
  $$\text{IDM}_t = \operatorname{clip}\!\left(\frac{1}{\sqrt{\frac{1}{N_t^2}\mathbf{1}^\top R_t \mathbf{1}}},\; 1.0,\; \min\!\left(2.5,\; \sqrt{N_t}\right)\right)$$
- **Target Weight per Asset (`w_raw`):**
  $$w^{\text{raw}}_{i,t} = \frac{\text{fc}_{i,t}}{10.0} \cdot \frac{\tau \cdot (1 / N_t) \cdot \text{IDM}_t}{\max(\sigma^{\text{ann}}_{i,t},\; 0.04)} \cdot g^{\text{vol}}_{i,t} \cdot g^{\text{dd}}_{i,t}$$
  *(Volatility floor `4%` prevents extreme leverage spikes on low-vol Treasury ETFs like `IEF` or FX like `UUP`.)*
- **Strict Venue Caps (Enforced Proportionally per Sleeve at Every Rebalance):**
  - **`LONG_SPOT` Arm (`tau = 0.15`):** Clip $w^{\text{raw}}_{i,t} \ge 0$; cap single asset $\le 0.25$; scale long vector proportionally if $\sum w_i > 1.00$ (strictly **zero spot margin borrow**).
  - **`SLPS` Arm (`tau = 0.20`):**
    - Spot Long sleeve: $w_i > 0$, single asset $\le 0.25$, aggregate $\sum w_{\text{long}} \le 0.80$ (zero spot borrow).
    - Perp Short sleeve: $w_i < 0$, single asset $|w_i| \le 0.20$, aggregate $\sum |w_{\text{short}}| \le 0.70$ (`<= 3.5x` on segregated `20%` margin sleeve).
    - Combined gross leverage strictly $\le 1.50\times$ equity at every rebalance.
- **Carver `10%` No-Trade Buffer (with Zero-Weight Floor):**
  Rebalance asset $i$ from $w^{\text{curr}}_i$ to $w^{\text{target}}_i$ only if:
  $$|w^{\text{target}}_i - w^{\text{curr}}_i| > \max\!\left(0.10 \cdot |w^{\text{curr}}_i|,\; 0.01\right)$$
  *(Except when $w^{\text{target}}_i = 0$ and $|w^{\text{curr}}_i| > 0$, which always flattens cleanly.)*
- **Explicit Cost & Financing Schedule (No Fantasy Free Leverage):**
  - **Spot ETFs & Spot Crypto (`w > 0`):** `10 bps` round-trip (`5 bps/side` commission + half-spread); `0%` financing drag.
  - **Crypto Perp Shorts (`w < 0`):** `20 bps` round-trip (`10 bps/side` taker fee + slippage); actual Binance 8h funding settled where archived (strictly `0%` assumed credit where unarchived — never credit unverified positive funding).
  - **Macro Shorts (`w < 0`):** `20 bps` round-trip (`10 bps/side`) + **`2.0%/yr`** annualized short-borrow / dividend drag accrued daily on macro short notional (zero assumed HIP-3 funding credit).
  - **Cash Yield:** `0.0%` in all primary contest tables (T-Bill `%IRX` yield reported separately as a non-gating diagnostic).

---

## 4. Frozen Trial Budget (`N_F = 12`) & Mandatory Controls

Zero parameters may be tuned or added after this document is frozen. Any subsequent change requires incrementing to `v2`, updating cumulative trial counts, and authoring a new registry prior to execution.

### 4.1 Mandatory Controls & Benchmarks (4 Runs — Tracked Outside `N_F`)

| ID | Control / Benchmark | Purpose |
|---|---|---|
| `F_ctrl_spy` | `SPY` Buy & Hold (`auto_adjust=True` DRIP) | Primary external wealth & Sharpe hurdle |
| `F_ctrl_eqw_bh` | Equal-Weight Buy & Hold (same 12/15 active universe, monthly rebal, `10 bps` RT) | Proves active timing beats passive cross-asset diversification |
| `F_ctrl_withheld` | A separate strategy that is not published here, on the same dates | Descriptive correlation and blend only under §8.13 |
| `F_ctrl_block_null` | **20-Day Block-Preserving Random Null** (`200` seeds, `seed=42` primary) | Fixes S183's broken i.i.d. daily shuffle (`T17`): circular/block-permutes forecasts per asset in `20`-day blocks so turnover & autocorrelation match the real strategy |

### 4.2 Pre-Registered Candidate F Strategy Grid (`N_F = 12` Trials)

| # | Policy ID | Block | Arm (`tau`) | Alphas | Pooled FDM | `s_g_vol` | `s_g_dd` |
|---:|---|---|---|---|---|---|---|
| 1 | `F1_trend_ts_only__slps` | A · Alpha | `SLPS` (`0.20`) | TS-EWMAC only | Off (`1.0`) | Off | Off |
| 2 | `F2_trend_ts_xs__slps` | A · Alpha | `SLPS` (`0.20`) | `50/50` TS + XS Trend | Off (`1.0`) | Off | Off |
| 3 | `F3_trend_vov__slps` | A · Alpha | `SLPS` (`0.20`) | `50/50` Trend(`TS+XS`) + VoV | On (`cap √2`) | Off | Off |
| 4 | `F4_trend_skew__slps` | A · Alpha | `SLPS` (`0.20`) | `50/50` Trend(`TS+XS`) + `-Skew` | On (`cap √2`) | Off | Off |
| 5 | `F5_tri_alpha__slps` | A · Alpha | `SLPS` (`0.20`) | `1/3` Trend + `1/3` VoV + `1/3` `-Skew` | On (`cap √3`) | Off | Off |
| 6 | `F6_tri_gvol__slps` | B · Gates | `SLPS` (`0.20`) | `F5` Tri-Alpha | On (`cap √3`) | **On** | Off |
| 7 | `F7_tri_gdd__slps` | B · Gates | `SLPS` (`0.20`) | `F5` Tri-Alpha | On (`cap √3`) | Off | **On** |
| 8 | `F8_tri_full_gates__slps` | B · Gates | `SLPS` (`0.20`) | `F5` Tri-Alpha | On (`cap √3`) | **On** | **On** |
| 9 | `F9_trend_ts_xs__long_spot` | C · Spot | `LONG_SPOT` (`0.15`) | `50/50` TS + XS Trend (long-only control) | Off (`1.0`) | Off | Off |
| 10 | `F10_tri_full_gates__long_spot` | C · Spot | `LONG_SPOT` (`0.15`) | `1/3` Trend + `1/3` VoV + `1/3` `-Skew` | On (`cap √3`) | **On** | **On** |
| 11 | `F11_tri_vov_dampen__long_spot` | C · Spot | `LONG_SPOT` (`0.15`) | `50/50` Trend + `-Skew` × **Dampen-Only VoV** | On (`cap √2`) | **On** | **On** |
| 12 | `F12_quad_funding_carry__slps` | D · Carry | `SLPS` (`0.20`) | `F8` + **Crypto Perp Funding Carry** (Dev 2) | On (`cap 2.0`) | **On** | **On** |

- **Mandatory Non-Tuning Stress Checks (Run on Top Passing Finalists & Baselines `F2, F8, F9, F10, F11, F12`):**
  1. **`cost_2x`:** `20 bps` spot / `40 bps` perp RT + `4.0%/yr` macro short borrow drag.
  2. **`all_perp_3.7pct_drag`:** Models executing the *long* side on Liquid HIP-3 perps (`3.7%/yr` long funding drag + `20 bps` RT) to quantify exact value of Alpaca spot routing.
  3. **`universe_6etf_ablation`:** Re-run `F8` and `F10` on Candidate C's smaller 6-ETF subset (`SPY, QQQ, IWM, TLT, GLD, USO`) to isolate how much lift comes purely from adding FX (`UUP, FXE, FXY`), Silver (`SLV`), Mid-Bonds (`IEF`), and Broad Commodities (`DBC`).
  4. **`moc_vs_next_open`:** Confirm zero fragile close-to-open gap dependence.

---

## 5. Statistical Validation, Overfitting Gates & Fail-Closed Promotion Criteria

### 5.1 Required Statistical Diagnostics (Exact Workspace Parity)

- **Deflated Sharpe Ratio (`validation.py`):** Report `DSR(12)` (within-Candidate F), `DSR(100)`, and `DSR(300)` using measured per-bar trial Sharpe dispersion (`skew`, `kurtosis`, and Lo 2002 autocorrelation-adjusted SE).
- **CSCV Probability of Backtest Overfitting (`validation.py`):** `n_splits = 8` (`C(8,4) = 70` partitions) on the deduplicated (`max |Δ| >= 1e-8`) 12-config return matrix on **both** `dev_macro_2008_2016` and `dev_multi_2020_2023`, across both `sharpe` and `log_growth` objectives.
- **Factor-Adjusted Newey-West HAC Alpha (`nw_lags = 10`):**
  - Dev 1: 3-factor regression against `SPY + TLT + GLD`.
  - Dev 2: 4-factor regression against `SPY + TLT + GLD + BTC`.
- **Paired Moving-Block Bootstrap (`block_len = 10` NYSE days, `5,000` draws, `seed = 42`):** Test `(Policy - SPY)`, `(Policy - EQW_BH)`, and `(Multi-Alpha/Gated - Arm-Matched Pure Trend Control)` with Holm-Bonferroni & Benjamini-Hochberg adjustments across `m = 12`.
- **Portfolio Complementarity:** Daily correlation, crisis correlation and a 50/50 blend against a separate strategy that is not published here. Descriptive only.

### 5.2 Fail-Closed Promotion Scorecard (ALL 8 Gates Required in Development)

A Candidate F configuration is eligible to propose a **single** post-dev benchmark audit (and subsequent 60-day prospective shadow paper run) **ONLY IF ALL 8 GATES PASS STRICTLY ON `dev_macro_2008_2016` AND `dev_multi_2020_2023` (`next_open`, `0%` cash yield):**

| # | Mandatory Gate | Pass Threshold | Fail-Closed Action |
|---|---|---|---|
| 1 | **Beat Passive Benchmarks (Both Dev Windows)** | Exceed `SPY` **and** `F_ctrl_eqw_bh` on Sharpe and Calmar on both Dev 1 and Dev 2, with `MaxDD <= 20%` on Dev 1 and `MaxDD <= 22%` on Dev 2 | **REJECT** |
| 2 | **Beat Block-Preserving Random Null** | Exceed the `95th` percentile of the `200`-seed 20-day block-preserving random null on Sharpe on both Dev 1 and Dev 2 | **REJECT** |
| 3 | **Positive Factor-Adjusted Alpha** | Annualized NW-HAC factor alpha `> 0` on both Dev windows, with `NW t >= 2.0` on Dev 1 (`8.6` yrs) and `NW t >= 1.5` on Dev 2 (`3.3` yrs) | **REJECT** |
| 4 | **Incremental Value Over Pure Trend (`F1`/`F2`/`F9`)** | Any promoted multi-alpha or gated config (`F3–F8, F10–F12`) must beat its arm-matched pure-trend control (`F2` for `SLPS`, `F9` for `LONG_SPOT`) on **either** Sharpe (`>= +0.05` avg across Dev 1+2 with neither window degraded `> 0.03`) **or** MaxDD (`>= 3.0 pp` reduction without losing `> 5%` Sharpe); otherwise promote pure trend only or reject | **REJECT OVERLAY / KEEP SIMPLER** |
| 5 | **CSCV Overfitting Gate** | `CSCV PBO < 0.25` (`25%`) on both `sharpe` and `log_growth` objectives on Dev 1, and `< 0.35` on shorter Dev 2 (reporting exact effective non-degenerate config count) | **REJECT** |
| 6 | **Deflated Sharpe Gate** | `DSR(12) >= 0.90` and **`DSR(100) >= 0.75`** on Dev 1 (`8.6` yrs), plus `DSR(12) >= 0.85` on Dev 2 | **REJECT** |
| 7 | **Friction, Financing & Realized-Vol Hygiene** | Retains `Sharpe > SPY` and positive net return under `cost_2x` on both Dev windows; realized annual vol sits within `[0.45 * tau, 1.25 * tau]` (never choked dead by gates); annual turnover costs `< 2.5%/yr` | **REJECT** |
| 8 | **Portfolio Diversification Utility & Data Integrity** | Daily return correlation with `F_ctrl_withheld` `< 0.75` (or 50/50 blend beats it alone on both Sharpe and MaxDD; §8.13 later made this part non-gating); zero causality violations (unit-tested by future-perturbation invariance); zero `2024+` rows touched | **HALT / REJECT** |

**Explicit Closeout / Kill Rule:** If **zero** configs clear Gates 1–8 in development, formally **REJECT and close Candidate F** in `reports/candidate_f_dev_v1.md` without peeking at `2024+` data and without tuning thresholds.

---

## 6. Explicit Failure Modes to Monitor & Report

Every report produced under Candidate F MUST explicitly quantify and surface these failure modes:
1. **Correlation-to-1 Macro Shock (`2022` Stocks + Bonds Joint Selloff & `2008` Liquidity Crunch):** `EWM(512)` correlation `IDM` adapts slowly (~2 years), so sudden cross-asset correlation spikes temporarily over-size the book until realized vol (`s_g_vol`) and strategy P&L (`s_g_dd`) damp exposure.
2. **Inverted-Skew Crash Convexity:** `-Skew` intentionally holds negatively skewed carry/trend profiles that generate steady gains punctuated by sharp gap losses.
3. **V-Shaped Rebound Whipsaws:** Multi-speed trend + `VoV` fade + logistic dampers lag sudden policy reversals (e.g., March 2009, March 2020, March 2023).
4. **Commodity ETF Roll Drag (`USO`, `DBC`):** Spot commodity ETFs suffer structural contango roll drag absent from cash-settled futures; long-only `USO`/`DBC` signals may underperform futures backtests during steep contango regimes.
5. **Short-Side Execution Gap:** While `LONG_SPOT` (`F9–F11`) is 100% live-executable on Alpaca + Hyperliquid Spot today, `SLPS` (`F1–F8, F12`) requires either ETF margin shorting for Bonds/FX/IWM/DBC or restricting live shorts to liquid Liquid/Hyperliquid HIP-3 markets (`SP500`, `NASDAQ100`, `GOLD`, `SILVER`, `CL`, `BTC`, `ETH`, `SOL`).

---

## 7. Planned Implementation Blueprint (Do NOT Execute Until Authorized)

When authorized to build and run the strictly dev-only study:
0. `src/ml_bot/candidate_f_funding.py` — Binance USD-M monthly `fundingRate` loader/archiver for `BTCUSDT`, `ETHUSDT`, `SOLUSDT` (months enumerated strictly `<= 2023-12` before opening any path, cached under `data/candidate_f/funding/` with SHA-256 manifest, reusing `d_settlements.download_funding` and `d_funding.parse_funding`/`funding_coverage`, never globbing `data/candidate_d/` or modifying `d_archive.py`), plus `tests/test_candidate_f_funding.py` and per-module test files `tests/test_candidate_f_data.py`, `tests/test_candidate_f_signals.py`, `tests/test_candidate_f_portfolio.py`, `tests/test_candidate_f_study.py`.
1. `src/ml_bot/candidate_f_data.py` — Strictly causal dev-only loader (`end < 2024-01-01`, `allow_eval=False` firewall) reusing `candidate_c_data.py`'s NYSE bucket alignment for 12 ETFs + 3 crypto + Binance 8h funding (`2020–2023` cached with SHA-256 manifest).
2. `src/ml_bot/candidate_f_signals.py` — Pure Polars/NumPy implementation of 3-speed TS-EWMAC, 256d XS-Momentum, `VoV × 64d Dir` (bidirectional & dampen-only), `-Skew(256)`, Funding Carry, causal Pooled FDM, and `Live/` `s_g_vol`.
3. `src/ml_bot/candidate_f_portfolio.py` — Causal `next_open` walk-forward simulator with dynamic `EWM(512)` `IDM`, per-asset strategy-P&L `s_g_dd`, `10%` buffer (`0.01` floor), strict `LONG_SPOT` (`<= 1.0x`) / `SLPS` (`<= 1.50x`) venue caps, and explicit spot/perp/borrow cost accounting.
4. `src/ml_bot/candidate_f_study.py` — Pre-registered 12-config + 4-control + stress runner emitting `reports/candidate_f_dev_v1.md` and `reports/candidate_f_dev_v1.json` with full Gates 1–8 scorecard.
5. Invariant Test Coverage — All invariant tests (future-perturbation causality invariance, holdout-firewall enforcement, zero-borrow & gross-cap invariants, g_dd* profitable-short sanity, and joint circular-shift null turnover parity) live in the per-module test files listed in item 0 (tests/test_candidate_f_{funding,data,signals,portfolio,study}.py).


---

## 8. Pre-Run Amendment v1.1 / v1.2 / v1.2.1 (2026-12-24 / 2026-12-25 — Zero Real Dev Data Fetched, Zero Dev Returns Computed; `N_F = 12` Unchanged)

> Where Section 8 conflicts with Sections 1–7, **Section 8 governs**. Full-universe `SLPS` across all 12 ETFs + 3 cryptos is confirmed (with the §2.1 venue-liquidity honesty note preserved). Optional redesigns (universe-pooled expanding forecast scalars; continuous 64-day direction in VoV) are **declined** for `v1.1` to faithfully test `trends-research` `Live/`'s exact per-asset `normalise_signal` and binary `sign(64d)` mechanism. Note on FX breadth (L8): `UUP ≈ -FXE`, so effective FX breadth is approximately 2 independent bets; the 12-ETF universe remains unchanged per user directive.

### 8.1 Primary Objective & Gate 1 (Replaces §5.2 Row 1)

| # | Mandatory Gate | Pass Threshold | Fail-Closed Action |
|---:|---|---|---|
| 1 | **Beat `SPY` on Net Profitability + Risk, Beat Passive Diversification (Both Dev Windows)** | (a) net `CAGR_F > CAGR_SPY` (≡ total net return over the identical eval interval); (b) `Sharpe_F > Sharpe_SPY`; (c) `Sharpe_F > Sharpe_EQW` AND `Calmar_F > Calmar_EQW`; (d) `MaxDD_F <= 20%` (Dev 1), `<= 22%` (Dev 2). All under `next_open`, `1x` cost, `0%` cash, close-dated returns (§8.9). | **REJECT** |

- **Ex-ante disclosure:** Under the `1.0x` zero-borrow cap, `LONG_SPOT` (`F9–F11`, `tau = 0.15`) is expected to need `Sharpe ≳ 1.1` (Dev 1) / `≳ 1.5` (Dev 2) to pass 1(a); `SLPS` (`tau = 0.20`, `1.5x` gross cap) needs `Sharpe ≳ 0.8` (Dev 1) / `≳ 1.1` (Dev 2). Thresholds will **NOT** be relaxed post-run. `tau = 0.20` (`SLPS`) and `tau = 0.15` (`LONG_SPOT`) remain locked as specified in §3.4.

### 8.2 Neutral-Normalized `Live/` Gates (Replaces §3.3 Items 2–3 Formulas; Shape Preserved up to Analytic Constant)

- **Volatility Gate (`g_vol*`):**
  $$g^{\text{vol}*}_{i,t} = \frac{1 - 0.50 \cdot \sigma_{\text{logistic}}\!\left(10.0 \cdot (\rho^{\text{vol}}_{i,t} - 1.0)\right)}{0.75}$$
  Fixed `k_vol = 10.0` (`= 2 / 0.20`) for **both** arms (`LONG_SPOT` and `SLPS`); range `[0.6667, 1.3333]`. `rho_vol = EWMStd_{64, min=32}(r_{i,<=t}) / sigma_{i,t}`.
- **Strategy-P&L Drawdown Gate (`g_dd*`):**
  $$dd_{i,t} = \frac{\sum_{s=t-64}^{t-1} \text{pnl}_{i,s}}{\max(w^{\text{eq}}_t \cdot \text{IDM}_t,\; 10^{-8})}, \qquad g^{\text{dd}*}_{i,t} = \frac{1 - 0.50 \cdot \sigma_{\text{logistic}}\!\left(\frac{2}{\tau}\left(-\frac{\tau}{2} - dd_{i,t}\right)\right)}{0.865529}$$
  where `0.865529 = 1 - 0.50 * sigmoid(-1.0)` (exact float constant `1.0 - 0.5 / (1.0 + math.exp(1.0))`); range `[0.5777, 1.1554]`. Here `pnl_{i,s}` is asset `i`'s close-dated fractional contribution to the portfolio return (net of asset `i`'s own trading costs, funding, and short borrow drag — L9). Note: `w_eq_t = 1 / N_t`.
- At neutral state (`rho_vol = 1.0`, `dd = 0.0`): `g_vol* * g_dd* = 1.000` (eliminating v1.0's permanent `0.649x` de-grossing drag). Upside `> 1.0` remains strictly bounded by single-asset, sleeve, and gross caps.
- **Pre-Eval History:** The portfolio starts flat at the close before eval day 1. pnl_{i,s} = 0.0 for all earlier s, in real, control, and null runs.

### 8.3 Warmup, Readiness & Dynamic Entry (Replaces §2.2 Warmup Bullets & `SOL` Bullet)

- Loaders start each ETF at `max(2005-01-03, inception)` for Dev 1 (warmup only, never evaluated before `2008-06-02`). Dev 2 starts at **`2017-11-09`** (ETFs, `BTC`, `ETH`), with `SOL` starting at inception (`2020-04-10`).
- **Holdout Firewall (L10):** `candidate_f_data.py` enforces `end_date < date(2024, 1, 1)` when `allow_eval=False` (default), rejecting `None` or `>= 2024-01-01` with `ValueError`. It must **never** pass `end=None` to `candidate_c_data`.
- **ETF Split/Data QA Flag (L5):** Flag any macro ETF daily bar with `|r_ETF| > 0.25` (e.g., `USO` 2020 reverse split) in the QA report alongside invalid OHLC checks.
- **Readiness Mask:** `asset_ready_{i,t} := (sigma, TS_trend, XS_trend, Trend_sign, VoV_sign, Skew_sign all finite at t)` (carry excluded), identical across all 12 configs. Only ready assets enter `N_t`, `IDM`, `FDM` pooling, positions, and `F_ctrl_eqw_bh`. The XS cross-section consists of assets with finite `u_{i,t}`; if `n_valid < 3`, `XS_trend` is null (missing).
- **Expected Entries (reported exactly from data):** `UUP`/`FXY` ready `≈ 2008-11`; `SOL` ready `≈ 2022-01` (~bar 447 from inception); Dev 2 non-`SOL` assets ready `≈ 2019-08`, first non-fallback `FDM` `≈ 2020-02`.
- **Hard Assertions at Eval Day 1:** Dev 1 `>= 10/12` ETFs ready; Dev 2 all `14` non-`SOL` assets ready; `FDM_K` non-fallback for every config with `K >= 2`, on both windows. F12's FDM_4 is exempt from the eval-day-1 assertion: it uses the §8.4 fallback of 1.0 until its 128 carry observations exist (expected ≈ 2020-10), and its first non-fallback date is reported. FDM_3 in F12 remains asserted.

### 8.4 Signal Pipeline Pins (Amends §3.1–3.3)

- **EWM / Rolling Pins:** All EWM operations use `span=n`, `adjust=True`, with `min_periods` as stated (`EMA_f`: `min_periods=f`; `EWMStd_32`: `min_periods=32`; `EWMStd_64`: `min_periods=32`). Smoothing uses `fc_smooth = clip(EWM(alpha=0.5, adjust=False)(fc), -20.0, +20.0)`. `RollSkew` uses `bias=False` (unbiased sample skewness).
- **XS Vol Lag:** `XS_trend` uses lagged volatility `sigma_{i, tau-1}`: $u_{i,t} = \sum_{\tau=t-255}^{t} r_{i,\tau} / \max(\sigma_{i,\tau-1}, 10^{-8})$, so `r_tau` does not scale itself. `n_valid < 3 => XS = NaN`.
- **`normalise_signal` Validity (L1):** Let `n_t` = number of finite `x` in the trailing window `(t-255..t)`; missing values are excluded from both the count and the mean. Output is **missing (null)** if `x_t` is missing or `n_t < 64`; else `0.0` if `mean(|x|) < 1e-12`; else `clip(x_t * 10.0 / mean(|x|), -20.0, +20.0)`. Warmup is **never** filled with `0.0`. All missing values are encoded as Polars null, not float NaN (any reference to "NaN" elsewhere in §8 means Polars null / missing).
- `u_{i,t}` requires all `256` terms finite (null otherwise). `raw_ts_3speed_avg` requires all three normalized EWMAC speeds finite (null otherwise).
- **`TS_trend` & `Trend_sign` Parity:**
  - `TS_trend := normalise_signal(raw_ts_3speed_avg)` where `raw_ts_3speed_avg = (norm_ewmac_16_64 + norm_ewmac_32_128 + norm_ewmac_64_256) / 3.0` (used directly in `F1_trend_ts_only__slps` so `F1` and `F2` enter with identical `avg |f| = 10` scale).
  - `Trend_sign := normalise_signal(0.50 * TS_trend + 0.50 * XS_trend)` (identical object across `F2–F12`).
- **NO Post-FDM `normalise_signal`:** Final pre-smooth forecast for **ALL** configs is:
  $$\text{fc}_{i,t} = \operatorname{clip}\!\left(\text{FDM}_{K_i,t} \cdot \frac{1}{K_i} \sum_{a=1}^{K_i} f^{(a)}_{i,t},\; -20.0,\; +20.0\right)$$
  For `K_i = 1`, `FDM_{1,t} = 1.0`.
- **`F11` Dampen-Only Placement (L2):** `fc = clip(m_vov * FDM_2 * 0.50 * (Trend_sign + Skew_sign), -20.0, +20.0)`, applied *after* `FDM_2` and *before* `clip` and `ewm(alpha=0.5)` smoothing. `m_vov = clip(1.0 - max(0.0, VoV / avg_VoV - 1.0), 0.25, 1.0)`.
- **Pooled FDM Formula:**
  $$S^{(ab)}_t = \operatorname{EWM}_{\text{span}=512,\;\text{min}=128,\;\text{adjust}=\text{True}}\!\left[\operatorname{mean}_{i\;\text{ready},\;a\text{ \& }b\text{ active}}\!\left(f^{(a)}_{i,t} \cdot f^{(b)}_{i,t}\right)\right], \qquad C^{(ab)}_t = \frac{S^{(ab)}_t}{\sqrt{S^{(aa)}_t \cdot S^{(bb)}_t}}$$
  Compute `FDM_{K,t} = clip(1 / sqrt(w^T C_K w), 1.0, sqrt(K))` (`w = (1/K) * 1`) from the `K x K` sub-matrix of alphas active on asset `i`. Fallback to `1.0` if `w^T C_K w <= 0.01`, any required diagonal `<= 1e-12`, or during warmup. In `F12`, ETFs use `FDM_3` (cap `sqrt(3)`) while carry-active crypto uses `FDM_4` (cap `2.0`). In F12, off-diagonals involving Carry pool only carry-active crypto assets while non-Carry terms pool all ready assets, so C is deterministic though not strictly guaranteed PSD; the w^T C_K w <= 0.01 fallback guards any non-positive quadratic form.

### 8.5 `IDM` (Replaces §3.4 `IDM` Formula)

- Sub-system returns (using unclipped smoothed forecast, **both** arms):
  $$s_{i,t} = \frac{\text{fc\_smooth}_{i,t-1}}{10.0} \cdot \frac{r_{i,t}}{\max(\sigma_{i,t-1},\; 10^{-8})}$$
- `R_t` = causal `EWM(span=512, min_periods=128, adjust=True)` pairwise correlation matrix of `s_{i,t}` over ready assets (`asset_ready`). Floor off-diagonals `rho_ij <- max(rho_ij, 0.0)`; diagonal = `1.0`; missing/undefined pairs conservatively set to `+1.0`.
- `IDM_t = clip(1 / sqrt((1^T R_t 1) / N_t^2), 1.0, min(2.5, sqrt(N_t)))`. Flooring ensures `1^T R_t 1 >= N_t > 0` (always well-defined, `IDM <= sqrt(N_t)`).

### 8.6 Block Null (Replaces §4.1 `F_ctrl_block_null`)

- **Primary Null — Joint Circular Shift (`200` seeds, `s in {42, ..., 241}`):**
  For each seed `s`, `rng = np.random.default_rng(s)`, draw a single offset `k ~ UniformInt{126, ..., T_eval - 126}` (inclusive, requiring `T_eval >= 253`). Circularly shift the per-config pre-cap `fc_smooth` panel (pre long-only clip) of **ALL** assets jointly by the same `k` within the eval window (shifting each asset strictly within its `asset_ready` span so non-ready warmup/pre-entry slots stay non-ready). Recompute downstream on real market data: `sigma`, `IDM` (from null sub-systems), `g_vol*`, `g_dd*` (from null P&L), caps, buffer, and costs.
- **Turnover Parity Diagnostic:** Report `median(null_turnover) / real_turnover`; flag if outside `[0.80, 1.25]`.
- **Secondary Diagnostic (non-gating):** Per-asset independent circular shifts reported separately.
- **Short-Span Asset Rotation:** Let R_i be the eval bars from asset i's first ready bar to the end, L_i = |R_i|. Draw k with rng.integers(126, T_eval - 126, endpoint=True). Asset i uses k_i = k if k <= L_i - 126, else k_i = 126 + ((k - 126) % (L_i - 251)), and rotates within R_i: null[R_i[j]] = fc_smooth[R_i[(j - k_i) % L_i]]. If L_i < 253, asset i is held at zero forecast in the null and reported.

### 8.7 `F12` Funding Data (Amends §3.2 Item 4, §7 Item 1)

- New module `src/ml_bot/candidate_f_funding.py`: Binance USD-M monthly `fundingRate` for `BTCUSDT`, `ETHUSDT`, `SOLUSDT`. Months MUST be enumerated from listing to **`2023-12` inclusive BEFORE any path is opened** (`allow_eval=False` firewall raises `ValueError` on any month `>= "2024-01"`). Reuse `d_settlements.download_funding` and `d_funding.parse_funding` / `funding_coverage`. Cache under `data/candidate_f/funding/` with SHA-256 manifest. **Never** glob `data/candidate_d/binance/*/funding/` and do **not** modify `d_archive.SYMBOLS`.
- **NYSE Bucket Normalization (Fixes Weekend 3x / Holiday 4x Sawtooth):**
  - `n_funding_slots` = count of distinct realized settlement timestamps in `(D_{k-1} 23:59:59.999 UTC, D_k 23:59:59.999 UTC]`.
  - `funding_sum_{i,t} = sum` of those 8h settlement rates.
  - `has_real_funding_8h = (n_funding_slots >= 3 * expected_days_t - 1)`.
  - `funding_day_mean = funding_sum / expected_days_t` if `has_real_funding_8h`, else **null**, set **before** the EWM (so empty buckets never decay the EWM).
- **Carry Signal:** `Carry_raw = -EWM(span=21, adjust=True, ignore_nulls=True)(funding_day_mean) / max(sigma_{i,t}, 1e-8)`, then **null** wherever `has_real_funding_8h` is `False`. Carry is active (`K_i = 4`) only on bars where `has_real_funding_8h` is `True` AND `normalise_signal(Carry_raw)` is finite (and `sigma` finite). No separate monthly `95%` coverage threshold applies (supersedes §3.2 item 4).
- **Unpublished Binance Months:** For funding months the Binance archive never published (HTTP 404 / pre-listing), treat those bars as `has_real_funding_8h = False` and record the unpublished months explicitly in the funding manifest.
- **Simulator Settlement:** Crypto short leg receives `+|w_{i,t}| * funding_sum_{i,t+1}` where `has_real_funding_8h` is `True` on `t+1`, else `0.0` (never credit unverified funding). Report carry-active bar share in Dev 2; if `< 50%` of Dev 2 eval bars, flag `F12` as `carry_degenerate`.

### 8.8 Costs (Amends §3.4)

- Macro shorts: `20 bps` RT (`10 bps/side`) + **`2.0%/yr`** borrow/funding drag accrued daily on macro short notional. Because `yfinance` `auto_adjust=True` prices are total-return (dividends already embedded), there is **no separate dividend charge** (avoiding double-counting). Under `cost_2x`: `40 bps` RT + `4.0%/yr` macro short drag (`20 bps` spot RT).

### 8.9 Return Accounting & Benchmark Alignment

- **Close-Dated `next_open` Accounting:**
  - `E_open,t+1 = E_close,t * (1 + sum_i w_drift_{i,t-1} * (O_{i,t+1} / C_{i,t} - 1))`
  - Rebalance at `open_{t+1}` to `w_t`; deduct trading costs proportional to split-venue `|Delta w_i|` (sign flips pay exit + entry leg costs).
  - `E_close,t+1 = E_open,t+1 * (1 + sum_i w_{i,t} * (C_{i,t+1} / O_{i,t+1} - 1) + funding_and_borrow_t+1)`
  - Record close-dated daily return `r_{t+1} = E_close,t+1 / E_close,t - 1`, and per-asset `pnl_{i,t+1}` net of asset `i`'s costs/funding/borrow so `sum_i pnl_{i,t+1} == r_{t+1}` (exact conservation check).
- `SPY`, `F_ctrl_eqw_bh`, factor regressions, and paired moving-block bootstrap ALL use close-to-close returns on the identical NYSE dates. Do **NOT** use `candidate_c_portfolio.build_aligned_factor_returns` (which is open-to-open).

### 8.10 Caps, Buffer & Margin (Amends §3.4)

- **Exact Execution Order:** `w_raw -> single-asset caps -> sleeve caps -> gross cap -> buffer vs drifted close-marked weights (trade fully to target, not to buffer edge — L3) -> cap re-check: if any single-asset, sleeve, or gross cap is violated after keeping untraded buffered legs, execute the full capped target for that sleeve`.
- **`SLPS` Margin & Liquidation Monitor:** Collateral is rebalanced daily at zero cost between spot and perp sleeve. Track `perp_sleeve_loss` since last rebalance: if loss `>= 0.10 * E`, force-reduce shorts at next open to `3.5x` of remaining margin (increment `margin_breach_events`); `liquidation_events` (loss `>= 0.20 * E`) MUST equal `0`.
- **Weight & Cap Accounting Pins:** w_curr_{i,t} = signed units held * C_{i,t} / E_close,t. The buffer test is |w_target - w_curr| > max(0.10 * |w_curr|, 0.01); a zero target always flattens. At open_{t+1}, traded legs are set to w_target (fraction of E_open,t+1); untraded legs keep their units. w_{i,t} in §8.9 is this post-trade weight at the open. Costs apply only to traded legs, on |w_target - weight_drifted_to_open|. Cap invariants are asserted on the close-t post-buffer decision vector, not on later intraday/overnight price drift.

### 8.11 Controls Alignment (Amends §4.1)

- **`F_ctrl_withheld`:** Comparison with a separate strategy that is not published here. Under §8.13 it was descriptive only and no gate used it.
- **`F_ctrl_eqw_bh`:** Uses Candidate F's `asset_ready` mask from §8.3; rebalances to `1 / N_t` at the **open** of the first NYSE session of each month; newly ready assets join at the next monthly rebalance after readiness; `10 bps` RT (`5 bps/side`); long-only, `0%` cash yield.

### 8.12 Statistical Diagnostics — Exact `validation.py` Parity (Replaces §5.1 First Two Bullets)

- **DSR:** Use `validation.deflated_sharpe_ratio(returns, n_trials, 252.0)` directly (`validation.py` untouched). This computes Gaussian-null trial dispersion `sqrt(1 / (T - 1))`, Euler-Mascheroni expected max Sharpe, and skew / Pearson-kurtosis denominator — **no** Lo (2002) autocorrelation adjustment and **no** measured trial dispersion. Report **supplementary, non-gating**: measured-dispersion `DSR(12)` and Lo (2002) autocorrelation-adjusted annualized Sharpe.
- **PBO:** Use `validation.probability_of_backtest_overfitting(M_dedup, n_splits=8)` directly for `sharpe`; compute `log_growth` via a Candidate-F wrapper (`validation.py` untouched) whose `sharpe` branch is unit-tested bit-identical to `validation.py`. Caller deduplicates columns where `max |r_a - r_b| < 1e-8`; report effective column count `M_eff` (Dev 1: `F12 ≡ F8 => M_eff = 11`).
- **Factor Alpha:** Use `validation.three_factor_alpha_nw(..., bars_per_year=252.0, nw_lags=10)` on close-dated returns (Dev 1: `SPY, TLT, GLD`; Dev 2: `SPY, TLT, GLD, BTC`).
- **Paired Moving-Block Bootstrap (L7):** `block_len = 10` NYSE days, `5,000` draws, `seed = 42`, testing both **annualized Sharpe difference** and **annualized mean log-return difference** with Holm-Bonferroni and Benjamini-Hochberg adjustments across `m = 12`.

### 8.13 Revised Scorecard & Stress Scope (Replaces §5.2 Rows 2–8; Clarifies Gate 4 Role)

**Gates 1–3 and 5–8 are hard `REJECT` / `HALT` gates. Gate 4 is a `KEEP SIMPLER` selection rule (not a portfolio `REJECT` gate — L6).**

| # | Gate / Rule | Pass Threshold | Action |
|---:|---|---|---|
| 2 | **Beat Block-Preserving Null** | `Sharpe > 95th` percentile of §8.6 200-seed joint circular-shift null, both Dev windows | **REJECT** |
| 3 | **Positive Factor Alpha Sign** | `alpha_ann > 0` on both Dev windows (`NW t`-stat reported, non-gating) | **REJECT** |
| 4 | **Simpler-Preference (Selection Rule)** | Any multi-alpha or gated config (F3–F8, F10–F12) clears Gate 4 vs. its arm-matched pure-trend control (F2 for SLPS, F9 for LONG_SPOT) if it achieves **either** (a) Sharpe >= control_Sharpe + 0.05 averaged across Dev 1 + Dev 2 with neither window degraded > 0.03, **or** (b) >= 3.0 pp MaxDD reduction in **both** Dev windows without losing > 5% Sharpe in either, where the MaxDD leg is computed on candidate returns scaled to match the control's realized volatility (preventing static de-grossing from gaming Gate 4). If an overlay passes all hard gates (1–3, 5–8) AND clears Gate 4, it is eligible even if its weaker control failed a hard gate; if it fails Gate 4, KEEP SIMPLER defers to the control (eligible only if the control passes all hard gates 1–3, 5–8). | **KEEP SIMPLER** |
| 5 | **CSCV Overfitting Gate** | Unchanged thresholds (`PBO < 0.25` Dev 1, `< 0.35` Dev 2), both `sharpe` and `log_growth` objectives, reporting `M_eff` | **REJECT** |
| 6 | **Deflated Sharpe Gate** | Dev 1: DSR(12) >= 0.80 AND DSR(100) >= 0.50; Dev 2: DSR(12) >= 0.50 (implied pass bars under validation.py: annualized SR ≈ 0.86 Dev 1, ≈ 0.91 Dev 2; DSR(300) reported non-gating) | **REJECT** |
| 7 | **Friction, Financing & Vol Ceiling** | Under cost_2x, both Dev windows: CAGR > SPY, Sharpe > SPY, net return > 0. On the **1x** run: realized vol <= 1.25 * tau; annual cost drag (commissions plus slippage only, excluding borrow and funding, annualized mean of daily cost / equity) < 2.5%/yr (vol floor reported only, non-gating) | **REJECT** |
| 8 | **Integrity & Causality** | Future-perturbation causality tests pass; zero `2024+` rows/paths opened; all cap invariants hold; `liquidation_events == 0`. | **HALT / REJECT** |

- **Stress Scope (M10):** `cost_2x` and `moc_vs_next_open` MUST run on **ALL 12 configs** (not counted as additional trials). `all_perp_3.7pct_drag` runs on finalists & baselines (`F2, F8, F9, F10, F11, F12`). `universe_6etf_ablation` runs `F8` and `F10` on Dev 1 = 6 ETFs (`SPY, QQQ, IWM, TLT, GLD, USO`) and Dev 2 = 6 ETFs + 3 crypto (`BTC, ETH, SOL`).
- **Finalist Tie-Break:** If multiple configs pass all hard gates (1–3, 5–8) and Gate 4 selection, select the single finalist with the highest min(Sharpe_Dev1, Sharpe_Dev2) (ties go to the lower policy number).

### 8.14 Pre-Run Addendum v1.2.1 (Cross-Market Two-Stage Causal `next_open` & Stage 7 Hardening)

Prospective pre-run addendum approved following the Codex `gpt-6.3-astra` Stage 7 pre-run audit. **Zero study runs or dev returns have been computed and zero `2024+` holdout data have been requested (disclosure: during Stage 7 offline-test development, one exploratory probe briefly requested `2020-01-02..2020-01-03` dev bars for `SPY`/`BTC-USD` before `yfinance.multi.new_session` was mocked; no cached panel or returns were produced); `N_F = 12`, the 15-asset universe, signals, and all gate thresholds remain unchanged.**

- **Two-Stage Causal `next_open` (Supersedes §8.9/§8.10 single-stage open equity on mixed macro+crypto panels; bit-identical on macro-only Dev 1):**
  - Decision vector (`w_target`, `trade_mask`, `w_dec`) is formed at bar `t` close (`D_t 21:00 UTC` ETFs, `D_t 23:59:59.999 UTC` crypto); cap invariants asserted on close-`t` `w_dec`.
  - **Stage 1 (Crypto Open, `(D_t+1) 00:00:00 UTC`):** Only held crypto (`~is_macro`) marks from `C_{c,t}` to `O_{c,t+1}`; held macro ETFs remain marked at last known `C_{m,t}` (zero dependence on future `D_{t+1}` 09:30 ET ETF opens). `ov_pnl_crypto[c] = w_curr[c] * (O_{c,t+1} / C_{c,t} - 1)`, `e_s1_ratio = 1 + sum_c ov_pnl_crypto[c]`, `E_stage1 = E_close,t * e_s1_ratio`, `w_drift_s1[c] = (w_curr[c] + ov_pnl_crypto[c]) / e_s1_ratio`. Traded crypto legs set `w_post_s1[c] = w_target[c]` (fraction of `E_stage1`), untraded crypto keep units (`w_post_s1[c] = w_drift_s1[c]`), `units_new[c] = w_post_s1[c] * E_stage1 / O_{c,t+1}`, Stage 1 split-venue cost `e_s1_ratio * cost_s1[c]`.
  - **Stage 2 (Macro ETF Open, `D_{t+1} 09:30 ET`):** Held macro ETFs mark from `C_{m,t}` to `O_{m,t+1}`; crypto remains marked at `O_{c,t+1}` (daily OHLCV lacks intraday 09:30 ET crypto price, never peeking `C_{c,t+1}`) net of Stage 1 crypto trading costs. `ov_pnl_macro[m] = w_curr[m] * (O_{m,t+1} / C_{m,t} - 1)`, `e_s2_ratio = 1 + sum_c ov_pnl_crypto[c] - e_s1_ratio * sum_c cost_s1[c] + sum_m ov_pnl_macro[m]`, `E_stage2 = E_close,t * e_s2_ratio`, `w_drift_s2[m] = (w_curr[m] + ov_pnl_macro[m]) / e_s2_ratio`. Traded macro legs set `w_post_s2[m] = w_target[m]` (fraction of `E_stage2`), untraded macro keep units (`w_post_s2[m] = w_drift_s2[m]`), `units_new[m] = w_post_s2[m] * E_stage2 / O_{m,t+1}`, Stage 2 split-venue cost `e_s2_ratio * cost_s2[m]`.
  - **Close `D_{t+1}` & Exact Conservation:** `pnl_i[c] = ov_pnl_crypto[c] + e_s1_ratio * (intra_s1[c] - cost_s1[c] + fund_s1[c] + long_drag_s1[c])`; `pnl_i[m] = ov_pnl_macro[m] + e_s2_ratio * (intra_s2[m] - cost_s2[m] + borrow_s2[m] + long_drag_s2[m])`; `r_port = sum_i pnl_i[i] + cy`, `E_close,t+1 = E_close,t * (1 + r_port)` (`< 1e-11`). `F_ctrl_eqw_bh` uses the same two-stage causal `next_open` on monthly rebalance sessions. `SLPS` short-sleeve margin/liquidation monitor aggregates crypto Stage-1 short P&L/costs (`e_s1_ratio`-scaled) and macro Stage-2 short P&L/costs (`e_s2_ratio`-scaled).
- **Coincident `00:00:00 UTC` Funding Settlement Ownership & Zero-Latency Disclosure:** Daily-OHLCV Stage 1 crypto execution models fills at `O_{c,t+1}` (`(D_t+1) 00:00:00 UTC`) under a zero close-to-open latency approximation (equivalent to submitting orders immediately prior to midnight UTC once bar `t` close is formed; explicitly disclosed as a daily-bar modeling approximation). Accordingly, **100% of verified `funding_sum_{i,t+1}` in `(D_t 23:59:59.999 UTC, D_{t+1} 23:59:59.999 UTC]` (including the `(D_t+1) 00:00:00 UTC` settlement) accrues to the post-Stage-1 crypto short position `w_post_s1[c]`** when `has_real_funding_8h` is `True` on `t+1` (else `0.0`). Bar-`t` signals strictly use settlements `<= D_t 23:59:59.999 UTC`.
- **Stage 7 Transport, Pre-Listing & Fail-Closed Evaluator Clarifications:**
  - Yahoo Finance transport guard supplies static known exchange timezones (`America/New_York`, `UTC`, `America/Chicago`) without network discovery, blocks `range=1d`/`info`/`quoteSummary`/unbounded chart requests, enforces `period2 <= max_end_excl`, and validates raw downloaded timestamps `< 2024-01-01` before NaN filtering or persistence.
  - Binance USD-M pre-listing months (`BTCUSDT < 2019-09`, `ETHUSDT < 2019-11`, `SOLUSDT < 2020-09`) are recorded as `pre_listing` without requesting them; post-listing HTTP `404` or HTTP `403` explicitly identifying `NoSuchKey` are recorded as `unpublished`, while genuine `403 AccessDenied` and `5xx` fail loud.
  - Gate 3 enforces full prescribed factor set (`set(factors_used) == set(expected_factors)`, `n_obs > len(factors) + 2`, `is_degenerate is False`). Gates 1–8 fail closed on missing/non-finite/out-of-range metrics, `< 200` joint-null seeds for production verdicts, missing `liquidation_events`, or unverified causality provenance (Gate 8 runs an explicit runtime future-perturbation & cross-market Stage-1/Stage-2 causality probe).
  - **Incomplete Crypto Bucket Guard (`H1`):** Any crypto NYSE bucket missing its expected first calendar-day open (`(D_t+1) 00:00:00 UTC`, or `n_days_covered < expected_days`) gates `has_real_funding_8h = False` (`funding_sum = 0.0`, `funding_day_mean = null`) and defers Stage-1 crypto rebalance execution on that bar so pre-fill funding can never be credited.
