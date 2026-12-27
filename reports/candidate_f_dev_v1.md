# Candidate F Development Study Report (`v1.2.1`)

- **Verdict:** `REJECT_IN_DEVELOPMENT`
- **Selected Finalist:** `NONE`
- **Holdout Firewall:** Strictly `< 2024-01-01` (zero 2024+ rows touched)

## Dev 1 — Macro ETFs (2008–2016)

Eval window: `2008-06-02` to `2016-12-30` (`2163` NYSE bars). `M_eff = 11` (duplicates: `[['F12_quad_funding_carry__slps', 'F8_tri_full_gates__slps']]`). CSCV PBO (`sharpe`): `34.29%`, (`log_growth`): `38.57%`.

### Controls & Primary Policy Grid (`next_open`, `1x` Cost, `0%` Cash Yield)

| ID | CAGR | Vol | Sharpe | MaxDD | Calmar | Cost Drag | Null P95 SR | Alpha Ann (NW t) | DSR(12) | DSR(100) | DSR(300) | Lo2002 SR | 2x CAGR / SR | MOC SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F_ctrl_spy` | 7.87% | 21.36% | 0.461 | 50.70% | 0.155 | — | — | — | — | — | — | — | — | — |
| `F_ctrl_eqw_bh` | 0.72% | 10.80% | 0.121 | 34.24% | 0.021 | 0.03% | — | — | — | — | — | — | — | — |
| `F1_trend_ts_only__slps` | 2.32% | 11.93% | 0.252 | 19.96% | 0.116 | 0.82% | 0.680 | 4.32% (1.22) | 17.77% | 3.69% | 1.57% | 0.293 | 0.45% / 0.097 | 0.251 |
| `F2_trend_ts_xs__slps` | 0.66% | 12.09% | 0.115 | 24.57% | 0.027 | 0.97% | 0.879 | 2.28% (0.65) | 9.24% | 1.42% | 0.53% | 0.131 | -1.44% / -0.059 | 0.135 |
| `F3_trend_vov__slps` | -1.01% | 9.60% | -0.058 | 26.99% | -0.037 | 2.22% | 0.553 | -2.07% (-0.68) | 3.33% | 0.35% | 0.11% | -0.063 | -4.22% / -0.401 | -0.083 |
| `F4_trend_skew__slps` | 1.44% | 9.29% | 0.200 | 17.90% | 0.080 | 0.78% | 1.050 | 1.44% (0.49) | 14.03% | 2.59% | 1.05% | 0.215 | -0.31% / 0.013 | 0.210 |
| `F5_tri_alpha__slps` | -0.40% | 9.34% | 0.004 | 28.73% | -0.014 | 1.60% | 0.853 | -1.78% (-0.64) | 4.91% | 0.59% | 0.20% | 0.004 | -2.86% / -0.264 | 0.020 |
| `F6_tri_gvol__slps` | -0.31% | 9.28% | 0.013 | 28.03% | -0.011 | 1.58% | 0.888 | -1.70% (-0.62) | 5.19% | 0.63% | 0.21% | 0.014 | -2.73% / -0.252 | 0.024 |
| `F7_tri_gdd__slps` | -0.14% | 9.24% | 0.031 | 27.75% | -0.005 | 1.60% | 0.872 | -1.43% (-0.52) | 5.79% | 0.74% | 0.25% | 0.034 | -2.61% / -0.240 | 0.039 |
| `F8_tri_full_gates__slps` | -0.12% | 9.19% | 0.033 | 27.55% | -0.004 | 1.57% | 0.929 | -1.43% (-0.52) | 5.83% | 0.74% | 0.26% | 0.036 | -2.52% / -0.232 | 0.048 |
| `F9_trend_ts_xs__long_spot` | 3.65% | 7.93% | 0.492 | 10.67% | 0.342 | 0.40% | 0.879 | 1.23% (0.55) | 41.17% | 13.96% | 7.43% | 0.521 | 3.23% / 0.441 | 0.506 |
| `F10_tri_full_gates__long_spot` | 1.12% | 7.89% | 0.181 | 21.88% | 0.051 | 0.68% | 0.878 | -1.85% (-0.97) | 12.86% | 2.28% | 0.91% | 0.186 | 0.43% / 0.094 | 0.164 |
| `F11_tri_vov_dampen__long_spot` | 2.57% | 7.22% | 0.388 | 13.23% | 0.194 | 0.38% | 1.012 | 0.28% (0.14) | 29.93% | 8.25% | 3.99% | 0.405 | 2.18% / 0.335 | 0.418 |
| `F12_quad_funding_carry__slps` | -0.12% | 9.19% | 0.033 | 27.55% | -0.004 | 1.57% | 0.929 | -1.43% (-0.52) | 5.83% | 0.74% | 0.26% | 0.036 | -2.52% / -0.232 | 0.048 |

### Diagnostics & Failure Modes

- `F12` carry-active bar share: `0.00%` (degenerate: `False`), `fdm_4_first_non_fallback_date`: `None`
- First ready dates: `{'DBC': '2007-11-13', 'FXE': '2007-09-21', 'FXY': '2008-11-18', 'GLD': '2006-10-10', 'IEF': '2006-10-10', 'IWM': '2006-10-10', 'QQQ': '2006-10-10', 'SLV': '2008-02-06', 'SPY': '2006-10-10', 'TLT': '2006-10-10', 'USO': '2008-01-17', 'UUP': '2008-12-04'}`
- Sub-period SPY benchmarks: `{'gfc_2008_2009': {'start': '2008-06-02', 'end': '2009-03-09', 'cagr': -0.599360903882182, 'total_ret': -0.5054808465577594, 'ann_ret': -0.7985016021692863, 'ann_vol': 0.48107224270062904, 'sharpe': -1.6598371955253162, 'max_dd': 0.5069913711791034, 'calmar': -1.1821915282073854, 'n_eval_bars': 194}}`
- Sub-period `F8`: `{'gfc_2008_2009': {'start': '2008-06-02', 'end': '2009-03-09', 'cagr': -0.13142908169013146, 'total_ret': -0.10279893129862039, 'ann_ret': -0.12768525449474302, 'ann_vol': 0.16302680142300474, 'sharpe': -0.7832163385420217, 'max_dd': 0.19654336354787913, 'calmar': -0.6687027194287054, 'n_eval_bars': 194}}`
- Sub-period `F10`: `{'gfc_2008_2009': {'start': '2008-06-02', 'end': '2009-03-09', 'cagr': -0.2014927517113323, 'total_ret': -0.1590498825131158, 'ann_ret': -0.21976621726887677, 'ann_vol': 0.10176657670760146, 'sharpe': -2.1595127239104754, 'max_dd': 0.1951236485964082, 'calmar': -1.0326413695148653, 'n_eval_bars': 194}}`
- Commodity roll-drag check (`F8` cum P&L): `USO=-18.81%`, `DBC=-12.65%`

### Stress Suite (`all_perp_3.7pct_drag` & `universe_6etf_ablation`)

| Policy | All-Perp 3.7% CAGR | All-Perp Sharpe | All-Perp MaxDD | Joint Null Turnover Ratio |
|---|---:|---:|---:|---:|
| `F2_trend_ts_xs__slps` | -2.46% | -0.145 | 33.76% | 1.019 (ok) |
| `F8_tri_full_gates__slps` | -3.48% | -0.340 | 34.76% | 1.030 (ok) |
| `F9_trend_ts_xs__long_spot` | -0.12% | 0.024 | 16.66% | 0.986 (ok) |
| `F10_tri_full_gates__long_spot` | -2.81% | -0.322 | 26.13% | 1.023 (ok) |
| `F11_tri_vov_dampen__long_spot` | -1.13% | -0.122 | 19.85% | 1.021 (ok) |
| `F12_quad_funding_carry__slps` | -3.48% | -0.340 | 34.76% | 1.030 (ok) |

- `universe_6etf_ablation` symbols: `['GLD', 'IWM', 'QQQ', 'SPY', 'TLT', 'USO']`
  - `F8_tri_full_gates__slps`: CAGR `3.05%`, Sharpe `0.343`, MaxDD `24.11%`
  - `F10_tri_full_gates__long_spot`: CAGR `4.32%`, Sharpe `0.499`, MaxDD `14.29%`

## Dev 2 — Multi-Asset Macro + Crypto (2020–2023)

Eval window: `2020-09-01` to `2023-12-29` (`838` NYSE bars). `M_eff = 12` (duplicates: `[]`). CSCV PBO (`sharpe`): `34.29%`, (`log_growth`): `54.29%`.

### Controls & Primary Policy Grid (`next_open`, `1x` Cost, `0%` Cash Yield)

| ID | CAGR | Vol | Sharpe | MaxDD | Calmar | Cost Drag | Null P95 SR | Alpha Ann (NW t) | DSR(12) | DSR(100) | DSR(300) | Lo2002 SR | 2x CAGR / SR | MOC SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F_ctrl_spy` | 11.46% | 17.69% | 0.702 | 24.50% | 0.468 | — | — | — | — | — | — | — | — | — |
| `F_ctrl_eqw_bh` | 18.16% | 17.84% | 1.025 | 29.86% | 0.608 | 0.06% | — | — | — | — | — | — | — | — |
| `F1_trend_ts_only__slps` | 5.55% | 10.99% | 0.546 | 22.40% | 0.248 | 0.86% | 0.737 | 3.91% (0.74) | 25.37% | 6.42% | 2.99% | 0.568 | 3.48% / 0.366 | 0.561 |
| `F2_trend_ts_xs__slps` | 6.33% | 11.54% | 0.590 | 19.67% | 0.322 | 0.95% | 1.379 | 3.31% (0.64) | 27.99% | 7.51% | 3.60% | 0.645 | 3.89% / 0.389 | 0.556 |
| `F3_trend_vov__slps` | 3.44% | 10.43% | 0.376 | 16.93% | 0.203 | 2.19% | 0.898 | 0.48% (0.09) | 16.52% | 3.33% | 1.40% | 0.415 | 0.01% / 0.054 | 0.423 |
| `F4_trend_skew__slps` | 6.25% | 10.97% | 0.608 | 16.37% | 0.382 | 0.89% | 1.533 | -0.80% (-0.18) | 29.18% | 8.06% | 3.92% | 0.634 | 3.92% / 0.405 | 0.624 |
| `F5_tri_alpha__slps` | 4.75% | 10.09% | 0.511 | 11.86% | 0.401 | 1.66% | 1.340 | -2.01% (-0.53) | 23.38% | 5.66% | 2.59% | 0.577 | 1.87% / 0.234 | 0.554 |
| `F6_tri_gvol__slps` | 4.82% | 10.20% | 0.513 | 12.47% | 0.387 | 1.64% | 1.348 | -1.89% (-0.48) | 23.48% | 5.70% | 2.61% | 0.576 | 1.98% / 0.243 | 0.515 |
| `F7_tri_gdd__slps` | 5.25% | 10.14% | 0.556 | 11.74% | 0.447 | 1.65% | 1.339 | -1.60% (-0.42) | 25.93% | 6.65% | 3.12% | 0.621 | 2.23% / 0.268 | 0.569 |
| `F8_tri_full_gates__slps` | 4.58% | 10.25% | 0.488 | 14.38% | 0.319 | 1.65% | 1.340 | -2.33% (-0.60) | 22.12% | 5.20% | 2.34% | 0.544 | 1.74% / 0.220 | 0.506 |
| `F9_trend_ts_xs__long_spot` | 11.04% | 9.43% | 1.158 | 7.24% | 1.524 | 0.37% | 1.261 | 5.58% (1.41) | 66.79% | 34.09% | 22.19% | 1.235 | 10.64% / 1.119 | 1.126 |
| `F10_tri_full_gates__long_spot` | 8.55% | 9.23% | 0.936 | 12.35% | 0.693 | 0.56% | 1.330 | 1.72% (0.53) | 51.59% | 20.84% | 12.08% | 0.994 | 7.96% / 0.876 | 0.960 |
| `F11_tri_vov_dampen__long_spot` | 8.50% | 8.93% | 0.958 | 11.43% | 0.744 | 0.31% | 1.428 | 2.22% (0.63) | 53.12% | 22.25% | 13.17% | 0.998 | 8.30% / 0.934 | 0.933 |
| `F12_quad_funding_carry__slps` | 2.92% | 9.61% | 0.348 | 14.11% | 0.207 | 1.66% | 1.348 | -2.48% (-0.63) | 15.31% | 2.98% | 1.24% | 0.386 | 0.01% / 0.049 | 0.393 |

### Diagnostics & Failure Modes

- `F12` carry-active bar share: `100.00%` (degenerate: `False`), `fdm_4_first_non_fallback_date`: `2020-10-02`
- First ready dates: `{'BTC': '2019-08-21', 'DBC': '2019-08-21', 'ETH': '2019-08-21', 'FXE': '2019-08-21', 'FXY': '2019-08-21', 'GLD': '2019-08-21', 'IEF': '2019-08-21', 'IWM': '2019-08-21', 'QQQ': '2019-08-21', 'SLV': '2019-08-21', 'SOL': '2022-01-18', 'SPY': '2019-08-21', 'TLT': '2019-08-21', 'USO': '2019-08-21', 'UUP': '2019-08-21'}`
- Sub-period SPY benchmarks: `{'bear_2022': {'start': '2022-01-03', 'end': '2022-12-30', 'cagr': -0.1824074486932078, 'total_ret': -0.18175379102584954, 'ann_ret': -0.1720252806349807, 'ann_vol': 0.24242964763344263, 'sharpe': -0.7095884612887182, 'max_dd': 0.24496375509729162, 'calmar': -0.744630358155481, 'n_eval_bars': 251}}`
- Sub-period `F8`: `{'bear_2022': {'start': '2022-01-03', 'end': '2022-12-30', 'cagr': -0.051404368585424964, 'total_ret': -0.05120569728761515, 'ann_ret': -0.04857950420012409, 'ann_vol': 0.09159675903333643, 'sharpe': -0.5303626974666614, 'max_dd': 0.10120407694516856, 'calmar': -0.5079278437890934, 'n_eval_bars': 251}}`
- Sub-period `F10`: `{'bear_2022': {'start': '2022-01-03', 'end': '2022-12-30', 'cagr': -0.04804269823674756, 'total_ret': -0.047856689155991505, 'ann_ret': -0.04727560340307929, 'ann_vol': 0.06262621304621699, 'sharpe': -0.7548852326132313, 'max_dd': 0.08232697316292531, 'calmar': -0.5835596329002759, 'n_eval_bars': 251}}`
- Commodity roll-drag check (`F8` cum P&L): `USO=-1.90%`, `DBC=1.00%`

### Stress Suite (`all_perp_3.7pct_drag` & `universe_6etf_ablation`)

| Policy | All-Perp 3.7% CAGR | All-Perp Sharpe | All-Perp MaxDD | Joint Null Turnover Ratio |
|---|---:|---:|---:|---:|
| `F2_trend_ts_xs__slps` | 3.07% | 0.320 | 22.72% | 1.054 (ok) |
| `F8_tri_full_gates__slps` | 1.25% | 0.172 | 18.11% | 1.035 (ok) |
| `F9_trend_ts_xs__long_spot` | 7.49% | 0.813 | 11.32% | 1.058 (ok) |
| `F10_tri_full_gates__long_spot` | 5.08% | 0.585 | 15.24% | 1.018 (ok) |
| `F11_tri_vov_dampen__long_spot` | 5.37% | 0.628 | 13.75% | 1.000 (ok) |
| `F12_quad_funding_carry__slps` | -0.35% | 0.011 | 19.44% | 1.044 (ok) |

- `universe_6etf_ablation` symbols: `['BTC', 'ETH', 'GLD', 'IWM', 'QQQ', 'SOL', 'SPY', 'TLT', 'USO']`
  - `F8_tri_full_gates__slps`: CAGR `11.15%`, Sharpe `0.866`, MaxDD `17.49%`
  - `F10_tri_full_gates__long_spot`: CAGR `15.14%`, Sharpe `1.174`, MaxDD `16.07%`

## Gates 1–8 Scorecard (`v1.2.1` §8.1 & §8.13)

| Policy | G1 | G2 | G3 | G4 (`KEEP SIMPLER`) | G5 | G6 | G7 | G8 | Status |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `F1_trend_ts_only__slps` | FAIL | FAIL | PASS | PASS | FAIL | FAIL | FAIL | PASS | `REJECTED` |
| `F2_trend_ts_xs__slps` | FAIL | FAIL | PASS | PASS | FAIL | FAIL | FAIL | PASS | `REJECTED` |
| `F3_trend_vov__slps` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | `REJECTED` |
| `F4_trend_skew__slps` | FAIL | FAIL | FAIL | PASS | FAIL | FAIL | FAIL | PASS | `REJECTED` |
| `F5_tri_alpha__slps` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | `REJECTED` |
| `F6_tri_gvol__slps` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | `REJECTED` |
| `F7_tri_gdd__slps` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | `REJECTED` |
| `F8_tri_full_gates__slps` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | `REJECTED` |
| `F9_trend_ts_xs__long_spot` | FAIL | FAIL | PASS | PASS | FAIL | FAIL | FAIL | PASS | `REJECTED` |
| `F10_tri_full_gates__long_spot` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | `REJECTED` |
| `F11_tri_vov_dampen__long_spot` | FAIL | FAIL | PASS | FAIL | FAIL | FAIL | FAIL | PASS | `REJECTED` |
| `F12_quad_funding_carry__slps` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | `REJECTED` |

## SHA-256 Manifest

- `docs/candidate_f_registry.md`: `523c89c1a2d0f8d40991c326a36e5e36cbe14ce0cba3e67abeaa824882245b03`
- `src/ml_bot/candidate_f_funding.py`: `b2692dc81f4919ffb849a588bd7a3c3e8e774a49f06b3c1cf54009eecd8160d3`
- `src/ml_bot/candidate_f_data.py`: `475e73fe697a2c75f6657d47270699990cb7bb13098d85e2d905aa0c949643b7`
- `src/ml_bot/candidate_f_signals.py`: `2c06fa400d29d95c1e173ce1f63f55f6d9bbf04c3c9f79ffd3828eb1bc67ffc2`
- `src/ml_bot/candidate_f_portfolio.py`: `895582f32c36b1ba5f8495e3c57314d11c2f2dfbef4652beea42289f3f4bb4da`
- `src/ml_bot/candidate_f_study.py`: `9e1bde69215f6c8615a5d341d023cff95427d905f3a4f07b0d44084a925ed2aa`
