# Candidate F · Development closeout

**26 December 2026 · Stage 9 approved the development rejection.** No finalist qualified for a proposal. Keep the 2024+ market-data holdout closed. The original [scorecard](candidate_f_dev_v1.md), [machine-readable results](candidate_f_dev_v1.json) and [comparison with SPY](candidate_f_dev_v1_chart.html) accompany this audit.

## Decision

None of the 12 policies beat SPY on net compound annual growth in either period. F9, the long-only blend of time-series and cross-sectional trend, ranked first on net growth in both. Its smaller drawdowns did not offset the return shortfall under the [registered objective](../docs/candidate_f_registry.md).

| Metric | 2 Jun 2008 – 30 Dec 2016 | 1 Sep 2020 – 29 Dec 2023 |
|---|---:|---:|
| SPY annualized growth | 7.87% | 11.46% |
| F9 annualized growth | 3.65% | 11.04% |
| F9 minus SPY, percentage points | −4.22 | −0.42 |
| F9 at twice the trading costs | 3.23% | 10.64% |
| F9 maximum drawdown | 10.67% | 7.24% |
| SPY maximum drawdown | 50.70% | 24.50% |
| F9 Sharpe / randomized 95th percentile | 0.492 / 0.879 | 1.158 / 1.261 |
| F10 full long-only overlay annualized growth | 1.12% | 8.55% |

F9 passed every other component of Gate 1. The added signals and risk controls in F10 reduced growth and increased drawdowns relative to F9 in both periods. All 12 policies failed Gates 1, 2, 5, 6 and 7. The estimated probabilities of backtest overfitting for Sharpe and log growth were 34.29% and 38.57% in the first period, then 34.29% and 54.29% in the second. The limits were 25% and 35% respectively by period. These findings describe this implementation and these windows. They do not establish a statistically reliable forward advantage for any policy.

## Risk diagnostics under registry §6

These descriptive checks replay existing policies at primary costs and next-open execution. They add no trials or selection criteria. F8 combines trend, volatility of volatility and skew with both risk controls and allows shorts. F2 is its trend baseline. F4 blends trend with negative skew.

**Market shocks.** F8 lost less than SPY in both periods below. In late 2008 its peak 20-session volatility exceeded the 20% annual target. The full-period stock and bond correlations do not establish a sustained move toward perfect correlation.

| Interval | F8 compounded return | SPY compounded return | SPY–TLT daily correlation | Peak F8 20-session annualized volatility |
|---|---:|---:|---:|---:|
| June–December 2008 | −11.92% | −34.48% | −0.498 | 32.33% |
| 2022 | −5.12% | −18.18% | +0.085 | 14.01% |

**Downside with skew.** In the first window, the worst day was −6.04% for F2 and −2.82% for F4. Mean returns at or below each policy's fifth percentile were −1.82% and −1.39%. In the second window, the worst days were −4.13% and −4.27%, and tail means were −1.70% and −1.71%. The apparent downside benefit did not persist.

**Rebound losses.** In March 2009 SPY gained 8.33% while F8 lost 3.66%. In March 2023 SPY gained 3.71% while F8 lost 0.42%. March 2020 fell within warmup and was excluded.

**Commodity exposure.** Summing daily net contributions to F8 gives −18.81 and −12.65 percentage points from USO and DBC in the first window, then −1.90 and +1.00 in the second. These are additive daily contributions. They include price changes, positions and trading costs. Isolating roll drag would require a separate reference series.

**Short execution.** F8 averaged 45.46% and 59.00% gross short exposure across the two periods. The combined shorts in IWM, TLT, IEF, DBC, UUP, FXE and FXY averaged 31.55% and 47.40% of equity. At least one of those ETFs was short on 98.06% and 100% of sessions. The strategy depends on access to those instruments and modeled borrowing terms. These are decision weights, including zero positions in the averages.

Interval returns compound daily returns. Correlation uses daily close-to-close returns. Volatility uses the sample standard deviation times √252. The diagnostic replay matched all eight F2, F4, F8 and F9 annualized growth figures.

## Audit and reproducibility

- The registry lists 839 sessions for the second period. All 15 assets share 838 evaluation dates, comprising 85, 252, 251 and 250 sessions by calendar year. The exclusions agree with the NYSE holiday schedules for [2020–2021](https://ir.theice.com/press/news-details/2019/NYSE-Group-Announces-2020-2021-and-2022-Holiday-and-Early-Closings-Calendar/default.aspx) and [2022–2023](https://ir.theice.com/press/news-details/2021/NYSE-Group-Announces-2022-2023-and-2024-Holiday-and-Early-Closings-Calendar/default.aspx). The first period contains 2,163 sessions. The two USO daily changes over 25% occurred during the 2020 warmup.
- The first study attempt ended without a scorecard. On restart, an erroneous cache check capped funding at three settlements per day. November 2022 SOL had 165 distinct timestamps, including 64 eight-hour, 2 four-hour and 99 two-hour records. The legacy eight-hour coverage check labels 101 records invalid. The archive and panel hashes matched, and §8.7 counts distinct settlements with a minimum coverage rule. The corrected reader retained all settlements without changing panel values or thresholds.
- The completed run used the same two development panels, six workers, 200 joint shifts per policy per window and 5,000 paired block-bootstrap draws. Primary results use next-open fills, standard costs and zero cash yield. The independent audit reproduced all 24 primary summaries, the F9 stress results, both causality probes and both overfitting objectives. It checked the recorded null and bootstrap parameters without regenerating those distributions. The inspected market data end in 2016 and 2023. The artifacts alone cannot prove a complete history of file or network access.
- Stage 9 found that the report writer copied the last policy's cap flag to each row. The simulator enforced limits on every run. The auditor separately verified the primary weights and found no margin breaches or liquidations. The current source reads each policy's own base, double-cost and market-on-close flags. A synthetic test injects an F2 failure while leaving F12 valid. The original scorecard and JSON remain unchanged.
- The archived study source (not published) predates that reporting fix. All five archived Candidate F modules and the archived registry match the JSON manifest. The temporary execution snapshot used the Stage 7 validation module (not published) because the shared copy changed after pre-run verification. Its SHA-256 is `3d326f5dd8c70f4d54beda5ef6266946be66f3a377bf02356cf3a8e3e8c2d116`.
