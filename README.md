# Candidate F: trend, volatility and skew signals on 15 assets (failed)

This strategy combined several slow signals across 12 ETFs (stocks, bonds, metals, commodities and currencies) and three cryptocurrencies. **None of the 12 variants beat the S&P 500's annual growth in either test period.** The code and results are published so that anyone can check the method.

Do not use this to trade. It places no orders and is not financial advice.

## Signals used

- **EWMAC trend:** moving-average crossovers at three speeds.
- **Momentum ranking:** each asset's one-year return compared with the others.
- **Volatility of volatility:** follow the trend when volatility is steady, and lean against it when volatility is jumping.
- **Skew:** favour assets with a history of sudden falls.
- **Funding carry:** collect funding on crypto perpetuals (one variant).

Some variants also cut positions after volatility spikes or losses.

## Result

| | Jun 2008 – Dec 2016 | Sep 2020 – Dec 2023 |
|---|---:|---:|
| S&P 500 (SPY) annual growth | 7.87% | 11.46% |
| Best variant (F9) annual growth | 3.65% | 11.04% |
| SPY largest drop | 50.70% | 24.50% |
| F9 largest drop | 10.67% | 7.24% |

F9 had much smaller drops than SPY, but the main goal, set in advance, was to beat SPY's growth. All 12 variants failed five of the eight pass marks.

- [Rules, written before the run](docs/candidate_f_registry.md)
- [Report](reports/candidate_f_dev_v1.md) and [all numbers](reports/candidate_f_dev_v1.json)
- [Close-out and audit](reports/candidate_f_dev_v1_closeout.md)

## Check it yourself

You need Python 3.12 or later on macOS or Linux.

```sh
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python -m pytest -q
.venv/bin/python -m ml_bot.candidate_f_study --output-dir out/f
```

The last command downloads its own data from Yahoo Finance and Binance, with no account needed. It takes a long time because it runs 200 random comparisons for each variant. Compare the files in `out/f` with those in `reports/`.

The `d_*.py` files are shared data tools from the [Candidate D repository](https://github.com/gafbaf-fun/failed-candidate-d-order-flow-open-interest-btc-eth-divergence).

An optional comparison with a separate, unpublished strategy was removed from the code and the results file. It did not count towards any pass mark.

## What was checked before publishing

- The study was rerun from this code and the original data on 27 December 2026. It reached the same verdict. Every growth, Sharpe, drawdown and random-comparison figure matched exactly.
- **Two figures differ because a bug was fixed after the original run.** The estimated probability of overfitting (PBO) used to leave out ties, so it came out too low. For 2008–2016 this code gives 35.7% and 44.3%, where the published report says 34.3% and 38.6%. The limit is 25%, so the result is a fail either way.
- All 230 tests passed in a clean install.

## Limits

- **You cannot verify the dates from this repository.** It was created on 27 December 2026, after the work was finished. Dates in the documents are the author's own record.
- **The code was tidied after the original runs.** Any code hashes in the saved results refer to earlier versions and will not match these files.
- **Some wording was changed for publication.** Local file paths, internal tool names and references to unpublished work were removed.
- **Failing here does not prove the idea can never work.** The result covers these rules, assets, costs and dates.

Other failed candidates: [B](https://github.com/gafbaf-fun/failed-candidate-b-donchian-breakout-ema-trend-vix-funding), [C](https://github.com/gafbaf-fun/failed-candidate-c-ridge-ml-momentum-volatility-vix-regime), [D](https://github.com/gafbaf-fun/failed-candidate-d-order-flow-open-interest-btc-eth-divergence), [E](https://github.com/gafbaf-fun/failed-candidate-e-ema-trend-funding-open-interest-atr-cascade), [G](https://github.com/gafbaf-fun/failed-candidate-g-opening-range-breakout-sweep-reversal-volume-vix).
