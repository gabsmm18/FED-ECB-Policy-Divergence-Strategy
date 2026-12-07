# Fed–ECB Policy Divergence Strategy: Taylor-Rule Gaps in Rates and FX

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gabsmm18/fed-ecb-policy-divergence-strategy/blob/main/notebooks/fed_vs_ecb_taylor.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Data](https://img.shields.io/badge/data-FRED%20%7C%20ECB%20Data%20Portal-lightgrey)

A rules-based framework to (i) measure how far **Fed and ECB pricing** deviates from a Taylor-rule benchmark, (ii) test whether these deviations **predict future rate moves**, and (iii) turn the **cross-Atlantic policy divergence** into tradable signals in the **US–EUR 2-year rate spread** and **EUR/USD**.

It extends my single-country [Taylor Rule Duration Strategy](https://github.com/gabsmm18/taylor-rule-duration-strategy) to a two-economy setting, with an explicit treatment of the **effective lower bound (ELB)**, which matters for the ECB from 2014 to 2022.

---

## Key results (Feb 2005 – Nov 2026, monthly)

| Strategy | Sharpe | Ann. vol | Max DD | Skew | 2022 |
|---|---:|---:|---:|---:|---:|
| EUR 2y long (benchmark) | 0.01 | 1.32% | −10.3% | −0.12 | −5.8% |
| **EUR 2y, Taylor market gap** | **0.59** | 1.03% | **−2.7%** | **+1.11** | **+5.8%** |
| EUR 2y, Taylor policy gap | 0.53 | 0.98% | −2.4% | +1.61 | +5.8% |
| USD 2y, Taylor market gap | 0.51 | 0.94% | −2.7% | +1.11 | +6.1% |
| **Divergence: US vs EUR 2y spread** | **0.38** | 0.82% | −2.2% | +0.88 | +1.2% |
| Divergence: EUR/USD | 0.16 | 5.12% | −17.8% | +0.36 | +1.8% |

- The euro-area Taylor gap turns a **zero-Sharpe** buy-and-hold 2-year position into a **0.59 Sharpe** strategy, with a quarter of the drawdown and **positive skew**.
- In **2022** the signal was fully short duration all year. It earned **+5.8%** while the long benchmark lost the same amount.
- The US gap **predicts 2-year yield changes** at 6 and 12 months (t-stats ≈ −3.7, R² 15–20%).
- The **divergence spread trade** (Sharpe 0.38) is close to rate-neutral and is the most strategist-relevant output. It answers: *is the market pricing the Fed or the ECB too hawkish relative to its own fundamentals?*
- The **EUR/USD divergence trade** has a weak full-sample Sharpe but **made money in all six stress episodes** tested, so it behaves like crisis alpha rather than a steady carry stream.

---

## 1. Motivation

Rate strategists constantly ask two questions:

1. *Is the market pricing the right path for the policy rate?*
2. *Which central bank is mispriced relative to the other?*

The second question drives some of the most liquid macro trades: US–Bund spreads, cross-market curve trades, EUR/USD. A Taylor rule gives a transparent, fundamentals-based anchor for both questions. The project tests whether that anchor carries **predictive information** and whether it survives a **realistic, look-ahead-free backtest**.

---

## 2. Methodology

### 2.1 Taylor rule (Taylor, 1993)

For each economy $`j \in \{US, EA\}`$:

```math
i^{TR}_{j,t} = r^*_j + \pi_{j,t} + a_\pi(\pi_{j,t} - \pi^*) + a_y\,\tilde y_{j,t},
\qquad
\tilde y_{j,t} = \kappa\,(u^*_{j,t} - u_{j,t})
```

| Parameter | Value | Note |
|---|---|---|
| $`a_\pi,\ a_y`$ | 0.5, 0.5 | Original Taylor (1993) coefficients; $`a_y = 1`$ in robustness |
| $`\pi^*`$ | 2% | Both central banks |
| $`r^*`$ | 0.5% (US), 0% (EA) | Low post-GFC neutral real rates |
| $`\kappa`$ | 2 | Okun's law: 1pp of unemployment ≈ 2pp of output gap |
| $`\pi_{US}`$ | Core PCE, y/y | Fed's preferred measure |
| $`\pi_{EA}`$ | Core HICP (ex energy, food, alcohol, tobacco), y/y | |
| $`u^*_{US}`$ | CBO natural rate (NROU) | |
| $`u^*_{EA}`$ | 120-month rolling mean of $`u_{EA}`$ | Backward-looking; no official free series exists |

### 2.2 Effective lower bound

An unconstrained rule asked for ECB rates near **−2.3%** in 2013–14 and Fed rates near **−9%** in 2020. Neither central bank could deliver that, so an unconstrained gap would signal persistent "excess tightness" that policy could never close. The rule is floored at the ELB:

```math
\bar i^{TR}_{j,t} = \max\left(i^{TR}_{j,t},\ i^{ELB}_j\right), \qquad i^{ELB}_{US} = 0.125\%,\quad i^{ELB}_{EA} = -0.5\%
```

### 2.3 Gaps and divergence

```math
G^{mkt}_{j,t} = y^{2y}_{j,t} - \bar i^{TR}_{j,t}
\qquad\qquad
G^{pol}_{j,t} = i^{pol}_{j,t} - \bar i^{TR}_{j,t}
```

```math
D_t = G^{mkt}_{US,t} - G^{mkt}_{EA,t}
```

- $`G^{mkt} > 0`$: the 2-year yield prices **more tightening than fundamentals justify**, so we expect yields to fall and go long duration.
- $`D_t > 0`$: US pricing is **more hawkish relative to US fundamentals** than euro pricing is relative to euro fundamentals, so we expect the US–EUR spread to narrow and EUR/USD to rise.

For the ECB policy rate, the **deposit facility rate** is used from October 2008 (the operational rate under full allotment). Before that, DFR + 100bp is used as the MRO-equivalent.

### 2.4 Returns

**2-year bond excess return.** A constant-maturity par bond bought at the end of month $`t`$ and revalued at the end of month $`t+1`$, funded at the cash rate:

```math
r^{bond}_{j,t+1} = P\left(c = y_t,\ y_{t+1},\ T = 2\right) - 1 + \frac{y_t}{12} - \frac{i^{cash}_{j,t}}{12}
```

```math
P(c, y, T) = \frac{c}{2}\cdot\frac{1-(1+y/2)^{-2T}}{y/2} + (1+y/2)^{-2T}
```

Cash: 3-month T-bill (US), ECB policy rate (EA). Yields: US Treasury 2y (DGS2) and the ECB AAA euro-area government curve, 2y spot rate.

**EUR/USD excess return** (long EUR, short USD, including carry):

```math
r^{FX}_{t+1} = \Delta \ln S^{EURUSD}_{t+1} + \frac{i^{EA}_t - i^{US}_t}{12}
```

### 2.5 Positions and costs

```math
w_t = \text{clip}\left(\frac{\text{signal}_t}{s},\ -1,\ 1\right), \qquad s = 2\text{pp}
```

```math
R_{t+1} = w_t\, r_{t+1} - c\,|w_t - w_{t-1}|, \qquad c = 1\text{bp}
```

| Strategy | Signal | Return |
|---|---|---|
| EUR 2y market gap | $`G^{mkt}_{EA}`$ | $`r^{bond}_{EA}`$ |
| EUR 2y policy gap | $`G^{pol}_{EA}`$ | $`r^{bond}_{EA}`$ |
| USD 2y market gap | $`G^{mkt}_{US}`$ | $`r^{bond}_{US}`$ |
| Divergence spread | $`D`$ | $`r^{bond}_{US} - r^{bond}_{EA}`$ |
| Divergence FX | $`D`$ | $`r^{FX}`$ |

### 2.6 No look-ahead

- Inflation and unemployment are **lagged one month** to match their publication dates.
- $`u^*_{EA}`$ uses only past data (rolling window).
- Positions set with information at time $`t`$ earn the return from $`t`$ to $`t+1`$.

### 2.7 Predictive regressions

```math
x_{t+h} - x_t = \alpha + \beta\, \text{signal}_t + \varepsilon_{t+h}, \qquad h \in \{6, 12\}
```

Standard errors are **Newey-West with $`h`$ lags**, to correct for the overlap of multi-month changes.

---

## 3. Data

| Variable | Source | Code |
|---|---|---|
| US core PCE, unemployment, natural rate | FRED | `PCEPILFE`, `UNRATE`, `NROU` |
| Fed funds, 2y Treasury, 3m T-bill | FRED | `FEDFUNDS`, `DGS2`, `DTB3` |
| ECB deposit rate, EUR/USD | FRED | `ECBDFR`, `DEXUSEU` |
| Euro-area core HICP (ECOICOP v2) | ECB Data Portal | `HICP.M.U2.N.XEF000.4D0.ANR` |
| Euro-area unemployment | ECB Data Portal | `LFSI.M.I9.S.UNEHRT.TOTAL0.15_74.T` |
| Euro-area AAA govt 2y spot | ECB Data Portal | `YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y` |

The euro yield curve starts in September 2004, which sets the backtest start. The code has automatic fallbacks: old ECB `ICP` keys, headline HICP, and OECD unemployment via FRED. It also skips discontinued series and caches every download locally.

---

## 4. Results

### 4.1 Taylor rule vs policy and market rates

![Taylor rule vs policy rate and 2-year yield](figures/taylor_fed_ecb.png)

The dashed line shows why the ELB matters. Without the floor, the ECB rule sits up to 2pp below the deposit rate in 2012–2015, and the Fed rule drops to −9% in 2020. In 2022 both rules jumped well above policy rates **before** the hiking cycle started. This is the "behind the curve" episode the strategy captures.

### 4.2 Predictive power

| Regression | β | t-stat (NW) | R² | N |
|---|---:|---:|---:|---:|
| Δ USD 2y (6m) on US gap | −0.176 | **−3.72** | 0.152 | 600 |
| Δ USD 2y (12m) on US gap | −0.293 | **−3.70** | 0.204 | 594 |
| Δ EUR 2y (6m) on euro gap | −0.080 | **−1.97** | 0.112 | 255 |
| Δ EUR 2y (12m) on euro gap | −0.134 | −1.63 | 0.132 | 251 |
| Δ US–EUR 2y spread (6m) on divergence | −0.068 | −1.63 | 0.039 | 255 |
| Δ ln EUR/USD ×100 (6m) on divergence | +0.843 | 1.82 | 0.045 | 255 |

**Reading the table:**
- **All signs match theory.** When yields price more tightening than the rule implies, they subsequently fall. When US pricing is relatively too hawkish, the spread narrows and EUR/USD rises.
- **The US evidence is strong.** A 1pp gap predicts a ~29bp fall in the 2y yield over 12 months.
- **The euro-area evidence is weaker** and borderline significant. This is consistent with a shorter sample and a long ELB period in which the rule had little to say.
- **The divergence signal has modest R²** but correct signs on both instruments. It is a tilt, not a forecast.

(The US regressions use the full US history from the 1970s; all euro and divergence regressions use 2005–2026.)

### 4.3 Backtest

![Cumulative excess returns](figures/cumulative_returns.png)

*All strategies scaled to 5% annual volatility for comparability.*

The euro gap strategy compounds steadily and earns most of its return in **2022**, when it was short duration while the benchmark suffered its worst drawdown. The divergence spread strategy lost money from 2018 to 2019. It then recovered strongly from 2020 onwards, when Fed and ECB cycles decoupled.

### 4.4 Stress episodes (cumulative return, %)

| Episode | EUR long | EUR gap | USD gap | Div. spread | Div. EUR/USD |
|---|---:|---:|---:|---:|---:|
| Global financial crisis (07/08–06/09) | 6.35 | 2.13 | 0.36 | −0.01 | **8.79** |
| Euro debt crisis (04/11–09/12) | 3.98 | 2.48 | 0.34 | 1.02 | **4.31** |
| ECB negative rates and QE (06/14–12/15) | 0.85 | 0.10 | 0.20 | 0.22 | **4.07** |
| COVID-19 (02/20–12/20) | −0.02 | 0.01 | −1.93 | 2.37 | **8.42** |
| 2022 hiking cycle | −5.82 | **5.82** | **6.13** | 1.21 | 1.75 |
| 2024–25 easing (06/24–06/25) | 1.24 | −1.24 | 0.53 | 0.52 | **6.66** |

- The **duration strategies are defensive**: they give up part of the rally in easing episodes but protect when inflation surprises.
- The **EUR/USD divergence trade is positive in all six regimes**. Its weak full-sample Sharpe comes from quiet periods, which points to a natural extension: run it only when $`|D_t|`$ is large.
- The one clear failure is the **2024–25 easing** for the euro gap strategy. The rule still read the ECB as too loose because of sticky core inflation and the backward-looking $`u^*`$.

### 4.5 Robustness (Sharpe ratios)

| Variant | EUR gap | EUR policy gap | USD gap | Div. spread | Div. EUR/USD |
|---|---:|---:|---:|---:|---:|
| **Baseline** (floored, $`a_y`$ = 0.5, $`s`$ = 2) | 0.59 | 0.53 | 0.51 | 0.38 | 0.16 |
| Unconstrained rule (no ELB floor) | 0.59 | 0.54 | 0.56 | **0.21** | 0.22 |
| Balanced rule ($`a_y`$ = 1.0) | 0.57 | 0.53 | 0.44 | 0.38 | −0.08 |
| $`s`$ = 1 (more aggressive) | 0.60 | 0.49 | 0.51 | 0.32 | 0.19 |
| $`s`$ = 3 (less aggressive) | 0.57 | 0.53 | 0.52 | 0.42 | 0.14 |

- The **euro duration result is very stable** (0.57–0.60) across rule specification and sizing.
- **The ELB floor nearly doubles the divergence spread Sharpe** (0.21 → 0.38). Treating the lower bound correctly is economically important, not a cosmetic detail.
- The **EUR/USD trade is fragile** to the rule specification and should be read as a regime/stress overlay.

---

## 5. Latest signal

From the most recent run (euro data to March 2026; re-running the notebook updates it):

| | Policy rate | 2y yield | Taylor rate | Market gap |
|---|---:|---:|---:|---:|
| Fed | 3.64% | 3.79% | 3.94% | −0.15pp |
| ECB | 2.00% | 2.59% | 3.59% | −1.00pp |

**Divergence $`D`$ = +0.85pp → position +0.42**: long US 2y vs EUR 2y, long EUR/USD.

The market prices the Fed roughly in line with its rule. It prices the ECB about 100bp **below** what core inflation and a tight labour market would imply, so the euro leg is the more mispriced side.

---

## 6. Limitations

- **$`u^*`$ for the euro area** is a 10-year rolling mean. Because unemployment has been falling steadily to record lows, the trailing average sits above current unemployment. The rule therefore reads a large positive output gap and pushes the euro Taylor rate up (≈10% in 2022–23). A model-based estimate (e.g. Holston-Laubach-Williams $`r^*`$, a Kalman-filtered NAIRU) is the natural next step.
- **Fixed $`r^*`$**, while the neutral rate is likely time-varying.
- **Revised data**, not real-time vintages. ALFRED vintages for the US would remove this bias.
- **Euro "risk-free" yield = AAA curve**, not a single sovereign or €STR swaps. The tradable instrument would be Schatz futures or 2y €STR swaps.
- The **spread trade is not DV01-matched** (both legs are 2-year bonds, so the mismatch is small).
- **Costs** are a flat 1bp per unit of turnover. No financing spreads or futures roll.

## 7. Extensions

- Condition the FX trade on $`|D_t|`$ above a threshold (regime filter).
- Add a third central bank (BoE, SNB) for a cross-sectional "Taylor-gap carry" portfolio.
- Replace the rule with market-implied policy paths (OIS forwards vs. rule-implied path).
- Feed the signal into an automated weekly strategist monitor.

---

## Repository structure

```
├── notebooks/
│   └── fed_vs_ecb_taylor.ipynb   # full analysis, executed, runs end-to-end on Colab
├── src/
│   └── fed_ecb.py                # data download, Taylor rules, signals, backtest, statistics
├── figures/
│   ├── taylor_fed_ecb.png
│   └── cumulative_returns.png
├── requirements.txt
└── README.md
```

## How to run

1. Open the notebook in Colab with the badge at the top.
2. Get a free FRED API key ([fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html)). Store it in Colab **Secrets** as `FRED_API_KEY` with *Notebook access* enabled.
3. `Runtime → Run all`. ECB data need no key. Downloads are cached in `data_cache/`.

## Related projects

- **Taylor Rule Duration Strategy**: single-country version (US).
- **FX Carry with Momentum Filter**: G10 carry and crash risk.
- **Defending the Krone**: the EUR/DKK peg and Danmarks Nationalbank's interventions.
- **Danish MBS Rate-Neutral Carry**: callable mortgage bonds vs government bonds.

## References

- Taylor, J. B. (1993). *Discretion versus policy rules in practice.* Carnegie-Rochester Conference Series on Public Policy, 39.
- Clarida, R., Galí, J., Gertler, M. (1998). *Monetary policy rules in practice: some international evidence.* European Economic Review, 42.
- Molodtsova, T., Papell, D. (2009). *Out-of-sample exchange rate predictability with Taylor rule fundamentals.* Journal of International Economics, 77.
- Holston, K., Laubach, T., Williams, J. C. (2017). *Measuring the natural rate of interest: international trends and determinants.* Journal of International Economics, 108.

---

*Mattia Mariani · MSc Applied Economics and Finance, Copenhagen Business School*
