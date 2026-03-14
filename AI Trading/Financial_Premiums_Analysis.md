# Momentum, Value, and Size Premiums: An Empirical Analysis

**Financial Technology — Cesare Fracassi Assignment**

---

## Question 1: Load and Explore the Data

The merged CRSP–Compustat monthly dataset covers U.S. public firms from **July 1963 through November 2023**.

| Metric | Value |
|---|---|
| Total observations | 429,850 |
| Date range | 1963-07 to 2023-11 |
| Unique firms | 2,000 |
| Total variables | 81 (including 51 core financial variables and 30 additional accounting fields) |

**Summary Statistics for Key Variables:**

| Variable | Mean | Std Dev | Min | Median | Max |
|---|---|---|---|---|---|
| Monthly Return | 1.47% | 10.77% | -61.2% | 1.39% | 61.7% |
| Market Cap ($M) | 16,889 | 104,759 | 0.29 | 1,348 | 4,784,000 |
| Book-to-Market | 1.17 | 1.20 | 0.04 | 0.82 | 18.96 |
| Beta | 1.01 | 0.51 | -0.30 | 1.00 | 3.14 |
| 12-Month Momentum | 10.2% | 26.1% | -110.4% | 8.8% | 138.5% |

The average monthly return of 1.47% (approximately 17.6% annualized) is consistent with long-run U.S. equity returns. The wide distribution of market capitalization reflects the mix of small and large firms in the sample. Beta centers around 1.0 as expected.

---

## Question 2: Define the Variables

The four factor characteristics are constructed as follows:

**(a) Market Beta:** Monthly CAPM beta estimated from stock and market returns. This measures the firm's systematic risk — its sensitivity to overall market movements.

**(b) Size:** The natural log of market capitalization (price × shares outstanding). Smaller firms are hypothesized to earn higher returns (the "size premium").

**(c) Value (Book-to-Market):** The natural log of the book equity to market equity ratio. Firms with high book-to-market (cheap "value" stocks) are hypothesized to outperform (the "value premium").

**(d) Momentum:** The cumulative return over months t-12 through t-2 (skipping the most recent month to avoid short-term reversal). Past winners are hypothesized to continue outperforming (the "momentum premium").

All variables are **cross-sectionally rank-normalized** within each month, converting them to percentile ranks centered at zero. This ensures comparability across factors and mitigates the influence of extreme outliers.

After dropping observations with missing values, the regression sample contains **427,850 firm-month observations**.

---

## Question 4: Single-Factor Model (Market Beta Only)

**Regression:** Next-month excess return = α + β₁ × Market Beta + ε

Standard errors are clustered by firm to correct for within-firm serial correlation.

| Variable | Coefficient | Std Error | t-statistic | p-value |
|---|---|---|---|---|
| Intercept | 0.01165 | 0.00016 | 72.36 | 0.000 |
| Market Beta | 0.00898 | 0.00056 | 15.90 | 0.000 |

**R² = 0.058%** | N = 427,850

**Interpretation:** The positive and highly significant beta coefficient (t = 15.9) indicates that higher-beta stocks do earn higher returns in this sample. Moving from the bottom to the top of the beta distribution is associated with an additional ~0.9% monthly return. This is consistent with the CAPM's prediction that bearing more systematic risk should be compensated with higher expected returns. However, the very low R² shows that beta alone explains very little of the cross-sectional variation in individual stock returns.

---

## Question 5: Full Factor Model

**Regression:** Next-month excess return = α + β₁ × Beta + β₂ × Size + β₃ × Value + β₄ × Momentum + ε

| Variable | Coefficient | Std Error | t-statistic | p-value |
|---|---|---|---|---|
| Intercept | 0.01164 | 0.00015 | 75.53 | 0.000 |
| Market Beta | 0.00922 | 0.00054 | 17.02 | 0.000 |
| Size | −0.00363 | 0.00054 | −6.75 | 0.000 |
| Value (B/M) | 0.00509 | 0.00053 | 9.61 | 0.000 |
| Momentum | 0.00259 | 0.00058 | 4.46 | 0.000 |

**R² = 0.088%** | N = 427,850

### (a) Coefficient Estimates

All four factors are statistically significant at the 1% level. The full model's R² nearly doubles compared to the single-factor model, indicating that size, value, and momentum add meaningful explanatory power.

### (b) Interpretation of Coefficient Signs

- **Beta (+0.009):** Higher-beta stocks earn higher returns, consistent with risk-return tradeoff.
- **Size (−0.004):** Negative coefficient means larger firms earn *lower* returns. Equivalently, **small firms outperform** — the classic size premium.
- **Value (+0.005):** Higher book-to-market (cheaper) firms earn higher returns. This is the **value premium** — buying undervalued stocks and selling glamour stocks is profitable.
- **Momentum (+0.003):** Past winners continue to outperform — the **momentum premium**. Stocks with strong recent performance tend to keep rising.

### (c) Consistency with the Literature

**Jegadeesh and Titman (1993):** Our positive momentum coefficient is fully consistent with their finding that buying past winners and selling past losers generates significant profits over 3-12 month horizons. Our estimate implies a ~0.26% monthly spread, which is within the range they document.

**Fama and French (2015):** Our results confirm the size and value effects central to their factor models. The negative size coefficient and positive value coefficient match the SMB (Small Minus Big) and HML (High Minus Low) factors in their framework. Our beta result is slightly stronger than what Fama and French typically find — they argue beta is largely subsumed by other factors — but our cross-sectional rank normalization approach may preserve more of the beta signal.

---

## Question 6: Are the Effects Linear?

**Regression with quadratic terms added:**

| Variable | Coefficient | t-statistic | p-value | Significant? |
|---|---|---|---|---|
| Beta | 0.00921 | 17.04 | 0.000 | *** |
| Size | −0.00362 | −6.72 | 0.000 | *** |
| Value (B/M) | 0.00510 | 9.63 | 0.000 | *** |
| Momentum | 0.00258 | 4.45 | 0.000 | *** |
| Beta² | 0.00045 | 0.20 | 0.840 | |
| Size² | −0.00223 | −1.07 | 0.285 | |
| Value² | −0.00066 | −0.33 | 0.745 | |
| Momentum² | −0.00114 | −0.52 | 0.605 | |

**None of the quadratic terms are statistically significant** (all p-values > 0.28).

**Economic implication:** The relationships between these factor characteristics and expected returns are well-described by linear functions. There are no significant diminishing returns, threshold effects, or U-shaped patterns. This is good news for practitioners: a simple linear factor model captures the essential cross-sectional return patterns without needing more complex specifications. It also validates the common academic practice of using linear regressions to study these premiums.

---

## Question 7: Subsample Analysis

The full linear model is re-estimated on four subperiods:

| Period | Beta | Size | Value | Momentum | N |
|---|---|---|---|---|---|
| **1963–1980** | 0.0132*** | −0.0040*** | 0.0055*** | 0.0043*** | 63,535 |
| **1981–1999** | 0.0128*** | −0.0038*** | 0.0051*** | 0.0030*** | 172,411 |
| **2000–2011** | −0.0012 | −0.0038*** | 0.0043*** | 0.0019* | 119,695 |
| **2012–2023** | 0.0144*** | −0.0028** | 0.0065*** | 0.0013 | 72,209 |

\* p<0.10, \*\* p<0.05, \*\*\* p<0.01

### Key Findings:

**Weakened premiums:**
- **Momentum** has weakened substantially over time: from a highly significant 0.43% monthly premium in 1963–1980 down to an insignificant 0.13% in 2012–2023. This is consistent with the idea that once momentum was documented by Jegadeesh and Titman (1993), institutional capital flowed into momentum strategies, compressing the premium.
- **Beta** collapsed during 2000–2011 (the coefficient turned slightly negative and insignificant), consistent with the "low-beta anomaly" literature. The dot-com bust and financial crisis disrupted the standard risk-return relationship.
- **Size** has gradually weakened from −0.40% to −0.28%, though it remains significant.

**Robust premiums:**
- **Value** is the most robust premium across all subperiods, remaining highly significant with coefficients between 0.43% and 0.65%. In fact, value has *strengthened* in the most recent period (2012–2023), potentially reflecting a rebound after value's poor performance during the growth-dominated 2010s.

---

## Question 8: Out-of-Sample Backtesting

The full linear model is estimated on the training set (1963–2005) and used to predict returns in the test set (2005–2023). Each month, stocks are sorted into quintiles by predicted return, and a long-short portfolio goes long the top quintile and short the bottom quintile.

| Metric | Value |
|---|---|
| Training period | 1963-07 to 2005-08 |
| Test period | 2005-09 to 2023-10 |
| Average monthly L/S return | **0.72%** |
| Monthly standard deviation | 5.11% |
| Annualized Sharpe ratio | **0.49** |
| t-statistic | 2.07 |
| Number of test months | 216 |
| Average long leg return | 1.28% / month |
| Average short leg return | 0.56% / month |
| Fraction of positive months | 53.7% |

**Interpretation:** The model works out of sample. The long-short strategy generates a statistically significant average return of 0.72% per month (t = 2.07), with an annualized Sharpe ratio of 0.49. This is economically meaningful — a Sharpe ratio near 0.5 is considered attractive by institutional investors. The long leg outperforms the short leg consistently, though the strategy is only profitable in about 54% of months, indicating substantial monthly volatility. These results suggest that the classic factor premiums, while noisy at the individual stock level, do aggregate into a profitable trading strategy even out of sample.

---

## Question 9: Factor Farming

### (a) Candidate Factors

Twenty accounting-based variables were selected as candidate return predictors:

| # | Factor | Rationale |
|---|---|---|
| 1 | ROA | Profitability predicts returns (Novy-Marx, 2013) |
| 2 | ROE | Equity profitability signal |
| 3 | Leverage | Financial risk / distress proxy |
| 4 | Cash Ratio | Liquidity / financial flexibility |
| 5 | Current Ratio | Short-term solvency |
| 6 | Asset Turnover | Operating efficiency |
| 7 | Profit Margin | Pricing power / profitability |
| 8 | Gross Margin | Production efficiency |
| 9 | Capex Ratio | Investment intensity |
| 10 | R&D Intensity | Innovation investment |
| 11 | Dividend Yield | Cash return to shareholders |
| 12 | Earnings Yield | Cheap vs expensive stocks |
| 13 | Cash Flow to Price | Cash-based valuation |
| 14 | Debt-to-Equity | Capital structure risk |
| 15 | Intangible Ratio | Asset composition |
| 16 | Inventory Turnover | Working capital efficiency |
| 17 | Receivable Turnover | Collection efficiency |
| 18 | SGA Ratio | Operating cost structure |
| 19 | Accruals | Earnings quality (Sloan, 1996) |
| 20 | Investment Rate | Asset growth anomaly |

### (b) & (c) In-Sample vs. Out-of-Sample Results

| Metric | Result |
|---|---|
| Factors significant in-sample (p < 0.05) | **1 out of 20** (5%) |
| Factors surviving out-of-sample | **1 out of 1** (100%) |
| Survival rate | **100%** |

Only **debt-to-equity** was significant in-sample (t = −3.89, p < 0.01), and it survived out of sample (t = −3.22). This negative coefficient means firms with higher leverage earn lower subsequent returns — consistent with the idea that highly leveraged firms may be avoided by institutional investors or face higher costs of capital that depress their stock performance.

The low rate of in-sample significance (only 1 of 20 factors) is noteworthy: it suggests that most accounting variables, by themselves, do not have significant cross-sectional return predictability at the firm level once we properly cluster standard errors.

### (d) Implications for Factor Investing

The results illustrate several important lessons:

1. **The multiple testing problem:** When researchers test many candidate factors, some will appear significant by pure chance. With 20 candidates and a 5% significance threshold, we'd expect about 1 false positive — roughly what we observe. This is the essence of "factor farming" or "p-hacking."

2. **Data mining bias:** The academic literature has documented hundreds of return-predicting anomalies. Harvey, Liu, and Zhu (2016) argue that many of these are spurious — artifacts of researchers searching through the data for significant results. Our exercise shows how few survive honest out-of-sample testing.

3. **Regime changes:** Economic relationships are not stationary. A factor that worked in the 1990s may fail in the 2020s due to changes in market microstructure, regulation, monetary policy, or investor behavior.

4. **Crowding and arbitrage:** Once a factor is published, institutional capital flows into the strategy. This buying pressure compresses the very premium the factor was supposed to capture. The most robust factors (like value and momentum in Questions 5 and 7) tend to be those with behavioral or risk-based explanations that prevent full arbitrage.

5. **Transaction costs:** Even factors that survive out-of-sample tests may not survive real-world implementation. Turnover, bid-ask spreads, market impact, and short-selling costs can erode paper profits, especially for strategies that trade in smaller or less liquid stocks.

The bottom line: **factor investing requires humility.** A disciplined out-of-sample testing framework, combined with economic intuition about *why* a premium should exist, is essential to distinguish genuine anomalies from statistical noise.

---

*Analysis conducted using Python with OLS regressions, firm-clustered standard errors, and cross-sectional rank normalization. All code and data available in the AI Trading folder.*
