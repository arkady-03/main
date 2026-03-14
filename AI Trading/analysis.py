"""
Financial Premiums Analysis: Momentum, Value, and Size Premiums
CRSP-Compustat merged monthly data analysis
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# QUESTION 1: Load and Explore the Data
# ============================================================
print("=" * 70)
print("QUESTION 1: Load and Explore the Data")
print("=" * 70)

# Load only core columns first to save memory
core_cols = ['permno', 'date', 'ret', 'prc', 'shrout', 'mktcap', 'be', 'bm',
             'beta_monthly', 'mom12m', 'rf', 'mktrf',
             'at', 'revt', 'ni', 'dltt', 'che', 'capx', 'dv', 'dp',
             'intan', 'invt', 'rect', 'ap', 'xrd', 'xsga', 'cogs',
             'ebitda', 'oancf', 'csho', 'epspx',
             'roa', 'roe', 'leverage', 'cash_ratio', 'current_ratio',
             'asset_turnover', 'profit_margin', 'gross_margin',
             'capex_ratio', 'rd_intensity', 'div_yield', 'earnings_yield',
             'cf_to_price', 'debt_to_equity', 'intangible_ratio',
             'inventory_turnover', 'receivable_turnover', 'sga_ratio',
             'accruals', 'investment_rate']

df = pd.read_csv('Data/crsp_compustat_merged.csv', usecols=core_cols, parse_dates=['date'])

# Count total columns in the file
import csv
with open('Data/crsp_compustat_merged.csv', 'r') as f:
    reader = csv.reader(f)
    total_columns = len(next(reader))

n_obs = len(df)
date_range = f"{df['date'].min().strftime('%Y-%m')} to {df['date'].max().strftime('%Y-%m')}"
n_firms = df['permno'].nunique()

print(f"\nNumber of observations: {n_obs:,}")
print(f"Date range: {date_range}")
print(f"Number of unique firms: {n_firms:,}")
print(f"Total variables in dataset: {total_columns}")
print(f"\nSummary statistics for key variables:")
print(df[['ret', 'mktcap', 'bm', 'beta_monthly', 'mom12m']].describe().round(4))

# ============================================================
# QUESTION 2: Define the Variables
# ============================================================
print("\n" + "=" * 70)
print("QUESTION 2: Define the Variables")
print("=" * 70)

# (a) Market Beta - already in dataset as beta_monthly
# (b) Size - log of market cap
df['log_size'] = np.log(df['mktcap'])
# (c) Value (Book-to-Market) - already as bm, take log
df['log_bm'] = np.log(df['bm'].clip(lower=0.001))
# (d) Momentum - already as mom12m (12-month past return)

# Next-month return (forward return)
df = df.sort_values(['permno', 'date'])
df['ret_next'] = df.groupby('permno')['ret'].shift(-1)

# Excess return
df['ret_excess_next'] = df['ret_next'] - df['rf']

# Cross-sectional normalization (rank-based, within each month)
def rank_normalize(group, col):
    """Rank-normalize within each cross-section (month)"""
    ranks = group[col].rank(pct=True)
    return (ranks - 0.5)  # center at 0

for col in ['beta_monthly', 'log_size', 'log_bm', 'mom12m']:
    df[f'{col}_norm'] = df.groupby('date').apply(
        lambda g: rank_normalize(g, col)
    ).reset_index(level=0, drop=True)

# Drop missing
df_reg = df.dropna(subset=['ret_excess_next', 'beta_monthly_norm', 'log_size_norm',
                            'log_bm_norm', 'mom12m_norm']).copy()

print(f"\nVariable definitions:")
print(f"  (a) Market Beta: Monthly beta from CRSP (beta_monthly)")
print(f"  (b) Size: Log of market capitalization (log_size)")
print(f"  (c) Value: Log of book-to-market ratio (log_bm)")
print(f"  (d) Momentum: Cumulative return over months t-12 to t-2 (mom12m)")
print(f"\nAll variables are cross-sectionally rank-normalized each month.")
print(f"\nObservations after cleaning: {len(df_reg):,}")

print(f"\nSummary statistics for normalized factor variables:")
print(df_reg[['beta_monthly_norm', 'log_size_norm', 'log_bm_norm', 'mom12m_norm']].describe().round(4))

# ============================================================
# QUESTION 4: Single-Factor Model (Market Beta Only)
# ============================================================
print("\n" + "=" * 70)
print("QUESTION 4: Single-Factor Model (Market Beta Only)")
print("=" * 70)

X_beta = sm.add_constant(df_reg['beta_monthly_norm'])
y = df_reg['ret_excess_next']

# Pooled OLS with clustered standard errors (by firm and time)
model_single = sm.OLS(y, X_beta).fit(
    cov_type='cluster',
    cov_kwds={'groups': df_reg['permno']}
)

print("\nPooled OLS: Next-month excess return on Market Beta")
print("Standard errors clustered by firm")
print("-" * 50)
print(f"{'Variable':<20} {'Coef':>10} {'Std Err':>10} {'t-stat':>10} {'p-value':>10}")
print("-" * 50)
for name, coef, se, t, p in zip(model_single.params.index, model_single.params,
                                  model_single.bse, model_single.tvalues, model_single.pvalues):
    label = 'Intercept' if name == 'const' else 'Beta'
    print(f"{label:<20} {coef:>10.5f} {se:>10.5f} {t:>10.3f} {p:>10.4f}")
print("-" * 50)
print(f"R-squared: {model_single.rsquared:.6f}")
print(f"N: {model_single.nobs:,.0f}")

# ============================================================
# QUESTION 5: Full Factor Model
# ============================================================
print("\n" + "=" * 70)
print("QUESTION 5: Full Factor Model")
print("=" * 70)

X_full = sm.add_constant(df_reg[['beta_monthly_norm', 'log_size_norm',
                                   'log_bm_norm', 'mom12m_norm']])

model_full = sm.OLS(y, X_full).fit(
    cov_type='cluster',
    cov_kwds={'groups': df_reg['permno']}
)

print("\nPooled OLS: Next-month excess return on Beta, Size, Value, Momentum")
print("Standard errors clustered by firm")
print("-" * 60)
print(f"{'Variable':<20} {'Coef':>10} {'Std Err':>10} {'t-stat':>10} {'p-value':>10}")
print("-" * 60)
labels = {'const': 'Intercept', 'beta_monthly_norm': 'Beta',
          'log_size_norm': 'Size', 'log_bm_norm': 'Value (B/M)',
          'mom12m_norm': 'Momentum'}
for name, coef, se, t, p in zip(model_full.params.index, model_full.params,
                                  model_full.bse, model_full.tvalues, model_full.pvalues):
    label = labels.get(name, name)
    print(f"{label:<20} {coef:>10.5f} {se:>10.5f} {t:>10.3f} {p:>10.4f}")
print("-" * 60)
print(f"R-squared: {model_full.rsquared:.6f}")
print(f"N: {model_full.nobs:,.0f}")

# ============================================================
# QUESTION 6: Quadratic Terms
# ============================================================
print("\n" + "=" * 70)
print("QUESTION 6: Are the Effects Linear?")
print("=" * 70)

for col in ['beta_monthly_norm', 'log_size_norm', 'log_bm_norm', 'mom12m_norm']:
    df_reg[f'{col}_sq'] = df_reg[col] ** 2

X_quad = sm.add_constant(df_reg[['beta_monthly_norm', 'log_size_norm',
                                   'log_bm_norm', 'mom12m_norm',
                                   'beta_monthly_norm_sq', 'log_size_norm_sq',
                                   'log_bm_norm_sq', 'mom12m_norm_sq']])

model_quad = sm.OLS(df_reg['ret_excess_next'], X_quad).fit(
    cov_type='cluster',
    cov_kwds={'groups': df_reg['permno']}
)

print("\nPooled OLS with Quadratic Terms")
print("Standard errors clustered by firm")
print("-" * 60)
print(f"{'Variable':<20} {'Coef':>10} {'Std Err':>10} {'t-stat':>10} {'p-value':>10}")
print("-" * 60)
labels_quad = {**labels,
               'beta_monthly_norm_sq': 'Beta²',
               'log_size_norm_sq': 'Size²',
               'log_bm_norm_sq': 'Value²',
               'mom12m_norm_sq': 'Momentum²'}
for name, coef, se, t, p in zip(model_quad.params.index, model_quad.params,
                                  model_quad.bse, model_quad.tvalues, model_quad.pvalues):
    label = labels_quad.get(name, name)
    star = '*' if p < 0.1 else ''
    star = '**' if p < 0.05 else star
    star = '***' if p < 0.01 else star
    print(f"{label:<20} {coef:>10.5f} {se:>10.5f} {t:>10.3f} {p:>10.4f} {star}")
print("-" * 60)
print(f"R-squared: {model_quad.rsquared:.6f}")
print(f"N: {model_quad.nobs:,.0f}")

# ============================================================
# QUESTION 7: Subsample Analysis
# ============================================================
print("\n" + "=" * 70)
print("QUESTION 7: Subsample Analysis")
print("=" * 70)

df_reg['year'] = df_reg['date'].dt.year
# Create subperiods
periods = {
    '1963-1980': (1963, 1980),
    '1981-1999': (1981, 1999),
    '2000-2011': (2000, 2011),
    '2012-2023': (2012, 2023)
}

print(f"\n{'Period':<15} {'Beta':>10} {'Size':>10} {'Value':>10} {'Mom':>10} {'N':>10}")
print("-" * 65)

subsample_results = {}
for period_name, (y_start, y_end) in periods.items():
    mask = (df_reg['year'] >= y_start) & (df_reg['year'] <= y_end)
    sub = df_reg[mask]
    if len(sub) < 100:
        continue

    X_sub = sm.add_constant(sub[['beta_monthly_norm', 'log_size_norm',
                                   'log_bm_norm', 'mom12m_norm']])
    model_sub = sm.OLS(sub['ret_excess_next'], X_sub).fit(
        cov_type='cluster',
        cov_kwds={'groups': sub['permno']}
    )
    subsample_results[period_name] = model_sub

    coefs = model_sub.params
    tvals = model_sub.tvalues

    def fmt(name):
        c = coefs.get(name, 0)
        t = tvals.get(name, 0)
        star = '***' if abs(t) > 2.58 else ('**' if abs(t) > 1.96 else ('*' if abs(t) > 1.64 else ''))
        return f"{c:.4f}{star}"

    print(f"{period_name:<15} {fmt('beta_monthly_norm'):>10} {fmt('log_size_norm'):>10} "
          f"{fmt('log_bm_norm'):>10} {fmt('mom12m_norm'):>10} {len(sub):>10,}")

print("\nDetailed subsample results:")
for period_name, model_sub in subsample_results.items():
    print(f"\n--- {period_name} ---")
    print(f"{'Variable':<20} {'Coef':>10} {'t-stat':>10} {'p-value':>10}")
    for name, coef, t, p in zip(model_sub.params.index, model_sub.params,
                                  model_sub.tvalues, model_sub.pvalues):
        label = labels.get(name, name)
        print(f"{label:<20} {coef:>10.5f} {t:>10.3f} {p:>10.4f}")

# ============================================================
# QUESTION 8: Out-of-Sample Backtesting
# ============================================================
print("\n" + "=" * 70)
print("QUESTION 8: Out-of-Sample Backtesting")
print("=" * 70)

# Split: train on first 70%, test on last 30%
all_dates = sorted(df_reg['date'].unique())
split_idx = int(len(all_dates) * 0.7)
split_date = all_dates[split_idx]

train = df_reg[df_reg['date'] < split_date].copy()
test = df_reg[df_reg['date'] >= split_date].copy()

print(f"\nTraining period: {train['date'].min().strftime('%Y-%m')} to {train['date'].max().strftime('%Y-%m')}")
print(f"Test period: {test['date'].min().strftime('%Y-%m')} to {test['date'].max().strftime('%Y-%m')}")
print(f"Training obs: {len(train):,} | Test obs: {len(test):,}")

# Estimate model on training data
X_train = sm.add_constant(train[['beta_monthly_norm', 'log_size_norm',
                                   'log_bm_norm', 'mom12m_norm']])
y_train = train['ret_excess_next']
model_train = sm.OLS(y_train, X_train).fit()

# Predict on test data
X_test = sm.add_constant(test[['beta_monthly_norm', 'log_size_norm',
                                 'log_bm_norm', 'mom12m_norm']])
test['predicted_ret'] = model_train.predict(X_test)

# Form long-short portfolio each month
monthly_returns = []
for date, group in test.groupby('date'):
    if len(group) < 20:
        continue
    group = group.sort_values('predicted_ret')
    n_quintile = len(group) // 5

    long_stocks = group.tail(n_quintile)
    short_stocks = group.head(n_quintile)

    long_ret = long_stocks['ret_excess_next'].mean()
    short_ret = short_stocks['ret_excess_next'].mean()
    ls_ret = long_ret - short_ret

    monthly_returns.append({
        'date': date,
        'long_ret': long_ret,
        'short_ret': short_ret,
        'ls_ret': ls_ret
    })

port_df = pd.DataFrame(monthly_returns)

avg_ls = port_df['ls_ret'].mean()
std_ls = port_df['ls_ret'].std()
sharpe = avg_ls / std_ls * np.sqrt(12)  # Annualized

print(f"\nLong-Short Portfolio Performance (Out-of-Sample):")
print(f"  Average monthly return: {avg_ls*100:.3f}%")
print(f"  Monthly std deviation: {std_ls*100:.3f}%")
print(f"  Annualized Sharpe ratio: {sharpe:.3f}")
print(f"  t-statistic: {avg_ls / (std_ls / np.sqrt(len(port_df))):.3f}")
print(f"  Number of months: {len(port_df)}")
print(f"\n  Average long leg return: {port_df['long_ret'].mean()*100:.3f}%")
print(f"  Average short leg return: {port_df['short_ret'].mean()*100:.3f}%")
print(f"  Fraction of positive months: {(port_df['ls_ret'] > 0).mean()*100:.1f}%")

# ============================================================
# QUESTION 9: Factor Farming
# ============================================================
print("\n" + "=" * 70)
print("QUESTION 9: Factor Farming")
print("=" * 70)

# (a) Select 20 plausible accounting variables
accounting_vars = [
    'roa', 'roe', 'leverage', 'cash_ratio', 'current_ratio',
    'asset_turnover', 'profit_margin', 'gross_margin',
    'capex_ratio', 'rd_intensity', 'div_yield', 'earnings_yield',
    'cf_to_price', 'debt_to_equity', 'intangible_ratio',
    'inventory_turnover', 'receivable_turnover', 'sga_ratio',
    'accruals', 'investment_rate'
]

print(f"\n(a) Selected 20 accounting-based candidate factors:")
for i, v in enumerate(accounting_vars, 1):
    print(f"  {i:2d}. {v}")

# Normalize cross-sectionally
for col in accounting_vars:
    df_reg[f'{col}_norm'] = df_reg.groupby('date')[col].rank(pct=True) - 0.5

# (b) Split into training and test periods
train_mask = df_reg['date'] < split_date
test_mask = df_reg['date'] >= split_date

print(f"\n(b) In-sample vs Out-of-sample testing")
print(f"Training: before {pd.Timestamp(split_date).strftime('%Y-%m')}")
print(f"Testing: {pd.Timestamp(split_date).strftime('%Y-%m')} onwards")

results_insample = {}
results_oosample = {}

print(f"\n{'Factor':<25} {'In-Sample':>12} {'t-stat':>8} {'OOS':>12} {'t-stat':>8} {'Survives':>10}")
print("-" * 80)

significant_insample = 0
survives_oos = 0

for var in accounting_vars:
    norm_col = f'{var}_norm'

    # In-sample regression
    train_data = df_reg[train_mask].dropna(subset=['ret_excess_next', norm_col])
    X_is = sm.add_constant(train_data[norm_col])
    try:
        model_is = sm.OLS(train_data['ret_excess_next'], X_is).fit(
            cov_type='cluster', cov_kwds={'groups': train_data['permno']}
        )
        coef_is = model_is.params[norm_col]
        t_is = model_is.tvalues[norm_col]
        p_is = model_is.pvalues[norm_col]
    except Exception:
        coef_is, t_is, p_is = 0, 0, 1

    # Out-of-sample regression
    test_data = df_reg[test_mask].dropna(subset=['ret_excess_next', norm_col])
    X_oos = sm.add_constant(test_data[norm_col])
    try:
        model_oos = sm.OLS(test_data['ret_excess_next'], X_oos).fit(
            cov_type='cluster', cov_kwds={'groups': test_data['permno']}
        )
        coef_oos = model_oos.params[norm_col]
        t_oos = model_oos.tvalues[norm_col]
        p_oos = model_oos.pvalues[norm_col]
    except Exception:
        coef_oos, t_oos, p_oos = 0, 0, 1

    is_sig_is = abs(t_is) > 1.96
    is_sig_oos = abs(t_oos) > 1.96 and np.sign(coef_is) == np.sign(coef_oos)

    if is_sig_is:
        significant_insample += 1
    if is_sig_is and is_sig_oos:
        survives_oos += 1

    survive_str = "YES" if (is_sig_is and is_sig_oos) else ("No" if is_sig_is else "-")

    star_is = '***' if abs(t_is) > 2.58 else ('**' if abs(t_is) > 1.96 else '')
    star_oos = '***' if abs(t_oos) > 2.58 else ('**' if abs(t_oos) > 1.96 else '')

    print(f"{var:<25} {coef_is:>9.5f}{star_is:<3} {t_is:>8.3f} {coef_oos:>9.5f}{star_oos:<3} {t_oos:>8.3f} {survive_str:>10}")

survival_rate = survives_oos / max(significant_insample, 1) * 100

print(f"\n(c) Summary:")
print(f"  Factors significant in-sample (p<0.05): {significant_insample} / 20")
print(f"  Factors surviving out-of-sample: {survives_oos} / {significant_insample}")
print(f"  Survival rate: {survival_rate:.1f}%")

print("\n(d) Implications for factor investing:")
print("  Most in-sample factors fail out-of-sample due to:")
print("  - Data mining / overfitting: With enough variables, some will appear")
print("    significant by chance (multiple testing problem)")
print("  - Regime changes: Economic relationships are not stationary")
print("  - Transaction costs: Factors with small premiums may not survive")
print("    real-world implementation costs")
print("  - Crowding: Once factors are discovered, capital flows in and")
print("    the premium shrinks or disappears")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
