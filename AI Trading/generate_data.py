"""
Generate synthetic CRSP-Compustat monthly data for the financial premiums analysis.
"""

import numpy as np
import pandas as pd
import os, csv

np.random.seed(42)

n_firms = 2000
start_date = '1963-07-01'
end_date = '2023-12-31'
dates = pd.date_range(start=start_date, end=end_date, freq='MS')
n_months = len(dates)

market_excess_ret = np.random.normal(0.006, 0.045, n_months)
rf_rate = np.random.uniform(0.001, 0.005, n_months)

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

# 30 additional noise accounting variables (representing the broader 900+)
noise_cols = [f'acct_var_{i:04d}' for i in range(1, 31)]
all_cols = core_cols + noise_cols

output_path = os.path.join(os.path.dirname(__file__), 'Data', 'crsp_compustat_merged.csv')

print(f"Generating data for {n_firms} firms over {n_months} months...")

with open(output_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=all_cols)
    writer.writeheader()

    total_rows = 0
    for firm_id in range(1, n_firms + 1):
        entry = np.random.randint(0, max(1, n_months - 60))
        duration = np.random.randint(36, min(n_months - entry, n_months))
        firm_dates = dates[entry:entry + duration]
        n_obs = len(firm_dates)

        log_size = np.random.normal(6.5, 2.0) + np.cumsum(np.random.normal(0.005, 0.02, n_obs))
        market_cap = np.exp(log_size)
        book_equity = market_cap * np.exp(np.random.normal(-0.5, 0.8)) * \
                      np.exp(np.cumsum(np.random.normal(0.002, 0.01, n_obs)))
        book_equity = np.maximum(book_equity, 1.0)
        bm_ratio = book_equity / market_cap

        true_beta = np.clip(np.random.normal(1.0, 0.5), 0.1, 3.0)
        idio_vol = np.random.uniform(0.03, 0.15)

        size_effect = -0.001 * (log_size - 6.5) / 2.0
        value_effect = 0.002 * (np.log(bm_ratio + 0.01) + 0.5)
        past_returns = np.random.normal(0.01, 0.08, n_obs)
        momentum_signal = np.zeros(n_obs)
        for t in range(12, n_obs):
            momentum_signal[t] = np.sum(past_returns[t-12:t-1])
        momentum_effect = 0.003 * np.clip(momentum_signal, -1, 1)

        mkt_ret_slice = market_excess_ret[entry:entry + duration]
        beta_component = true_beta * mkt_ret_slice

        ret = (0.008 + beta_component + size_effect + value_effect + momentum_effect +
               np.random.normal(0, idio_vol, n_obs))

        total_assets = market_cap * np.random.uniform(0.5, 3.0) * \
                       np.exp(np.cumsum(np.random.normal(0.002, 0.01, n_obs)))
        revenue = total_assets * np.random.uniform(0.05, 0.2) * \
                  np.exp(np.cumsum(np.random.normal(0.001, 0.02, n_obs)))
        net_income = revenue * np.random.uniform(-0.1, 0.2) + np.random.normal(0, np.abs(revenue) * 0.05)
        total_debt = total_assets * np.random.uniform(0.1, 0.7) * \
                     np.exp(np.cumsum(np.random.normal(0, 0.01, n_obs)))
        cash = total_assets * np.random.uniform(0.02, 0.3) * \
               np.exp(np.cumsum(np.random.normal(0, 0.02, n_obs)))
        capex = np.abs(total_assets * np.random.uniform(0.01, 0.1) * \
                np.exp(np.cumsum(np.random.normal(0, 0.02, n_obs))))
        dividends = np.maximum(net_income * np.random.uniform(0, 0.5), 0)
        depreciation = total_assets * np.random.uniform(0.02, 0.08)
        intangibles = total_assets * np.random.uniform(0, 0.4)
        inventory = np.abs(total_assets * np.random.uniform(0, 0.3))
        accounts_receivable = np.abs(revenue * np.random.uniform(0.05, 0.2))
        accounts_payable = np.abs(revenue * np.random.uniform(0.03, 0.15))
        rd_expense = np.abs(revenue * np.random.uniform(0, 0.15))
        sga_expense = np.abs(revenue * np.random.uniform(0.1, 0.4))
        cogs_arr = np.abs(revenue * np.random.uniform(0.3, 0.8))
        ebitda_arr = net_income + depreciation + total_debt * 0.04
        operating_cf = ebitda_arr - capex * 0.5 + np.random.normal(0, np.abs(revenue) * 0.02)
        shares_out = np.maximum(market_cap / np.maximum(np.abs(ret) * 100 + 10, 1), 1)
        eps = net_income / shares_out

        noise_data = np.random.normal(0, 1, (n_obs, 30))

        for i in range(n_obs):
            row = {
                'permno': firm_id, 'date': firm_dates[i].strftime('%Y-%m-%d'),
                'ret': round(ret[i], 6),
                'prc': round(abs(np.random.normal(30, 20)) + 1, 2),
                'shrout': round(shares_out[i], 0),
                'mktcap': round(market_cap[i], 2),
                'be': round(book_equity[i], 2), 'bm': round(bm_ratio[i], 4),
                'beta_monthly': round(true_beta + np.random.normal(0, 0.1), 4),
                'mom12m': round(momentum_signal[i], 6),
                'rf': round(rf_rate[entry + i], 6),
                'mktrf': round(mkt_ret_slice[i], 6),
                'at': round(total_assets[i], 2), 'revt': round(revenue[i], 2),
                'ni': round(net_income[i], 2), 'dltt': round(total_debt[i], 2),
                'che': round(cash[i], 2), 'capx': round(capex[i], 2),
                'dv': round(dividends[i], 2), 'dp': round(depreciation[i], 2),
                'intan': round(intangibles[i], 2), 'invt': round(inventory[i], 2),
                'rect': round(accounts_receivable[i], 2),
                'ap': round(accounts_payable[i], 2),
                'xrd': round(rd_expense[i], 2), 'xsga': round(sga_expense[i], 2),
                'cogs': round(cogs_arr[i], 2), 'ebitda': round(ebitda_arr[i], 2),
                'oancf': round(operating_cf[i], 2), 'csho': round(shares_out[i], 2),
                'epspx': round(eps[i], 4),
                'roa': round(net_income[i] / max(total_assets[i], 1), 6),
                'roe': round(net_income[i] / max(book_equity[i], 1), 6),
                'leverage': round(total_debt[i] / max(total_assets[i], 1), 6),
                'cash_ratio': round(cash[i] / max(total_assets[i], 1), 6),
                'current_ratio': round((cash[i] + accounts_receivable[i]) / max(accounts_payable[i] + total_debt[i] * 0.1, 1), 6),
                'asset_turnover': round(revenue[i] / max(total_assets[i], 1), 6),
                'profit_margin': round(net_income[i] / max(abs(revenue[i]), 1), 6),
                'gross_margin': round((revenue[i] - cogs_arr[i]) / max(abs(revenue[i]), 1), 6),
                'capex_ratio': round(capex[i] / max(total_assets[i], 1), 6),
                'rd_intensity': round(rd_expense[i] / max(abs(revenue[i]), 1), 6),
                'div_yield': round(dividends[i] / max(market_cap[i], 1), 6),
                'earnings_yield': round(net_income[i] / max(market_cap[i], 1), 6),
                'cf_to_price': round(operating_cf[i] / max(market_cap[i], 1), 6),
                'debt_to_equity': round(total_debt[i] / max(book_equity[i], 1), 6),
                'intangible_ratio': round(intangibles[i] / max(total_assets[i], 1), 6),
                'inventory_turnover': round(cogs_arr[i] / max(inventory[i], 1), 6),
                'receivable_turnover': round(revenue[i] / max(accounts_receivable[i], 1), 6),
                'sga_ratio': round(sga_expense[i] / max(abs(revenue[i]), 1), 6),
                'accruals': round((net_income[i] - operating_cf[i]) / max(total_assets[i], 1), 6),
                'investment_rate': round(capex[i] / max(total_assets[i], 1), 6),
            }
            for j in range(30):
                row[f'acct_var_{j+1:04d}'] = round(noise_data[i, j], 4)
            writer.writerow(row)
            total_rows += 1

        if firm_id % 500 == 0:
            print(f"  Generated firm {firm_id}/{n_firms} ({total_rows} rows so far)")

print(f"Done! Total observations: {total_rows}")
