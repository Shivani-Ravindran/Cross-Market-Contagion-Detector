import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from statsmodels.tsa.stattools import adfuller
plt.style.use('seaborn-v0_8-whitegrid')

# Define tickers and download daily Adj Close prices
tickers = {
    'SP500': '^GSPC',
    'Nifty50': '^NSEI',
    'DAX': '^GDAXI',
    'CrudeOil': 'CL=F',
    'VIX': '^VIX'
}

#Augmented Dickey-Fuller test for stationarity (ADF test)
def adf_test(series, name):
    result = adfuller(series.dropna())
    print(f"\nADF Test for {name}:")
    print(f"ADF Statistic: {result[0]}")
    print(f"p-value: {result[1]}")
    if result[1] < 0.05:
        print("Result: The series is stationary (reject H0)")
    else:
        print("Result: The series is non-stationary (fail to reject H0)")

data_dict = {}
# Download each ticker individually to bypass MultiIndex headaches
for name, ticker in tickers.items():
    print(f"Downloading {name} ({ticker})...")
    # Fetch data
    df = yf.download(ticker, start="2005-01-01", end="2026-06-01")
    
    # yfinance might return 'Adj Close' or just 'Close' if auto-adjusted
    if 'Adj Close' in df.columns:
        series = df['Adj Close'].squeeze()
    elif 'Close' in df.columns:
        series = df['Close'].squeeze()
    else:
        print(f"Warning: Could not find Close price for {name}")
        continue
    
    data_dict[name] = series

# Combine all series into a single DataFrame aligned by Date index
raw_data = pd.DataFrame(data_dict)
print("\n--- Download Complete ---")
'''print("\nMissing values per market before alignment:")
print(raw_data.isnull().sum())'''

#Aligning Calenders
cleaned_data = raw_data.dropna()
'''print("\n--- Missing Values AFTER Alignment ---")
print(cleaned_data.isnull().sum())'''
print(cleaned_data)

#Findind stationarity of the data before log returns
for i in cleaned_data.columns:
    adf_test(cleaned_data[i], i)

#Finding log returns
with np.errstate(invalid='ignore'):  
    log_returns = np.log(cleaned_data / cleaned_data.shift(1))
log_returns = log_returns.replace([np.inf, -np.inf], np.nan)
log_returns = log_returns.dropna()
print("--- Log Returns Head ---")
print(log_returns.head())

os.makedirs('data', exist_ok=True)
log_returns.to_csv('data/aligned_log_returns.csv')
cleaned_data.to_csv('data/aligned_raw_prices.csv')

#Finding stationarity of the log returns
for i in log_returns.columns:
    adf_test(log_returns[i], i)

#Visulaizing the log returns
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

# Panel 1: US & European Equities
axes[0].plot(cleaned_data['SP500'], label='S&P 500 (US)', color='#1f77b4', lw=1.5)
axes[0].plot(cleaned_data['DAX'], label='DAX (EU)', color='#aec7e8', lw=1.5)
axes[0].set_title('Global Equities (US & Europe)', fontsize=12, fontweight='bold')
axes[0].legend(loc='upper left')

# Panel 2: Indian Equities & Commodities
axes[1].plot(cleaned_data['Nifty50'], label='Nifty 50 (India)', color='#ff7f0e', lw=1.5)
axes[1].plot(cleaned_data['CrudeOil'] * 100, label='Crude Oil (WTI) [Scaled x100]', color='#2ca02c', lw=1.2, linestyle='--')
axes[1].set_title('Emerging Market & Commodities', fontsize=12, fontweight='bold')
axes[1].legend(loc='upper left')

# Panel 3: Volatility (The Fear Index)
axes[2].plot(cleaned_data['VIX'], label='VIX (US Fear Index)', color='#d62728', lw=1.5)
axes[2].set_title('Market Volatility Expectations (VIX)', fontsize=12, fontweight='bold')
axes[2].legend(loc='upper left')

# 3. Highlight the 3 Crisis Windows across ALL panels
# Window A: 2008 Global Financial Crisis (Lehman collapse onward)
# Window B: 2020 COVID-19 Market Crash
# Window C: 2022 Fed Rate Hike Regime & Inflation Shock
crisis_windows = [
    ('2008-09-01', '2009-03-31', '2008 GFC', '#d62728'),
    ('2020-02-15', '2020-04-30', '2020 COVID', '#ff7f0e'),
    ('2022-01-01', '2022-12-31', '2022 Rate Hikes', '#9467bd')
]

for ax in axes:
    for start, end, label, color in crisis_windows:
        ax.axvspan(pd.to_datetime(start), pd.to_datetime(end), color=color, alpha=0.15)
        # Only add text label to the top panel to prevent clutter
        if ax == axes[0]:
            ax.text(pd.to_datetime(start), ax.get_ylim()[1]*0.85, label, 
                    color=color, fontsize=10, fontweight='bold', rotation=0, ha='left')

plt.savefig('data/crisis_windows_plot.png', dpi=300)
plt.xlabel('Year', fontsize=11)
plt.tight_layout()
plt.show()
