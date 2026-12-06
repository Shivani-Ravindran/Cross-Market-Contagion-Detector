import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
import warnings
import seaborn as sns
from statsmodels.tsa.stattools import grangercausalitytests
warnings.filterwarnings('ignore')

log_returns = pd.read_csv('data/aligned_log_returns.csv', index_col='Date', parse_dates=True)

# Define our Training split (Pre-COVID) and Testing split (COVID Crash window)
arima_train_data = log_returns.loc['2010-01-01':'2020-02-14']
test_data = log_returns.loc['2020-02-15':'2020-04-30']

# Run the ROLLING ARIMA One-Step Forecast using this clean baseline
arima_residuals = pd.DataFrame(index=test_data.index, columns=log_returns.columns)

print("--- Running Rolling ARIMA One-Step Forecasts (Clean Baseline) ---")
for asset in log_returns.columns:
    print(f"Processing rolling residuals for {asset}...")
    
    # Initialize history with our unpolluted calm data
    history = list(arima_train_data[asset].values)
    errors = []
    
    for t in range(len(test_data)):
        model = ARIMA(history, order=(1, 0, 1))
        model_fitted = model.fit()
        
        # Predict tomorrow
        yhat = model_fitted.forecast(steps=1)[0]
        actual = test_data[asset].iloc[t]
        
        # Calculate how much ARIMA is "surprised"
        error = actual - yhat
        errors.append(error)
        
        # Update history rolling forward
        history.append(actual)
        
    arima_residuals[asset] = errors

from sklearn.metrics import f1_score, matthews_corrcoef

# Convert absolute residuals to Z-scores using standard deviation from calm times
arima_z_scores = arima_residuals.abs().apply(lambda x: (x - x.mean()) / x.std())
# Flag individual asset shocks (Z-score > 2.0 standard deviations)
individual_flags = (arima_z_scores > 2.0).astype(int)
# Trigger a global contagion signal if 3 or more assets experience shocks together
arima_signals = (individual_flags.sum(axis=1) >= 2).astype(int)

# Ground Truth Crisis Window (Actual)
ground_truth = pd.Series(0, index=test_data.index)
ground_truth.loc['2020-03-01':'2020-04-15'] = 1

# 5. Evaluate the Baseline Model's Performance
f1 = f1_score(ground_truth, arima_signals)
mcc = matthews_corrcoef(ground_truth, arima_signals)

print("--- 📊 ARIMA Baseline Signal Evaluation Results ---")
print(f"F1-Score: {f1:.4f}")
print(f"MCC Score: {mcc:.4f}\n")

baseline_results = {
    'Model': 'Rolling ARIMA Baseline',
    'F1-Score': f1,
    'MCC': mcc
}

plt.figure(figsize=(14, 4))
plt.plot(arima_signals.index, arima_signals.values, label='ARIMA Contagion Alarm (Predicted)', color='red', drawstyle='steps-pre', lw=2)
plt.fill_between(ground_truth.index, 0, ground_truth.values, color='gray', alpha=0.2, label='Actual Crisis Window (Ground Truth)')
plt.title('ARIMA Baseline Contagion Flagging Accuracy (2020 COVID)', fontweight='bold')
plt.ylabel('Signal State (0=Normal, 1=Contagion)')
plt.xlabel('Date')
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()

def get_granger_matrix(df, max_lag=2):
    assets = df.columns
    matrix = pd.DataFrame(index=assets, columns=assets)
    
    for row_asset in assets:
        for col_asset in assets:
            if row_asset == col_asset:
                matrix.loc[row_asset, col_asset] = 1.00  # An asset cannot cause itself
                continue
            
            # statsmodels expects [Variable_to_Predict, Predictor_Variable]
            # We are testing if row_asset (Predictor) Granger-causes col_asset (Predicted)
            test_data = df[[col_asset, row_asset]]
            
            try:
                # Run the F-tests across specified daily lags
                result = grangercausalitytests(test_data, maxlag=max_lag, verbose=False)
                # Extract the p-values for all lags and find the strongest connection (minimum p-value)
                p_values = [result[lag][0]['ssr_ftest'][1] for lag in range(1, max_lag + 1)]
                matrix.loc[row_asset, col_asset] = min(p_values)
            except Exception:
                matrix.loc[row_asset, col_asset] = 1.00 # Fallback if data lacks variance
                
    return matrix.astype(float)

calm_returns = log_returns.loc['2010-01-01':'2019-12-31']
crisis_returns = log_returns.loc['2020-02-15':'2020-04-30']

# 2. Compute the transmission matrices using the function you wrote
print("Calculating Calm Transmission Channels...")
matrix_calm = get_granger_matrix(calm_returns)

print("Calculating Crisis Transmission Channels...")
matrix_crisis = get_granger_matrix(crisis_returns)

# 3. Plot them side-by-side to witness the structural shift
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# A p-value < 0.05 indicates a significant predictive lead channel
sns.heatmap(matrix_calm, annot=True, fmt=".3f", cmap="viridis_r", vmax=0.05, ax=axes[0], cbar_kws={'label': 'p-value'})
axes[0].set_title('Calm Period Information Channels (2010-2019)\n(Row leads Column if p < 0.05)', fontweight='bold')
axes[0].set_xlabel('Effect (Column)')
axes[0].set_ylabel('Cause (Row)')

sns.heatmap(matrix_crisis, annot=True, fmt=".3f", cmap="viridis_r", vmax=0.05, ax=axes[1], cbar_kws={'label': 'p-value'})
axes[1].set_title('Crisis Contagion Transmission Channels (2020)\n(Row leads Column if p < 0.05)', fontweight='bold')
axes[1].set_xlabel('Effect (Column)')
axes[1].set_ylabel('Cause (Row)')

plt.tight_layout()
plt.show()