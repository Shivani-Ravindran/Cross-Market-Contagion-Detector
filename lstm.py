import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, matthews_corrcoef

# Load data
log_returns = pd.read_csv('data/aligned_log_returns.csv', index_col='Date', parse_dates=True)

# Splits
lstm_train_raw = log_returns.loc[:'2019-12-31']
lstm_test_raw = log_returns.loc['2020-01-01':'2020-04-30']

# Scale the data (fit on training data only to prevent data leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(lstm_train_raw)
X_test_scaled = scaler.transform(lstm_test_raw)

# Sequence function that handles historical training crashes vs 2020 testing crash
def create_sequences(data, raw_df, lookback=10, is_test_set=False):
    X, y = [], []
    target_dates = raw_df.index
    for i in range(len(data) - lookback):
        X.append(data[i:(i + lookback)])
        target_date = target_dates[i + lookback]
        
        if is_test_set:
            # --- TESTING GROUND TRUTH ---
            is_crisis = 1 if pd.Timestamp('2020-03-01') <= target_date <= pd.Timestamp('2020-04-15') else 0
        else:
            # --- TRAINING GROUND TRUTH ---
            is_2008_crisis = pd.Timestamp('2008-09-01') <= target_date <= pd.Timestamp('2009-03-31')
            is_2011_crisis = pd.Timestamp('2011-08-01') <= target_date <= pd.Timestamp('2011-10-31')
            
            is_crisis = 1 if (is_2008_crisis or is_2011_crisis) else 0
            
        y.append(is_crisis)
        
    return np.array(X), np.array(y)

lookback = 10
X_train, y_train = create_sequences(X_train_scaled, lstm_train_raw, lookback, is_test_set=False)
X_test, y_test = create_sequences(X_test_scaled, lstm_test_raw, lookback, is_test_set=True)

# Quick verification prints
print("--- Data Synchronization Verify ---")
print(f"Total training windows: {len(X_train)} | Active Crisis days to learn from: {sum(y_train)}")
print(f"Total testing windows:  {len(X_test)}  | Target COVID Crisis days to catch: {sum(y_test)}\n")

# Define the network layout
model = Sequential([
    LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=False),
    Dropout(0.2), 
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid') 
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("--- Training Multivariate LSTM Network ---")
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.1, verbose=1)

# Generate probability forecasts
lstm_probs = model.predict(X_test).flatten()

# Define structural threshold to trigger the contagion alarm
lstm_signals = (lstm_probs > 0.5).astype(int)

# Calculate identical metrics for the Week 5 matrix
lstm_f1 = f1_score(y_test, lstm_signals)
lstm_mcc = matthews_corrcoef(y_test, lstm_signals)

print("\n--- LSTM Model Evaluation Results ---")
print(f"LSTM F1-Score: {lstm_f1:.4f}")
print(f"LSTM MCC Score: {lstm_mcc:.4f}\n")

# Extract test dates matching the sequence output window
test_dates = lstm_test_raw.index[lookback:]

# Find the exact market bottom (March 23, 2020 for S&P 500)
market_bottom = pd.Timestamp('2020-03-23')

# Find the first day the LSTM consistently flagged a contagion alarm (state = 1)
flagged_days = test_dates[lstm_signals == 1]
if len(flagged_days) > 0:
    first_alarm = flagged_days[0]
    days_before_bottom = (market_bottom - first_alarm).days
    print(f"SUCCESS: LSTM flagged contagion on {first_alarm.date()} — That is {days_before_bottom} days BEFORE the market bottom!")
else:
    print("The model failed to flag any contagion days.")

# Plot the Comparative Chart
plt.figure(figsize=(14, 5))
plt.plot(test_dates, lstm_probs, label='LSTM Contagion Probability Output', color='darkblue', lw=2)
plt.axhline(0.5, color='red', linestyle='--', alpha=0.6, label='Alarm Trigger Threshold (0.5)')
plt.fill_between(test_dates, 0, y_test, color='gray', alpha=0.2, label='Actual Crisis Window')
plt.title('Multivariate LSTM Contagion Forecasting Dashboard (2020 COVID)', fontweight='bold')
plt.ylabel('Probability / Crisis State')
plt.xlabel('Date')
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()