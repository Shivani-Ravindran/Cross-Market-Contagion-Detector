import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, matthews_corrcoef
import matplotlib.pyplot as plt

# Load data
log_returns = pd.read_csv('data/aligned_log_returns.csv', index_col='Date', parse_dates=True)

# train/test splits 
train_raw = log_returns.loc[:'2019-12-31']
test_raw  = log_returns.loc['2020-01-01':'2020-04-30']

# Scale 
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(train_raw)
X_test_scaled  = scaler.transform(test_raw)

# Sequence builder 
def create_sequences(data, raw_df, lookback=10, is_test_set=False):
    X, y = [], []
    dates = raw_df.index
    for i in range(len(data) - lookback):
        X.append(data[i:(i + lookback)])
        d = dates[i + lookback]
        if is_test_set:
            is_crisis = 1 if pd.Timestamp('2020-03-01') <= d <= pd.Timestamp('2020-04-15') else 0
        else:
            is_2008 = pd.Timestamp('2008-09-01') <= d <= pd.Timestamp('2009-03-31')
            is_2011 = pd.Timestamp('2011-08-01') <= d <= pd.Timestamp('2011-10-31')
            is_crisis = 1 if (is_2008 or is_2011) else 0
        y.append(is_crisis)
    return np.array(X), np.array(y)

lookback = 10
X_train, y_train = create_sequences(X_train_scaled, train_raw, lookback, is_test_set=False)
X_test,  y_test  = create_sequences(X_test_scaled,  test_raw,  lookback, is_test_set=True)

print("--- Data Synchronization Verify ---")
print(f"Total training windows: {len(X_train)} | Active Crisis days to learn from: {sum(y_train)}")
print(f"Total testing windows:  {len(X_test)}  | Target COVID Crisis days to catch: {sum(y_test)}\n")


class TransformerBlock(layers.Layer):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attn  = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout)
        self.ffn   = tf.keras.Sequential([layers.Dense(ff_dim, activation='relu'), layers.Dense(d_model)])
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x, training=False):
        x = self.norm1(x + self.drop1(self.attn(x, x, training=training), training=training))
        x = self.norm2(x + self.drop2(self.ffn(x), training=training))
        return x

def build_model(input_shape):
    inp = tf.keras.Input(shape=input_shape)
    x = layers.Dense(64)(inp)
  
    positions = tf.range(start=0, limit=input_shape[0], delta=1)
    x = x + layers.Embedding(input_shape[0], 64)(positions)
    x = TransformerBlock(d_model=64, num_heads=2, ff_dim=128, dropout=0.1)(x)
    x = TransformerBlock(d_model=64, num_heads=2, ff_dim=128, dropout=0.1)(x)

    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    out = layers.Dense(1, activation='sigmoid')(x)

    return Model(inp, out)

# Compute class weights to handle imbalanced crisis vs non-crisis days
neg, pos = np.bincount(y_train)
class_weight = {0: 1.0, 1: neg / pos}

model = build_model(input_shape=(lookback, X_train.shape[2]))
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss='binary_crossentropy', metrics=['accuracy'])

print("--- Training Transformer Network ---")
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1, verbose=1, class_weight=class_weight)

# Predict 
trans_probs   = model.predict(X_test).flatten()
trans_signals = (trans_probs > 0.4).astype(int)

# Evaluate 
trans_f1  = f1_score(y_test, trans_signals)
trans_mcc = matthews_corrcoef(y_test, trans_signals)

print("\n---  Transformer Model Evaluation Results ---")
print(f"Transformer F1-Score:  {trans_f1:.4f}")
print(f"Transformer MCC Score: {trans_mcc:.4f}\n")

# Early warning check 
test_dates    = test_raw.index[lookback:]
market_bottom = pd.Timestamp('2020-03-23')

flagged = test_dates[trans_signals == 1]
if len(flagged) > 0:
    first_alarm = flagged[0]
    days_before = (market_bottom - first_alarm).days
    print(f"🚨 SUCCESS: Transformer flagged contagion on {first_alarm.date()} — That is {days_before} days BEFORE the market bottom!")
else:
    print("❌ The model failed to flag any contagion days.")

#  Plot 
plt.figure(figsize=(14, 5))
plt.plot(test_dates, trans_probs, label='Transformer Contagion Probability', color='darkorange', lw=2)
plt.axhline(0.5, color='red', linestyle='--', alpha=0.6, label='Alarm Trigger Threshold (0.5)')
plt.fill_between(test_dates, 0, y_test, color='gray', alpha=0.2, label='Actual Crisis Window')
plt.title('Transformer Contagion Forecasting Dashboard (2020 COVID)', fontweight='bold')
plt.ylabel('Probability / Crisis State')
plt.xlabel('Date')
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()
