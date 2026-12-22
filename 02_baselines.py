import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# Setup
os.makedirs("models", exist_ok=True)
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# 1. Load clean dataset
df = pd.read_csv("data/processed/nasa_battery_features.csv")

FEATURES = [
    "cycle",
    "max_temp",
    "mean_temp",
    "temp_rise_rate",
    "voltage_drop",
    "min_voltage",
    "mean_current",
    "duration_sec",
]
TARGET = "soh_percent"

# Train on B0005, B0006, B0007 | Test on B0018
train_df = df[df["battery_id"].isin(["B0005", "B0006", "B0007"])].copy()
test_df = df[df["battery_id"] == "B0018"].copy()

# Scale features (fit ONLY on train set to prevent data leakage)
scaler = MinMaxScaler()
train_df[FEATURES] = scaler.fit_transform(train_df[FEATURES])
test_df[FEATURES] = scaler.transform(test_df[FEATURES])

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# ==================== MODEL 1: SVR (Support Vector Regression) ====================
print("Training Baseline 1: SVR ...")
svr = SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.1)
svr.fit(train_df[FEATURES], train_df[TARGET])
svr_preds = svr.predict(test_df[FEATURES])
svr_true = test_df[TARGET].values

def print_metrics(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"  {name:15s} -> RMSE: {rmse:.3f}% | MAE: {mae:.3f}% | R²: {r2:.4f}")
    return rmse, mae, r2

# ==================== HELPER: SLIDING WINDOW FOR LSTM ====================
WINDOW_SIZE = 10

def create_sequences(data_df, window_size=WINDOW_SIZE):
    X, y = [], []
    for bid in data_df["battery_id"].unique():
        sub = data_df[data_df["battery_id"] == bid].reset_index(drop=True)
        feat_vals = sub[FEATURES].values
        targ_vals = sub[TARGET].values
        for i in range(len(sub) - window_size):
            X.append(feat_vals[i : i + window_size])
            y.append(targ_vals[i + window_size])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

X_train, y_train = create_sequences(train_df)
X_test, y_test = create_sequences(test_df)

train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
    batch_size=32,
    shuffle=True,
)

# ==================== MODEL 2: STANDARD LSTM ====================
class StandardLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

print("Training Baseline 2: Standard LSTM ...")
model = StandardLSTM(input_size=len(FEATURES))
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

EPOCHS = 120
model.train()
for epoch in range(EPOCHS):
    for xb, yb in train_loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    lstm_preds = model(torch.tensor(X_test)).numpy()

# ==================== RESULTS SUMMARY ====================
print("\n=== BASELINE BENCHMARK RESULTS (Test Battery: B0018) ===")
print_metrics("SVR", svr_true[WINDOW_SIZE:], svr_preds[WINDOW_SIZE:])
print_metrics("Standard LSTM", y_test, lstm_preds)

# Plot comparison
cycles = test_df["cycle"].values[WINDOW_SIZE:]
plt.figure(figsize=(10, 5))
plt.plot(cycles, y_test, label="Actual B0018 SoH", color="black", linewidth=2)
plt.plot(cycles, svr_preds[WINDOW_SIZE:], label="SVR Prediction", linestyle="--", color="orange")
plt.plot(cycles, lstm_preds, label="Standard LSTM Prediction", linestyle="-.", color="blue")
plt.axhline(80, color="red", linestyle=":", label="80% EoL Threshold")
plt.title("Baseline Models vs Actual SoH (Test Battery: B0018)")
plt.xlabel("Discharge Cycle Number")
plt.ylabel("State of Health (%)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()