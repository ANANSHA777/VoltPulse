import os
import scipy.io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

BATTERIES = ["B0005", "B0006", "B0007", "B0018"]

def parse_battery_mat(battery_id):
    path = os.path.join(RAW_DIR, f"{battery_id}.mat")
    mat = scipy.io.loadmat(path)
    cycles = mat[battery_id][0, 0]["cycle"][0]

    rows = []
    discharge_idx = 0

    for c in cycles:
        ctype = str(c["type"][0])
        if ctype != "discharge":
            continue

        discharge_idx += 1
        data = c["data"][0, 0]

        voltage = data["Voltage_measured"][0]
        current = data["Current_measured"][0]
        temp = data["Temperature_measured"][0]
        time = data["Time"][0]
        capacity = float(data["Capacity"][0][0])

        # Simple feature engineering
        duration = float(time[-1] - time[0])
        max_temp = float(np.max(temp))
        min_temp = float(np.min(temp))
        mean_temp = float(np.mean(temp))
        temp_rise_rate = (max_temp - min_temp) / duration if duration > 0 else 0.0
        voltage_drop = float(voltage[0] - voltage[-1])

        rows.append({
            "battery_id": battery_id,
            "cycle": discharge_idx,
            "capacity": capacity,
            "max_temp": max_temp,
            "mean_temp": mean_temp,
            "temp_rise_rate": temp_rise_rate,
            "voltage_drop": voltage_drop,
            "min_voltage": float(np.min(voltage)),
            "mean_current": float(np.mean(current)),
            "duration_sec": duration,
        })

    df = pd.DataFrame(rows)
    # State of Health (%) relative to the battery's initial discharge capacity
    initial_cap = df["capacity"].iloc[0]
    df["soh_percent"] = (df["capacity"] / initial_cap) * 100.0
    return df

# Parse all 4 batteries
all_dfs = []
for b in BATTERIES:
    print(f"Parsing {b}.mat ...")
    df_b = parse_battery_mat(b)
    print(f"  -> {len(df_b)} discharge cycles | Start Cap: {df_b['capacity'].iloc[0]:.3f} Ah | End Cap: {df_b['capacity'].iloc[-1]:.3f} Ah")
    all_dfs.append(df_b)

full_df = pd.concat(all_dfs, ignore_index=True)
csv_path = os.path.join(OUT_DIR, "nasa_battery_features.csv")
full_df.to_csv(csv_path, index=False)
print(f"\nSaved clean dataset to: {csv_path}")

# Plot SoH Degradation Curves
plt.figure(figsize=(10, 5))
for b in BATTERIES:
    sub = full_df[full_df["battery_id"] == b]
    plt.plot(sub["cycle"], sub["soh_percent"], label=b, linewidth=2)

plt.axhline(80, color="red", linestyle="--", linewidth=1.2, label="80% SoH (End-of-Life Threshold)")
plt.title("NASA Lithium-Ion Battery State-of-Health (SoH) Degradation")
plt.xlabel("Discharge Cycle Number")
plt.ylabel("State of Health (%)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()