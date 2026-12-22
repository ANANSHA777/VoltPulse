import os
import pickle
from functools import wraps
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
from db import init_db, create_user, get_user_by_email, save_session, get_recent_sessions, get_session_by_id, delete_session

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "voltpulse-dev-secret-change-in-prod")
init_db()

FEATURES = [
    "cycle", "max_temp", "mean_temp", "temp_rise_rate",
    "voltage_drop", "min_voltage", "mean_current", "duration_sec",
]
WINDOW_SIZE = 10

# ===== Load Model & Scaler =====
class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, lstm_out):
        scores = self.attn(lstm_out)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(weights * lstm_out, dim=1)
        return context, weights.squeeze(-1)

class CNNBiLSTMAttention(nn.Module):
    def __init__(self, num_features, cnn_channels=32, lstm_hidden=64):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=num_features, out_channels=cnn_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.bilstm = nn.LSTM(
            input_size=cnn_channels, hidden_size=lstm_hidden,
            num_layers=2, batch_first=True, bidirectional=True, dropout=0.2,
        )
        self.attention = AttentionLayer(lstm_hidden * 2)
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def forward(self, x):
        x_cnn = self.relu(self.conv1(x.permute(0, 2, 1))).permute(0, 2, 1)
        lstm_out, _ = self.bilstm(x_cnn)
        context, attn_weights = self.attention(lstm_out)
        return self.fc(context).squeeze(-1), attn_weights

model = CNNBiLSTMAttention(num_features=len(FEATURES))
model.load_state_dict(torch.load("models/voltpulse_hybrid.pth", map_location="cpu"))
model.eval()

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# ===== Helpers =====
def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to access the diagnostics portal.", "warning")
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper

def assess_risk(final_soh, max_temp, avg_rise_rate):
    if final_soh < 80 or max_temp > 42.0 or avg_rise_rate > 0.015:
        return "Critical Thermal Risk", "danger"
    elif final_soh <= 85 or max_temp > 38.0:
        return "Inspect Soon", "warning"
    return "Safe", "success"

def estimate_rul(preds, eol_threshold=80.0):
    final_soh = preds[-1]
    if final_soh <= eol_threshold:
        return 0  # Already reached End-of-Life
    if len(preds) < 2:
        return None
    # Linear degradation rate per cycle across the analyzed window
    deg_per_cycle = (preds[0] - preds[-1]) / max(len(preds) - 1, 1)
    if deg_per_cycle <= 0.01:
        return ">500"  # Very slow degradation / healthy cell
    return int(round((final_soh - eol_threshold) / deg_per_cycle))

def run_diagnosis(df, battery_name):
    scaled = scaler.transform(df[FEATURES])
    X = [scaled[i : i + WINDOW_SIZE] for i in range(len(scaled) - WINDOW_SIZE)]
    X_tensor = torch.tensor(np.array(X, dtype=np.float32))

    with torch.no_grad():
        preds, attn = model(X_tensor)
        preds = preds.numpy().round(2).tolist()
        attn_last = attn[-1].numpy().round(4).tolist()

    cycles = df["cycle"].values[WINDOW_SIZE:].tolist()
    actual = df["soh_percent"].values[WINDOW_SIZE:].round(2).tolist() if "soh_percent" in df.columns else None

    final_soh = preds[-1]
    max_temp = round(float(df["max_temp"].max()), 2)
    avg_rise = float(df["temp_rise_rate"].mean())
    risk_label, risk_color = assess_risk(final_soh, max_temp, avg_rise)
    rul_cycles = estimate_rul(preds, eol_threshold=80.0)

    return {
        "battery_name": battery_name,
        "final_soh": final_soh,
        "max_temp": max_temp,
        "cycles_analyzed": len(cycles),
        "risk_label": risk_label,
        "risk_color": risk_color,
        "cycles": cycles,
        "preds": preds,
        "actual": actual,
        "attn_labels": [f"t-{WINDOW_SIZE - i}" for i in range(WINDOW_SIZE)],
        "attn_weights": attn_last,
        "rul_cycles": rul_cycles,
    }

# ===== Public & Auth Routes =====
@app.route("/")
def landing():
    return render_template("landing.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        if not full_name or not email or len(password) < 6:
            flash("Please fill all fields (password must be at least 6 characters).", "danger")
            return redirect(url_for("register"))

        if get_user_by_email(email):
            flash("An account with this email already exists.", "danger")
            return redirect(url_for("register"))

        pw_hash = generate_password_hash(password)
        user_id = create_user(full_name, email, pw_hash)
        session["user_id"] = user_id
        session["user_name"] = full_name
        flash("Account created! Welcome to VoltPulse.", "success")
        return redirect(url_for("portal"))

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        user = get_user_by_email(email)
        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password.", "danger")
            return redirect(url_for("login"))

        session["user_id"] = user["id"]
        session["user_name"] = user["full_name"]
        return redirect(url_for("portal"))

    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("landing"))

# ===== Protected Diagnostics Routes =====
@app.route("/portal")
@login_required
def portal():
    history = get_recent_sessions(session["user_id"], limit=6)
    return render_template("portal.html", history=history)

@app.route("/analyze", methods=["POST"])
@login_required
def analyze():
    if "file" in request.files and request.files["file"].filename != "":
        file = request.files["file"]
        df = pd.read_csv(file)
        name = file.filename
    else:
        full_df = pd.read_csv("data/processed/nasa_battery_features.csv")
        battery_id = request.form.get("demo_battery", "B0018")
        df = full_df[full_df["battery_id"] == battery_id].copy()
        name = f"NASA_{battery_id}"

    result = run_diagnosis(df, name)

    save_session(
        session["user_id"],
        result["battery_name"],
        result["final_soh"],
        result["risk_label"],
        result["max_temp"],
        result["cycles_analyzed"],
        result["preds"],
        result["attn_weights"],
    )

    return render_template("dashboard.html", r=result)


@app.route("/report/<int:session_id>")
@login_required
def view_report(session_id):
    import json
    row = get_session_by_id(session_id, session["user_id"])
    if not row:
        flash("Report not found.", "warning")
        return redirect(url_for("portal"))

    preds = json.loads(row["predictions"]) if isinstance(row["predictions"], str) else row["predictions"]
    attn = json.loads(row["attn_weights"]) if isinstance(row["attn_weights"], str) else row["attn_weights"]

    risk_map = {"Safe": "success", "Inspect Soon": "warning", "Critical Thermal Risk": "danger"}
    result = {
        "battery_name": row["battery_name"],
        "final_soh": row["final_soh"],
        "max_temp": row["max_temp"],
        "cycles_analyzed": row["cycles_analyzed"],
        "risk_label": row["risk_level"],
        "risk_color": risk_map.get(row["risk_level"], "secondary"),
        "rul_cycles": estimate_rul(preds),
        "cycles": list(range(1, len(preds) + 1)),
        "preds": preds,
        "actual": None,
        "attn_labels": [f"t-{len(attn) - i}" for i in range(len(attn))],
        "attn_weights": attn,
    }
    return render_template("dashboard.html", r=result)

@app.route("/delete/<int:session_id>", methods=["POST"])
@login_required
def remove_session(session_id):
    delete_session(session_id, session["user_id"])
    flash("Diagnostic session deleted.", "info")
    return redirect(url_for("portal"))

@app.route("/benchmarks")
def benchmarks():
    # Update these values with your exact evaluation metrics if you retrain
    models = [
        {
            "name": "SVR (Baseline)",
            "mae": 5.82,
            "rmse": 6.441,
            "r2": 0.2564,
            "color": "#64748b",
            "notes": "Classical kernel regression; lacks temporal sequence modeling."
        },
        {
            "name": "Standard LSTM",
            "mae": 5.91,
            "rmse": 6.890,
            "r2": 0.1482,
            "color": "#0d9488",
            "notes": "Captures sequential dependencies, but treats all past cycles equally."
        },
        {
            "name": "1D-CNN-BiLSTM-Attention (VoltPulse)",
            "mae": 5.355,
            "rmse": 6.613,
            "r2": 0.2163,
            "color": "#2563eb",
            "notes": "Best MAE; highlights high-stress degradation cycles via attention weights."
        },
    ]
    return render_template("benchmarks.html", models=models)

if __name__ == "__main__":
    app.run(debug=True)