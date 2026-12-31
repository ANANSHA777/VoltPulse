import os
import json
import pickle
from io import BytesIO
from datetime import datetime
from functools import wraps

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash,
    send_file,
)
from werkzeug.security import generate_password_hash, check_password_hash
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image

from db import (
    init_db,
    create_user,
    get_user_by_email,
    save_session,
    get_recent_sessions,
    get_session_by_id,
    delete_session,
)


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
        self.conv1 = nn.Conv1d(
            in_channels=num_features, out_channels=cnn_channels, kernel_size=3, padding=1
        )
        self.relu = nn.ReLU()
        self.bilstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.attention = AttentionLayer(lstm_hidden * 2)
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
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


def generate_insight(final_soh, max_temp, avg_rise_rate, rul_cycles, attn_labels, attn_weights):
    notes = []

    # 1. Health & End-of-Life insight
    if final_soh < 80:
        notes.append(
            f"State of Health has dropped to {final_soh}% (below the 80% EV End-of-Life threshold). "
            "Capacity fade is significant; battery replacement or secondary-life repurposing is recommended."
        )
    elif final_soh <= 85:
        notes.append(
            f"Battery health is entering the aging zone ({final_soh}% SoH). "
            f"Estimated Remaining Useful Life is ~{rul_cycles} cycles before hitting 80% EoL."
        )
    else:
        rul_text = f"~{rul_cycles} cycles" if rul_cycles != ">500" else "over 500 cycles"
        notes.append(
            f"Battery pack is healthy at {final_soh}% SoH with an estimated RUL of {rul_text}."
        )

    # 2. Thermal behavior insight
    if max_temp > 42.0 or (isinstance(avg_rise_rate, (int, float)) and avg_rise_rate > 0.015):
        notes.append(
            f"Elevated thermal stress detected (peak {max_temp}°C). "
            "Reduce fast-charging rates and inspect cooling/ventilation channels."
        )
    elif max_temp > 38.0:
        notes.append(
            f"Moderate operating temperature observed (peak {max_temp}°C). "
            "Monitor cell temperature during high-load discharge cycles."
        )
    else:
        notes.append(
            f"Thermal profile remained within normal operating limits (peak {max_temp}°C)."
        )

    # 3. Attention explainability insight
    if attn_labels and attn_weights:
        peak_idx = int(np.argmax(attn_weights))
        notes.append(
            f"The attention layer weighted cycle {attn_labels[peak_idx]} highest "
            f"({attn_weights[peak_idx]:.3f}), indicating it contributed most strongly to this prediction."
        )

    return " ".join(notes)


def run_diagnosis(df, battery_name):
    scaled = scaler.transform(df[FEATURES])
    X = [scaled[i : i + WINDOW_SIZE] for i in range(len(scaled) - WINDOW_SIZE)]
    X_tensor = torch.tensor(np.array(X, dtype=np.float32))

    with torch.no_grad():
        preds, attn = model(X_tensor)
        preds = preds.numpy().round(2).tolist()
        attn_last = attn[-1].numpy().round(4).tolist()

    cycles = df["cycle"].values[WINDOW_SIZE:].tolist()
    actual = (
        df["soh_percent"].values[WINDOW_SIZE:].round(2).tolist()
        if "soh_percent" in df.columns
        else None
    )

    final_soh = preds[-1]
    max_temp = round(float(df["max_temp"].max()), 2)
    avg_rise = float(df["temp_rise_rate"].mean())
    risk_label, risk_color = assess_risk(final_soh, max_temp, avg_rise)
    rul_cycles = estimate_rul(preds, eol_threshold=80.0)
    attn_labels = [f"t-{WINDOW_SIZE - i}" for i in range(WINDOW_SIZE)]
    insight = generate_insight(final_soh, max_temp, avg_rise, rul_cycles, attn_labels, attn_last)

    return {
        "battery_name": battery_name,
        "final_soh": final_soh,
        "max_temp": max_temp,
        "avg_rise_rate": round(avg_rise, 4),
        "cycles_analyzed": len(cycles),
        "risk_label": risk_label,
        "risk_color": risk_color,
        "cycles": cycles,
        "preds": preds,
        "actual": actual,
        "attn_labels": attn_labels,
        "attn_weights": attn_last,
        "rul_cycles": rul_cycles,
        "insight": insight,
    }


def build_diagnostic_pdf(data):
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )
    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle(
        "VoltPulseTitle",
        parent=styles["Heading1"],
        fontSize=20,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=2,
        leading=24,
    )
    subtitle_style = ParagraphStyle(
        "VoltPulseSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#64748B"),
        spaceAfter=0,
    )

    # Header with Logo (falls back cleanly to text-only if logo file is missing)
    logo_path = os.path.join(app.root_path, "static", "img", "voltpulse-logo.png")
    header_text = [
        Paragraph("VoltPulse — EV Battery Diagnostic Report", title_style),
        Paragraph(
            f"Generated on {datetime.now().strftime('%d %b %Y, %I:%M %p')}  |  "
            f"Model: Hybrid 1D-CNN-BiLSTM-Attention (PyTorch)",
            subtitle_style,
        ),
    ]

    if os.path.exists(logo_path):
        logo_img = Image(logo_path, width=48, height=48)
        header_table = Table(
            [[logo_img, header_text]],
            colWidths=[60, 440],
        )
        header_table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                    ("LINEBELOW", (0, 0), (-1, 0), 1.5, colors.HexColor("#2563EB")),
                ]
            )
        )
        story.append(header_table)
    else:
        story.extend(header_text)

    story.append(Spacer(1, 18))

    # Diagnostic Summary Table
    status = data.get("status", "Safe")
    status_color = (
        colors.HexColor("#DC2626")
        if "Critical" in status
        else colors.HexColor("#D97706")
        if "Inspect" in status or "Warning" in status
        else colors.HexColor("#16A34A")
    )

    table_data = [
        ["Diagnostic Metric", "Value"],
        ["Battery / File Name", str(data.get("battery_name", "N/A"))],
        ["Predicted State of Health (SoH)", f"{data.get('soh', 'N/A')}%"],
        ["Remaining Useful Life (RUL)", f"{data.get('rul', 'N/A')} cycles"],
        ["Max Temperature", f"{data.get('max_temp', 'N/A')} °C"],
        ["Temp Rise Rate", f"{data.get('temp_rise_rate', 'N/A')} °C/s"],
        ["Safety Status", status],
    ]

    table = Table(table_data, colWidths=[230, 270])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 11),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
                ("TOPPADDING", (0, 0), (-1, 0), 10),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("FONTSIZE", (0, 1), (-1, -1), 10),
                ("TOPPADDING", (0, 1), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 8),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("TEXTCOLOR", (1, 6), (1, 6), status_color),
                ("FONTNAME", (1, 6), (1, 6), "Helvetica-Bold"),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 20))

    # Recommendation / Note
    note_style = ParagraphStyle(
        "NoteStyle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#334155"),
    )
    recommendation = data.get("insight") or (
        "Continue routine monitoring. If SoH drops near 80% (End-of-Life) or peak "
        "temperature exceeds 42°C, schedule a detailed cell inspection."
    )
    story.append(Paragraph("<b>Diagnostic Summary &amp; Recommendation:</b>", styles["Heading3"]))
    story.append(Paragraph(recommendation, note_style))

    doc.build(story)
    buffer.seek(0)
    return buffer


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
    row = get_session_by_id(session_id, session["user_id"])
    if not row:
        flash("Report not found.", "warning")
        return redirect(url_for("portal"))

    preds = json.loads(row["predictions"]) if isinstance(row["predictions"], str) else row["predictions"]
    attn = json.loads(row["attn_weights"]) if isinstance(row["attn_weights"], str) else row["attn_weights"]

    risk_map = {"Safe": "success", "Inspect Soon": "warning", "Critical Thermal Risk": "danger"}
    rul_cycles = estimate_rul(preds)
    attn_labels = [f"t-{len(attn) - i}" for i in range(len(attn))]

    result = {
        "battery_name": row["battery_name"],
        "final_soh": row["final_soh"],
        "max_temp": row["max_temp"],
        "avg_rise_rate": "N/A",
        "cycles_analyzed": row["cycles_analyzed"],
        "risk_label": row["risk_level"],
        "risk_color": risk_map.get(row["risk_level"], "secondary"),
        "rul_cycles": rul_cycles,
        "cycles": list(range(1, len(preds) + 1)),
        "preds": preds,
        "actual": None,
        "attn_labels": attn_labels,
        "attn_weights": attn,
        "insight": generate_insight(
            row["final_soh"], row["max_temp"], None, rul_cycles, attn_labels, attn
        ),
    }
    return render_template("dashboard.html", r=result)


@app.route("/delete/<int:session_id>", methods=["POST"])
@login_required
def remove_session(session_id):
    delete_session(session_id, session["user_id"])
    flash("Diagnostic session deleted.", "info")
    return redirect(url_for("portal"))


@app.route("/download-report", methods=["POST"])
@login_required
def download_report():
    data = {
        "battery_name": request.form.get("battery_name", "Battery_Pack"),
        "soh": request.form.get("soh", "N/A"),
        "rul": request.form.get("rul", "N/A"),
        "max_temp": request.form.get("max_temp", "N/A"),
        "temp_rise_rate": request.form.get("temp_rise_rate", "N/A"),
        "status": request.form.get("status", "Safe"),
        "insight": request.form.get("insight", ""),
    }
    pdf_buffer = build_diagnostic_pdf(data)
    safe_name = data["battery_name"].replace(" ", "_").replace(".csv", "")
    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=f"VoltPulse_Report_{safe_name}.pdf",
        mimetype="application/pdf",
    )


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
            "notes": "Classical kernel regression; lacks temporal sequence modeling.",
        },
        {
            "name": "Standard LSTM",
            "mae": 5.91,
            "rmse": 6.890,
            "r2": 0.1482,
            "color": "#0d9488",
            "notes": "Captures sequential dependencies, but treats all past cycles equally.",
        },
        {
            "name": "1D-CNN-BiLSTM-Attention (VoltPulse)",
            "mae": 5.355,
            "rmse": 6.613,
            "r2": 0.2163,
            "color": "#2563eb",
            "notes": "Best MAE; highlights high-stress degradation cycles via attention weights.",
        },
    ]
    return render_template("benchmarks.html", models=models)


if __name__ == "__main__":
    app.run(debug=True)