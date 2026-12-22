import json
import mysql.connector

DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "",       # WampServer default is empty; change if you set a password
    "database": "voltpulse",
    "port": 3306,
}

def get_conn():
    return mysql.connector.connect(**DB_CONFIG)

def init_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INT AUTO_INCREMENT PRIMARY KEY,
            full_name VARCHAR(100) NOT NULL,
            email VARCHAR(120) NOT NULL UNIQUE,
            password_hash VARCHAR(255) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS diagnostic_sessions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NULL,
            battery_name VARCHAR(100),
            final_soh FLOAT,
            risk_level VARCHAR(50),
            max_temp FLOAT,
            cycles_analyzed INT,
            predictions JSON,
            attn_weights JSON,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
        );
    """)

    # Safely add user_id column if you already created the table earlier
    try:
        cur.execute("ALTER TABLE diagnostic_sessions ADD COLUMN user_id INT NULL AFTER id;")
    except mysql.connector.Error:
        pass

    conn.commit()
    cur.close()
    conn.close()

def create_user(full_name, email, password_hash):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO users (full_name, email, password_hash) VALUES (%s, %s, %s)",
        (full_name, email.lower().strip(), password_hash),
    )
    conn.commit()
    user_id = cur.lastrowid
    cur.close()
    conn.close()
    return user_id

def get_user_by_email(email):
    conn = get_conn()
    cur = conn.cursor(dictionary=True)
    cur.execute("SELECT * FROM users WHERE email = %s", (email.lower().strip(),))
    user = cur.fetchone()
    cur.close()
    conn.close()
    return user

def save_session(user_id, battery_name, final_soh, risk_level, max_temp, cycles_analyzed, predictions, attn_weights):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO diagnostic_sessions
        (user_id, battery_name, final_soh, risk_level, max_temp, cycles_analyzed, predictions, attn_weights)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """, (
        user_id,
        battery_name,
        float(final_soh),
        risk_level,
        float(max_temp),
        int(cycles_analyzed),
        json.dumps(predictions),
        json.dumps(attn_weights),
    ))
    session_id = cur.lastrowid
    conn.commit()
    cur.close()
    conn.close()
    return session_id

def get_recent_sessions(user_id, limit=6):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT id, battery_name, final_soh, risk_level, max_temp, cycles_analyzed, created_at
        FROM diagnostic_sessions
        WHERE user_id = %s
        ORDER BY created_at DESC
        LIMIT %s
    """, (user_id, limit))
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

def get_session_by_id(session_id, user_id):
    conn = get_conn()
    cur = conn.cursor(dictionary=True)
    cur.execute("""
        SELECT id, battery_name, final_soh, risk_level, max_temp, cycles_analyzed, predictions, attn_weights, created_at
        FROM diagnostic_sessions
        WHERE id = %s AND user_id = %s
    """, (session_id, user_id))
    row = cur.fetchone()
    cur.close()
    conn.close()
    return row

def delete_session(session_id, user_id):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "DELETE FROM diagnostic_sessions WHERE id = %s AND user_id = %s",
        (session_id, user_id),
    )
    conn.commit()
    cur.close()
    conn.close()