
from flask import (
    Flask, request, render_template, session, jsonify,
    redirect, url_for, Response
)
import sqlite3
import os
import requests
import joblib
import pandas as pd
import csv
import io
from datetime import datetime, timezone
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = "REPLACE_WITH_A_LONG_RANDOM_SECRET"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE = os.path.join(BASE_DIR, "users.db")

# ---------------- THINGSPEAK CONFIGURATION ----------------

CHANNEL_ID = "3597019"

# Replace these locally with your newly generated API keys.
READ_API_KEY = "7BHXABMVUPN3RUVD"
WRITE_API_KEY = "0YM5JRY3WZPMBUEP"

THINGSPEAK_READ_URL = (
    f"https://api.thingspeak.com/channels/{CHANNEL_ID}/feeds.json"
)
THINGSPEAK_WRITE_URL = "https://api.thingspeak.com/update.json"

AI_FOLDER = os.path.join(BASE_DIR, "Women_AI")
MODEL_FILE = os.path.join(AI_FOLDER, "isolation_forest_model.pkl")
SCALER_FILE = os.path.join(AI_FOLDER, "sensor_scaler.pkl")
INFO_FILE = os.path.join(AI_FOLDER, "ai_sensor_info.pkl")


# ---------------- MULTI-PARAMETER AI CONFIGURATION ----------------

# Temperature risk is disabled until the exact sensor type
# and its measurement method are confirmed.
TEMPERATURE_RISK_ENABLED = False

# Preliminary demonstration thresholds only.
# These are not medically validated emergency limits.
RISK_LIMITS = {
    "heart_rate": (50, 120),
    "oxygen": (92, 100),
    "temperature": (35, 38)
}

MIN_VALID_PARAMETERS = 3
MIN_ABNORMAL_PARAMETERS = 2

# Automatic alerts require fresh ThingSpeak data.
MAX_DATA_AGE_SECONDS = 60

MAX_DATA_AGE_SECONDS = 60

DEMO_MODE = True
DEMO_SCENARIO = "normal"

# ---------------- DATABASE ----------------

def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database():
    conn = get_db()
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fullname TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            phone TEXT NOT NULL,
            gender TEXT NOT NULL,
            place TEXT NOT NULL,
            password TEXT NOT NULL
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS emergency_contacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            phone TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            alert_type TEXT NOT NULL,
            message TEXT,
            latitude TEXT,
            longitude TEXT,
            alert_time TEXT NOT NULL,
            status TEXT DEFAULT 'ACTIVE',
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS gps_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            feed_id TEXT NOT NULL,
            latitude TEXT,
            longitude TEXT,
            recorded_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id),
            UNIQUE(user_id, feed_id)
        )
    """)

    conn.commit()
    conn.close()


initialize_database()


# ---------------- LOGIN CHECK ----------------

def logged_in():
    return 'user' in session


def current_user_id():
    return session['user'][0]


# ---------------- THINGSPEAK FUNCTIONS ----------------

def get_thingspeak_feeds(results=10):
    if (
        not READ_API_KEY
        or READ_API_KEY.startswith("YOUR_")
    ):
        raise ValueError("ThingSpeak Read API key is not configured")

    response = requests.get(
        THINGSPEAK_READ_URL,
        params={
            "api_key": READ_API_KEY,
            "results": results
        },
        timeout=15
    )

    response.raise_for_status()
    return response.json().get("feeds", [])


def write_sos_status(status):
    """
    Field 7:
    1 = SOS activated
    0 = SOS reset
    """

    if (
        not WRITE_API_KEY
        or WRITE_API_KEY.startswith("YOUR_")
    ):
        return False, "ThingSpeak Write API key is not configured"

    try:
        response = requests.post(
            THINGSPEAK_WRITE_URL,
            data={
                "api_key": WRITE_API_KEY,
                "field7": int(status)
            },
            timeout=15
        )

        response.raise_for_status()
        entry_id = response.json()

        if entry_id:
            return True, "ThingSpeak SOS status updated"

        return False, "ThingSpeak rejected update. Check update interval."

    except requests.RequestException as error:
        print("ThingSpeak Write Error:", error)
        return False, "Unable to update ThingSpeak"


def save_gps_history(user_id, feeds):
    conn = get_db()

    for feed in feeds:
        latitude = feed.get("field1")
        longitude = feed.get("field2")
        feed_id = feed.get("entry_id")
        recorded_at = feed.get("created_at")

        if not latitude or not longitude or not feed_id:
            continue

        try:
            lat = float(latitude)
            lon = float(longitude)

            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue

        except (TypeError, ValueError):
            continue

        conn.execute("""
            INSERT OR IGNORE INTO gps_history
            (user_id, feed_id, latitude, longitude, recorded_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            user_id,
            str(feed_id),
            str(lat),
            str(lon),
            recorded_at
        ))

    conn.commit()
    conn.close()


# ---------------- DEVICE CONNECTION STATUS ----------------

def get_device_status(created_at):
    if not created_at:
        return "NO DATA"

    try:
        timestamp = datetime.fromisoformat(
            created_at.replace("Z", "+00:00")
        )

        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)

        age_seconds = (
            datetime.now(timezone.utc) -
            timestamp.astimezone(timezone.utc)
        ).total_seconds()

        if 0 <= age_seconds <= MAX_DATA_AGE_SECONDS:
            return "CONNECTED"

        return "NO RECENT DATA"

    except (ValueError, TypeError):
        return "UNKNOWN"


# ---------------- SENSOR HEALTH ----------------

def get_sensor_health(latest):
    sensor_values = {
        "Heart Rate": latest.get("field3"),
        "Temperature": latest.get("field4"),
        "Oxygen": latest.get("field5"),
        "Systolic BP": latest.get("field6"),
        "GPS Latitude": latest.get("field1"),
        "GPS Longitude": latest.get("field2"),
        "Motion": latest.get("field8")
    }

    health = {}

    for name, value in sensor_values.items():
        try:
            number = float(value)

            if name == "Heart Rate":
                valid = 30 <= number <= 220
            elif name == "Temperature":
                valid = 0 <= number <= 85
            elif name == "Oxygen":
                valid = 50 <= number <= 100
            elif name == "Systolic BP":
                valid = 60 <= number <= 250
            elif name == "GPS Latitude":
                valid = -90 <= number <= 90
            elif name == "GPS Longitude":
                valid = -180 <= number <= 180
            elif name == "Motion":
                valid = number >= 0
            else:
                valid = False

            health[name] = "AVAILABLE" if valid else "INVALID"

        except (TypeError, ValueError):
            health[name] = "NO DATA"

    return health


# ---------------- MULTI-PARAMETER RISK ASSESSMENT ----------------

def assess_emergency(reading):
    abnormal = []
    valid = []

    # Only use parameters whose measurement type is configured.
    enabled_parameters = ["heart_rate", "oxygen"]

    if TEMPERATURE_RISK_ENABLED:
        enabled_parameters.append("temperature")

    for parameter in enabled_parameters:
        value = reading.get(parameter)

        try:
            value = float(value)
        except (TypeError, ValueError):
            continue

        if parameter == "heart_rate":
            is_valid = 30 <= value <= 220
        elif parameter == "oxygen":
            is_valid = 50 <= value <= 100
        elif parameter == "temperature":
            is_valid = 0 <= value <= 85
        else:
            is_valid = False

        if not is_valid:
            continue

        valid.append(parameter)

        low, high = RISK_LIMITS[parameter]

        if parameter == "oxygen":
            is_abnormal = value < low
        else:
            is_abnormal = value < low or value > high

        if is_abnormal:
            abnormal.append(parameter)

    if len(valid) < MIN_VALID_PARAMETERS:
        status = "INSUFFICIENT DATA"
        emergency = False

    elif len(abnormal) >= MIN_ABNORMAL_PARAMETERS:
        status = "POSSIBLE EMERGENCY"
        emergency = True

    elif len(abnormal) == 1:
        status = "MONITOR"
        emergency = False

    else:
        status = "NORMAL"
        emergency = False

    return {
        "status": status,
        "valid_parameters": valid,
        "abnormal_parameters": abnormal,
        "valid_count": len(valid),
        "abnormal_count": len(abnormal),
        "required_valid_parameters": MIN_VALID_PARAMETERS,
        "emergency": emergency,
        "message": (
            "Multiple abnormal parameters detected."
            if emergency
            else "Insufficient valid sensor data."
            if status == "INSUFFICIENT DATA"
            else "Continue monitoring sensor readings."
        )
    }


# ---------------- AUTOMATIC EMERGENCY ALERT ----------------

def create_automatic_alert(
    user_id,
    reading,
    latitude,
    longitude
):
    assessment = assess_emergency(reading)

    if not assessment["emergency"]:
        return assessment

    conn = get_db()

    # Avoid repeated alerts for the same active emergency.
    existing = conn.execute("""
        SELECT id
        FROM alerts
        WHERE user_id = ?
        AND alert_type = 'AI_EMERGENCY'
        AND status = 'ACTIVE'
        LIMIT 1
    """, (user_id,)).fetchone()

    if existing:
        assessment["alert_id"] = existing["id"]
        assessment["alert_created"] = False
        conn.close()
        return assessment

    abnormal_names = ", ".join(
        assessment["abnormal_parameters"]
    )

    message = (
        "AI detected multiple abnormal parameters: "
        + abnormal_names
    )

    cursor = conn.execute("""
        INSERT INTO alerts
        (user_id, alert_type, message, latitude, longitude,
         alert_time, status)
        VALUES (?, 'AI_EMERGENCY', ?, ?, ?,
                datetime('now', 'localtime'), 'ACTIVE')
    """, (
        user_id,
        message,
        str(latitude) if latitude is not None else None,
        str(longitude) if longitude is not None else None
    ))

    conn.commit()
    alert_id = cursor.lastrowid
    conn.close()

    updated, write_message = write_sos_status(1)

    assessment["alert_id"] = alert_id
    assessment["alert_created"] = True
    assessment["thingspeak_updated"] = updated
    assessment["thingspeak_message"] = write_message

    return assessment


# ---------------- AI ISOLATION FOREST PREDICTION ----------------

def get_ai_prediction(latest_reading):
    try:
        if not all(os.path.exists(f) for f in [
            MODEL_FILE, SCALER_FILE, INFO_FILE
        ]):
            return "AI MODEL UNAVAILABLE"

        model = joblib.load(MODEL_FILE)
        scaler = joblib.load(SCALER_FILE)
        info = joblib.load(INFO_FILE)

        features = info["features"]
        medians = info["medians"]

        reading = {}
        valid_count = 0

        for feature in features:
            value = latest_reading.get(feature)

            try:
                value = float(value)
                if not pd.notna(value):
                    value = None
            except (TypeError, ValueError):
                value = None

            if feature == "temperature":
                valid = value is not None and 0 <= value <= 85
            elif feature == "heart_rate":
                valid = value is not None and 30 <= value <= 220
            elif feature == "oxygen":
                valid = value is not None and 50 <= value <= 100
            elif feature == "systolic":
                valid = value is not None and 60 <= value <= 250
            else:
                valid = False

            if valid:
                reading[feature] = value
                valid_count += 1
            else:
                reading[feature] = medians[feature]

        if valid_count == 0:
            return "SENSOR ERROR"

        X = pd.DataFrame([reading], columns=features)
        X_scaled = scaler.transform(X)
        prediction = model.predict(X_scaled)[0]

        result = (
            "UNUSUAL PATTERN"
            if prediction == -1
            else "NORMAL PATTERN"
        )

        if valid_count < len(features):
            result += " - PARTIAL SENSOR DATA"

        return result

    except Exception as error:
        print("AI Prediction Error:", error)
        return "AI UNAVAILABLE"


# ---------------- SENSOR DATA API ----------------

@app.route('/sensor_data')
def sensor_data():
    if not logged_in():
        return jsonify({"error": "Please login first"}), 401

    try:
        feeds = get_thingspeak_feeds(10)

        if not feeds:
            return jsonify({
                "error": "No sensor data available"
            }), 404

        latest = feeds[-1]

        save_gps_history(current_user_id(), feeds)

        systolic = [row.get("field6") for row in feeds]
        oxygen_level = [row.get("field5") for row in feeds]
        heart_rate = [row.get("field3") for row in feeds]
        temperature = [row.get("field4") for row in feeds]
        motion = [row.get("field8") for row in feeds]
        timestamp = [row.get("created_at") for row in feeds]

        latest_reading = {
            "heart_rate": latest.get("field3"),
            "temperature": latest.get("field4"),
            "oxygen": latest.get("field5"),
            "systolic": latest.get("field6"),
            "motion": latest.get("field8")
        }

        device_status = get_device_status(
            latest.get("created_at")
        )

        if device_status == "CONNECTED":
            emergency_assessment = create_automatic_alert(
                current_user_id(),
                latest_reading,
                latest.get("field1"),
                latest.get("field2")
            )
        else:
            emergency_assessment = assess_emergency(
                latest_reading
            )
            emergency_assessment["status"] = "STALE SENSOR DATA"
            emergency_assessment["emergency"] = False
            emergency_assessment["message"] = (
                "Automatic detection paused because sensor data is not fresh."
            )

        return jsonify({
            "systolic": systolic,
            "oxygen_level": oxygen_level,
            "heart_rate": heart_rate,
            "temperature": temperature,
            "motion": motion,
            "timestamp": timestamp,

            "ai_status": get_ai_prediction(latest_reading),
            "ai_readings": latest_reading,

            "emergency_assessment": emergency_assessment,
            "emergency_status": emergency_assessment["status"],
            "emergency_parameters": (
                emergency_assessment["abnormal_parameters"]
            ),

            "latitude": latest.get("field1"),
            "longitude": latest.get("field2"),
            "sos_status": latest.get("field7"),
            "device_status": device_status,
            "sensor_health": get_sensor_health(latest)
        })

    except ValueError as error:
        return jsonify({"error": str(error)}), 500

    except requests.RequestException as error:
        print("ThingSpeak Error:", error)
        return jsonify({
            "error": "Unable to connect to ThingSpeak"
        }), 502

    except Exception as error:
        print("Sensor Data Error:", error)
        return jsonify({
            "error": "Unable to process sensor data"
        }), 500


# ---------------- WEBSITE ROUTES ----------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/login')
def login():
    return render_template('signin.html')


@app.route('/home')
def home():
    if not logged_in():
        return redirect(url_for('login'))
    return render_template('loggedin.html')


@app.route('/profile')
def profile():
    if not logged_in():
        return redirect(url_for('login'))
    return render_template('profile.html', user=session['user'])


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))


# ---------------- SIGNUP ----------------

@app.route('/signup', methods=['POST'])
def signup():
    fullname = request.form.get('fullname', '').strip()
    email = request.form.get('email', '').strip()
    phone = request.form.get('phone', '').strip()
    gender = request.form.get('gender', '').strip()
    place = request.form.get('place', '').strip()
    password = request.form.get('password', '')
    confirm_password = request.form.get('confirm_password', '')

    if not all([fullname, email, phone, gender, place, password]):
        return render_template(
            'signin.html',
            msg="Please fill all fields"
        )

    if password != confirm_password:
        return render_template(
            'signin.html',
            msg="Passwords do not match"
        )

    try:
        conn = get_db()

        conn.execute("""
            INSERT INTO users
            (fullname, email, phone, gender, place, password)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            fullname, email, phone, gender, place,
            generate_password_hash(password)
        ))

        conn.commit()
        conn.close()

        return render_template(
            'signin.html',
            msg="Registered successfully"
        )

    except sqlite3.IntegrityError:
        return render_template(
            'signin.html',
            msg="Email already registered"
        )


# ---------------- SIGNIN ----------------

@app.route('/signin', methods=['POST'])
def signin():
    email = request.form.get('email', '').strip()
    password = request.form.get('password', '')

    conn = get_db()

    user = conn.execute(
        "SELECT * FROM users WHERE email = ?",
        (email,)
    ).fetchone()

    conn.close()

    if user and check_password_hash(user['password'], password):
        session['user'] = (
            user['id'], user['fullname'], user['email'],
            user['phone'], user['gender'], user['place'],
            user['password']
        )

        return redirect(url_for('home'))

    return render_template(
        'signin.html',
        msg="Invalid email or password"
    )


# ---------------- GUARDIAN CONTACTS ----------------

@app.route('/api/contacts', methods=['GET', 'POST'])
def emergency_contacts():
    if not logged_in():
        return jsonify({"error": "Please login first"}), 401

    user_id = current_user_id()

    if request.method == 'POST':
        data = request.get_json(silent=True) or {}

        name = str(data.get('name', '')).strip()
        phone = str(data.get('phone', '')).strip()

        if not name or not phone:
            return jsonify({
                "error": "Enter name and phone number"
            }), 400

        conn = get_db()

        cursor = conn.execute("""
            INSERT INTO emergency_contacts (user_id, name, phone)
            VALUES (?, ?, ?)
        """, (user_id, name, phone))

        conn.commit()
        contact_id = cursor.lastrowid
        conn.close()

        return jsonify({
            "message": "Contact added",
            "id": contact_id
        }), 201

    conn = get_db()

    rows = conn.execute("""
        SELECT id, name, phone
        FROM emergency_contacts
        WHERE user_id = ?
        ORDER BY id DESC
    """, (user_id,)).fetchall()

    conn.close()

    return jsonify([dict(row) for row in rows])


@app.route('/api/contacts/<int:contact_id>', methods=['PUT', 'DELETE'])
def manage_contact(contact_id):
    if not logged_in():
        return jsonify({"error": "Please login first"}), 401

    user_id = current_user_id()
    conn = get_db()

    if request.method == 'DELETE':
        cursor = conn.execute("""
            DELETE FROM emergency_contacts
            WHERE id = ? AND user_id = ?
        """, (contact_id, user_id))

    else:
        data = request.get_json(silent=True) or {}

        name = str(data.get('name', '')).strip()
        phone = str(data.get('phone', '')).strip()

        if not name or not phone:
            conn.close()
            return jsonify({
                "error": "Enter name and phone number"
            }), 400

        cursor = conn.execute("""
            UPDATE emergency_contacts
            SET name = ?, phone = ?
            WHERE id = ? AND user_id = ?
        """, (name, phone, contact_id, user_id))

    conn.commit()
    changed = cursor.rowcount
    conn.close()

    if changed == 0:
        return jsonify({"error": "Contact not found"}), 404

    return jsonify({
        "message": (
            "Contact updated"
            if request.method == 'PUT'
            else "Contact deleted"
        )
    })


# ---------------- MANUAL SOS ALERT ----------------

@app.route('/api/sos', methods=['POST'])
def trigger_sos():
    if not logged_in():
        return jsonify({"error": "Please login first"}), 401

    data = request.get_json(silent=True) or {}

    latitude = data.get('latitude')
    longitude = data.get('longitude')

    conn = get_db()

    cursor = conn.execute("""
        INSERT INTO alerts
        (user_id, alert_type, message, latitude, longitude,
         alert_time, status)
        VALUES (?, 'SOS', 'Dashboard SOS button activated',
                ?, ?, datetime('now', 'localtime'), 'ACTIVE')
    """, (
        current_user_id(),
        str(latitude) if latitude is not None else None,
        str(longitude) if longitude is not None else None
    ))

    conn.commit()
    alert_id = cursor.lastrowid
    conn.close()

    updated, write_message = write_sos_status(1)

    return jsonify({
        "message": "SOS alert recorded",
        "alert_id": alert_id,
        "status": "ACTIVE",
        "thingspeak_updated": updated,
        "thingspeak_message": write_message,
        "sms_sent": False
    }), 201


# ---------------- ALERT HISTORY ----------------

@app.route('/api/alerts', methods=['GET'])
def get_alert_history():
    if not logged_in():
        return jsonify({"error": "Please login first"}), 401

    conn = get_db()

    rows = conn.execute("""
        SELECT id, alert_type, message, latitude, longitude,
               alert_time, status
        FROM alerts
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT 50
    """, (current_user_id(),)).fetchall()

    conn.close()

    return jsonify([dict(row) for row in rows])


@app.route('/api/alerts/<int:alert_id>/resolve', methods=['POST'])
def resolve_alert(alert_id):
    if not logged_in():
        return jsonify({"error": "Please login first"}), 401

    conn = get_db()

    cursor = conn.execute("""
        UPDATE alerts
        SET status = 'RESOLVED'
        WHERE id = ? AND user_id = ?
    """, (alert_id, current_user_id()))

    conn.commit()
    changed = cursor.rowcount

    remaining = conn.execute("""
        SELECT COUNT(*) AS total
        FROM alerts
        WHERE user_id = ? AND status = 'ACTIVE'
    """, (current_user_id(),)).fetchone()['total']

    conn.close()

    if changed == 0:
        return jsonify({"error": "Alert not found"}), 404

    reset_result = None

    if remaining == 0:
        reset_result, _ = write_sos_status(0)

    return jsonify({
        "message": "Alert marked as resolved",
        "thingspeak_reset": reset_result
    })


# ---------------- SAFETY STATUS ----------------

@app.route('/api/safety_status')
def safety_status():
    if not logged_in():
        return jsonify({"error": "Please login first"}), 401

    conn = get_db()

    alert = conn.execute("""
        SELECT id, alert_type, alert_time
        FROM alerts
        WHERE user_id = ? AND status = 'ACTIVE'
        ORDER BY id DESC
        LIMIT 1
    """, (current_user_id(),)).fetchone()

    conn.close()

    if alert:
        return jsonify({
            "status": "SOS ALERT",
            "alert_id": alert['id'],
            "alert_type": alert['alert_type'],
            "time": alert['alert_time']
        })

    return jsonify({
        "status": "SAFE",
        "message": "No active dashboard alert"
    })


# ---------------- GPS LOCATION HISTORY ----------------

@app.route('/api/gps_history')
def gps_history():
    if not logged_in():
        return jsonify({"error": "Please login first"}), 401

    conn = get_db()

    rows = conn.execute("""
        SELECT latitude, longitude, recorded_at
        FROM gps_history
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT 100
    """, (current_user_id(),)).fetchall()

    conn.close()

    return jsonify([dict(row) for row in rows])


# ---------------- CSV EXPORT ----------------

@app.route('/export/sensors.csv')
def export_sensors():
    if not logged_in():
        return jsonify({"error": "Please login first"}), 401

    try:
        feeds = get_thingspeak_feeds(100)

        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow([
            "Entry ID", "Timestamp", "Latitude", "Longitude",
            "Heart Rate", "Temperature", "Oxygen",
            "Systolic BP", "SOS Status", "Motion"
        ])

        for feed in feeds:
            writer.writerow([
                feed.get("entry_id"),
                feed.get("created_at"),
                feed.get("field1"),
                feed.get("field2"),
                feed.get("field3"),
                feed.get("field4"),
                feed.get("field5"),
                feed.get("field6"),
                feed.get("field7"),
                feed.get("field8")
            ])

        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={
                "Content-Disposition":
                "attachment; filename=sensor_report.csv"
            }
        )

    except Exception as error:
        print("Sensor CSV Error:", error)

        return jsonify({
            "error": "Unable to export sensor report"
        }), 500


@app.route('/export/alerts.csv')
def export_alerts():
    if not logged_in():
        return jsonify({"error": "Please login first"}), 401

    conn = get_db()

    rows = conn.execute("""
        SELECT alert_type, message, latitude, longitude,
               alert_time, status
        FROM alerts
        WHERE user_id = ?
        ORDER BY id DESC
    """, (current_user_id(),)).fetchall()

    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "Alert Type", "Message", "Latitude", "Longitude",
        "Alert Time", "Status"
    ])

    for row in rows:
        writer.writerow([
            row['alert_type'],
            row['message'],
            row['latitude'],
            row['longitude'],
            row['alert_time'],
            row['status']
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=alerts_report.csv"
        }
    )


# ---------------- RUN APPLICATION ----------------

if __name__ == '__main__':
    app.run(
        host='127.0.0.1',
        port=5000,
        debug=True
    )
