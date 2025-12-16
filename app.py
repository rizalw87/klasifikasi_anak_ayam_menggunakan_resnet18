"""
Flask Backend - AI Gender Detection + MQTT + Database (FIXED)
File: app.py

FIXES:
1. Deteksi langsung saat request datang (tidak tunggu frame berikutnya)
2. Retry mechanism kalau confidence rendah
3. Lock mechanism untuk prevent race condition
"""

from flask import Flask, render_template, Response, jsonify, request
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
import paho.mqtt.client as mqtt
import ssl
import json
import sqlite3
from datetime import datetime, timedelta
import threading
import time

app = Flask(__name__)
CORS(app)

# ================== DATABASE SETUP ==================
def init_db():
    conn = sqlite3.connect('chicken_data.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        gender TEXT,
        weight REAL,
        grade TEXT,
        confidence REAL
    )''')
    conn.commit()
    conn.close()

init_db()

# ================== MQTT CONFIG ==================
MQTT_BROKER = "04f92fdc12ec43bfa0819b3199b896b7.s1.eu.hivemq.cloud"
MQTT_PORT = 8883
MQTT_USER = "esp32"
MQTT_PASS = "1Sampai8"

TOPIC_SERVO = "alat/servo_kotak"
TOPIC_WEIGHT = "alat/weight"
TOPIC_GRADE = "alat/grade"
TOPIC_GENDER = "alat/gender"
TOPIC_REQUEST = "alat/request_gender"

# Global state
latest_data = {
    "weight": 0,
    "grade": "",
    "gender": "",
    "confidence": 0,
    "servo_status": "OPEN",
    "timestamp": ""
}

current_detection = {
    "gender": "TIDAK TERDETEKSI",
    "confidence": 0
}

# Flag untuk tracking state
detection_active = False
detection_lock = threading.Lock()  # NEW: Lock untuk prevent race condition
last_detection_time = 0
DETECTION_COOLDOWN = 2  # seconds

# NEW: Frame buffer untuk deteksi
latest_frame = None
frame_lock = threading.Lock()

mqtt_client = None

# ================== MQTT CALLBACKS ==================
def on_connect(client, userdata, flags, rc):
    print(f"✅ MQTT Connected with code {rc}")
    client.subscribe(TOPIC_WEIGHT)
    client.subscribe(TOPIC_GRADE)
    client.subscribe(TOPIC_SERVO)
    client.subscribe(TOPIC_REQUEST)
    print(f"📡 Subscribed to: {TOPIC_WEIGHT}, {TOPIC_GRADE}, {TOPIC_SERVO}, {TOPIC_REQUEST}")

def on_message(client, userdata, msg):
    global latest_data, detection_active
    topic = msg.topic
    payload = msg.payload.decode()
    
    print(f"📨 MQTT [{topic}]: {payload}")
    
    if topic == TOPIC_WEIGHT:
        try:
            latest_data["weight"] = float(payload)
            latest_data["timestamp"] = datetime.now().isoformat()
            print(f"⚖️  Weight received: {latest_data['weight']}g")
        except ValueError:
            print(f"❌ Invalid weight data: {payload}")
        
    elif topic == TOPIC_GRADE:
        latest_data["grade"] = payload
        print(f"📊 Grade received: {payload}")
        save_record()
        
    elif topic == TOPIC_SERVO:
        latest_data["servo_status"] = payload
        print(f"🔧 Servo status: {payload}")
    
    elif topic == TOPIC_REQUEST:
        if payload == "DETECT":
            print("🔍 Gender detection requested by ESP32")
            with detection_lock:
                detection_active = True
            # NEW: Langsung proses deteksi di thread terpisah
            threading.Thread(target=process_detection_request, daemon=True).start()

def save_record():
    """Save record to database"""
    try:
        conn = sqlite3.connect('chicken_data.db')
        c = conn.cursor()
        c.execute('''INSERT INTO records (gender, weight, grade, confidence) 
                     VALUES (?, ?, ?, ?)''',
                  (latest_data["gender"], latest_data["weight"], 
                   latest_data["grade"], latest_data["confidence"]))
        conn.commit()
        conn.close()
        print(f"💾 Record saved: Gender={latest_data['gender']}, Weight={latest_data['weight']}g, Grade={latest_data['grade']}, Confidence={latest_data['confidence']:.1f}%")
    except Exception as e:
        print(f"❌ Database save error: {e}")

# NEW: Function untuk proses deteksi langsung
def process_detection_request():
    """Process detection immediately when requested"""
    global latest_frame, detection_active, last_detection_time
    
    max_attempts = 10  # Coba sampai 10 kali
    attempt = 0
    
    print("🔄 Starting immediate detection process...")
    
    while attempt < max_attempts:
        attempt += 1
        
        # Ambil frame terbaru
        with frame_lock:
            if latest_frame is None:
                print(f"⚠️  Attempt {attempt}: No frame available, waiting...")
                time.sleep(0.1)
                continue
            frame = latest_frame.copy()
        
        # Deteksi
        result = detect_gender(frame)
        
        if result["confidence"] >= 70:
            gender = result["gender"]
            confidence = result["confidence"]
            
            print(f"✅ Detection successful on attempt {attempt}: {gender} ({confidence:.1f}%)")
            
            # Kirim ke ESP32
            if mqtt_client and mqtt_client.is_connected():
                mqtt_client.publish(TOPIC_GENDER, gender)
                print(f"📤 Gender sent to ESP32: {gender}")
                
                # Update global state
                latest_data["gender"] = gender
                latest_data["confidence"] = confidence
                current_detection["gender"] = gender
                current_detection["confidence"] = confidence
                
                with detection_lock:
                    detection_active = False
                last_detection_time = time.time()
                return
        else:
            print(f"⚠️  Attempt {attempt}: Low confidence ({result['confidence']:.1f}%), retrying...")
            time.sleep(0.2)  # Wait 200ms before retry
    
    # Kalau sampai sini berarti gagal
    print(f"❌ Detection failed after {max_attempts} attempts")
    with detection_lock:
        detection_active = False

# NEW: Function untuk deteksi gender
def detect_gender(frame):
    """Detect gender from a frame"""
    if model is None:
        return {"gender": "TIDAK TERDETEKSI", "confidence": 0}
    
    try:
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_tensor = transform(img_rgb).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)
            confidence = conf.item() * 100

        if confidence >= 70:
            label = labels[pred.item()]
            return {"gender": label, "confidence": confidence}
        else:
            return {"gender": "TIDAK TERDETEKSI", "confidence": confidence}
            
    except Exception as e:
        print(f"❌ Detection error: {e}")
        return {"gender": "TIDAK TERDETEKSI", "confidence": 0}

def setup_mqtt():
    global mqtt_client
    mqtt_client = mqtt.Client()
    mqtt_client.username_pw_set(MQTT_USER, MQTT_PASS)
    mqtt_client.tls_set(cert_reqs=ssl.CERT_NONE)
    mqtt_client.tls_insecure_set(True)
    mqtt_client.on_connect = on_connect
    mqtt_client.on_message = on_message
    
    try:
        mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
        mqtt_client.loop_start()
        print("✅ MQTT Started")
    except Exception as e:
        print(f"❌ MQTT Error: {e}")

# ================== AI MODEL ==================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None

def load_model():
    global model
    try:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(
            "output_resnet/best_model_resnet18.pth", 
            map_location=DEVICE
        ))
        model.to(DEVICE)
        model.eval()
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Model load error: {e}")
        model = None

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

labels = ["BETINA", "JANTAN"]

# ================== CAMERA ==================
camera = None

def get_camera():
    global camera
    if camera is None:
        camera = cv2.VideoCapture(1)  # Ganti ke 0 untuk webcam internal
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return camera

def gen_frames():
    global current_detection, latest_data, latest_frame
    
    cam = get_camera()
    
    while True:
        success, frame = cam.read()
        if not success:
            break

        # NEW: Simpan frame terbaru untuk deteksi on-demand
        with frame_lock:
            latest_frame = frame.copy()

        # Deteksi untuk display saja
        result = detect_gender(frame)
        label = result["gender"]
        confidence = result["confidence"]
        
        # Color coding
        if confidence >= 70:
            color = (0, 255, 0) if label == "JANTAN" else (255, 0, 255)
        else:
            label = "TIDAK TERDETEKSI"
            color = (0, 0, 255)

        # Update display state (bukan untuk kirim ke ESP32)
        current_detection["gender"] = label
        current_detection["confidence"] = confidence

        # Draw on frame
        label_text = f"{label} ({confidence:.1f}%)"
        cv2.putText(frame, label_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # Show weight & grade
        info_text = f"Weight: {latest_data['weight']:.2f}g | Grade: {latest_data['grade']}"
        cv2.putText(frame, info_text, (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show MQTT status
        mqtt_status = "MQTT: Connected" if (mqtt_client and mqtt_client.is_connected()) else "MQTT: Disconnected"
        cv2.putText(frame, mqtt_status, (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Show detection status
        with detection_lock:
            if detection_active:
                cv2.putText(frame, "DETECTING...", (20, 160),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ================== API ROUTES ==================
@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def get_status():
    mqtt_connected = mqtt_client.is_connected() if mqtt_client else False
    return jsonify({
        "detection": current_detection,
        "latest": latest_data,
        "mqtt_connected": mqtt_connected
    })

@app.route('/api/records')
def get_records():
    """Get records with optional date filter"""
    date_filter = request.args.get('date', None)
    gender_filter = request.args.get('gender', None)
    
    conn = sqlite3.connect('chicken_data.db')
    c = conn.cursor()
    
    query = "SELECT * FROM records WHERE 1=1"
    params = []
    
    if date_filter:
        query += " AND DATE(timestamp) = ?"
        params.append(date_filter)
    
    if gender_filter:
        query += " AND gender = ?"
        params.append(gender_filter)
    
    query += " ORDER BY timestamp DESC LIMIT 100"
    
    c.execute(query, params)
    rows = c.fetchall()
    conn.close()
    
    records = []
    for row in rows:
        records.append({
            "id": row[0],
            "timestamp": row[1],
            "gender": row[2],
            "weight": row[3],
            "grade": row[4],
            "confidence": row[5]
        })
    
    return jsonify(records)

@app.route('/api/stats')
def get_stats():
    """Get daily statistics"""
    date_filter = request.args.get('date', datetime.now().strftime('%Y-%m-%d'))
    
    conn = sqlite3.connect('chicken_data.db')
    c = conn.cursor()
    
    # Count by gender
    c.execute('''SELECT gender, COUNT(*) FROM records 
                 WHERE DATE(timestamp) = ? GROUP BY gender''', (date_filter,))
    gender_counts = dict(c.fetchall())
    
    # Count by grade
    c.execute('''SELECT grade, COUNT(*) FROM records 
                 WHERE DATE(timestamp) = ? GROUP BY grade''', (date_filter,))
    grade_counts = dict(c.fetchall())
    
    # Average weight by gender
    c.execute('''SELECT gender, AVG(weight) FROM records 
                 WHERE DATE(timestamp) = ? GROUP BY gender''', (date_filter,))
    avg_weights = dict(c.fetchall())
    
    # Total today
    c.execute('''SELECT COUNT(*) FROM records WHERE DATE(timestamp) = ?''', 
              (date_filter,))
    total = c.fetchone()[0]
    
    conn.close()
    
    return jsonify({
        "date": date_filter,
        "total": total,
        "gender_counts": gender_counts,
        "grade_counts": grade_counts,
        "avg_weights": avg_weights
    })

@app.route('/api/daily_summary')
def daily_summary():
    """Get summary for last 7 days"""
    conn = sqlite3.connect('chicken_data.db')
    c = conn.cursor()
    
    c.execute('''SELECT DATE(timestamp) as date, gender, COUNT(*) 
                 FROM records 
                 WHERE timestamp >= DATE('now', '-7 days')
                 GROUP BY DATE(timestamp), gender
                 ORDER BY date''')
    rows = c.fetchall()
    conn.close()
    
    summary = {}
    for row in rows:
        date = row[0]
        if date not in summary:
            summary[date] = {"JANTAN": 0, "BETINA": 0}
        summary[date][row[1]] = row[2]
    
    return jsonify(summary)

# ================== MAIN ==================
if __name__ == '__main__':
    print("🚀 Starting Flask Application...")
    load_model()
    setup_mqtt()
    print("🌐 Server running on http://0.0.0.0:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)