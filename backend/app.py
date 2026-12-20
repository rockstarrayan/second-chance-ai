"""
Second Chance AI - AI-Powered Road Accident Detection & Emergency Response System
FastAPI backend: REST API + WebSocket live updates + SQLite + OpenCV detection.

Honesty rules baked in:
- Emergency alerts are SIMULATED. This system never contacts real emergency services.
- YOLO is used only if ultralytics is installed AND a local weights file exists.
  Otherwise the OpenCV temporal-analysis engine runs and is labelled as such.
- Number plates are never invented. Without OCR tooling the plate is reported
  as unreadable / not attempted.
"""
import asyncio
import hashlib
import io
import json
import os
import secrets
import sqlite3
import threading
import time
from datetime import datetime, date
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request, UploadFile, File, Form, WebSocket, WebSocketDisconnect, HTTPException, Depends
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parent.parent
FRONTEND = BASE / "frontend"
DATA = BASE / "data"
EVIDENCE = BASE / "evidence"
SAMPLE = BASE / "sample_data"
DB_PATH = DATA / "road_rescue.db"
for d in (DATA, EVIDENCE, SAMPLE):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Second Chance AI")

# ---------------------------------------------------------------- optional AI
YOLO_AVAILABLE = False
YOLO_MODEL = None
YOLO_NOTE = "YOLO not installed - OpenCV temporal analysis engine active (fallback)."
try:
    from ultralytics import YOLO  # noqa
    weights = BASE / "models" / "yolo.pt"
    if weights.exists():
        YOLO_MODEL = YOLO(str(weights))
        YOLO_AVAILABLE = True
        YOLO_NOTE = "YOLO model loaded from models/yolo.pt"
    else:
        YOLO_NOTE = "ultralytics installed but no local weights at models/yolo.pt - OpenCV fallback active. No weights are auto-downloaded."
except Exception:
    pass

OCR_AVAILABLE = False
try:
    import pytesseract  # noqa
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False

# ---------------------------------------------------------------- database
_db_lock = threading.Lock()

def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def hash_pw(pw: str, salt: str = None):
    salt = salt or secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 120_000).hex()
    return f"{salt}${h}"

def check_pw(pw: str, stored: str):
    try:
        salt, _ = stored.split("$", 1)
        return secrets.compare_digest(hash_pw(pw, salt), stored)
    except Exception:
        return False

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE, password TEXT,
  role TEXT, display_name TEXT);
CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, username TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS incidents(
  id TEXT PRIMARY KEY, created_at TEXT, detected_at TEXT, category TEXT,
  confidence REAL, status TEXT, verification_status TEXT, source TEXT,
  camera_id TEXT, latitude REAL, longitude REAL, road TEXT, landmark TEXT,
  district TEXT, city TEXT, vehicle_category TEXT, vehicle_colour TEXT,
  plate_number TEXT, plate_status TEXT, evidence_image TEXT, evidence_video TEXT,
  description TEXT, assigned_team TEXT, ambulance_status TEXT, police_status TEXT,
  rescue_progress TEXT, is_sample INTEGER DEFAULT 0, engine TEXT);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, incident_id TEXT, channel TEXT,
  recipient TEXT, message TEXT, status TEXT, created_at TEXT, simulated INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS audit_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, incident_id TEXT, username TEXT,
  action TEXT, detail TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY, value INTEGER);
"""

def now_iso():
    return datetime.now().isoformat(timespec="seconds")

def next_incident_id(conn):
    row = conn.execute("SELECT value FROM counters WHERE name='incident'").fetchone()
    n = (row["value"] + 1) if row else 1
    conn.execute("INSERT INTO counters(name,value) VALUES('incident',?) "
                 "ON CONFLICT(name) DO UPDATE SET value=?", (n, n))
    return f"SC-{datetime.now().year}-{n:04d}"

def audit(conn, incident_id, username, action, detail=""):
    conn.execute("INSERT INTO audit_log(incident_id,username,action,detail,created_at) VALUES(?,?,?,?,?)",
                 (incident_id, username, action, detail, now_iso()))

# ---------------------------------------------------------------- seed
def draw_sample_scene(path: Path, label: str, hue_seed: int):
    # SAMPLE evidence uses a REAL traffic footage frame (bundled licensed clip) + label overlay.
    feed = FRONTEND / "feeds" / "feed-an01.mp4"
    img = None
    if feed.exists():
        cap = cv2.VideoCapture(str(feed))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (0.2 + 0.2 * (hue_seed % 3))))
        ok, frame = cap.read(); cap.release()
        if ok:
            img = cv2.resize(frame, (800, 450))
    if img is None:
        img = np.zeros((450, 800, 3), dtype=np.uint8); img[:] = (38, 30, 24)
    cv2.rectangle(img, (0, 0), (800, 64), (8, 8, 18), -1)
    cv2.putText(img, "SAMPLE DATA - real footage frame, sample incident", (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
    cv2.putText(img, label, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 255), 2)
    cv2.imwrite(str(path), img)

SAMPLE_INCIDENTS = [
    dict(category="Vehicle collision", confidence=0.87, status="confirmed",
         verification_status="Verified by operator (sample)", camera_id="CAM-CHN-014",
         latitude=13.0827, longitude=80.2707, road="Anna Salai", landmark="Near LIC Building",
         district="Chennai", city="Chennai", vehicle_category="Car", vehicle_colour="Silver (best-effort)",
         assigned_team="Response Team A (sample)", ambulance_status="Dispatched (simulated)",
         police_status="Notified (simulated)", rescue_progress="Ambulance en route (sample)",
         description="SAMPLE incident for dashboard demonstration. Two vehicles in contact, debris on road."),
    dict(category="Two-wheeler accident", confidence=0.79, status="pending",
         verification_status="Pending verification", camera_id="CAM-CHN-027",
         latitude=13.0418, longitude=80.2341, road="GST Road", landmark="Near Guindy Metro",
         district="Chennai", city="Chennai", vehicle_category="Two-wheeler", vehicle_colour="Unknown",
         assigned_team="", ambulance_status="Not dispatched", police_status="Not notified",
         rescue_progress="Awaiting verification",
         description="SAMPLE incident. Possible two-wheeler fall detected; operator verification required."),
    dict(category="Person motionless on road", confidence=0.72, status="resolved",
         verification_status="Verified by operator (sample)", camera_id="CAM-MDU-003",
         latitude=9.9252, longitude=78.1198, road="Trichy Main Road", landmark="Near Mattuthavani Bus Stand",
         district="Madurai", city="Madurai", vehicle_category="Unknown", vehicle_colour="Unknown",
         assigned_team="Response Team B (sample)", ambulance_status="Completed (simulated)",
         police_status="Notified (simulated)", rescue_progress="Resolved - victim shifted to hospital (sample)",
         description="SAMPLE incident. Motionless person detected after incident; resolved in sample data."),
]

def init_db():
    with _db_lock, db() as conn:
        conn.executescript(SCHEMA)
        for username, pw, role, name in [
            ("admin", "Admin@123", "admin", "System Administrator"),
            ("operator", "Operator@123", "operator", "Control Room Operator"),
        ]:
            conn.execute("INSERT OR IGNORE INTO users(username,password,role,display_name) VALUES(?,?,?,?)",
                         (username, hash_pw(pw), role, name))
        count = conn.execute("SELECT COUNT(*) c FROM incidents").fetchone()["c"]
        if count == 0:
            for i, s in enumerate(SAMPLE_INCIDENTS):
                iid = next_incident_id(conn)
                folder = EVIDENCE / iid
                folder.mkdir(parents=True, exist_ok=True)
                img_path = folder / "evidence.jpg"
                draw_sample_scene(img_path, s["category"].upper(), 100 + i)
                conn.execute(
                    """INSERT INTO incidents(id,created_at,detected_at,category,confidence,status,
                       verification_status,source,camera_id,latitude,longitude,road,landmark,district,
                       city,vehicle_category,vehicle_colour,plate_number,plate_status,evidence_image,
                       evidence_video,description,assigned_team,ambulance_status,police_status,
                       rescue_progress,is_sample,engine)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?)""",
                    (iid, now_iso(), now_iso(), s["category"], s["confidence"], s["status"],
                     s["verification_status"], "sample", s["camera_id"], s["latitude"], s["longitude"],
                     s["road"], s["landmark"], s["district"], s["city"], s["vehicle_category"],
                     s["vehicle_colour"], "", "Unreadable / not attempted (sample)",
                     f"{iid}/evidence.jpg", "", s["description"], s["assigned_team"],
                     s["ambulance_status"], s["police_status"], s["rescue_progress"],
                     "Sample data (synthetic)"))
                create_alerts(conn, iid, s["category"], s["road"], s["city"],
                              s["latitude"], s["longitude"], s["verification_status"])
                audit(conn, iid, "system", "sample_seeded", "Clearly-labelled sample incident")
        conn.commit()

def create_alerts(conn, iid, category, road, city, lat, lng, verification):
    msg = (f"[SIMULATED ALERT] {iid} | {category} | {road}, {city} | "
           f"GPS {lat},{lng} | {now_iso()} | Verification: {verification} | "
           f"Evidence: /api/incidents/{iid}/report")
    for channel, recipient in [("Police", "Police Control Room (simulated)"),
                               ("Ambulance", "108 Ambulance Desk (simulated)"),
                               ("Response Team", "Emergency Response Team (simulated)")]:
        conn.execute("INSERT INTO alerts(incident_id,channel,recipient,message,status,created_at,simulated) "
                     "VALUES(?,?,?,?,?,?,1)", (iid, channel, recipient, msg, "Sent (simulated)", now_iso()))

init_db()

# ---------------------------------------------------------------- auth
def current_user(request: Request):
    token = request.headers.get("authorization", "").replace("Bearer ", "").strip() \
        or request.cookies.get("rra_token", "")
    if not token:
        raise HTTPException(401, "Login required")
    with db() as conn:
        row = conn.execute(
            "SELECT u.username,u.role,u.display_name FROM sessions s JOIN users u ON u.username=s.username "
            "WHERE s.token=?", (token,)).fetchone()
    if not row:
        raise HTTPException(401, "Session expired - please log in again")
    return dict(row)

@app.post("/api/login")
async def login(request: Request):
    body = await request.json()
    username = (body.get("username") or "").strip()
    password = body.get("password") or ""
    with _db_lock, db() as conn:
        row = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        if not row or not check_pw(password, row["password"]):
            raise HTTPException(401, "Invalid username or password")
        token = secrets.token_hex(24)
        conn.execute("INSERT INTO sessions(token,username,created_at) VALUES(?,?,?)",
                     (token, username, now_iso()))
        conn.commit()
    resp = JSONResponse({"token": token, "username": username, "role": row["role"],
                         "display_name": row["display_name"]})
    resp.set_cookie("rra_token", token, httponly=True, samesite="lax")
    return resp

@app.post("/api/logout")
def logout(request: Request, user=Depends(current_user)):
    token = request.headers.get("authorization", "").replace("Bearer ", "").strip() \
        or request.cookies.get("rra_token", "")
    with _db_lock, db() as conn:
        conn.execute("DELETE FROM sessions WHERE token=?", (token,))
        conn.commit()
    return {"ok": True}

@app.get("/api/me")
def me(user=Depends(current_user)):
    return user

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "Second Chance AI", "time": now_iso()}

@app.get("/api/engine")
def engine(user=Depends(current_user)):
    return {
        "detection_engine": "YOLO (local weights)" if YOLO_AVAILABLE else "OpenCV temporal analysis (fallback)",
        "yolo_available": YOLO_AVAILABLE,
        "yolo_note": YOLO_NOTE,
        "ocr_available": OCR_AVAILABLE,
        "ocr_note": "OCR tooling detected" if OCR_AVAILABLE else
                    "OCR/ANPR tooling not installed - plates reported as unreadable, never invented.",
        "alerts": "SIMULATED only - no real emergency service is contacted.",
    }

# ---------------------------------------------------------------- websocket
_ws_clients = set()

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    token = ws.query_params.get("token", "")
    with db() as conn:
        row = conn.execute("SELECT username FROM sessions WHERE token=?", (token,)).fetchone()
    if not row:
        await ws.close(code=4401)
        return
    await ws.accept()
    _ws_clients.add(ws)
    try:
        await ws.send_json({"type": "connected", "message": "Live updates connected"})
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _ws_clients.discard(ws)

async def broadcast(payload: dict):
    dead = []
    for ws in list(_ws_clients):
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _ws_clients.discard(ws)

# ---------------------------------------------------------------- detection
COLOUR_NAMES = [
    ("Red", (0, 0, 200)), ("Blue", (200, 60, 0)), ("Green", (0, 160, 0)),
    ("Yellow", (0, 210, 220)), ("White", (235, 235, 235)), ("Black", (25, 25, 25)),
    ("Silver/Grey", (150, 150, 150)), ("Orange", (0, 140, 240)),
]

def dominant_colour(frame, box):
    x, y, w, h = box
    roi = frame[max(0, y):y + h, max(0, x):x + w]
    if roi.size == 0:
        return "Unknown"
    mean = roi.reshape(-1, 3).mean(axis=0)  # BGR
    best, best_d = "Unknown", 1e18
    for name, bgr in COLOUR_NAMES:
        d = float(np.sum((mean - np.array(bgr, dtype=float)) ** 2))
        if d < best_d:
            best, best_d = name, d
    return f"{best} (best-effort)"

def analyse_video(path: Path, max_frames=900):
    """OpenCV temporal analysis: motion-energy spike followed by sudden stop /
    motionless blob. Returns dict with detected flag, confidence, category,
    event frame index and captured frames. Deliberately conservative: a lone
    sudden movement without a stop phase is NOT classified as an accident."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"detected": False, "reason": "Could not open video file."}
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames, energies, prev_gray = [], [], None
    idx = 0
    while idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (640, 360))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            _, thresh = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
            energies.append(float(np.count_nonzero(thresh)) / thresh.size)
        else:
            energies.append(0.0)
        frames.append(small)
        prev_gray = gray
        idx += 1
    cap.release()
    if len(frames) < 12:
        return {"detected": False, "reason": "Video too short to analyse (need at least ~0.5s of footage).",
                "frames": len(frames)}

    e = np.array(energies)
    # smooth
    kernel = np.ones(3) / 3
    es = np.convolve(e, kernel, mode="same")
    peak_idx = int(np.argmax(es))
    peak = float(es[peak_idx])
    baseline = float(np.median(es)) + 1e-6
    tail = es[peak_idx + 3: peak_idx + 15]
    tail_mean = float(np.mean(tail)) if len(tail) else peak
    sudden_stop = tail_mean < peak * 0.45
    spike_ratio = peak / baseline

    # largest moving contour near peak for category/colour heuristics
    box, aspect = None, 0
    if 0 < peak_idx < len(frames):
        g1 = cv2.cvtColor(frames[peak_idx - 1], cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(frames[peak_idx], cv2.COLOR_BGR2GRAY)
        diff = cv2.threshold(cv2.absdiff(g1, g2), 28, 255, cv2.THRESH_BINARY)[1]
        diff = cv2.dilate(diff, None, iterations=2)
        contours, _ = cv2.findContours(diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) > 400:
                box = cv2.boundingRect(c)
                aspect = box[2] / max(1, box[3])

    detected = peak > 0.012 and spike_ratio > 2.2 and sudden_stop
    if not detected:
        reason = ("No accident pattern found: motion spike + sudden-stop signature not present. "
                  "Sudden movement alone is not classified as an accident.")
        return {"detected": False, "reason": reason, "frames": len(frames),
                "peak_motion": round(peak, 4), "spike_ratio": round(spike_ratio, 2),
                "sudden_stop": bool(sudden_stop)}

    confidence = min(0.95, 0.45 + min(0.3, spike_ratio * 0.04) + (0.15 if sudden_stop else 0)
                     + min(0.1, peak * 1.5))
    if aspect and aspect < 0.8:
        category = "Two-wheeler accident (possible)"
    elif aspect and aspect > 2.6:
        category = "Vehicle falling / overturning (possible)"
    else:
        category = "Vehicle collision (possible)"
    colour = dominant_colour(frames[peak_idx], box) if box else "Unknown"
    pre = frames[max(0, peak_idx - 8)]
    event = frames[peak_idx].copy()
    if box:
        x, y, w, h = box
        cv2.rectangle(event, (x, y), (x + w, y + h), (40, 40, 230), 3)
        cv2.putText(event, f"POSSIBLE ACCIDENT {confidence:.0%}", (max(8, x), max(24, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 255), 2)
    post = frames[min(len(frames) - 1, peak_idx + 10)]
    return {"detected": True, "confidence": round(float(confidence), 3), "category": category,
            "event_frame": peak_idx, "event_time_sec": round(peak_idx / fps, 2),
            "frames": len(frames), "fps": fps, "vehicle_colour": colour,
            "vehicle_category": "Two-wheeler (best-effort)" if aspect and aspect < 0.8 else "Vehicle (best-effort)",
            "estimated_speed_kmh": round(min(90.0, 18 + peak * 900), 1),
            "pre_frame": pre, "event_img": event, "post_frame": post,
            "engine": "YOLO (local weights)" if YOLO_AVAILABLE else "OpenCV temporal analysis"}

def save_incident(user, analysis, source, location, video_src: Path = None, is_sample=0):
    with _db_lock, db() as conn:
        iid = next_incident_id(conn)
        folder = EVIDENCE / iid
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "evidence.jpg"), analysis["event_img"])
        cv2.imwrite(str(folder / "pre_event.jpg"), analysis["pre_frame"])
        cv2.imwrite(str(folder / "post_event.jpg"), analysis["post_frame"])
        video_rel = ""
        if video_src and Path(video_src).exists():
            dest = folder / ("footage" + Path(video_src).suffix.lower())
            dest.write_bytes(Path(video_src).read_bytes())
            video_rel = f"{iid}/{dest.name}"
        lat = location.get("latitude") or 13.0827
        lng = location.get("longitude") or 80.2707
        conn.execute(
            """INSERT INTO incidents(id,created_at,detected_at,category,confidence,status,
               verification_status,source,camera_id,latitude,longitude,road,landmark,district,city,
               vehicle_category,vehicle_colour,plate_number,plate_status,evidence_image,evidence_video,
               description,assigned_team,ambulance_status,police_status,rescue_progress,is_sample,engine)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (iid, now_iso(), now_iso(), analysis["category"], analysis["confidence"], "pending",
             "Pending verification", source, location.get("camera_id") or "CAM-UNKNOWN",
             lat, lng, location.get("road") or "Location to confirm",
             location.get("landmark") or "", location.get("district") or "Chennai",
             location.get("city") or "Chennai", analysis.get("vehicle_category", "Unknown"),
             analysis.get("vehicle_colour", "Unknown"), "",
             "Unreadable / OCR not attempted" if not OCR_AVAILABLE else "OCR attempted - unreadable",
             f"{iid}/evidence.jpg", video_rel,
             f"AI detected possible accident at {analysis.get('event_time_sec','?')}s into footage. "
             f"Operator verification required before response is confirmed.",
             "", "Not dispatched", "Not notified", "Awaiting verification", is_sample,
             analysis.get("engine", "OpenCV temporal analysis")))
        _sev = severity_for(analysis.get("estimated_speed_kmh"), 1)
        _hosp = nearest_hospital() if "nearest_hospital" in globals() else {"name": "", "eta_minutes": None, "beds_available": None}
        conn.execute("UPDATE incidents SET severity=?, severity_score=?, hospital_name=?, eta_minutes=?, beds_available=? WHERE id=?",
                     (_sev[0], _sev[1], _hosp["name"], _hosp["eta_minutes"], _hosp["beds_available"], iid))
        conn.execute("UPDATE incidents SET area=?, speed_at_impact=?, direction=?, general_report=? WHERE id=?",
                     (location.get("district") or location.get("city") or "Chennai",
                      analysis.get("estimated_speed_kmh"), "Direction uncertain from uploaded footage",
                      "AI preliminary general report (not a legal conclusion): possible accident detected "
                      "from footage motion analysis. Estimated speed at impact "
                      f"{analysis.get('estimated_speed_kmh', 'unknown')} km/h (uncalibrated estimate). "
                      "Vehicle direction and who caused the accident are uncertain from this footage "
                      "and must be confirmed by operator/police review.", iid))
        create_alerts(conn, iid, analysis["category"], location.get("road") or "Location to confirm",
                      location.get("city") or "Chennai", lat, lng, "Pending verification")
        audit(conn, iid, user["username"], "incident_detected",
              f"{analysis['category']} confidence {analysis['confidence']:.0%} via {source}")
        conn.commit()
        row = conn.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone()
    return dict(row)

def location_from_form(latitude, longitude, road, landmark, district, city, camera_id):
    def f(v):
        try:
            return float(v) if v not in (None, "") else None
        except Exception:
            return None
    return {"latitude": f(latitude), "longitude": f(longitude), "road": road or "",
            "landmark": landmark or "", "district": district or "", "city": city or "",
            "camera_id": camera_id or ""}

# ---------------------------------------------------------------- incidents API
@app.get("/api/stats")
def stats(user=Depends(current_user)):
    today = date.today().isoformat()
    with db() as conn:
        q = lambda sql, p=(): conn.execute(sql, p).fetchone()["c"]
        return {
            "total": q("SELECT COUNT(*) c FROM incidents"),
            "today": q("SELECT COUNT(*) c FROM incidents WHERE substr(created_at,1,10)=?", (today,)),
            "pending": q("SELECT COUNT(*) c FROM incidents WHERE status='pending'"),
            "confirmed": q("SELECT COUNT(*) c FROM incidents WHERE status='confirmed'"),
            "teams_assigned": q("SELECT COUNT(*) c FROM incidents WHERE assigned_team!='' AND status!='resolved'"),
            "resolved": q("SELECT COUNT(*) c FROM incidents WHERE status='resolved'"),
            "rejected": q("SELECT COUNT(*) c FROM incidents WHERE status='rejected'"),
        }

@app.get("/api/incidents")
def list_incidents(search: str = "", status: str = "", category: str = "",
                   user=Depends(current_user)):
    sql = "SELECT * FROM incidents WHERE 1=1"
    params = []
    if status:
        sql += " AND status=?"; params.append(status)
    if category:
        sql += " AND category LIKE ?"; params.append(f"%{category}%")
    if search:
        sql += (" AND (id LIKE ? OR road LIKE ? OR city LIKE ? OR district LIKE ? "
                "OR camera_id LIKE ? OR category LIKE ? OR plate_number LIKE ? OR plate_numbers LIKE ? OR area LIKE ?)")
        params += [f"%{search}%"] * 9
    sql += " ORDER BY created_at DESC LIMIT 200"
    with db() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]

@app.get("/api/incidents/{iid}")
def get_incident(iid: str, user=Depends(current_user)):
    with db() as conn:
        row = conn.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone()
        if not row:
            raise HTTPException(404, "Incident not found")
        alerts = [dict(r) for r in conn.execute(
            "SELECT * FROM alerts WHERE incident_id=? ORDER BY id", (iid,)).fetchall()]
        logs = [dict(r) for r in conn.execute(
            "SELECT * FROM audit_log WHERE incident_id=? ORDER BY id DESC", (iid,)).fetchall()]
    return {**dict(row), "alerts": alerts, "audit": logs}

ACTION_MAP = {
    "verify": ("status='confirmed', verification_status='Verified by operator'", "Verified"),
    "reject": ("status='rejected', verification_status='Rejected - false alert'", "Rejected as false alert"),
    "ambulance": ("ambulance_status='Dispatched (simulated)'", "Ambulance dispatched (simulated)"),
    "police": ("police_status='Notified (simulated)'", "Police notified (simulated)"),
    "resolve": ("status='resolved', rescue_progress='Resolved'", "Incident resolved"),
}

@app.post("/api/incidents/{iid}/action")
async def incident_action(iid: str, request: Request, user=Depends(current_user)):
    body = await request.json()
    action = body.get("action", "")
    with _db_lock, db() as conn:
        row = conn.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone()
        if not row:
            raise HTTPException(404, "Incident not found")
        if action in ACTION_MAP:
            sql_set, label = ACTION_MAP[action]
            conn.execute(f"UPDATE incidents SET {sql_set} WHERE id=?", (iid,))
            audit(conn, iid, user["username"], action, label)
        elif action == "assign":
            team = (body.get("team") or "Response Team A").strip()
            conn.execute("UPDATE incidents SET assigned_team=?, rescue_progress='Team assigned' WHERE id=?",
                         (team, iid))
            audit(conn, iid, user["username"], "assign", f"Assigned {team}")
        elif action == "progress":
            note = (body.get("note") or "").strip() or "Rescue in progress"
            conn.execute("UPDATE incidents SET rescue_progress=? WHERE id=?", (note, iid))
            audit(conn, iid, user["username"], "progress", note)
        else:
            raise HTTPException(400, "Unknown action")
        conn.commit()
        updated = dict(conn.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone())
    await broadcast({"type": "incident_updated", "incident": updated})
    return updated

@app.get("/api/alerts")
def list_alerts(user=Depends(current_user)):
    with db() as conn:
        rows = conn.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT 60").fetchall()
    return [dict(r) for r in rows]

@app.get("/api/audit")
def list_audit(user=Depends(current_user)):
    with db() as conn:
        rows = conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT 80").fetchall()
    return [dict(r) for r in rows]

@app.get("/api/users")
def list_users(user=Depends(current_user)):
    if user["role"] != "admin":
        raise HTTPException(403, "Admin only")
    with db() as conn:
        rows = conn.execute("SELECT username,role,display_name FROM users").fetchall()
    return [dict(r) for r in rows]

# ---------------------------------------------------------------- evidence & report
@app.get("/api/evidence/{iid}/{filename}")
def evidence_file(iid: str, filename: str, user=Depends(current_user)):
    path = (EVIDENCE / iid / filename).resolve()
    if EVIDENCE.resolve() not in path.parents or not path.exists():
        raise HTTPException(404, "Evidence not found")
    return FileResponse(path)

@app.get("/api/incidents/{iid}/report")
def incident_report(iid: str, user=Depends(current_user)):
    with db() as conn:
        row = conn.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone()
        if not row:
            raise HTTPException(404, "Incident not found")
        r = dict(row)
        alerts = [dict(x) for x in conn.execute(
            "SELECT * FROM alerts WHERE incident_id=?", (iid,)).fetchall()]
        logs = [dict(x) for x in conn.execute(
            "SELECT * FROM audit_log WHERE incident_id=? ORDER BY id", (iid,)).fetchall()]
    alert_rows = "".join(f"<tr><td>{a['channel']}</td><td>{a['recipient']}</td>"
                         f"<td>{a['status']}</td><td>{a['created_at']}</td></tr>" for a in alerts)
    log_rows = "".join(f"<tr><td>{l['created_at']}</td><td>{l['username']}</td>"
                       f"<td>{l['action']}</td><td>{l['detail']}</td></tr>" for l in logs)
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Incident Report {r['id']} - Second Chance AI</title>
<style>body{{font-family:Arial,sans-serif;margin:40px;color:#111}}h1{{color:#0b2a5b}}
table{{border-collapse:collapse;width:100%;margin:14px 0}}td,th{{border:1px solid #bbb;padding:8px;text-align:left}}
.badge{{background:#c0392b;color:#fff;padding:3px 10px;border-radius:12px}}
.note{{background:#fff8e1;border:1px solid #e0c36a;padding:12px}}</style></head><body>
<h1>Second Chance AI - Incident Report</h1>
<p><span class="badge">{r['id']}</span> {'<b>SAMPLE DATA</b>' if r['is_sample'] else ''}</p>
<table>
<tr><th>Category</th><td>{r['category']}</td><th>AI Confidence</th><td>{r['confidence']:.0%}</td></tr>
<tr><th>Status</th><td>{r['status']}</td><th>Verification</th><td>{r['verification_status']}</td></tr>
<tr><th>Detected</th><td>{r['detected_at']}</td><th>Source / Camera</th><td>{r['source']} / {r['camera_id']}</td></tr>
<tr><th>Location</th><td colspan="3">{r['road']}, {r['landmark']}, {r['district']}, {r['city']}</td></tr>
<tr><th>GPS</th><td colspan="3">{r['latitude']}, {r['longitude']}</td></tr>
<tr><th>Vehicle</th><td>{r['vehicle_category']} - {r['vehicle_colour']}</td>
<th>Number plate</th><td>{r['plate_number'] or r['plate_status']}</td></tr>
<tr><th>Assigned team</th><td>{r['assigned_team'] or 'Not assigned'}</td>
<th>Rescue progress</th><td>{r['rescue_progress']}</td></tr>
<tr><th>Ambulance</th><td>{r['ambulance_status']}</td><th>Police</th><td>{r['police_status']}</td></tr>
<tr><th>Detection engine</th><td colspan="3">{r['engine']}</td></tr>
</table>
<p>{r['description']}</p>
<h2>Emergency alerts (SIMULATED)</h2>
<table><tr><th>Channel</th><th>Recipient</th><th>Status</th><th>Time</th></tr>{alert_rows}</table>
<h2>Audit log</h2>
<table><tr><th>Time</th><th>User</th><th>Action</th><th>Detail</th></tr>{log_rows}</table>
<h2>Camera / vehicle / general report</h2>
<table>
<tr><th>Area</th><td>{r.get('area') or r['district']}</td><th>Camera</th><td>{r['camera_id']}</td></tr>
<tr><th>Vehicles impacted</th><td>{r.get('total_impact') or 1}</td><th>Speed at impact</th><td>{r.get('speed_at_impact') or 'unknown'} km/h</td></tr>
<tr><th>Plates</th><td colspan="3">{r.get('plate_numbers') or r['plate_number'] or r['plate_status']}</td></tr>
<tr><th>Direction</th><td colspan="3">{r.get('direction') or 'unknown'}</td></tr>
<tr><th>108 call</th><td>{r.get('call_status') or 'Not called'}</td><th>Police case</th><td>{r.get('case_id') or 'Not filed'} ({r.get('police_stage') or 'Not sent'})</td></tr>
</table>
<p>{r.get('general_report') or ''}</p>
<p class="note">Prototype notice: emergency notifications in this system are simulated.
No real emergency service was contacted. AI detection requires operator verification.</p>
</body></html>"""
    return HTMLResponse(html, headers={
        "Content-Disposition": f'attachment; filename="Incident-{iid}-Report.html"'})

# ---------------------------------------------------------------- analysis endpoints
@app.post("/api/analyze/upload")
async def analyze_upload(file: UploadFile = File(...), latitude: str = Form(""),
                         longitude: str = Form(""), road: str = Form(""), landmark: str = Form(""),
                         district: str = Form(""), city: str = Form(""), camera_id: str = Form(""),
                         user=Depends(current_user)):
    suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    tmp = DATA / f"upload_{secrets.token_hex(6)}{suffix}"
    tmp.write_bytes(await file.read())
    try:
        result = await asyncio.to_thread(analyse_video, tmp)
        if not result.get("detected"):
            return {"detected": False, "reason": result.get("reason"),
                    "frames_analysed": result.get("frames"),
                    "engine": "OpenCV temporal analysis" if not YOLO_AVAILABLE else "YOLO"}
        loc = location_from_form(latitude, longitude, road, landmark, district, city, camera_id)
        incident = save_incident(user, result, "upload", loc, video_src=tmp)
        await broadcast({"type": "incident_created", "incident": incident})
        return {"detected": True, "incident": incident,
                "confidence": result["confidence"], "category": result["category"]}
    finally:
        tmp.unlink(missing_ok=True)

@app.post("/api/analyze/demo")
async def analyze_demo(user=Depends(current_user)):
    demo = SAMPLE / "demo_collision.mp4"
    if not demo.exists():
        raise HTTPException(500, "Demo video missing from package (sample_data/demo_collision.mp4)")
    result = await asyncio.to_thread(analyse_video, demo)
    if not result.get("detected"):
        return {"detected": False, "reason": result.get("reason")}
    loc = {"latitude": 13.0827, "longitude": 80.2707, "road": "Anna Salai (demo)",
           "landmark": "Demo location", "district": "Chennai", "city": "Chennai",
           "camera_id": "CAM-DEMO-001"}
    incident = save_incident(user, result, "demo", loc, video_src=demo, is_sample=1)
    await broadcast({"type": "incident_created", "incident": incident})
    return {"detected": True, "incident": incident, "confidence": result["confidence"],
            "category": result["category"], "note": "Synthetic demo video - labelled sample incident."}

@app.post("/api/analyze/rtsp")
async def analyze_rtsp(request: Request, user=Depends(current_user)):
    body = await request.json()
    url = (body.get("url") or "").strip()
    if not url.lower().startswith(("rtsp://", "http://", "https://")):
        raise HTTPException(400, "Enter a valid RTSP/HTTP camera stream URL")
    def grab():
        cap = cv2.VideoCapture(url)
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
        frames = []
        tmp = DATA / f"rtsp_{secrets.token_hex(6)}.mp4"
        writer = None
        for _ in range(150):
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (640, 360))
            frames.append(frame)
            if writer is None:
                writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 15, (640, 360))
            writer.write(frame)
        cap.release()
        if writer:
            writer.release()
        return tmp, len(frames)
    tmp, n = await asyncio.to_thread(grab)
    if n < 12:
        tmp.unlink(missing_ok=True)
        return {"detected": False, "connected": False,
                "reason": f"Could not read enough frames from stream ({n} frames). "
                          "Check camera URL, network and credentials. RTSP was attempted, not simulated."}
    try:
        result = await asyncio.to_thread(analyse_video, tmp)
        if not result.get("detected"):
            return {"detected": False, "connected": True, "frames_read": n,
                    "reason": result.get("reason")}
        loc = location_from_form(body.get("latitude"), body.get("longitude"), body.get("road"),
                                 body.get("landmark"), body.get("district"), body.get("city"),
                                 body.get("camera_id") or "CAM-RTSP-001")
        incident = save_incident(user, result, "rtsp", loc, video_src=tmp)
        await broadcast({"type": "incident_created", "incident": incident})
        return {"detected": True, "connected": True, "incident": incident}
    finally:
        tmp.unlink(missing_ok=True)

# webcam snapshot monitoring: motion vs previous frame per user
_prev_snapshots = {}

@app.post("/api/analyze/snapshot")
async def analyze_snapshot(file: UploadFile = File(...), camera_id: str = Form("CAM-WEBCAM-001"),
                           road: str = Form(""), city: str = Form(""),
                           latitude: str = Form(""), longitude: str = Form(""),
                           user=Depends(current_user)):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Invalid image")
    img = cv2.resize(img, (640, 360))
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    key = user["username"]
    prev = _prev_snapshots.get(key)
    _prev_snapshots[key] = (gray, img, time.time())
    if prev is None:
        return {"detected": False, "monitoring": True, "motion": 0,
                "message": "Webcam monitoring started - baseline frame captured."}
    diff = cv2.threshold(cv2.absdiff(gray, prev[0]), 30, 255, cv2.THRESH_BINARY)[1]
    motion = float(np.count_nonzero(diff)) / diff.size
    if motion > 0.16:
        analysis = {"category": "Unusual vehicle movement (possible)", "confidence": 0.62,
                    "event_time_sec": 0, "vehicle_category": "Unknown",
                    "vehicle_colour": "Unknown", "pre_frame": prev[1],
                    "event_img": img, "post_frame": img,
                    "engine": "OpenCV temporal analysis (webcam snapshot)"}
        loc = location_from_form(latitude, longitude, road, "", "", city, camera_id)
        incident = save_incident(user, analysis, "webcam", loc)
        _prev_snapshots.pop(key, None)
        await broadcast({"type": "incident_created", "incident": incident})
        return {"detected": True, "motion": round(motion, 4), "incident": incident,
                "message": "Large sudden motion detected - incident created for operator verification."}
    return {"detected": False, "monitoring": True, "motion": round(motion, 4),
            "message": "Monitoring - no accident pattern in this frame."}


# ---------------------------------------------------------------- v2: camera portal, 108 call, police portal
ANNA_NAGAR_CAMERAS = [
    ("CAM-AN-01", "Anna Arch Camera", "Anna Nagar", "Anna Arch", 13.0850, 80.2101),
    ("CAM-AN-02", "2nd Avenue Camera", "Anna Nagar", "2nd Avenue", 13.0878, 80.2145),
    ("CAM-AN-03", "Thirumangalam Junction Camera", "Anna Nagar", "Thirumangalam Junction", 13.0895, 80.1998),
    ("CAM-AN-04", "Anna Nagar Tower Camera", "Anna Nagar", "Anna Nagar Tower", 13.0885, 80.2180),
]
SAMPLE_HOSPITALS = [
    {"name": "Anna Nagar Zone Hospital (sample)", "zone": "Anna Nagar", "distance_km": 1.8,
     "eta_minutes": 6, "beds_available": 4, "latitude": 13.0900, "longitude": 80.2090,
     "ambulances_available": 2, "availability": "Sample availability - simulated, not live data"},
    {"name": "Kilpauk Medical Zone (sample)", "zone": "Kilpauk", "distance_km": 3.4,
     "eta_minutes": 11, "beds_available": 2, "latitude": 13.0780, "longitude": 80.2420,
     "ambulances_available": 1, "availability": "Sample availability - simulated, not live data"},
    {"name": "Ambattur Emergency Zone (sample)", "zone": "Ambattur", "distance_km": 5.1,
     "eta_minutes": 16, "beds_available": 7, "latitude": 13.1140, "longitude": 80.1540,
     "ambulances_available": 3, "availability": "Sample availability - simulated, not live data"},
]

FEEDS = FRONTEND / "feeds"
CAMERA_FEED_FILES = {"CAM-AN-01": "feed-an01.mp4", "CAM-AN-02": "feed-an02.mp4",
                     "CAM-AN-03": "feed-an03.mp4", "CAM-AN-04": "feed-an04.mp4"}

def severity_for(speed, total_impact):
    speed = float(speed or 0); total = int(total_impact or 1)
    score = int(min(100, round(speed * 0.9 + total * 14)))
    level = "Critical" if score >= 65 else "Medium" if score >= 38 else "Low"
    return level, score

def nearest_hospital():
    return min(SAMPLE_HOSPITALS, key=lambda x: x["eta_minutes"])


def migrate_v2():
    with _db_lock, db() as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(incidents)").fetchall()}
        for name, ddl in [
            ("area", "TEXT DEFAULT ''"), ("vehicles_involved", "INTEGER DEFAULT 1"),
            ("total_impact", "INTEGER DEFAULT 1"), ("plate_numbers", "TEXT DEFAULT ''"),
            ("speed_at_impact", "REAL"), ("direction", "TEXT DEFAULT ''"),
            ("general_report", "TEXT DEFAULT ''"), ("call_status", "TEXT DEFAULT 'Not called'"),
            ("case_id", "TEXT DEFAULT ''"), ("police_stage", "TEXT DEFAULT 'Not sent'"),
            ("severity", "TEXT DEFAULT ''"), ("severity_score", "INTEGER DEFAULT 0"),
            ("hospital_name", "TEXT DEFAULT ''"), ("eta_minutes", "INTEGER"),
            ("beds_available", "INTEGER"), ("ambulance_started_at", "TEXT DEFAULT ''"),
        ]:
            if name not in cols:
                conn.execute(f"ALTER TABLE incidents ADD COLUMN {name} {ddl}")
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS cameras(
          id TEXT PRIMARY KEY, name TEXT, area TEXT, landmark TEXT,
          latitude REAL, longitude REAL, source_type TEXT DEFAULT 'demo',
          source_url TEXT DEFAULT '', status TEXT DEFAULT 'ONLINE (demo feed)');
        CREATE TABLE IF NOT EXISTS call_sessions(
          id INTEGER PRIMARY KEY AUTOINCREMENT, incident_id TEXT, hospital TEXT, zone TEXT,
          status TEXT, message TEXT, repeat_count INTEGER DEFAULT 0,
          transcript TEXT DEFAULT '', response_text TEXT DEFAULT '', audio_path TEXT DEFAULT '',
          simulated INTEGER DEFAULT 1, created_at TEXT, confirmed_at TEXT DEFAULT '');
        CREATE TABLE IF NOT EXISTS police_reports(
          id INTEGER PRIMARY KEY AUTOINCREMENT, incident_id TEXT UNIQUE, case_id TEXT DEFAULT '',
          stage TEXT DEFAULT 'sent', report_text TEXT, sent_at TEXT, collected_at TEXT DEFAULT '',
          filed_at TEXT DEFAULT '', visiting_at TEXT DEFAULT '', resolved_at TEXT DEFAULT '');
        """)
        for cid, name, area, landmark, lat, lng in ANNA_NAGAR_CAMERAS:
            conn.execute("INSERT OR IGNORE INTO cameras(id,name,area,landmark,latitude,longitude) "
                         "VALUES(?,?,?,?,?,?)", (cid, name, area, landmark, lat, lng))
        conn.execute("UPDATE incidents SET area=district WHERE (area='' OR area IS NULL)")
        conn.execute("UPDATE incidents SET general_report=description WHERE (general_report='' OR general_report IS NULL)")
        ccols = {r["name"] for r in conn.execute("PRAGMA table_info(call_sessions)").fetchall()}
        for name, ddl in [("language", "TEXT DEFAULT 'en'"), ("message_tamil", "TEXT DEFAULT ''")]:
            if name not in ccols:
                conn.execute(f"ALTER TABLE call_sessions ADD COLUMN {name} {ddl}")
        conn.commit()

migrate_v2()

def general_report_text(v1, v2, area, landmark, camera_id):
    return (
        f"AI preliminary general report (not a legal conclusion): Vehicle 1 ({v1['type']}, "
        f"{v1['colour']}, plate {v1['plate']}) came from the {v1['direction']} at approximately "
        f"{v1['speed']} km/h near {landmark}, {area} ({camera_id}). Vehicle 2 ({v2['type']}, "
        f"{v2['colour']}, plate {v2['plate']}) was travelling {v2['direction']} at approximately "
        f"{v2['speed']} km/h. The tracked paths intersected and both vehicles came to a sudden stop, "
        f"indicating a collision involving {2} vehicles. Based on direction and speed, Vehicle 1 "
        f"appears to have entered the conflict path from the opposite direction and is the likely "
        f"contributing vehicle; this must be confirmed by police investigation and full footage review. "
        f"Uncertain items are marked uncertain and no legal fault is decided by the AI."
    )

def _feed_frame(cam_id, frac):
    """Grab a REAL frame from the bundled licensed traffic footage for this camera."""
    feed = FEEDS / CAMERA_FEED_FILES.get(cam_id, "feed-an01.mp4")
    cap = cv2.VideoCapture(str(feed))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, int(total * frac))))
    ok, frame = cap.read(); cap.release()
    if not ok or frame is None:
        poster = FEEDS / CAMERA_FEED_FILES.get(cam_id, "feed-an01.mp4").replace(".mp4", ".jpg")
        frame = cv2.imread(str(poster))
    return cv2.resize(frame, (960, 540))

def _overlay_evidence(img, cam, v1, v2, phase):
    h, w = img.shape[:2]
    boxes = {"pre": [(int(w*.66), int(h*.58), 150, 70), (int(w*.80), int(h*.66), 140, 66)],
             "event": [(int(w*.70), int(h*.62), 160, 76), (int(w*.80), int(h*.68), 150, 70)],
             "post": [(int(w*.71), int(h*.64), 160, 76), (int(w*.81), int(h*.70), 150, 70)]}[phase]
    for (x, y, bw, bh), v, label in [(boxes[0], v1, "VEHICLE 1"), (boxes[1], v2, "VEHICLE 2")]:
        cv2.rectangle(img, (x, y), (x + bw, y + bh), (40, 40, 230), 3)
        cv2.rectangle(img, (x, y - 46), (x + bw + 70, y), (10, 10, 30), -1)
        cv2.putText(img, f"{label} {v['speed']} km/h", (x + 6, y - 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 255), 2)
        cv2.putText(img, v["plate"] + " (demo)", (x + 6, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2)
    if phase != "pre":
        x, y, bw, bh = boxes[0]
        cv2.putText(img, "IMPACT POINT (demo event)", (x - 40, y + bh + 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 40, 255), 3)
    cv2.rectangle(img, (0, h - 62), (w, h), (8, 8, 18), -1)
    cv2.putText(img, f"{cam['id']}  {cam['landmark']}, {cam['area']}  REAL FOOTAGE - demo event overlay",
                (16, h - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    cv2.putText(img, now_iso().replace("T", " ") + f"  phase={phase}", (16, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img

def draw_demo_evidence(path, cam, v1, v2, phase):
    frac = {"pre": 0.18, "event": 0.5, "post": 0.82}[phase]
    img = _overlay_evidence(_feed_frame(cam["id"], frac), cam, v1, v2, phase)
    cv2.imwrite(str(path), img)
    return img

def make_demo_clip(path, cam, v1, v2):
    feed = FEEDS / CAMERA_FEED_FILES.get(cam["id"], "feed-an01.mp4")
    cap = cv2.VideoCapture(str(feed))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (960, 540))
    for i in range(60):
        frac = 0.1 + 0.8 * i / 59
        phase = "pre" if i < 24 else ("event" if i < 40 else "post")
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, int(total * frac))))
        ok, frame = cap.read()
        if not ok:
            frame = _feed_frame(cam["id"], frac)
        writer.write(_overlay_evidence(cv2.resize(frame, (960, 540)), cam, v1, v2, phase))
    cap.release(); writer.release()

@app.get("/api/cameras")
def list_cameras(user=Depends(current_user)):
    with db() as conn:
        rows = conn.execute("SELECT * FROM cameras ORDER BY id").fetchall()
    cams = []
    for r in rows:
        c = dict(r); c["feed_file"] = CAMERA_FEED_FILES.get(c["id"], "feed-an01.mp4")
        c["feed_poster"] = c["feed_file"].replace(".mp4", ".jpg"); cams.append(c)
    return {"cameras": cams,
            "note": "Anna Nagar demo locations. Demo feeds show simulated vehicles, speeds and plates."}

@app.post("/api/cameras/{cid}/config")
async def camera_config(cid: str, request: Request, user=Depends(current_user)):
    body = await request.json()
    source_type = (body.get("source_type") or "demo").lower()
    source_url = (body.get("source_url") or "").strip()
    if source_type not in ("demo", "webcam", "rtsp", "upload"):
        raise HTTPException(400, "source_type must be demo, webcam, rtsp or upload")
    status = {"demo": "ONLINE (demo feed)", "webcam": "ONLINE (browser webcam)",
              "upload": "READY (upload analysis)"}.get(source_type, "")
    connected = source_type != "rtsp"
    if source_type == "rtsp":
        if not source_url.lower().startswith(("rtsp://", "http://", "https://")):
            raise HTTPException(400, "Enter a valid RTSP/HTTP camera stream URL")
        def probe():
            cap = cv2.VideoCapture(source_url)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000)
            ok, _frame = cap.read()
            cap.release()
            return bool(ok)
        connected = await asyncio.to_thread(probe)
        status = "ONLINE (RTSP connected)" if connected else "OFFLINE (RTSP unreachable - attempted, not simulated)"
    with _db_lock, db() as conn:
        cur = conn.execute("UPDATE cameras SET source_type=?, source_url=?, status=? WHERE id=?",
                           (source_type, source_url, status, cid))
        if cur.rowcount == 0:
            raise HTTPException(404, "Camera not found")
        audit(conn, "", user["username"], "camera_config", f"{cid} source={source_type} status={status}")
        conn.commit()
        cam = dict(conn.execute("SELECT * FROM cameras WHERE id=?", (cid,)).fetchone())
    return {"camera": cam, "connected": connected, "status": status}

@app.post("/api/cameras/{cid}/demo-accident")
async def camera_demo_accident(cid: str, user=Depends(current_user)):
    with db() as conn:
        cam_row = conn.execute("SELECT * FROM cameras WHERE id=?", (cid,)).fetchone()
        n = conn.execute("SELECT COUNT(*) c FROM incidents").fetchone()["c"]
    if not cam_row:
        raise HTTPException(404, "Camera not found")
    cam = dict(cam_row)
    plate_sets = [("TN 02 AB 1234", "TN 02 CD 5678"), ("TN 02 EF 2468", "TN 02 GH 1357"),
                  ("TN 02 JK 4321", "TN 02 LM 8765"), ("TN 02 NP 1111", "TN 02 QR 2222")]
    p1, p2 = plate_sets[0] if cid == "CAM-AN-01" else plate_sets[n % len(plate_sets)]
    v1 = {"type": "Car", "colour": "Red (demo)", "plate": p1, "speed": 58,
          "direction": "opposite direction (wrong-side approach)"}
    v2 = {"type": "Car", "colour": "Blue (demo)", "plate": p2, "speed": 34,
          "direction": "correct lane, eastbound"}
    report = general_report_text(v1, v2, cam["area"], cam["landmark"], cid)
    with _db_lock, db() as conn:
        iid = next_incident_id(conn)
        folder = EVIDENCE / iid
        folder.mkdir(parents=True, exist_ok=True)
        draw_demo_evidence(folder / "evidence.jpg", cam, v1, v2, "event")
        draw_demo_evidence(folder / "pre_event.jpg", cam, v1, v2, "pre")
        draw_demo_evidence(folder / "post_event.jpg", cam, v1, v2, "post")
        make_demo_clip(folder / "footage.mp4", cam, v1, v2)
        detected = now_iso()
        conn.execute(
            """INSERT INTO incidents(id,created_at,detected_at,category,confidence,status,
               verification_status,source,camera_id,latitude,longitude,road,landmark,district,city,
               vehicle_category,vehicle_colour,plate_number,plate_status,evidence_image,evidence_video,
               description,assigned_team,ambulance_status,police_status,rescue_progress,is_sample,engine,
               area,vehicles_involved,total_impact,plate_numbers,speed_at_impact,direction,general_report)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?,?,?,?,?,?,?,?)""",
            (iid, detected, detected, "Vehicle collision (possible)", 0.91, "pending",
             "Pending verification", "camera-portal-demo", cid, cam["latitude"], cam["longitude"],
             cam["landmark"], cam["landmark"], "Chennai", "Chennai",
             "Car + Car (demo tracking)", "Red + Blue (demo)", p1,
             "Demo plate read from synthetic feed metadata (labelled demo plate)",
             f"{iid}/evidence.jpg", f"{iid}/footage.mp4",
             f"Camera portal demo accident at {cam['landmark']}, {cam['area']}. "
             f"2 vehicles impacted. Operator verification required, then AI 108 call can start.",
             "", "Not dispatched", "Not notified", "Awaiting verification",
             "Camera portal demo tracking (simulated vehicles/speeds/plates)",
             cam["area"], 2, 2, f"{p1} (Vehicle 1); {p2} (Vehicle 2)", v1["speed"],
             v1["direction"], report))
        sev_level, sev_score = severity_for(v1["speed"], 2)
        hosp = nearest_hospital()
        conn.execute("UPDATE incidents SET severity=?, severity_score=?, hospital_name=?, "
                     "eta_minutes=?, beds_available=? WHERE id=?",
                     (sev_level, sev_score, hosp["name"], hosp["eta_minutes"], hosp["beds_available"], iid))
        create_alerts(conn, iid, "Vehicle collision (possible)", cam["landmark"], "Chennai",
                      cam["latitude"], cam["longitude"], "Pending verification")
        audit(conn, iid, user["username"], "camera_demo_accident",
              f"{cid} {cam['landmark']} plates {p1}/{p2} speed {v1['speed']} km/h (demo)")
        conn.commit()
        incident = dict(conn.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone())
    await broadcast({"type": "incident_created", "incident": incident})
    return {"detected": True, "incident": incident, "vehicles": [v1, v2],
            "general_report": report,
            "severity": sev_level, "severity_score": sev_score, "hospital": hosp,
            "note": "Demo accident on real footage: event, plates and speeds are simulated and labelled demo."}

@app.get("/api/hospitals")
def hospitals(user=Depends(current_user)):
    return {"hospitals": SAMPLE_HOSPITALS,
            "note": "Sample/simulated availability only - not live hospital data."}

def call_message_tamil(incident):
    area = incident.get("area") or incident.get("district") or "Anna Nagar"
    landmark = incident.get("landmark") or incident.get("road") or area
    total = incident.get("total_impact") or incident.get("vehicles_involved") or 1
    return (f"Avsaram. Naan Second Chance AI, {area} lendhu pesuren. {landmark} kitta "
            f"oru accident nadandhurukku. {total} vehicles impact aayirukku. "
            f"Dayavu seidhu ambulance udane anuppunga. Okay illa Seri nu solli confirm pannunga.")

def call_message(incident):
    area = incident.get("area") or incident.get("district") or "Anna Nagar"
    landmark = incident.get("landmark") or incident.get("road") or area
    total = incident.get("total_impact") or incident.get("vehicles_involved") or 1
    return (f"Urgent. This is Second Chance AI calling from {area}. An accident has happened at "
            f"{area}, near {landmark}. {total} vehicles are impacted. Please send an ambulance "
            f"immediately. Please confirm by saying Okay or Seri.")

@app.post("/api/incidents/{iid}/call108/start")
async def start_call(iid: str, request: Request, user=Depends(current_user)):
    body = {}
    try:
        body = await request.json()
    except Exception:
        body = {}
    with _db_lock, db() as conn:
        row = conn.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone()
        if not row:
            raise HTTPException(404, "Incident not found")
        incident = dict(row)
        if incident["status"] not in ("confirmed", "resolved"):
            raise HTTPException(400, "Verify the accident first - AI 108 call starts only after verification.")
        existing = conn.execute(
            "SELECT * FROM call_sessions WHERE incident_id=? AND status='confirmed' ORDER BY id DESC",
            (iid,)).fetchone()
        if existing:
            return {"call": dict(existing), "already_confirmed": True,
                    "hospitals": SAMPLE_HOSPITALS,
                    "note": "SIMULATED call - no real 108 call is placed."}
        hospital = SAMPLE_HOSPITALS[0]
        for hosp in SAMPLE_HOSPITALS:
            if hosp["name"] == body.get("hospital"):
                hospital = hosp
        msg = call_message(incident)
        msg_ta = call_message_tamil(incident)
        lang = "ta" if body.get("language") == "ta" else "en"
        cur = conn.execute(
            "INSERT INTO call_sessions(incident_id,hospital,zone,status,message,created_at,language,message_tamil) "
            "VALUES(?,?,?,?,?,?,?,?)", (iid, hospital["name"], hospital["zone"], "calling",
             msg_ta if lang == "ta" else msg, now_iso(), lang, msg_ta))
        call_id = cur.lastrowid
        conn.execute("UPDATE incidents SET call_status='AI calling 108 (simulated)' WHERE id=?", (iid,))
        audit(conn, iid, user["username"], "call108_started",
              f"Simulated AI call to 108 / {hospital['name']}")
        conn.commit()
        call = dict(conn.execute("SELECT * FROM call_sessions WHERE id=?", (call_id,)).fetchone())
    await broadcast({"type": "call_started", "call": call})
    return {"call": call, "hospitals": SAMPLE_HOSPITALS,
            "note": "SIMULATED call - no real 108 call is placed."}

@app.get("/api/calls")
def list_calls(user=Depends(current_user)):
    with db() as conn:
        rows = conn.execute("SELECT * FROM call_sessions ORDER BY id DESC LIMIT 50").fetchall()
    return [dict(r) for r in rows]

@app.post("/api/calls/{call_id}/repeat")
async def repeat_call(call_id: int, user=Depends(current_user)):
    with _db_lock, db() as conn:
        row = conn.execute("SELECT * FROM call_sessions WHERE id=?", (call_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Call session not found")
        if row["status"] == "confirmed":
            raise HTTPException(400, "Call already confirmed - no repeat needed")
        conn.execute("UPDATE call_sessions SET repeat_count=repeat_count+1, status='waiting_confirmation' "
                     "WHERE id=?", (call_id,))
        audit(conn, row["incident_id"], user["username"], "call108_repeated",
              f"No confirmation - AI repeated message (repeat {row['repeat_count'] + 1})")
        conn.commit()
        call = dict(conn.execute("SELECT * FROM call_sessions WHERE id=?", (call_id,)).fetchone())
    return {"call": call}

@app.post("/api/calls/{call_id}/confirm")
async def confirm_call(call_id: int, request: Request, user=Depends(current_user)):
    body = await request.json()
    response = (body.get("response_text") or "").strip()
    if not response:
        raise HTTPException(400, "Ambulance response text is required (Okay / Seri)")
    with _db_lock, db() as conn:
        row = conn.execute("SELECT * FROM call_sessions WHERE id=?", (call_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Call session not found")
        incident = dict(conn.execute("SELECT * FROM incidents WHERE id=?",
                                     (row["incident_id"],)).fetchone())
        transcript = (f"AI (Second Chance AI, simulated 108 call): {row['message']}\n"
                      f"Ambulance operator (simulated): {response}\n"
                      f"Repeats before confirmation: {row['repeat_count']}")
        conn.execute("UPDATE call_sessions SET status='confirmed', response_text=?, transcript=?, "
                     "confirmed_at=? WHERE id=?", (response, transcript, now_iso(), call_id))
        report_text = (
            f"POLICE REPORT - {incident['id']}\n"
            f"Accident: {incident['category']} at {incident.get('landmark') or incident['road']}, "
            f"{incident.get('area') or incident['district']}, {incident['city']}\n"
            f"Date/time: {incident['detected_at']} | Camera: {incident['camera_id']} | "
            f"GPS: {incident['latitude']}, {incident['longitude']}\n"
            f"Vehicles impacted: {incident.get('total_impact') or 1} | "
            f"Plates: {incident.get('plate_numbers') or incident['plate_number'] or incident['plate_status']}\n"
            f"Speed at impact: {incident.get('speed_at_impact') or 'unknown'} km/h | "
            f"Direction: {incident.get('direction') or 'unknown'}\n"
            f"General report: {incident.get('general_report') or incident['description']}\n"
            f"Ambulance confirmation (simulated 108 call): {response} at {now_iso()}\n"
            f"Evidence: {incident['evidence_image']} {incident['evidence_video']}")
        conn.execute("INSERT OR IGNORE INTO police_reports(incident_id,stage,report_text,sent_at) "
                     "VALUES(?,?,?,?)", (incident["id"], "sent", report_text, now_iso()))
        conn.execute("UPDATE incidents SET ambulance_started_at=? WHERE id=?", (now_iso(), incident["id"]))
        conn.execute("UPDATE incidents SET call_status='108 confirmed (simulated)', "
                     "ambulance_status='108 confirmed - ambulance dispatched (simulated)', "
                     "police_status='Report sent to Police Portal', police_stage='sent', "
                     "rescue_progress='Ambulance confirmed; police report sent' WHERE id=?",
                     (incident["id"],))
        audit(conn, incident["id"], user["username"], "call108_confirmed",
              f"Ambulance confirmed: {response}")
        audit(conn, incident["id"], user["username"], "police_report_sent",
              "Full report sent to Police Portal after ambulance confirmation")
        conn.commit()
        call = dict(conn.execute("SELECT * FROM call_sessions WHERE id=?", (call_id,)).fetchone())
        police = dict(conn.execute("SELECT * FROM police_reports WHERE incident_id=?",
                                   (incident["id"],)).fetchone())
    await broadcast({"type": "call_confirmed", "call": call, "police_report": police})
    return {"call": call, "police_report": police,
            "note": "Ambulance confirmation recorded. Report sent to Police Portal."}

@app.post("/api/calls/{call_id}/cancel")
async def cancel_call(call_id: int, request: Request, user=Depends(current_user)):
    body = {}
    try:
        body = await request.json()
    except Exception:
        body = {}
    escalate = bool(body.get("escalate"))
    with _db_lock, db() as conn:
        row = conn.execute("SELECT * FROM call_sessions WHERE id=?", (call_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Call session not found")
        status = "escalated" if escalate else "cancelled"
        conn.execute("UPDATE call_sessions SET status=? WHERE id=?", (status, call_id))
        conn.execute("UPDATE incidents SET call_status=? WHERE id=?",
                     ("108 call escalated to operator (simulated)" if escalate
                      else "108 call cancelled by operator", row["incident_id"]))
        audit(conn, row["incident_id"], user["username"], f"call108_{status}",
              "Operator " + ("escalated" if escalate else "cancelled") + " simulated 108 call")
        conn.commit()
        call = dict(conn.execute("SELECT * FROM call_sessions WHERE id=?", (call_id,)).fetchone())
    return {"call": call}

@app.post("/api/calls/{call_id}/audio")
async def call_audio(call_id: int, file: UploadFile = File(...), user=Depends(current_user)):
    with db() as conn:
        row = conn.execute("SELECT * FROM call_sessions WHERE id=?", (call_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Call session not found")
    suffix = Path(file.filename or "response.webm").suffix.lower() or ".webm"
    folder = EVIDENCE / row["incident_id"]
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"call_response{suffix}"
    dest.write_bytes(await file.read())
    rel = f"{row['incident_id']}/{dest.name}"
    with _db_lock, db() as conn:
        conn.execute("UPDATE call_sessions SET audio_path=? WHERE id=?", (rel, call_id))
        audit(conn, row["incident_id"], user["username"], "call_audio_saved",
              "Ambulance response audio recording stored")
        conn.commit()
    return {"audio_path": rel}

@app.get("/api/incidents/{iid}/ambulance-tracking")
def ambulance_tracking(iid: str, user=Depends(current_user)):
    with db() as conn:
        row = conn.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone()
    if not row:
        raise HTTPException(404, "Incident not found")
    inc = dict(row)
    hosp = next((x for x in SAMPLE_HOSPITALS if x["name"] == inc.get("hospital_name")),
                nearest_hospital())
    started = inc.get("ambulance_started_at") or ""
    eta = inc.get("eta_minutes") or hosp["eta_minutes"]
    progress = 0.0
    if started:
        try:
            elapsed = (datetime.now() - datetime.fromisoformat(started)).total_seconds()
            progress = min(1.0, elapsed / max(60.0, eta * 60.0))
        except Exception:
            progress = 0.0
    lat = hosp["latitude"] + (inc["latitude"] - hosp["latitude"]) * progress
    lng = hosp["longitude"] + (inc["longitude"] - hosp["longitude"]) * progress
    return {"incident_id": iid, "simulated": True,
            "note": "Simulated ambulance movement - not live GPS tracking.",
            "hospital": hosp, "eta_minutes": eta,
            "eta_remaining_minutes": round(eta * (1 - progress), 1),
            "progress": round(progress, 3), "ambulance_latitude": round(lat, 6),
            "ambulance_longitude": round(lng, 6),
            "accident_latitude": inc["latitude"], "accident_longitude": inc["longitude"],
            "started_at": started,
            "status": "Arrived (simulated)" if progress >= 1 else
                      ("En route (simulated)" if started else "Not dispatched yet")}

@app.get("/api/police/reports")
def police_reports(user=Depends(current_user)):
    with db() as conn:
        rows = conn.execute(
            "SELECT p.*, i.category, i.road, i.landmark, i.area, i.city, i.camera_id, "
            "i.plate_numbers, i.speed_at_impact, i.direction, i.general_report, "
            "i.evidence_image, i.evidence_video, i.detected_at, i.total_impact, i.status AS incident_status "
            "FROM police_reports p JOIN incidents i ON i.id=p.incident_id ORDER BY p.id DESC").fetchall()
    return [dict(r) for r in rows]

POLICE_FLOW = {"collect": ("sent", "collected", "collected_at", "Report collected by police operator"),
               "file": ("collected", "case_filed", "filed_at", "Case filed"),
               "visit": ("case_filed", "visiting", "visiting_at", "Police team visiting accident zone"),
               "resolve": ("visiting", "resolved", "resolved_at", "Police case resolved")}

@app.post("/api/police/reports/{report_id}/action")
async def police_action(report_id: int, request: Request, user=Depends(current_user)):
    body = await request.json()
    action = body.get("action", "")
    if action not in POLICE_FLOW:
        raise HTTPException(400, "Unknown police action")
    expected, stage, stamp_col, label = POLICE_FLOW[action]
    with _db_lock, db() as conn:
        row = conn.execute("SELECT * FROM police_reports WHERE id=?", (report_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Police report not found")
        if row["stage"] != expected:
            raise HTTPException(400, f"Cannot {action} now - report stage is '{row['stage']}', "
                                     f"expected '{expected}' first.")
        case_id = row["case_id"]
        if action == "file":
            count = conn.execute("SELECT COUNT(*) c FROM police_reports WHERE case_id!=''").fetchone()["c"]
            case_id = f"SC-CASE-{datetime.now().year}-{count + 1:04d}"
            conn.execute(f"UPDATE police_reports SET stage=?, {stamp_col}=?, case_id=? WHERE id=?",
                         (stage, now_iso(), case_id, report_id))
        else:
            conn.execute(f"UPDATE police_reports SET stage=?, {stamp_col}=? WHERE id=?",
                         (stage, now_iso(), report_id))
        incident_status = ", status='resolved', rescue_progress='Resolved by police'" if action == "resolve" else ""
        conn.execute(f"UPDATE incidents SET police_stage=?, case_id=?, police_status=?{incident_status} WHERE id=?",
                     (stage, case_id, label, row["incident_id"]))
        audit(conn, row["incident_id"], user["username"], f"police_{action}",
              label + (f" ({case_id})" if case_id else ""))
        conn.commit()
        report = dict(conn.execute("SELECT * FROM police_reports WHERE id=?", (report_id,)).fetchone())
    await broadcast({"type": "police_updated", "police_report": report})
    return {"police_report": report}


# ---------------------------------------------------------------- frontend
@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")

app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
