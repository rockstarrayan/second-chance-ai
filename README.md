# Second Chance AI

### AI-Powered Crash Detection & Emergency Response System

**Presented by Raihan Ahmed Hussain R — RI TECH PARK**
🌐 https://ritechpark.netlify.app

> *When a crash victim lies on the road, waiting for help that may never come —
> our camera sees them, and calls for them.*
> **Because every life deserves a second chance.**

Second Chance AI watches road camera footage, detects possible accidents with
AI computer vision, captures video evidence automatically, records the exact
incident details, speaks to the ambulance service, and sends the full report
to the police — so help starts moving even when the victim cannot call.

Built for **Road Safety Hackathon 2027 (IIT Madras CoERS) — Theme 03:
Emergency Care that Saves Crash Victims**.

📊 Pitch deck: [`docs/Second-Chance-AI-Pitch-Deck.pdf`](docs/Second-Chance-AI-Pitch-Deck.pdf)

> **Prototype safety notice:** The AI 108 call and all emergency alerts are
> **simulated demo flows**. This system never calls real 108, police,
> ambulance or hospital services. AI detections always require operator
> verification. Demo events, plates, speeds and hospital availability are
> labelled demo/simulated. Camera demo feeds use **real road footage**
> (licensed stock, credited below) — not 3D/Blender imagery.

---

## The Problem

After a serious crash, the victim may be unconscious or unable to call for
help. Every minute lost in the **golden hour** reduces the chance of
survival — crash severity in India reached **36.3 deaths per 100 accidents
(2024)**. Today, rescue depends on a bystander noticing, calling, and
explaining the location correctly.

**Second Chance AI makes the camera the first responder.**

## How It Works

```
CCTV / Webcam / Upload / RTSP
        │
        ▼
AI accident detection (OpenCV temporal analysis, optional YOLO)
        │
        ▼
Evidence captured — date, time, area, camera no., GPS, vehicle, plate, speed
        │
        ▼
AI general report — what happened, likely cause, severity score
        │
        ▼
Operator verifies ──► AI 108 demo call (Tamil + English voice)
        │                  repeats every 12s until "Okay" / "Seri"
        ▼
Ambulance confirms ──► nearest hospital + ETA, ambulance live tracking
        │
        ▼
Police Portal — collect report → file case → visit zone → resolve
```

## Features

- **Camera Portal** — 4 Anna Nagar demo cameras (CAM-AN-01 Anna Arch,
  CAM-AN-02 2nd Avenue, CAM-AN-03 Thirumangalam Junction, CAM-AN-04 Anna
  Nagar Tower) with real traffic footage, live timestamps and
  speed/direction/plate overlays; per-camera Demo / Webcam / RTSP / Upload
  source config with honest connect status.
- **AI detection** — OpenCV temporal analysis (motion spike → sudden stop)
  with confidence score and mandatory operator verification; optional YOLO
  only when `ultralytics` + local weights are present, otherwise the OpenCV
  fallback is clearly labelled.
- **Automatic evidence** — before/event/after frames, footage, incident ID,
  date/time, area, camera number, GPS, vehicle type/colour, plate, speed,
  direction and total vehicles impacted, all stored in SQLite.
- **AI general report** — preliminary narrative including likely cause
  (e.g. "Vehicle 1 came from the opposite direction"), clearly marked as
  not a legal conclusion, with a **Severity Score** (Low/Medium/Critical)
  and **Golden Hour Timer**.
- **AI 108 demo call** — simulated call screen; the AI speaks in Tamil or
  English: *"Urgent. This is Second Chance AI calling from Anna Nagar. An
  accident has happened… Please confirm — 'Okay' in English, or 'Seri' in
  Tamil."* It **repeats every 12 seconds** until the ambulance driver
  confirms; the reply transcript (and optional audio) is stored.
- **Nearest hospital + ETA** and **ambulance live tracking** after
  confirmation (simulated sample data, labelled).
- **Police Portal** — the report arrives only after ambulance confirmation;
  collect → file case (case ID generated) → visit accident zone → resolve,
  fully timestamped with an audit log.
- **Judge Demo Mode** — one click runs the full guided sequence:
  accident → evidence → verify → AI call → Okay/Seri → police case.
- **Accident Replay with Report**, incident search/filters, GPS map,
  response tracking, downloadable incident reports, WebSocket live updates,
  and admin/operator role login.
- **Premium dark command-centre dashboard** — black/dark navy, electric
  blue, red alerts, green resolved status.

## Run It (Windows 11)

1. Install **Python 3.11 or newer** from https://www.python.org/downloads/
   (tick **"Add python.exe to PATH"**).
2. Double-click **`INSTALL.bat`** — creates a virtual environment and
   installs packages (internet needed the first time).
3. Double-click **`START.bat`** — starts the server and opens
   **http://127.0.0.1:8000**.
4. Log in with a local demo account below. Keep the START window open;
   press `Ctrl+C` to stop.

No Node.js or build step. The React + Tailwind + Leaflet frontend is served
as static files by the FastAPI backend (CDN libraries — full look and map
need internet; a GPS-list fallback covers map CDN failure).

### Local demo accounts (judges/demo only)

| Role     | Username   | Password       |
|----------|------------|----------------|
| Admin    | `admin`    | `Admin@123`    |
| Operator | `operator` | `Operator@123` |

These are local prototype demo accounts only — change them before any real
deployment.

### Manual run (any OS)

```bash
python -m venv venv
venv/bin/pip install -r requirements.txt   # Windows: venv\Scripts\pip
venv/bin/python backend/app.py             # Windows: venv\Scripts\python
# open http://127.0.0.1:8000
```

## Judge Demo Flow (2 minutes)

1. Log in as **admin**, open **Judge Demo Mode**, click **Start Judge Demo**.
   CAM-AN-01 shows a demo accident on real traffic footage; evidence, demo
   plates, speed, direction, severity, Golden Hour timer and the AI general
   report are stored.
2. Click **Verify Accident** — the **AI 108 demo call** opens and speaks
   (Tamil/English toggle).
3. Answer as the ambulance driver: tap **Okay** / **Seri**, speak it, or
   type it. No confirmation in 12 seconds → the AI repeats automatically.
4. On confirmation: transcript stored, hospital ETA + ambulance tracking
   appear, and the report goes to the **Police Portal**.
5. **Collect Report → File Case → Visit Accident Zone → Resolve Case.**

## Architecture

- **Frontend:** React 18 + Tailwind CSS (CDN, no build step), Leaflet map,
  served statically by FastAPI.
- **Backend:** Python FastAPI — REST API + WebSocket live updates.
- **AI:** OpenCV + NumPy temporal frame analysis; optional YOLO
  (`ultralytics`, local `models/yolo.pt`); optional plate OCR if tooling is
  installed (plates are never invented — unreadable stays unreadable).
- **Database:** SQLite (prototype); PostgreSQL is the production path.
- **Storage:** local `evidence/<incident-id>/` folders; evidence is served
  only to logged-in users.

```
second-chance-ai/
├── INSTALL.bat / START.bat     Windows install + run
├── requirements.txt
├── README.md
├── backend/app.py              FastAPI API, WebSocket, SQLite, detection
├── frontend/
│   ├── index.html              Command-centre dashboard
│   └── feeds/                  Real licensed traffic footage (demo cameras)
├── sample_data/demo_collision.mp4
├── tools/make_demo_video.py
├── docs/Second-Chance-AI-Pitch-Deck.pdf
├── evidence/                   Captured evidence (runtime)
└── data/                       SQLite database (runtime)
```

## Implemented vs Simulated (honest stage)

**Implemented and working:** camera portal with real footage, OpenCV
detection with confidence + verification, evidence capture and storage,
general report, severity score, Golden Hour timer, simulated 108 call
session with repeat + confirmation transcript, police report/case workflow,
Judge Demo Mode, replay view, search/filters, map, audit log, role login —
verified end-to-end (70/70 checks on the delivered prototype).

**Simulated / labelled demo:** the 108 call (in-portal demo screen, never a
real phone call), demo accident event, tracking boxes / live speeds / demo
plates on feeds, Anna Nagar camera names (footage is real licensed stock,
not actual Anna Nagar CCTV), hospital ETA/beds and ambulance GPS movement,
and emergency alert records. Real deployment needs authorised
emergency-service integration, trained models and production infrastructure.

## Real Footage Credits

Demo camera feeds are real traffic videos from Pexels (Pexels License — free
to use), trimmed/compressed for the prototype:

- CAM-AN-01: "Drone Footage Of Cars On The Road" by Tom Fisk —
  https://www.pexels.com/video/drone-footage-of-cars-on-the-road-3405804/
- CAM-AN-02: "Birds Eye View of City Streets" by K —
  https://www.pexels.com/video/birds-eye-view-of-city-streets-6595761/
- CAM-AN-03: "An aerial view of a city street with cars" by Altaf Shah —
  https://www.pexels.com/video/an-aerial-view-of-a-city-street-with-cars-17560047/
- CAM-AN-04: "Motor Vehicles Traffic On A Busy Road Intersection In Kuala
  Lumpur" by Nazim Zafri —
  https://www.pexels.com/video/motor-vehicles-traffic-on-a-busy-road-intersection-in-kuala-lumpur-3148317/

## Impact & Roadmap

Faster detection → faster ambulance confirmation → better golden-hour
survival, with clear evidence for police and insurers. Pilot: one junction
cluster (Anna Nagar demo) → city-wide camera network. Future scope: family
alerts, black-spot heatmap, helmet/seatbelt detection, hit-and-run tracking,
hospital pre-alert.

---

**Second Chance AI** — presented by **Raihan Ahmed Hussain R**,
**RI TECH PARK** · https://ritechpark.netlify.app

*The victim cannot call. So the camera calls for them.*
