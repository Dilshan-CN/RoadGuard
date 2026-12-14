# 🛡️ RoadGuard AI

> **PROTOTYPE – Hackathon project.**  
> Detects possible anomalies in road/traffic video using YOLO + heuristics.  
> Does **not** reliably detect accidents. Does **not** contact real emergency services.

---

## What It Does

- Reads a webcam or video file via OpenCV
- Detects vehicles and pedestrians with YOLOv8n (CPU-compatible)
- Tracks objects across frames with a centroid tracker
- Analyses movement for sudden stops, direction changes, overlaps, and person falls
- Scores each frame; if the score exceeds a configurable threshold → incident triggered
- Saves evidence (frame JPEG + metadata JSON) to `recordings/incidents/<id>/`
- Emits a Windows beep alert (with cooldown)
- Exposes a FastAPI REST API on `http://127.0.0.1:8000`
- React + Vite dashboard on `http://localhost:5173`

---

## Project Structure

```
RoadGuard_AI/
├── ai/                  # Detection, tracking, movement, scoring
├── core/                # Config, data models, logging
├── alerts/              # Sound + simulated emergency dispatch
├── backend/             # FastAPI app + routes + in-memory DB
├── dashboard/           # React + Vite frontend
├── models/              # YOLO model weights (not in git)
├── recordings/          # Input videos + incident evidence
├── tests/               # pytest test suite
├── scripts/             # Utility scripts
├── config.yaml          # All tuneable parameters
├── run.py               # Main entry point
└── requirements.txt
```

---

## Quick Start (Windows PowerShell)

### 1. Clone / unzip the project

```powershell
cd C:\Projects
# unzip RoadGuard_AI_Initial.zip  OR  git clone …
cd RoadGuard_AI
```

### 2. Create and activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If you get a script-execution error:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 3. Install Python dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download the YOLO model

```powershell
python scripts/download_model.py
```

This downloads `yolov8n.pt` (~6 MB) and saves it to `models/`.  
The model is also auto-downloaded on first run if not present.

### 5. Copy environment file

```powershell
Copy-Item .env.example .env
```

---

## Running the Application

### Webcam mode (default camera)

```powershell
python run.py
```

### Webcam – specify index

```powershell
python run.py --source 0
```

### Video file mode

```powershell
python run.py --source recordings/input/traffic.mp4
```

### Loop video file

```powershell
python run.py --loop
```

### Headless (no OpenCV window, useful for servers)

```powershell
python run.py --no-display
```

The OpenCV window opens automatically. Press **Q** to quit, or **Ctrl+C** in the terminal.

---

## Running Only the FastAPI Backend

If you want to run the API server without the camera pipeline:

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/health` | Health check |
| GET | `/api/system/status` | System info + incident count |
| GET | `/api/incidents` | List recent incidents |
| GET | `/api/incidents/{id}` | Get single incident |
| POST | `/api/incidents/{id}/acknowledge` | Acknowledge incident |
| GET | `/api/video_feed` | Live MJPEG annotated video stream |

---

## Running the React Dashboard

```powershell
cd dashboard
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173)

The dashboard polls the API every 3 seconds and shows:
- System status (online/offline, uptime, model, threshold)
- Live annotated camera feed streamed via `/api/video_feed`
- Recent incident list in the sidebar
- Incident detail with score breakdown
- Simulated emergency action buttons

---

## Running Tests

From the project root (with venv activated):

```powershell
pytest
```

Or verbose:

```powershell
pytest -v
```

Run a specific test file:

```powershell
pytest tests/test_movement.py -v
```

---

## Configuration

All tuneable parameters live in `config.yaml`.  
Key settings:

| Section | Key | Default | Description |
|---------|-----|---------|-------------|
| `detection` | `confidence_threshold` | `0.30` | YOLO confidence cutoff |
| `detection` | `model` | `yolov8n.pt` | YOLO model file |
| `accident_detection` | `incident_threshold` | `60` | Score to trigger incident |
| `accident_detection.scores` | `collision` | `50` | Score for collision signal |
| `accident_detection.scores` | `person_fall` | `30` | Score for fall signal |
| `accident_detection` | `persistence_frames` | `4` | Frames signal must persist |
| `alerts` | `cooldown_seconds` | `30` | Min seconds between alerts |
| `camera` | `source` | `videoplayback (online-video-cutter.com).mp4` | Webcam index (`0`) or video path |

---

## Tuning Detection Sensitivity

- **Too many false positives:** Increase `incident_threshold` or `persistence_frames`
- **Missing incidents:** Lower `incident_threshold` or decrease `persistence_frames`
- **Overlap false positives:** Increase `overlap_iou_threshold`
- **Sudden-stop false positives:** Increase `sudden_stop_threshold`

---

## Disclaimer

This is a **prototype built for a hackathon**. The anomaly scoring is heuristic and will produce false positives and false negatives. A high incident score means the system detected *possible* anomalous behaviour — it does **not** prove an accident occurred. No real emergency services are contacted at any point.
