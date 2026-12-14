# AGENTS.md – Instructions for AI Coding Agents

This document tells future AI agents how to work safely and correctly in the RoadGuard AI codebase.

---

## Project Purpose

RoadGuard AI is a **hackathon prototype** that detects possible road anomalies from camera or video input using YOLO and heuristic scoring. It is NOT a production safety system.

---

## Critical Rules

### 1. Never implement real emergency dispatch

The `alerts/emergency_service.py` module contains **simulated** police/ambulance notifications only. Do NOT:
- Add real API calls to emergency services
- Add SMS/email sending to real recipients
- Add any network call that could reach an actual emergency dispatcher

Any simulated function must log clearly with `[SIMULATED]` and return a fake reference ID.

### 2. Never claim detection proves an accident

Incident scores indicate *possible anomalous behaviour*. Every incident-related string, comment, log message, and UI label must reflect this uncertainty. Do not write:
- "accident detected"
- "collision confirmed"
- "emergency in progress"

Write instead:
- "possible anomaly detected"
- "incident score exceeded threshold"
- "anomalous behaviour signal"

### 3. Keep detection separate from decision logic

| Module | Responsibility |
|--------|---------------|
| `ai/detector.py` | YOLO inference only – returns `Detection` objects |
| `ai/tracker.py` | Assigns stable IDs – no scoring |
| `ai/movement.py` | Classifies movement per object – no scoring |
| `ai/fall_detector.py` | Aspect-ratio heuristic – no scoring |
| `ai/accident_detector.py` | Combines signals into `IncidentScore` – no alerts |
| `ai/incident_engine.py` | Orchestrates pipeline, triggers alerts and evidence |

Do not put scoring logic in detector.py or tracking logic in accident_detector.py.

### 4. Keep all configuration in config.yaml

Thresholds, score weights, model paths, camera settings, cooldown values — all go in `config.yaml`. Do not hard-code numerical thresholds in Python source files. Read them via `core/config.py`.

### 5. Keep secrets in .env

API keys, database URLs, or any credential goes in `.env` (loaded via `python-dotenv`). Never commit `.env`. Use `.env.example` for templates.

### 6. Maintain Windows / CPU compatibility

- Default `device: cpu` in config.yaml
- Use `winsound` only inside a `platform.system() == "Windows"` guard with a non-Windows fallback
- Do not add GPU-only dependencies without a CPU fallback
- Test with `pytest` on Windows 10/11

### 7. Run tests after every change

```powershell
pytest
```

All existing tests must pass before committing. If you add a feature, add tests for it in `tests/`.

### 8. Avoid unnecessary dependencies

The requirements.txt is intentionally lean. Do not add:
- ORMs (SQLAlchemy, Tortoise) – the in-memory DB is sufficient for the prototype
- Heavy ML frameworks beyond ultralytics + opencv-python
- Cloud SDKs

Ask before adding a new package.

### 9. Module import order

All Python files should import in this order:
1. Standard library
2. Third-party (cv2, numpy, fastapi, etc.)
3. Internal (`core.*`, `ai.*`, `alerts.*`, `backend.*`)

### 10. File structure

Do not reorganise the directory structure without updating README.md, AGENTS.md, and all affected imports.

---

## Architecture Summary

```
run.py
  └── IncidentEngine
        ├── Detector         (YOLO)
        ├── CentroidTracker  (IDs)
        ├── MovementAnalyzer (signals)
        ├── FallDetector     (person fall)
        ├── AccidentDetector (scoring)
        ├── EvidenceSaver    (disk)
        └── SoundAlert       (beep)

FastAPI (backend/main.py)
  ├── GET /api/health
  ├── GET /api/system/status
  ├── GET /api/incidents
  ├── GET /api/incidents/{id}
  ├── POST /api/incidents/{id}/acknowledge
  └── GET /api/video_feed

React dashboard (dashboard/src/)
  └── Polls /api/* every 3s
```

---

## Common Tasks

### Add a new scoring signal
1. Add the signal constant to `core/models.py` (MovementSignal or similar)
2. Detect it in the appropriate `ai/` module
3. Add a score weight to `config.yaml` under `accident_detection.scores`
4. Add scoring logic in `ai/accident_detector.py`
5. Write a test in `tests/test_accident_detector.py`

### Add a new API endpoint
1. Create or extend a file in `backend/routes/`
2. Register the router in `backend/main.py`
3. Add corresponding UI in the React dashboard

### Change the YOLO model
1. Update `config.yaml`: `detection.model`
2. Run `python scripts/download_model.py` or place the `.pt` file in `models/`
3. No code changes required
