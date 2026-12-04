# AIFace Backend — Face Recognition & Attendance API

Standalone **FastAPI + PyTorch (MTCNN + FaceNet) + Typesense** backend service for the Dual-Gate AI Face Recognition Attendance System.

## Features
- 512-dim FaceNet (`InceptionResnetV1`) canonical face alignment and embedding extraction
- **100% Typesense vector search** (`employee_face_embeddings` & `unknown_visitor_embeddings` via `POST /multi_search`) — zero in-memory NumPy vector cache
- Strict fixed recognition threshold **`0.90`** (`RECOGNITION_THRESHOLD=0.90`, `UNKNOWN_THRESHOLD=0.90`)
- Enterprise Registration Studio quality validation (Laplacian sharpness + single-face verification), Gate RTSP snapshot capture, and multi-angle enrollment (`/add-photos`)
- Option A daily attendance persistence (1 fixed row per employee per day) + cross-midnight 18-hour shift handling and orphan checkout rejection
- Real-time **WebSocket** broadcasts (`ATTENDANCE_UPDATE`, `CAMERA_DETECTION`, `STREAM_HEARTBEAT`) with IST date & time + live camera thumbnail relay
- JSON attendance backup & restore endpoints
- Health check endpoint (`/api/health`) and interactive API docs (`/docs`)

## Setup & Run

1. **Create `.env` from template:**
   ```bash
   cp .env.example .env
   ```

2. **Start MySQL & Typesense containers:**
   ```bash
   docker compose up -d
   ```

3. **Create virtual environment & install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

4. **Start FastAPI server:**
   ```bash
   python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

## Main API Endpoints
- `GET /api/health` — Database, Typesense status & threshold health check
- `POST /api/attendance/process` — Process incoming face crop from camera gateway
- `POST /api/stream/frame` & `GET /api/stream/frame/{camera_id}` — Live camera preview frame relay
- `GET /api/stream/status` — Active camera streams and recent live detections
- `GET /attendance/logs` — Fetch attendance logs
- `GET /api/registration/cameras` & `GET /api/registration/rtsp-snapshot/{gate}` — Studio camera discovery & RTSP snapshots
- `POST /api/employees/validate-face` — Real-time sharpness and single-face check
- `POST /api/employees/register` — Enroll employee with clear canonical face photo(s)
- `POST /api/employees/{emp_id}/add-photos` — Append extra gate angles to an existing employee
- `GET /api/employees/list` — List registered employees
- `DELETE /api/employees/{emp_id}` — Remove employee (retains attendance history)
- `WS /ws/attendance` — Live dashboard updates

## Project Documentation
- [`PRD.md`](./PRD.md) — Product requirements
- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — System & Typesense architecture
- [`DATABASE_SCHEMA.md`](./DATABASE_SCHEMA.md) — MySQL & Typesense collection schemas
- [`API_DOCUMENTATION.md`](./API_DOCUMENTATION.md) — REST & WebSocket specifications
- [`TECH_STACK.md`](./TECH_STACK.md) — Backend, DB & AI stack
- [`TASKS.md`](./TASKS.md) — Completed milestones & roadmap
- [`ACCEPTANCE_CRITERIA.md`](./ACCEPTANCE_CRITERIA.md) — Definition of done
