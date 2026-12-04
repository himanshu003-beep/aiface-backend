# ACCEPTANCE_CRITERIA.md — Definition of Done

## 1. Vector Search & Recognition (`aiface-backend`)
- [x] Zero in-memory NumPy vector caches (`VECTOR_INDEX_MATRIX`, `VECTOR_INDEX_MAP`, `UNKNOWN_VISITOR_EMBEDDINGS`, `rebuild_vector_cache`, `np.dot` matching) exist anywhere in backend Python modules.
- [x] Both `employee_face_embeddings` and `unknown_visitor_embeddings` Typesense collections use `POST /multi_search` cleanly with 512-dim vectors.
- [x] Recognition threshold is fixed at `0.90` (`RECOGNITION_THRESHOLD=0.90`, `UNKNOWN_THRESHOLD=0.90`): similarity `>= 0.90` yields `REGISTERED`, `< 0.90` yields `UNKNOWN`.
- [x] `GET /api/health` reports `database: connected`, Typesense status (`in_memory_numpy_removed: true`), and `recognition_threshold: 0.90`.

## 2. Camera Gateway (`Ai-Model` / `AI Model`)
- [x] Auto-switches cleanly between dual office RTSP gates (`Techgentsia`) and laptop webcam (`Galaxy A55` / remote).
- [x] `ThreadedCamera` probes RTSP reachability (`1.5s` timeout) before opening FFmpeg capture and stops cleanly (`q` / `Ctrl+C`) without OpenCV segfaults.
- [x] Stationary subjects detected after an initially blurry frame still trigger capture retry (`awaiting_first_capture`) until dispatched or routed via `UNCLEAR_FALLBACK_SECONDS`.
- [x] Live preview frames push non-blockingly (`POST /api/stream/frame`) without dropping OpenCV FPS.

## 3. Attendance Integrity & Real-Time UI (`aiface-frontend`)
- [x] Hardware gates strictly reject checkouts from `LOGIN`-only cameras and check-ins from `LOGOUT`-only cameras.
- [x] Option A reuses each employee's same-day attendance row (`today_record`) while preserving initial `login_time`.
- [x] WebSocket updates both persistent attendance changes (`ATTENDANCE_UPDATE`) and live re-detections (`CAMERA_DETECTION`) + live video heartbeats (`STREAM_HEARTBEAT`) with IST Date & Time.
- [x] Every frontend HTML ID referenced by `app.js` exists cleanly (zero console/syntax errors in `node --check`), and `.env` / `.venv` / local backups remain `.gitignore`d across all repositories.
