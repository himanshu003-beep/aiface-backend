# API_DOCUMENTATION.md — Backend REST & WebSocket Reference

Base URL: `http://127.0.0.1:8000` (Swagger UI: `/docs`)

## 1. System & Configuration Endpoints
- `GET /` — Service heartbeat JSON (`status`, `service`, `docs`, `health`).
- `GET /api/health` — Checks MySQL connection, Typesense vector readiness, `recognition_threshold` (`0.90`), employee count, and cached attendance log count (`200` healthy / `503` degraded).
- `GET /api/config/client` — Returns dashboard polling interval, `recognition_threshold`, `unknown_threshold`, and `min_registration_sharpness`.

## 2. Attendance & Real-Time Streaming Endpoints
- `POST /api/attendance/process` *(alias `/api/attendance/process/`)*
  - **Multipart Form:** `file` (image), `camera_id` (e.g. `OFFICE_RTSP_LOGIN`), `camera_type` (`LOGIN` | `LOGOUT`), `is_clear` (`"true"` | `"false"`, default `"true"`).
  - **Behavior:** Extracts 512-dim canonical FaceNet vector, searches Typesense at threshold `0.90`, persists attendance/unknown event in MySQL + Typesense, broadcasts WebSocket `ATTENDANCE_UPDATE` or `CAMERA_DETECTION` with IST Date & Time.
- `GET /attendance/logs` — Returns latest in-memory attendance rows (`attendance_records`, initialized from MySQL `LIMIT 500`).
- `POST /api/attendance/clear-dashboard` — Saves JSON backup under `backups/attendance_<ts>.json`, deletes `attendance` rows, clears `unknown_visitor_embeddings` in Typesense.
- `POST /api/attendance/restore-latest-backup` — Restores latest JSON backup into MySQL inside a transaction and re-syncs Typesense.
- `POST /api/stream/frame` — Accepts preview JPEG (`file` <= 512 KB, `camera_id`, `camera_type`, `mode_info`), stores latest frame in memory, broadcasts throttled `STREAM_HEARTBEAT`.
- `GET /api/stream/frame/{camera_id}` — Returns latest live preview JPEG (`Cache-Control: no-store`).
- `GET /api/stream/status` — Returns active streams, recent detections, Typesense status, `recognition_threshold`, and `server_time_ist`.

## 3. Employee & Registration Studio Endpoints
- `GET /api/registration/cameras` — Lists `browser`, `office_login`, and `office_logout` availability + `min_sharpness`.
- `GET /api/registration/rtsp-snapshot/{gate}` — Captures single live RTSP frame (`office_login` | `office_logout`) with `1.5s` TCP check and runs face quality inspection.
- `POST /api/employees/validate-face` — Validates uploaded frame (`sharpness`, `face_count == 1`, alignment) before queuing shot.
- `POST /api/employees/register` — **Form:** `emp_id`, `name`, `files[]`. Inserts employee into MySQL, indexes embeddings in Typesense (`0.90`), returns `vector_count` & `vector_index`.
- `POST /api/employees/{emp_id}/add-photos` — Appends additional face angle embeddings to existing employee in MySQL & Typesense.
- `GET /api/employees/list` — Lists registered employees with `vector_count` and photo URLs.
- `GET /api/employees/{emp_id}/photos` — Returns registered vs latest live verification photos.
- `DELETE /api/employees/{emp_id}` — Deletes employee from MySQL & Typesense (attendance audit history retained).

## 4. Static Media & WebSocket
- `GET /captures/unknown/{filename}`, `GET /captures/live_punches/{filename}`, `/employee_photos/...`
- `WS /ws/attendance` — Sends `ATTENDANCE_UPDATE` (`initial_load`, `login_recorded`, `logout_recorded`, `unknown_detected`), `CAMERA_DETECTION`, and `STREAM_HEARTBEAT` JSON payloads.
