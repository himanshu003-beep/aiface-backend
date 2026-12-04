# PRD — AIFace Dual-Gate Biometric Attendance System

## 1. Product Vision
Automate employee office check-in/check-out and unknown visitor monitoring using real-time RTSP gate cameras, laptop/room webcams, FaceNet canonical face embeddings, Typesense vector search, MySQL durable storage, and a live WebSocket web dashboard.

## 2. Target Users
- **HR / Office Administrators:** Enroll employees via multi-angle camera capture, monitor live gate arrivals, review attendance hours, and manage backups/employee records.
- **Employees:** Hands-free automatic attendance on entering (`LOGIN` gate) and exiting (`LOGOUT` gate).
- **Security Desk:** Immediate visibility of unrecognized/blurry (`UNKNOWN` / `UNAUTHORIZED`) gate detections with live captured photos and IST timestamps.

## 3. Core Functional Requirements
1. **Automatic Network-Based Camera Switching (`AI Model/stream.py`):**
   - `auto` mode (default): Uses dual office RTSP cameras (`OFFICE_RTSP_LOGIN` + `OFFICE_RTSP`) on company Wi-Fi (`OFFICE_WIFI_SSIDS`) or reachable LAN, and switches automatically to system webcam (`SYSTEM_CAM`) on mobile hotspot/remote networks (`PHONE_WIFI_SSIDS`).
   - Non-blocking `ThreadedCamera` reader with `1.5s` TCP reachability pre-check and segfault-safe thread-joined shutdown.
2. **Typesense-Only Face Recognition (`RECOGNITION_THRESHOLD=0.90`):**
   - All face vector matching runs against Typesense (`employee_face_embeddings` and `unknown_visitor_embeddings` via `POST /multi_search`) with zero in-memory NumPy vector cache.
   - Similarity `>= 0.90` resolves to `REGISTERED`; `< 0.90` resolves to `UNKNOWN`.
3. **Attendance Rules (`Option A` Single Daily Row):**
   - Hardware gate enforcement (`LOGIN` cameras cannot perform `LOGOUT`, and `LOGOUT` cameras cannot perform `LOGIN`).
   - One persistent daily log row per registered employee (`today_record` reuse); repeat same-day re-entry updates the active session while preserving initial check-in time.
   - Cross-midnight active shift matching (`0 <= delta_hours <= 18.0`) and orphan checkout rejection (`no_active_login_found`).
   - Persistent blurry faces (`UNCLEAR_FALLBACK_SECONDS=1.5`, `is_clear="false"`) safely route under `Unknown Visitor` (`UNKNOWN`).
4. **Enterprise Multi-Camera Registration Studio:**
   - Supports Webcam Studio, live Office Gate RTSP frame snapshot capture, and multi-file upload.
   - Pre-enrollment Laplacian sharpness check (`MIN_REGISTRATION_SHARPNESS=45.0`), single-face validation, 5-shot angle queue, and **Add Angles** expansion for existing employees.
5. **Real-Time Web Dashboard:**
   - Live IST Date & Time clock, real-time gate camera thumbnails, live detection ticker (`ATTENDANCE_UPDATE`, `CAMERA_DETECTION`, `STREAM_HEARTBEAT`), search, status filters, photo comparison, and JSON backup/restore.

## 4. Out of Scope (Current Release)
- Multi-branch / multi-tenant authentication & RBAC roles (tracked in `TASKS.md`).
- Hardware turnstile / relay actuation.
