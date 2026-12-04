# TASKS.md — Development Roadmap

## Completed Milestones
- [x] Separate monolithic project into standalone GitHub repos (`aiface-backend`, `aiface-frontend`, `Ai-Model`)
- [x] Automatic network camera switching (`Techgentsia` office RTSP dual-gate ↔ `Galaxy A55` hotspot webcam)
- [x] Non-blocking `ThreadedCamera` with TCP reachability pre-check and segfault-safe `stop()`
- [x] Registration Studio: Webcam + Office RTSP Snapshot + Multi-upload + Laplacian sharpness + `Add Angles`
- [x] Option A daily row reuse (`today_record`) + `UNCLEAR_FALLBACK_SECONDS` (`is_clear="false"` → `UNKNOWN`)
- [x] Typesense `POST /multi_search` fix, pure Typesense vector matching (`employee_face_embeddings` + `unknown_visitor_embeddings`), and removal of in-memory NumPy vector caches
- [x] Fixed `0.90` recognition threshold across backend, Typesense, `.env`, and dashboard UI
- [x] Glassmorphic frontend redesign + Live Camera Screening feed + Real-time IST Date & Time updates
- [x] Stationary-before-first-capture fix (`awaiting_first_capture`) in `stream.py`

## Upcoming Production Hardening Roadmap
- [ ] **P1 — Unaligned Recognition Cleanup:** Remove/tighten `extract_canonical_face_embedding_sync(..., require_face=False)` unaligned crop fallback and filter MTCNN `probs` in `stream.py` (`>= 0.90`) to stop background false-positive `UNKNOWN` entries.
- [ ] **P2 — Multi-Person Gate Tracking:** Replace single `max(boxes)` selection per camera in `stream.py` with a multi-face IOU/centroid tracker so simultaneous walk-ins are all captured.
- [ ] **P3 — API Authentication & Security:** Protect admin endpoints (`register`, `delete`, `clear-dashboard`, `restore-latest-backup`, `rtsp-snapshot`) with auth tokens and add `X-Camera-API-Key` for `/api/attendance/process` and `/api/stream/frame`.
- [ ] **P4 — Anti-Spoofing / Liveness Check:** Add passive liveness detection (e.g., ONNX MiniFASNet or multi-frame depth check) to block photo/mobile-screen spoofing.
- [ ] **P5 — Shift & Audit History Enhancements:** Separate immutable `punch_events` log table for lunch break net duration calculation and prevent `<18h` previous-day unclosed shifts from suppressing morning login.
- [ ] **P6 — Automated CI/CD:** Add `pytest` + Playwright smoke checks on GitHub Actions.
