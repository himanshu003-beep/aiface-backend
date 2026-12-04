# ARCHITECTURE.md — System Architecture

## 1. High-Level Topology

```
+-----------------------+       Wi-Fi/LAN Auto-Switch        +---------------------------+
| Office Gate 1 (RTSP)  | --\                             /->| ThreadedCamera (LOGIN)    |
| Office Gate 2 (RTSP)  | ---+--> [AI Model / stream.py] -+  | ThreadedCamera (LOGOUT)   |
| Laptop Webcam (0)     | --/      MTCNN + Quality Check   \->| NetworkModeMonitor (10s)  |
+-----------------------+                                     +-------------+-------------+
                                                                            |
          POST /api/stream/frame (1.2s JPEG)                               | POST /api/attendance/process
          (Non-blocking live preview relay)                                v (Face Crop + is_clear flag)
+--------------------------------------------------------------------------+-------------+
|                      aiface-backend (FastAPI :8000)                                    |
|                                                                                        |
|  MTCNN + InceptionResnetV1 (512-dim) ---> Typesense (:8109) POST /multi_search         |
|  (GPU_MODEL_LOCK serialized)              - employee_face_embeddings                   |
|                                           - unknown_visitor_embeddings                 |
|                                                                                        |
|  ATTENDANCE_PROCESS_LOCK ---------------> MySQL 8.0 (:3306) (DBUtils PooledDB)         |
|                                           - employees, attendance tables               |
|  WebSocket ConnectionManager (/ws/attendance)                                          |
+------------------------------------------+---------------------------------------------+
                                           |
            ATTENDANCE_UPDATE / CAMERA_DETECTION / STREAM_HEARTBEAT (JSON)
                                           v
+----------------------------------------------------------------------------------------+
|                     aiface-frontend (:5500 Static HTTP)                                |
|  Glassmorphic Dashboard | Live Gate Feeds | Detection Ticker | Registration Studio     |
+----------------------------------------------------------------------------------------+
```

## 2. Repository Split
- **`aiface-backend`**: FastAPI server, FaceNet model inference, Typesense sync/search client, MySQL persistence, WebSocket broadcaster, live preview RAM buffer.
- **`aiface-frontend`**: Standalone browser UI (`index.html`, `styles.css`, `app.js`, `config.js`) connecting over HTTP/WS to `:8000`.
- **`Ai-Model`** *(local folder `AI Model`)*: Stateless edge camera gateway (`stream.py`) pushing crops & preview thumbnails.

## 3. Concurrency & Resource Boundaries
- **`GPU_MODEL_LOCK` (`threading.Lock`):** Non-reentrant lock serializing PyTorch MTCNN/ResNet inference; released before secondary calls to prevent deadlocks.
- **`ATTENDANCE_PROCESS_LOCK` (`asyncio.Lock`):** Prevents duplicate concurrent check-ins/checkouts inside `record_attendance_strict`.
- **Zero In-Memory NumPy Vector Cache:** Registered employee vectors and unknown visitor vectors are stored durably in MySQL (`embedding_json` / photos) and indexed/queried purely in Typesense.
- **OpenCV Thread Safety (`ThreadedCamera`):** `cap.release()` executes exclusively inside the reader thread's `finally:` block after `stop()` sets `self.stopped = True` and joins the thread, preventing FFmpeg double-free segfaults.
