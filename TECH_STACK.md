# TECH_STACK.md — Technology Stack

## 1. Backend & AI Engine (`aiface-backend`)
- **Language / Runtime:** Python 3.12 (`uvicorn` ASGI server)
- **Web Framework:** FastAPI + Starlette WebSockets + `python-multipart`
- **Face Detection & Embeddings:**
  - PyTorch (`torch`, `torchvision`)
  - `facenet-pytorch` — `MTCNN` (canonical alignment) + `InceptionResnetV1(pretrained="vggface2")` (512-dim L2-normalized vectors)
- **Image Processing:** OpenCV (`cv2`, Laplacian sharpness & JPEG encoding), Pillow (`PIL`)
- **Primary Database (System of Record):** MySQL 8.0 via `PyMySQL` + `DBUtils` (`PooledDB`, max 20 connections)
- **Vector Search Engine (100% Primary):** Typesense `27.1` (`typesense==0.21.0`, `POST /multi_search` cosine distance on `float[512]`)
- **Timezone & Config:** `pytz` (`Asia/Kolkata` / IST), `python-dotenv`

## 2. Edge Camera Gateway (`AI Model`)
- **Video Capture & Streaming:** OpenCV `cv2.VideoCapture` (FFMPEG RTSP over TCP + local webcam)
- **Face Detection:** `facenet-pytorch` (`MTCNN`), NumPy, OpenCV
- **Network Auto-Detection:** `nmcli` (Linux NetworkManager Wi-Fi SSID lookup) + TCP `socket` RTSP probing
- **Transport:** `requests` HTTP multipart upload (`POST /api/attendance/process`, `POST /api/stream/frame`)

## 3. Web Frontend (`aiface-frontend`)
- **Core:** Semantic HTML5, CSS3 Custom Properties / Glassmorphism, Vanilla JavaScript (ES6+)
- **Typography:** Google Fonts `Inter` + inline SVG icons
- **Real-Time Communication:** Native browser `WebSocket` (`ws://<host>:8000/ws/attendance`) with HTTP polling fallback (`fetch`)
- **Webcam Capture:** Browser `navigator.mediaDevices.getUserMedia` + HTML5 `<canvas>` snapshot encoding
- **Static Serving:** Standalone HTTP server (`python3 -m http.server 5500`) with centralized `config.js`

## 4. Infrastructure & Orchestration (`aiface-workspace`)
- **Containers:** Docker & Docker Compose (`attendance_mysql`, `attendance_typesense`)
- **Automation Scripts:** Bash launchers (`start_all.sh --restart --no-camera`, `stop_all.sh`)
