# AIFace Backend (`aiface-backend`)

FastAPI backend for the AIFace facial recognition attendance platform (`http://127.0.0.1:8000`, Swagger UI at `/docs`).

- **Fast Inference & Liveness Gate:** `MiniFASNetV2` ONNX CPU (`2.7x` passive anti-spoofing) + `MTCNN` + `InceptionResnetV1` (`vggface2`, 512-D embeddings) under `GPU_MODEL_LOCK`
- **Vector Search:** 100% Typesense (`employee_face_embeddings`, `unknown_visitor_embeddings`, cosine threshold `0.90`, no NumPy fallback)
- **Database:** MySQL 8.0 (`employees`, `attendance`, `security_events`) via `PooledDB`
- **Streaming & Realtime:** `POST /api/stream/frame`, `GET /api/stream/frame/{camera_id}`, `WS /ws/attendance`

## Quick Start

```bash
cd ~/Music/aiface-workspace && ./start_all.sh --restart --no-camera
```

## Documentation in This Repository

- [1. PRD.md](./1.%20PRD.md)
- [3. ARCHITECTURE.md](./3.%20ARCHITECTURE.md)
- [4. DATABASE.md](./4.%20DATABASE.md)
- [5. API.md](./5.%20API.md)
- [6. AGENTS.md](./6.%20AGENTS.md)
- [8. Project Implementation.md](./8.%20Project%20Implementation.md)
- [9. Setup.md](./9.%20Setup.md)
- [11. Authentication & Security.md](./11.%20Authentication%20%26%20Security.md)
- [12. MCP Connection.md](./12.%20MCP%20Connection.md)
- Cross-repo index (`1`–`15`): [7. Readme.md](https://github.com/himanshu003-beep/aiface-frontend/blob/main/7.%20Readme.md)
