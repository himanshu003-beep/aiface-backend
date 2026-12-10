import asyncio
import base64
from contextlib import asynccontextmanager
import json
import os
import re
import socket
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

if __package__:
    from .attendance_core import (
        ATTENDANCE_PUNCH_COOLDOWN,
        BACKUPS_DIR,
        BASE_DIR,
        CAPTURES_DIR,
        DASHBOARD_REFRESH_INTERVAL,
        EMPLOYEE_PHOTOS_DIR,
        IST,
        LIVENESS_CONFIG,
        LIVENESS_ENGINE,
        LIVE_PUNCHES_DIR,
        LivenessStatus,
        MIN_REG_SHARPNESS,
        RECOGNITION_THRESHOLD,
        REGISTERED_USERS,
        REGISTERED_USERS_LOCK,
        TYPESENSE_VECTOR_STORE,
        UNKNOWN_DIR,
        UNKNOWN_THRESHOLD,
        attendance_records,
        calculate_duration,
        clear_unknown_visitors_in_typesense,
        evaluate_liveness_sequence_sync,
        extract_canonical_face_embedding_sync,
        format_timestamp,
        get_current_ist,
        get_db_connection,
        get_recent_security_events,
        get_registered_users_snapshot,
        identify_face_strict,
        identify_face_with_engine,
        inspect_registration_face_sync,
        l2_normalize,
        log_security_event,
        parse_stored_embeddings,
        remove_employee_from_typesense,
        record_attendance_strict,
        save_live_punch_photo,
        sync_employee_to_typesense,
        sync_typesense_index,
    )
else:
    from attendance_core import (
        ATTENDANCE_PUNCH_COOLDOWN,
        BACKUPS_DIR,
        BASE_DIR,
        CAPTURES_DIR,
        DASHBOARD_REFRESH_INTERVAL,
        EMPLOYEE_PHOTOS_DIR,
        IST,
        LIVENESS_CONFIG,
        LIVENESS_ENGINE,
        LIVE_PUNCHES_DIR,
        LivenessStatus,
        MIN_REG_SHARPNESS,
        RECOGNITION_THRESHOLD,
        REGISTERED_USERS,
        REGISTERED_USERS_LOCK,
        TYPESENSE_VECTOR_STORE,
        UNKNOWN_DIR,
        UNKNOWN_THRESHOLD,
        attendance_records,
        calculate_duration,
        clear_unknown_visitors_in_typesense,
        evaluate_liveness_sequence_sync,
        extract_canonical_face_embedding_sync,
        format_timestamp,
        get_current_ist,
        get_db_connection,
        get_recent_security_events,
        get_registered_users_snapshot,
        identify_face_strict,
        identify_face_with_engine,
        inspect_registration_face_sync,
        l2_normalize,
        log_security_event,
        parse_stored_embeddings,
        remove_employee_from_typesense,
        record_attendance_strict,
        save_live_punch_photo,
        sync_employee_to_typesense,
        sync_typesense_index,
    )

ATTENDANCE_PROCESS_LOCK = asyncio.Lock()
LIVE_CAMERA_FRAMES: Dict[str, dict] = {}
RECENT_CAMERA_DETECTIONS: List[dict] = []
_LAST_STREAM_HEARTBEAT_TS: float = 0.0


@asynccontextmanager
async def lifespan(_app: FastAPI):
    port = os.getenv("BACKEND_PORT", "8000").strip() or "8000"
    print("\n" + "=" * 54)
    print(f"  Backend API  : http://127.0.0.1:{port} ")
    print(f"  API Docs     : http://127.0.0.1:{port}/docs ")
    print(f"  Health Check : http://127.0.0.1:{port}/api/health ")
    print("=" * 54 + "\n", flush=True)
    yield


app = FastAPI(
    title="Enterprise Office Attendance AI Engine - Standalone Backend API",
    lifespan=lifespan,
)

class WebSocketOriginBypassMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] == "websocket":
            new_headers = []

            for name, value in scope.get("headers", []):
                if name.lower() == b"origin":
                    new_headers.append((b"origin", b"http://127.0.0.1:8000"))
                else:
                    new_headers.append((name, value))

            scope["headers"] = new_headers

        await self.app(scope, receive, send)

app.add_middleware(WebSocketOriginBypassMiddleware)

raw_cors_origins = os.getenv(
    "CORS_ORIGINS",
    "http://127.0.0.1:5500,http://localhost:5500,http://127.0.0.1:8000,http://localhost:8000",
).strip()
allowed_origins = ["*"] if raw_cors_origins == "*" else [
    origin.strip() for origin in raw_cors_origins.split(",") if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

DUMMY_JPEG_BYTES = cv2.imencode('.jpg', np.zeros((48, 48, 3), dtype=np.uint8))[1].tobytes()

@app.get("/captures/unknown/{filename}")

async def get_unknown_photo_fallback(filename: str):
    sanitized = os.path.basename(filename)
    p = (UNKNOWN_DIR / sanitized).resolve()

    if p.is_file() and str(p).startswith(str(UNKNOWN_DIR.resolve())):
        return FileResponse(p)

    return Response(content=DUMMY_JPEG_BYTES, media_type="image/jpeg", status_code=200)

@app.get("/captures/live_punches/{filename}")

async def get_live_punch_photo(filename: str):
    sanitized = os.path.basename(filename)
    p = (LIVE_PUNCHES_DIR / sanitized).resolve()

    if p.is_file() and str(p).startswith(str(LIVE_PUNCHES_DIR.resolve())):
        return FileResponse(p)

    return Response(content=DUMMY_JPEG_BYTES, media_type="image/jpeg", status_code=200)

app.mount("/employee_photos", StaticFiles(directory=str(EMPLOYEE_PHOTOS_DIR)), name="employee_photos")

app.mount("/captures", StaticFiles(directory=str(CAPTURES_DIR)), name="captures")

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()

        if websocket not in self.active_connections:
            self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        payload = json.dumps(message, default=str)
        dead = []

        for conn in list(self.active_connections):
            try:
                await conn.send_text(payload)
            except Exception:
                dead.append(conn)

        for d in dead:
            self.disconnect(d)

manager = ConnectionManager()

def _serialize_active_stream_cameras() -> List[dict]:
    now_ts = time.time()
    cameras = []
    for cam_id, info in LIVE_CAMERA_FRAMES.items():
        age = round(max(0.0, now_ts - float(info.get("updated_at_ts", 0.0))), 1)
        cameras.append(
            {
                "camera_id": cam_id,
                "camera_type": info.get("camera_type", ""),
                "mode_info": info.get("mode_info", ""),
                "updated_at_ist": info.get("updated_at_ist", ""),
                "updated_at_ts": info.get("updated_at_ts", 0.0),
                "age_seconds": age,
                "active": age <= 8.0,
                "track_states": info.get("track_states", []),
            }
        )
    return cameras


@app.post("/api/stream/frame")
async def ingest_live_stream_frame(
    file: UploadFile = File(...),
    camera_id: str = Form(...),
    camera_type: str = Form(...),
    mode_info: str = Form(""),
    track_states: str = Form("[]"),
):
    global _LAST_STREAM_HEARTBEAT_TS
    clean_cam = re.sub(r"[^A-Za-z0-9_-]", "", camera_id.strip().upper())[:40]
    if not clean_cam:
        raise HTTPException(status_code=400, detail="Invalid camera_id.")
    frame_bytes = await file.read()
    if not frame_bytes or len(frame_bytes) > 512 * 1024:
        raise HTTPException(status_code=400, detail="Invalid preview frame payload.")

    parsed_tracks: List[dict] = []
    try:
        raw_tracks = json.loads(track_states)
        if isinstance(raw_tracks, list):
            for item in raw_tracks[:10]:
                if isinstance(item, dict) and item.get("track_id"):
                    parsed_tracks.append(
                        {
                            "track_id": str(item.get("track_id", ""))[:40],
                            "liveness_status": str(
                                item.get("liveness_status", "PROCESSING")
                            )[:30],
                            "frames_collected": int(item.get("frames_collected", 0)),
                            "min_frames": int(
                                item.get("min_frames", LIVENESS_CONFIG.min_frames)
                            ),
                        }
                    )
    except (ValueError, TypeError):
        parsed_tracks = []

    now_ts = time.time()
    now_ist_str = format_timestamp(get_current_ist())
    LIVE_CAMERA_FRAMES[clean_cam] = {
        "bytes": frame_bytes,
        "camera_type": camera_type.strip().upper()[:20],
        "mode_info": mode_info.strip()[:80],
        "updated_at_ts": now_ts,
        "updated_at_ist": now_ist_str,
        "track_states": parsed_tracks,
    }

    if now_ts - _LAST_STREAM_HEARTBEAT_TS >= 0.8:
        _LAST_STREAM_HEARTBEAT_TS = now_ts
        await manager.broadcast(
            {
                "event": "STREAM_HEARTBEAT",
                "cameras": _serialize_active_stream_cameras(),
                "event_time_ist": now_ist_str,
                "vector_store": TYPESENSE_VECTOR_STORE.status(),
                "liveness": LIVENESS_ENGINE.status(),
            }
        )
    return {"status": "ok", "camera_id": clean_cam, "updated_at_ist": now_ist_str}


@app.get("/api/stream/frame/{camera_id}")
async def get_live_stream_frame(camera_id: str):
    clean_cam = re.sub(r"[^A-Za-z0-9_-]", "", camera_id.strip().upper())[:40]
    info = LIVE_CAMERA_FRAMES.get(clean_cam)
    if not info or not info.get("bytes"):
        return Response(
            content=DUMMY_JPEG_BYTES,
            media_type="image/jpeg",
            status_code=200,
            headers={"Cache-Control": "no-store"},
        )
    return Response(
        content=info["bytes"],
        media_type="image/jpeg",
        status_code=200,
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/stream/status")
async def get_live_stream_status():
    return {
        "cameras": _serialize_active_stream_cameras(),
        "recent_detections": RECENT_CAMERA_DETECTIONS[:10],
        "vector_store": TYPESENSE_VECTOR_STORE.status(),
        "liveness": LIVENESS_ENGINE.status(),
        "recognition_threshold": RECOGNITION_THRESHOLD,
        "server_time_ist": format_timestamp(get_current_ist()),
    }


@app.get("/api/liveness/status")
async def get_liveness_status():
    """Report ONNX liveness model availability, configuration, and security history count."""
    return {
        "engine": LIVENESS_ENGINE.status(),
        "config": {
            "model_version": LIVENESS_CONFIG.model_version,
            "model_license": LIVENESS_CONFIG.model_license,
            "crop_scale": LIVENESS_CONFIG.crop_scale,
            "input_size": [LIVENESS_CONFIG.input_width, LIVENESS_CONFIG.input_height],
            "min_frames": LIVENESS_CONFIG.min_frames,
            "max_frames": LIVENESS_CONFIG.max_frames,
            "max_sequence_age_seconds": LIVENESS_CONFIG.max_sequence_age_seconds,
            "live_threshold": LIVENESS_CONFIG.live_threshold,
            "spoof_threshold": LIVENESS_CONFIG.spoof_threshold,
            "min_frame_sharpness": LIVENESS_CONFIG.min_frame_sharpness,
        },
        "recent_events_count": len(
            get_recent_security_events(LIVENESS_CONFIG.max_events_history)
        ),
        "server_time_ist": format_timestamp(get_current_ist()),
    }


@app.get("/api/liveness/events")
async def get_liveness_events(limit: int = 50):
    """Return recent security event metadata without exposing raw images or biometrics."""
    events = get_recent_security_events(limit)
    return {
        "events": events,
        "count": len(events),
        "model_version": LIVENESS_CONFIG.model_version,
        "server_time_ist": format_timestamp(get_current_ist()),
    }


@app.get("/api/config/client")

def get_client_config():
    return {
        "refresh_interval_seconds": DASHBOARD_REFRESH_INTERVAL,
        "recognition_threshold": RECOGNITION_THRESHOLD,
        "unknown_threshold": UNKNOWN_THRESHOLD,
        "min_registration_sharpness": MIN_REG_SHARPNESS,
    }


def _get_rtsp_registration_sources() -> dict:
    login_src = os.getenv("CAM_OFFICE_LOGIN_SRC", os.getenv("CAM1_RTSP_URL", "")).strip()
    logout_src = os.getenv(
        "CAM_OFFICE_LOGOUT_SRC",
        os.getenv("CAM_LOGOUT_SRC", os.getenv("CAM2_RTSP_URL", "")),
    ).strip()
    return {
        "office_login": login_src,
        "office_logout": logout_src,
    }


def _capture_rtsp_snapshot_sync(gate: str) -> bytes:
    sources = _get_rtsp_registration_sources()
    rtsp_url = sources.get(gate, "")
    if not rtsp_url:
        raise ValueError(f"Camera '{gate}' is not configured in backend .env.")

    parsed = urlsplit(rtsp_url)
    host = parsed.hostname
    port = parsed.port or 554
    if not host:
        raise ValueError(f"Invalid RTSP URL configured for '{gate}'.")

    try:
        with socket.create_connection((host, port), timeout=1.5):
            pass
    except OSError as exc:
        raise RuntimeError(
            f"Office camera ({host}:{port}) is currently unreachable from this network."
        ) from exc

    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open RTSP stream for {gate}.")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        frame = None
        for _ in range(3):
            ok, grabbed = cap.read()
            if ok and grabbed is not None:
                frame = grabbed
        if frame is None:
            raise RuntimeError(f"Timed out waiting for a live video frame from {gate}.")
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            raise RuntimeError("Failed to encode snapshot frame.")
        return encoded.tobytes()
    finally:
        cap.release()


@app.get("/api/registration/cameras")
def list_registration_cameras():
    sources = _get_rtsp_registration_sources()
    cameras = [
        {"id": "browser", "label": "Laptop / Browser Webcam", "type": "webcam", "available": True},
        {
            "id": "office_login",
            "label": "Office Gate 1 (LOGIN RTSP Camera)",
            "type": "rtsp",
            "available": bool(sources["office_login"]),
        },
        {
            "id": "office_logout",
            "label": "Office Gate 2 (LOGOUT RTSP Camera)",
            "type": "rtsp",
            "available": bool(sources["office_logout"]),
        },
    ]
    return {"cameras": cameras, "min_sharpness": MIN_REG_SHARPNESS}


@app.get("/api/registration/rtsp-snapshot/{gate}")
async def capture_registration_rtsp_snapshot(gate: str):
    if gate not in {"office_login", "office_logout"}:
        raise HTTPException(status_code=400, detail="Unsupported camera gate.")
    try:
        image_bytes = await asyncio.to_thread(_capture_rtsp_snapshot_sync, gate)
        quality = await asyncio.to_thread(inspect_registration_face_sync, image_bytes)
        encoded = base64.b64encode(image_bytes).decode("ascii")
        return {
            "status": "ok",
            "gate": gate,
            "content_type": "image/jpeg",
            "image_base64": encoded,
            "quality": quality,
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re_err:
        raise HTTPException(status_code=503, detail=str(re_err))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RTSP snapshot failed: {exc}")


@app.post("/api/employees/validate-face")
async def validate_registration_face(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
    except Exception as exc:
        return JSONResponse(
            status_code=400,
            content={
                "valid": False,
                "face_detected": False,
                "sharpness": 0.0,
                "reason": f"Could not read uploaded photo: {exc}",
            },
        )
    if not image_bytes:
        return JSONResponse(
            status_code=400,
            content={
                "valid": False,
                "face_detected": False,
                "sharpness": 0.0,
                "reason": "Empty image upload.",
            },
        )
    try:
        return await asyncio.to_thread(inspect_registration_face_sync, image_bytes)
    except Exception as exc:
        print(f"[VALIDATE FACE ERROR] -> {traceback.format_exc()}")
        return JSONResponse(
            status_code=400,
            content={
                "valid": False,
                "face_detected": False,
                "sharpness": 0.0,
                "reason": f"Could not process uploaded image: {exc}",
            },
        )

@app.get("/api/employees/{emp_id}/photos")

def get_employee_photos_comparison(emp_id: str):
    clean_id = emp_id.strip()
    users = get_registered_users_snapshot()

    if clean_id not in users:
        raise HTTPException(status_code=404, detail="Employee not found")

    user_info = users[clean_id]
    registered_photo = user_info.get("photo_url", "")
    latest_live_photo = user_info.get("latest_live_photo", "")
    latest_live_timestamp = user_info.get("latest_live_timestamp", "")
    if not latest_live_photo:
        for r in attendance_records:
            if r["user_id"] == clean_id and r.get("live_photo_url"):
                latest_live_photo = r["live_photo_url"]
                latest_live_timestamp = r.get("login_time") or r.get("logout_time") or ""
                break

    return {
        "emp_id": clean_id,
        "name": user_info["name"],
        "registered_photo": registered_photo,
        "latest_live_photo": latest_live_photo,
        "latest_live_timestamp": latest_live_timestamp
    }

@app.get("/")

async def root():
    return {
        "status": "online",
        "service": "aiface-backend",
        "docs": "/docs",
        "health": "/api/health"
    }

@app.get("/api/health")

async def health_check():
    """Verify MySQL connectivity and report loaded vector/attendance state."""
    db_ok = False
    db_error = None
    conn = None
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute("SELECT 1 AS ok")
            row = cur.fetchone()
            db_ok = bool(row)
    except Exception as exc:
        db_error = str(exc)
    finally:
        if conn:
            conn.close()

    payload = {
        "status": "healthy" if db_ok else "degraded",
        "service": "aiface-backend",
        "database": "connected" if db_ok else f"error: {db_error}",
        "vector_store": TYPESENSE_VECTOR_STORE.status(),
        "liveness": LIVENESS_ENGINE.status(),
        "recognition_threshold": RECOGNITION_THRESHOLD,
        "registered_employees": len(REGISTERED_USERS),
        "attendance_logs_cached": len(attendance_records),
    }
    return JSONResponse(status_code=200 if db_ok else 503, content=payload)

@app.get("/attendance/logs")

def get_logs():
    return attendance_records

@app.get("/api/employees/list")

def list_employees():
    result = []

    for uid, data in get_registered_users_snapshot().items():
        result.append({
            "emp_id": uid,
            "name": data["name"],
            "photo_url": data.get("photo_url", ""),
            "latest_live_photo": data.get("latest_live_photo", ""),
            "latest_live_timestamp": data.get("latest_live_timestamp", ""),
            "vector_count": int(data.get("vector_count", 0)),
        })

    return result

@app.post("/api/employees/register")

async def register_employee(
    emp_id: str = Form(...),
    name: str = Form(...),
    files: List[UploadFile] = File(...)
):
    try:
        clean_emp_id = emp_id.strip()
        clean_name = name.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", clean_emp_id):
            return JSONResponse(status_code=400, content={"message": "Employee ID must contain only letters, numbers, underscores, or hyphens (max 50 characters)."})

        if not clean_name or len(clean_name) > 100:
            return JSONResponse(status_code=400, content={"message": "Employee name is required and must be at most 100 characters."})

        if not files or len(files) == 0:
            return JSONResponse(status_code=400, content={"message": "Photo is required."})

        conn_check = None

        try:
            conn_check = get_db_connection()

            with conn_check.cursor() as cur:
                cur.execute("SELECT emp_id FROM employees WHERE emp_id = %s LIMIT 1", (clean_emp_id,))

                if cur.fetchone():
                    return JSONResponse(status_code=409, content={"message": "Employee ID already exists. Use a new ID; existing employee data was not changed."})
        finally:
            if conn_check:
                conn_check.close()

        embeddings_list = []
        primary_photo_url = ""

        saved_photo_path = None
        for file in files:
            image_bytes = await file.read()
            if not image_bytes:
                continue

            try:
                emb, aligned_pil = await asyncio.to_thread(extract_canonical_face_embedding_sync, image_bytes, True)
            except ValueError as ve:
                return JSONResponse(status_code=400, content={"message": str(ve)})

            if emb is not None:
                embeddings_list.append(l2_normalize(emb))

            if primary_photo_url == "" and aligned_pil is not None:
                filename = f"{clean_emp_id}_registered_{int(time.time())}.jpg"
                filepath = EMPLOYEE_PHOTOS_DIR / filename
                aligned_pil.save(filepath, "JPEG", quality=95)
                saved_photo_path = filepath
                primary_photo_url = f"/employee_photos/{filename}"

        if not embeddings_list or not primary_photo_url:
            return JSONResponse(status_code=400, content={"message": "Clear front face could not be aligned."})

        conn = None

        try:
            conn = get_db_connection()

            with conn.cursor() as cur:
                payload = json.dumps([e.tolist() for e in embeddings_list])
                cur.execute(
                    """INSERT INTO employees

                       (emp_id, name, photo_url, latest_live_photo, latest_live_timestamp, embedding_json)

                       VALUES (%s, %s, %s, %s, %s, %s)""",
                    (clean_emp_id, clean_name, primary_photo_url, "", "", payload)
                )
        finally:
            if conn:
                conn.close()

        with REGISTERED_USERS_LOCK:
            REGISTERED_USERS[clean_emp_id] = {
                "name": clean_name,
                "photo_url": primary_photo_url,
                "latest_live_photo": "",
                "latest_live_timestamp": "",
                "vector_count": len(embeddings_list),
            }

        vector_index = await asyncio.to_thread(
            sync_employee_to_typesense, clean_emp_id, embeddings_list
        )
        if not vector_index.get("synced"):
            # Roll back DB + cache so we never leave unindexed phantom employees
            conn_rb = None
            try:
                conn_rb = get_db_connection()
                with conn_rb.cursor() as cur:
                    cur.execute("DELETE FROM employees WHERE emp_id = %s", (clean_emp_id,))
            except Exception:
                pass
            finally:
                if conn_rb:
                    conn_rb.close()
            with REGISTERED_USERS_LOCK:
                REGISTERED_USERS.pop(clean_emp_id, None)
            if saved_photo_path is not None:
                try:
                    saved_photo_path.unlink(missing_ok=True)
                except OSError:
                    pass
            return JSONResponse(
                status_code=503,
                content={"message": "Typesense vector store is unreachable; registration rolled back cleanly."},
            )

        print(
            f"[REGISTRATION SUCCESS] Enrolled {clean_name} ({clean_emp_id}) with {len(embeddings_list)} "
            f"face descriptors in Typesense (threshold={RECOGNITION_THRESHOLD:.2f})."
        )
        return {
            "status": "success",
            "message": f"Successfully Registered: {clean_name} (Typesense Threshold: {RECOGNITION_THRESHOLD:.2f})",
            "vector_count": len(embeddings_list),
            "recognition_threshold": RECOGNITION_THRESHOLD,
            "vector_index": vector_index,
        }
    except Exception as e:
        print(f"[REGISTRATION CRASH] -> {traceback.format_exc()}")
        return JSONResponse(status_code=500, content={"message": str(e)})


@app.post("/api/employees/{emp_id}/add-photos")
async def add_employee_photos(emp_id: str, files: List[UploadFile] = File(...)):
    """Append additional face embeddings (e.g. from office RTSP angles) to an existing employee."""
    clean_id = emp_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", clean_id):
        raise HTTPException(status_code=400, detail="Invalid employee ID.")
    with REGISTERED_USERS_LOCK:
        if clean_id not in REGISTERED_USERS:
            raise HTTPException(status_code=404, detail="Employee not found.")
        emp_name_snapshot = REGISTERED_USERS[clean_id]["name"]
    if not files:
        raise HTTPException(status_code=400, detail="At least one photo is required.")

    new_embeddings = []
    for file in files:
        image_bytes = await file.read()
        if not image_bytes:
            continue
        try:
            emb, _ = await asyncio.to_thread(extract_canonical_face_embedding_sync, image_bytes, True)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        if emb is not None:
            new_embeddings.append(l2_normalize(emb))

    if not new_embeddings:
        raise HTTPException(status_code=400, detail="No valid clear face angles could be extracted.")

    conn = None
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute("SELECT embedding_json FROM employees WHERE emp_id=%s LIMIT 1", (clean_id,))
            existing_row = cur.fetchone()
            if not existing_row:
                raise HTTPException(status_code=404, detail="Employee not found in database.")
            existing = parse_stored_embeddings(existing_row.get("embedding_json", ""))
            combined = existing + new_embeddings
            payload = json.dumps([e.tolist() for e in combined])
            cur.execute(
                "UPDATE employees SET embedding_json=%s WHERE emp_id=%s",
                (payload, clean_id),
            )
    finally:
        if conn:
            conn.close()

    with REGISTERED_USERS_LOCK:
        if clean_id in REGISTERED_USERS:
            REGISTERED_USERS[clean_id]["vector_count"] = len(combined)
            emp_name_snapshot = REGISTERED_USERS[clean_id]["name"]
    vector_index = await asyncio.to_thread(sync_employee_to_typesense, clean_id, combined)
    return {
        "status": "success",
        "message": f"Added {len(new_embeddings)} face angle(s) to {emp_name_snapshot} ({clean_id}) (Typesense Threshold: {RECOGNITION_THRESHOLD:.2f}).",
        "vector_count": len(combined),
        "recognition_threshold": RECOGNITION_THRESHOLD,
        "vector_index": vector_index,
    }

@app.delete("/api/employees/{emp_id}")

def delete_employee(emp_id: str):
    clean_id = emp_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", clean_id):
        raise HTTPException(status_code=400, detail="Invalid employee ID.")

    conn = None

    try:
        conn = get_db_connection()

        with conn.cursor() as cur:
            cur.execute("DELETE FROM employees WHERE emp_id = %s", (clean_id,))
            if cur.rowcount == 0:
                raise HTTPException(status_code=404, detail="Employee not found.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete employee: {exc}")
    finally:
        if conn:
            conn.close()

    with REGISTERED_USERS_LOCK:
        removed_info = REGISTERED_USERS.pop(clean_id, None)

    photo_rel = str((removed_info or {}).get("photo_url") or "")
    if photo_rel.startswith("/employee_photos/"):
        candidate = (EMPLOYEE_PHOTOS_DIR / os.path.basename(photo_rel)).resolve()
        if candidate.parent == EMPLOYEE_PHOTOS_DIR.resolve() and candidate.is_file():
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass

    typesense_removed = remove_employee_from_typesense(clean_id)

    # Attendance history is intentionally retained for audit purposes.
    return {
        "status": "success",
        "message": f"Employee {clean_id} deleted. Attendance history was retained.",
        "typesense_index_removed": typesense_removed,
    }

def _clear_attendance_dashboard_sync() -> dict:
    conn = None
    backup_path = BACKUPS_DIR / f"attendance_{int(time.time())}.json"

    try:
        conn = get_db_connection()

        with conn.cursor() as cur:
            cur.execute("""

                SELECT id, user_id, name, camera_id, photo_url, live_photo_url,

                       registered_photo_url, similarity_score, login_time, logout_time,

                       duration, status

                FROM attendance ORDER BY id DESC

            """)

            rows = cur.fetchall() or []

            with backup_path.open("w", encoding="utf-8") as fh:
                json.dump(rows, fh, ensure_ascii=False, default=str, indent=2)

            cur.execute("DELETE FROM attendance")

        attendance_records.clear()
        clear_unknown_visitors_in_typesense()
        return {"status": "success", "message": f"Dashboard cleared. Backup saved as {backup_path.name}.", "backup": backup_path.name, "count": len(rows)}
    except Exception as exc:
        if backup_path.exists():
            try:
                backup_path.unlink()
            except OSError:
                pass
        raise exc
    finally:
        if conn:
            conn.close()


@app.post("/api/attendance/clear-dashboard")

async def clear_attendance_dashboard():
    """Back up all attendance rows to JSON, clear attendance history safely under lock, and notify WS clients."""
    try:
        async with ATTENDANCE_PROCESS_LOCK:
            result = await asyncio.to_thread(_clear_attendance_dashboard_sync)
        await manager.broadcast({
            "event": "ATTENDANCE_UPDATE",
            "action": "dashboard_cleared",
            "logs": [],
            "event_time_ist": format_timestamp(get_current_ist()),
        })
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not clear attendance: {exc}")


def _restore_latest_attendance_backup_sync() -> dict:
    backups = sorted(BACKUPS_DIR.glob("attendance_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not backups:
        raise HTTPException(status_code=404, detail="No attendance backup is available.")

    rows = json.loads(backups[0].read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Backup format is invalid.")

    conn = get_db_connection()

    try:
        conn.begin()
        with conn.cursor() as cur:
            cur.execute("DELETE FROM attendance")

            for row in reversed(rows):
                cur.execute("""

                    INSERT INTO attendance

                    (id, user_id, name, camera_id, photo_url, live_photo_url,

                     registered_photo_url, similarity_score, login_time, logout_time,

                     duration, status)

                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)

                """, (
                    row.get("id"), row.get("user_id", "UNKNOWN"), row.get("name", "Unknown"),
                    row.get("camera_id", "SYSTEM_CAM"), row.get("photo_url", ""),
                    row.get("live_photo_url", ""), row.get("registered_photo_url", ""),
                    row.get("similarity_score", "-"), row.get("login_time", ""),
                    row.get("logout_time", "-"), row.get("duration", "-"),
                    row.get("status", "UNKNOWN")
                ))

            cur.execute("""

                SELECT id, user_id, name, camera_id, photo_url, live_photo_url,

                       registered_photo_url, similarity_score, login_time, logout_time,

                       duration, status

                FROM attendance ORDER BY id DESC LIMIT 1000

            """)

            restored = cur.fetchall() or []
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        conn.close()

    attendance_records[:] = restored
    sync_typesense_index()
    return {
        "status": "success",
        "message": f"Restored {len(restored)} attendance records from {backups[0].name}.",
        "count": len(restored),
        "logs": restored,
    }


@app.post("/api/attendance/restore-latest-backup")

async def restore_latest_attendance_backup():
    try:
        async with ATTENDANCE_PROCESS_LOCK:
            res = await asyncio.to_thread(_restore_latest_attendance_backup_sync)
        logs = res.pop("logs", [])
        await manager.broadcast({
            "event": "ATTENDANCE_UPDATE",
            "action": "backup_restored",
            "logs": logs,
            "event_time_ist": format_timestamp(get_current_ist()),
        })
        return res
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not restore backup: {exc}")

@app.post("/api/attendance/process")

@app.post("/api/attendance/process/")

async def process_attendance(
    file: UploadFile = File(...),
    camera_id: str = Form(...),
    camera_type: str = Form(...),
    is_clear: str = Form("true"),
    frames: Optional[List[UploadFile]] = File(default=None),
    track_id: str = Form("face_001"),
    context_cropped: str = Form("false"),
    sequence_started_at: str = Form(""),
    sequence_id: str = Form(""),
    frame_timestamps: str = Form(""),
):
    try:
        clean_cam = re.sub(r"[^A-Za-z0-9_-]", "", camera_id.strip().upper())[:40] or "SYSTEM_CAM"
        clean_cam_type = camera_type.strip().upper()[:20] or "LOGIN"
        clean_track = re.sub(r"[^A-Za-z0-9_-]", "", track_id.strip())[:40] or "face_001"
        clear_capture = is_clear.strip().lower() != "false"
        is_ctx_crop = context_cropped.strip().lower() == "true"

        raw_seq_id = sequence_id if isinstance(sequence_id, str) else ""
        clean_seq_id = re.sub(r"[^A-Za-z0-9_.-]", "", raw_seq_id.strip())[:64]

        parsed_timestamps: Optional[List[float]] = None
        raw_ts_json = frame_timestamps if isinstance(frame_timestamps, str) else ""
        if raw_ts_json.strip():
            try:
                loaded_ts = json.loads(raw_ts_json)
                if isinstance(loaded_ts, list) and loaded_ts:
                    parsed_timestamps = [float(x) for x in loaded_ts[: LIVENESS_CONFIG.max_frames]]
            except (ValueError, TypeError):
                parsed_timestamps = None

        started_ts: Optional[float] = None
        if sequence_started_at.strip():
            try:
                started_ts = float(sequence_started_at.strip())
            except ValueError:
                started_ts = None

        image_bytes = await file.read()
        sequence_bytes: List[bytes] = []
        if frames:
            for item in frames[: LIVENESS_CONFIG.max_frames]:
                raw = await item.read()
                if raw:
                    sequence_bytes.append(raw)
        if not sequence_bytes and image_bytes:
            sequence_bytes = [image_bytes]

        event_time_ist = format_timestamp(get_current_ist())

        # -----------------------------------------------------------------
        # PHASE 1 GATE: VIDEO-BASED PASSIVE LIVENESS (MUST PRECEDE IDENTITY)
        # -----------------------------------------------------------------
        liveness = await asyncio.to_thread(
            evaluate_liveness_sequence_sync,
            sequence_bytes,
            is_context_crop=is_ctx_crop,
            sequence_started_at=started_ts,
            sequence_id=clean_seq_id,
            track_id=clean_track,
            camera_id=clean_cam,
            frame_timestamps=parsed_timestamps,
        )

        if liveness.status == LivenessStatus.MODEL_UNAVAILABLE:
            sec_event = log_security_event(
                clean_cam, clean_track, "liveness_model_error", liveness.model_version
            )
            await manager.broadcast(
                {
                    "event": "liveness_model_error",
                    "camera_id": clean_cam,
                    "track_id": clean_track,
                    "liveness_status": LivenessStatus.MODEL_UNAVAILABLE.value,
                    "model_version": liveness.model_version,
                    "reason": liveness.reason,
                    "event_time_ist": event_time_ist,
                    "liveness": LIVENESS_ENGINE.status(),
                    "security_event": sec_event,
                }
            )
            return JSONResponse(
                status_code=503,
                content={
                    "status": "liveness_model_error",
                    "liveness_status": LivenessStatus.MODEL_UNAVAILABLE.value,
                    "user_id": None,
                    "similarity_score": 0.0,
                    "camera_id": clean_cam,
                    "camera_type": clean_cam_type,
                    "track_id": clean_track,
                    "reason": liveness.reason,
                    "event_time_ist": event_time_ist,
                },
            )

        if liveness.status == LivenessStatus.SPOOF:
            sec_event = log_security_event(
                clean_cam, clean_track, "spoof_detected", liveness.model_version
            )
            await manager.broadcast(
                {
                    "event": "spoof_detected",
                    "camera_id": clean_cam,
                    "track_id": clean_track,
                    "liveness_status": LivenessStatus.SPOOF.value,
                    "real_score": round(liveness.real_score, 4),
                    "spoof_score": round(liveness.spoof_score, 4),
                    "model_version": liveness.model_version,
                    "reason": liveness.reason,
                    "event_time_ist": event_time_ist,
                    "liveness": LIVENESS_ENGINE.status(),
                    "security_event": sec_event,
                }
            )
            return {
                "status": "spoof_detected",
                "liveness_status": LivenessStatus.SPOOF.value,
                "user_id": None,
                "name": "Spoof Blocked",
                "similarity_score": 0.0,
                "real_score": round(liveness.real_score, 4),
                "spoof_score": round(liveness.spoof_score, 4),
                "camera_id": clean_cam,
                "camera_type": clean_cam_type,
                "track_id": clean_track,
                "sequence_id": getattr(liveness, "sequence_id", clean_seq_id),
                "reason": liveness.reason,
                "event_time_ist": event_time_ist,
            }

        if liveness.status != LivenessStatus.LIVE:
            sec_event = log_security_event(
                clean_cam, clean_track, "liveness_uncertain", liveness.model_version
            )
            await manager.broadcast(
                {
                    "event": "liveness_uncertain",
                    "camera_id": clean_cam,
                    "track_id": clean_track,
                    "liveness_status": LivenessStatus.UNCERTAIN.value,
                    "real_score": round(liveness.real_score, 4),
                    "model_version": liveness.model_version,
                    "reason": liveness.reason,
                    "event_time_ist": event_time_ist,
                    "liveness": LIVENESS_ENGINE.status(),
                    "security_event": sec_event,
                }
            )
            return {
                "status": "liveness_uncertain",
                "liveness_status": LivenessStatus.UNCERTAIN.value,
                "user_id": None,
                "similarity_score": 0.0,
                "real_score": round(liveness.real_score, 4),
                "camera_id": clean_cam,
                "camera_type": clean_cam_type,
                "track_id": clean_track,
                "sequence_id": getattr(liveness, "sequence_id", clean_seq_id),
                "reason": liveness.reason,
                "event_time_ist": event_time_ist,
            }

        # -----------------------------------------------------------------
        # PHASE 2: STRICT FACE ALIGNMENT (require_face=True AFTER LIVE)
        # -----------------------------------------------------------------
        embedding = None
        if clear_capture:
            align_candidates = [image_bytes]
            if 0 <= liveness.best_frame_index < len(sequence_bytes):
                best_seq = sequence_bytes[liveness.best_frame_index]
                if best_seq != image_bytes:
                    align_candidates.append(best_seq)

            for cand_bytes in align_candidates:
                try:
                    emb, _ = await asyncio.to_thread(
                        extract_canonical_face_embedding_sync, cand_bytes, True
                    )
                    if emb is not None:
                        embedding = emb
                        break
                except ValueError:
                    continue

            if embedding is None:
                return {
                    "status": "alignment_failed",
                    "liveness_status": LivenessStatus.LIVE.value,
                    "user_id": None,
                    "similarity_score": 0.0,
                    "real_score": round(liveness.real_score, 4),
                    "camera_id": clean_cam,
                    "camera_type": clean_cam_type,
                    "track_id": clean_track,
                    "event_time_ist": event_time_ist,
                }

        search_engine = "typesense"

        if not clear_capture or embedding is None:
            user_id = "UNKNOWN"
            name = "Unknown Visitor"
            score = 0.0
            classification = "UNKNOWN"
        else:
            user_id, name, score, classification, search_engine = await asyncio.to_thread(
                identify_face_with_engine, embedding
            )
            if classification == "UNCERTAIN":
                user_id = "UNKNOWN"
                name = "Unknown Visitor"
                classification = "UNKNOWN"

        live_photo_url = save_live_punch_photo(image_bytes, user_id)

        async with ATTENDANCE_PROCESS_LOCK:
            action, current_logs, target_record = await asyncio.to_thread(
                record_attendance_strict,
                user_id=user_id,
                name=name,
                camera_id=clean_cam,
                camera_type=clean_cam_type,
                live_photo_url=live_photo_url,
                score=score,
                classification=classification,
                incoming_embedding=embedding,
            )

        detection_event = {
            "action": action,
            "user_id": user_id,
            "name": name,
            "camera_id": clean_cam,
            "camera_type": clean_cam_type,
            "track_id": clean_track,
            "liveness_status": LivenessStatus.LIVE.value,
            "real_score": round(liveness.real_score, 4),
            "similarity_score": round(score, 4),
            "threshold": RECOGNITION_THRESHOLD,
            "search_engine": search_engine,
            "event_time_ist": event_time_ist,
            "live_photo_url": live_photo_url or get_registered_users_snapshot().get(user_id, {}).get("photo_url", ""),
            "record_id": target_record.get("id") if isinstance(target_record, dict) else None,
        }
        RECENT_CAMERA_DETECTIONS.insert(0, detection_event)
        del RECENT_CAMERA_DETECTIONS[15:]

        if action in ["login_recorded", "logout_recorded", "unknown_detected"]:
            await manager.broadcast({
                "event": "ATTENDANCE_UPDATE",
                "action": action,
                "record": target_record,
                "logs": current_logs,
                "detection": detection_event,
                "event_time_ist": event_time_ist,
                "search_engine": search_engine,
                "recognition_threshold": RECOGNITION_THRESHOLD,
                "vector_store": TYPESENSE_VECTOR_STORE.status(),
                "liveness": LIVENESS_ENGINE.status(),
            })
        elif action not in ["invalid_image", "illegal_gate_operation"]:
            await manager.broadcast({
                "event": "CAMERA_DETECTION",
                "detection": detection_event,
                "event_time_ist": event_time_ist,
                "search_engine": search_engine,
                "recognition_threshold": RECOGNITION_THRESHOLD,
                "vector_store": TYPESENSE_VECTOR_STORE.status(),
                "liveness": LIVENESS_ENGINE.status(),
            })

        return {
            "status": action,
            "liveness_status": LivenessStatus.LIVE.value,
            "real_score": round(liveness.real_score, 4),
            "track_id": clean_track,
            "sequence_id": getattr(liveness, "sequence_id", clean_seq_id),
            "user_id": user_id,
            "name": name,
            "similarity_score": round(score, 4),
            "threshold": RECOGNITION_THRESHOLD,
            "camera_id": clean_cam,
            "camera_type": clean_cam_type,
            "search_engine": search_engine,
            "event_time_ist": event_time_ist,
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

@app.websocket("/ws/attendance")

async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)

    try:
        payload = json.dumps({
            "event": "ATTENDANCE_UPDATE",
            "action": "initial_load",
            "logs": attendance_records,
            "stream_cameras": _serialize_active_stream_cameras(),
            "recent_detections": RECENT_CAMERA_DETECTIONS[:10],
            "security_events": get_recent_security_events(25),
            "vector_store": TYPESENSE_VECTOR_STORE.status(),
            "liveness": LIVENESS_ENGINE.status(),
            "recognition_threshold": RECOGNITION_THRESHOLD,
            "server_time_ist": format_timestamp(get_current_ist()),
        }, default=str)

        await websocket.send_text(payload)

        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
