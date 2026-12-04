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
from typing import Dict, List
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
        LIVE_PUNCHES_DIR,
        MIN_REG_SHARPNESS,
        RECOGNITION_THRESHOLD,
        REGISTERED_USERS,
        TYPESENSE_VECTOR_STORE,
        UNKNOWN_DIR,
        UNKNOWN_THRESHOLD,
        attendance_records,
        calculate_duration,
        clear_unknown_visitors_in_typesense,
        extract_canonical_face_embedding_sync,
        format_timestamp,
        get_current_ist,
        get_db_connection,
        identify_face_strict,
        identify_face_with_engine,
        inspect_registration_face_sync,
        l2_normalize,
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
        LIVE_PUNCHES_DIR,
        MIN_REG_SHARPNESS,
        RECOGNITION_THRESHOLD,
        REGISTERED_USERS,
        TYPESENSE_VECTOR_STORE,
        UNKNOWN_DIR,
        UNKNOWN_THRESHOLD,
        attendance_records,
        calculate_duration,
        clear_unknown_visitors_in_typesense,
        extract_canonical_face_embedding_sync,
        format_timestamp,
        get_current_ist,
        get_db_connection,
        identify_face_strict,
        identify_face_with_engine,
        inspect_registration_face_sync,
        l2_normalize,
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
            }
        )
    return cameras


@app.post("/api/stream/frame")
async def ingest_live_stream_frame(
    file: UploadFile = File(...),
    camera_id: str = Form(...),
    camera_type: str = Form(...),
    mode_info: str = Form(""),
):
    global _LAST_STREAM_HEARTBEAT_TS
    clean_cam = re.sub(r"[^A-Za-z0-9_-]", "", camera_id.strip().upper())[:40]
    if not clean_cam:
        raise HTTPException(status_code=400, detail="Invalid camera_id.")
    frame_bytes = await file.read()
    if not frame_bytes or len(frame_bytes) > 512 * 1024:
        raise HTTPException(status_code=400, detail="Invalid preview frame payload.")

    now_ts = time.time()
    now_ist_str = format_timestamp(get_current_ist())
    LIVE_CAMERA_FRAMES[clean_cam] = {
        "bytes": frame_bytes,
        "camera_type": camera_type.strip().upper()[:20],
        "mode_info": mode_info.strip()[:80],
        "updated_at_ts": now_ts,
        "updated_at_ist": now_ist_str,
    }

    if now_ts - _LAST_STREAM_HEARTBEAT_TS >= 0.8:
        _LAST_STREAM_HEARTBEAT_TS = now_ts
        await manager.broadcast(
            {
                "event": "STREAM_HEARTBEAT",
                "cameras": _serialize_active_stream_cameras(),
                "event_time_ist": now_ist_str,
                "vector_store": TYPESENSE_VECTOR_STORE.status(),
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
        "recognition_threshold": RECOGNITION_THRESHOLD,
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
    image_bytes = await file.read()
    if not image_bytes:
        return JSONResponse(
            status_code=400,
            content={"valid": False, "face_detected": False, "reason": "Empty image upload."},
        )
    result = await asyncio.to_thread(inspect_registration_face_sync, image_bytes)
    return result

@app.get("/api/employees/{emp_id}/photos")

def get_employee_photos_comparison(emp_id: str):
    clean_id = emp_id.strip()

    if clean_id not in REGISTERED_USERS:
        raise HTTPException(status_code=404, detail="Employee not found")

    user_info = REGISTERED_USERS[clean_id]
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

    for uid, data in REGISTERED_USERS.items():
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
    if clean_id not in REGISTERED_USERS:
        raise HTTPException(status_code=404, detail="Employee not found.")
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

    REGISTERED_USERS[clean_id]["vector_count"] = len(combined)
    vector_index = await asyncio.to_thread(sync_employee_to_typesense, clean_id, combined)
    return {
        "status": "success",
        "message": f"Added {len(new_embeddings)} face angle(s) to {REGISTERED_USERS[clean_id]['name']} ({clean_id}) (Typesense Threshold: {RECOGNITION_THRESHOLD:.2f}).",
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

    REGISTERED_USERS.pop(clean_id, None)

    typesense_removed = remove_employee_from_typesense(clean_id)

    # Attendance history is intentionally retained for audit purposes.
    return {
        "status": "success",
        "message": f"Employee {clean_id} deleted. Attendance history was retained.",
        "typesense_index_removed": typesense_removed,
    }

@app.post("/api/attendance/clear-dashboard")

def clear_attendance_dashboard():
    """Back up all attendance rows to JSON, then clear attendance history."""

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

            # Save backup before deleting anything.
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

        raise HTTPException(status_code=500, detail=f"Could not clear attendance: {exc}")
    finally:
        if conn:
            conn.close()

@app.post("/api/attendance/restore-latest-backup")

def restore_latest_attendance_backup():
    backups = sorted(BACKUPS_DIR.glob("attendance_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not backups:
        raise HTTPException(status_code=404, detail="No attendance backup is available.")

    try:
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

                    FROM attendance ORDER BY id DESC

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
        return {"status": "success", "message": f"Restored {len(restored)} attendance records from {backups[0].name}.", "count": len(restored)}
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
):
    try:
        image_bytes = await file.read()
        clear_capture = is_clear.strip().lower() != "false"

        try:
            embedding, _ = await asyncio.to_thread(extract_canonical_face_embedding_sync, image_bytes, False)
        except ValueError:
            return {"status": "invalid_image", "user_id": None, "similarity_score": 0.0}

        search_engine = "typesense"

        if not clear_capture:
            user_id = "UNKNOWN"
            name = "Unknown Visitor"
            score = 0.0
            classification = "UNKNOWN"
        elif embedding is None:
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
                camera_id=camera_id.upper(),
                camera_type=camera_type.upper(),
                live_photo_url=live_photo_url,
                score=score,
                classification=classification,
                incoming_embedding=embedding,
            )

        event_time_ist = format_timestamp(get_current_ist())
        detection_event = {
            "action": action,
            "user_id": user_id,
            "name": name,
            "camera_id": camera_id.upper(),
            "camera_type": camera_type.upper(),
            "similarity_score": round(score, 4),
            "threshold": RECOGNITION_THRESHOLD,
            "search_engine": search_engine,
            "event_time_ist": event_time_ist,
            "live_photo_url": live_photo_url or REGISTERED_USERS.get(user_id, {}).get("photo_url", ""),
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
            })
        elif action not in ["invalid_image", "illegal_gate_operation"]:
            await manager.broadcast({
                "event": "CAMERA_DETECTION",
                "detection": detection_event,
                "event_time_ist": event_time_ist,
                "search_engine": search_engine,
                "recognition_threshold": RECOGNITION_THRESHOLD,
                "vector_store": TYPESENSE_VECTOR_STORE.status(),
            })

        return {
            "status": action,
            "user_id": user_id,
            "name": name,
            "similarity_score": round(score, 4),
            "threshold": RECOGNITION_THRESHOLD,
            "camera_id": camera_id.upper(),
            "camera_type": camera_type.upper(),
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
            "vector_store": TYPESENSE_VECTOR_STORE.status(),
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
