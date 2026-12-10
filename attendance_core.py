import io
import json
import os
import threading
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymysql
import pytz
import torch
from dbutils.pooled_db import PooledDB
from dotenv import load_dotenv
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image, ImageOps, UnidentifiedImageError
from pymysql.cursors import DictCursor

if __package__:
    from .liveness import (
        LivenessEvaluation,
        LivenessStatus,
        MiniFASNetOnnxEngine,
        TemporalLivenessAnalyzer,
        load_liveness_config,
    )
    from .typesense_vector_store import (
        TYPESENSE_VECTOR_STORE,
        TypesenseVectorStoreError,
    )
else:
    from liveness import (
        LivenessEvaluation,
        LivenessStatus,
        MiniFASNetOnnxEngine,
        TemporalLivenessAnalyzer,
        load_liveness_config,
    )
    from typesense_vector_store import (
        TYPESENSE_VECTOR_STORE,
        TypesenseVectorStoreError,
    )

load_dotenv(Path(__file__).resolve().parent / ".env")

BASE_DIR = Path(__file__).resolve().parent

CAPTURES_DIR = BASE_DIR / "captures"

UNKNOWN_DIR = CAPTURES_DIR / "unknown"

LIVE_PUNCHES_DIR = CAPTURES_DIR / "live_punches"

EMPLOYEE_PHOTOS_DIR = BASE_DIR / "employee_photos"

BACKUPS_DIR = BASE_DIR / "backups"

for directory in (CAPTURES_DIR, UNKNOWN_DIR, LIVE_PUNCHES_DIR, EMPLOYEE_PHOTOS_DIR, BACKUPS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

IST = pytz.timezone("Asia/Kolkata")

RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", "0.90"))

UNKNOWN_THRESHOLD = float(os.getenv("UNKNOWN_THRESHOLD", "0.90"))

MIN_REG_SHARPNESS = float(os.getenv("MIN_REGISTRATION_SHARPNESS", "45.0"))

try:
    DASHBOARD_REFRESH_INTERVAL = int(os.getenv("DASHBOARD_REFRESH_INTERVAL", "15"))
    if DASHBOARD_REFRESH_INTERVAL < 3:
        DASHBOARD_REFRESH_INTERVAL = 3
except ValueError:
    DASHBOARD_REFRESH_INTERVAL = 15

GPU_MODEL_LOCK = threading.Lock()
REGISTERED_USERS_LOCK = threading.RLock()
_TYPESENSE_RESYNC_LOCK = threading.Lock()
_LAST_TYPESENSE_RESYNC_AT: float = 0.0

DB_POOL = PooledDB(
    creator=pymysql,
    maxconnections=20,
    mincached=3,
    maxcached=10,
    maxshared=0,
    blocking=True,
    host=os.getenv("DB_HOST", "127.0.0.1"),
    port=int(os.getenv("DB_PORT", 3306)),
    user=os.getenv("DB_USER", "ai_attendance"),
    password=os.getenv("DB_PASSWORD", ""),
    database=os.getenv("DB_NAME", "Ai_attendance"),
    cursorclass=DictCursor,
    autocommit=True,
    charset="utf8mb4"
)

def get_db_connection():
    return DB_POOL.connection()

def get_current_ist() -> datetime:
    return datetime.now(IST)

def format_timestamp(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")

def calculate_duration(start_str: str, end_dt: datetime) -> str:
    try:
        start_dt = datetime.strptime(start_str, "%Y-%m-%d %H:%M:%S")
        start_dt = IST.localize(start_dt)
        delta = end_dt - start_dt
        total_seconds = max(0, int(delta.total_seconds()))
        hrs, rem = divmod(total_seconds, 3600)
        mins, secs = divmod(rem, 60)
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    except Exception:
        return "00:00:00"

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

mtcnn_aligner = MTCNN(image_size=160, margin=14, keep_all=False, post_process=True, device=device)

resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

def l2_normalize(vec: Any) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).flatten()
    norm = np.linalg.norm(arr)
    if norm == 0 or np.isnan(norm):
        return arr

    return arr / norm

def _decode_normalized_pil_and_cv(
    image_bytes: bytes, max_dim: int = 1920
) -> Tuple[np.ndarray, Image.Image]:
    """Decode uploaded image bytes safely, fix phone EXIF rotation, and cap giant dimensions."""
    if not image_bytes:
        raise ValueError("Empty image buffer.")
    try:
        pil_raw = Image.open(io.BytesIO(image_bytes))
        pil_rgb = ImageOps.exif_transpose(pil_raw).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            "Unsupported or corrupted image file. Please upload a valid JPEG or PNG photo."
        ) from exc

    w, h = pil_rgb.size
    if w <= 0 or h <= 0:
        raise ValueError("Invalid image dimensions.")
    if max(w, h) > max_dim:
        scale = float(max_dim) / float(max(w, h))
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        pil_rgb = pil_rgb.resize(new_size, Image.Resampling.LANCZOS)

    cv_bgr = cv2.cvtColor(np.array(pil_rgb), cv2.COLOR_RGB2BGR)
    if cv_bgr is None or cv_bgr.size == 0:
        raise ValueError("Invalid image buffer.")
    return cv_bgr, pil_rgb


def extract_canonical_face_embedding_sync(image_bytes: bytes, require_face: bool = True) -> Tuple[Optional[np.ndarray], Optional[Image.Image]]:
    _cv_img, img = _decode_normalized_pil_and_cv(image_bytes)

    with GPU_MODEL_LOCK:
        face_tensor = mtcnn_aligner(img)

        if face_tensor is None:
            if require_face:
                raise ValueError("No aligned face detected. Ensure face is directly facing camera.")

            w, h = img.size
            if min(w, h) >= 60:
                img_resized = img.resize((160, 160), Image.Resampling.LANCZOS)
                tensor_fallback = torch.from_numpy(np.array(img_resized).transpose((2, 0, 1))).float()
                tensor_fallback = (tensor_fallback - 127.5) / 128.0

                with torch.no_grad():
                    raw_emb = resnet(tensor_fallback.unsqueeze(0).to(device)).squeeze().cpu().numpy()

                return l2_normalize(raw_emb), img_resized

            return None, None

        with torch.no_grad():
            face_tensor = face_tensor.unsqueeze(0).to(device)
            raw_emb = resnet(face_tensor).squeeze().cpu().numpy()

        aligned_pil = None

        try:
            aligned_np = face_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
            aligned_np = ((aligned_np * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
            aligned_pil = Image.fromarray(aligned_np)
        except Exception:
            aligned_pil = img

    return l2_normalize(raw_emb), aligned_pil


def compute_image_sharpness(cv_img: Optional[np.ndarray]) -> float:
    """Compute Laplacian variance sharpness score on a BGR OpenCV image."""
    if cv_img is None or cv_img.size == 0:
        return 0.0
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def inspect_registration_face_sync(image_bytes: bytes) -> Dict[str, Any]:
    """Validate sharpness, face count, and canonical alignment without mutating shared state."""
    try:
        cv_img, rgb_img = _decode_normalized_pil_and_cv(image_bytes)
    except ValueError as exc:
        return {
            "valid": False,
            "face_detected": False,
            "face_count": 0,
            "sharpness": 0.0,
            "min_sharpness": MIN_REG_SHARPNESS,
            "reason": str(exc),
        }

    h_img, w_img = cv_img.shape[:2]
    sharpness = round(compute_image_sharpness(cv_img), 1)

    with GPU_MODEL_LOCK:
        boxes, _ = mtcnn_aligner.detect(rgb_img)

    face_count = 0 if boxes is None else len(boxes)
    if face_count == 0:
        return {
            "valid": False,
            "face_detected": False,
            "face_count": 0,
            "sharpness": sharpness,
            "min_sharpness": MIN_REG_SHARPNESS,
            "width": w_img,
            "height": h_img,
            "reason": "No face detected. Ensure good lighting and face the camera directly.",
        }

    if face_count > 1:
        return {
            "valid": False,
            "face_detected": True,
            "face_count": face_count,
            "sharpness": sharpness,
            "min_sharpness": MIN_REG_SHARPNESS,
            "width": w_img,
            "height": h_img,
            "reason": f"{face_count} faces detected. Keep only 1 person in the frame.",
        }

    try:
        emb, _ = extract_canonical_face_embedding_sync(image_bytes, require_face=True)
    except ValueError as err:
        return {
            "valid": False,
            "face_detected": False,
            "face_count": face_count,
            "sharpness": sharpness,
            "min_sharpness": MIN_REG_SHARPNESS,
            "width": w_img,
            "height": h_img,
            "reason": str(err),
        }

    if emb is None:
        return {
            "valid": False,
            "face_detected": False,
            "face_count": face_count,
            "sharpness": sharpness,
            "min_sharpness": MIN_REG_SHARPNESS,
            "width": w_img,
            "height": h_img,
            "reason": "Could not extract face embedding.",
        }

    if sharpness < MIN_REG_SHARPNESS:
        return {
            "valid": False,
            "face_detected": True,
            "face_count": face_count,
            "sharpness": sharpness,
            "min_sharpness": MIN_REG_SHARPNESS,
            "width": w_img,
            "height": h_img,
            "reason": f"Image is blurry (sharpness {sharpness:.1f} < {MIN_REG_SHARPNESS:.0f}). Capture again steadily.",
        }

    return {
        "valid": True,
        "face_detected": True,
        "face_count": face_count,
        "sharpness": sharpness,
        "min_sharpness": MIN_REG_SHARPNESS,
        "width": w_img,
        "height": h_img,
        "reason": f"Clear front face ready (sharpness {sharpness:.1f}).",
    }

REGISTERED_USERS: Dict[str, Dict[str, Any]] = {}


def get_registered_users_snapshot() -> Dict[str, Dict[str, Any]]:
    """Thread-safe shallow snapshot of REGISTERED_USERS for concurrent readers."""
    with REGISTERED_USERS_LOCK:
        return {k: dict(v) for k, v in REGISTERED_USERS.items()}


attendance_records: List[Dict[str, Any]] = []

ATTENDANCE_PUNCH_COOLDOWN: Dict[str, float] = {}

LIVENESS_CONFIG = load_liveness_config(BASE_DIR)
LIVENESS_ENGINE = MiniFASNetOnnxEngine(LIVENESS_CONFIG)
LIVENESS_ANALYZER = TemporalLivenessAnalyzer(LIVENESS_ENGINE, LIVENESS_CONFIG)

RECENT_SECURITY_EVENTS: List[Dict[str, Any]] = []
SECURITY_EVENT_COOLDOWN: Dict[str, float] = {}
SECURITY_EVENT_LOCK = threading.Lock()


def _detect_face_box_for_liveness(bgr_image: np.ndarray) -> Optional[List[float]]:
    """Locate largest face bounding box for uncropped raw images via MTCNN."""
    if bgr_image is None or bgr_image.size == 0:
        return None
    rgb_img = Image.fromarray(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB))
    with GPU_MODEL_LOCK:
        boxes, _ = mtcnn_aligner.detect(rgb_img)
    if boxes is None or len(boxes) == 0:
        return None
    primary = max(boxes, key=lambda b: max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1])))
    return [float(v) for v in primary]


def evaluate_liveness_sequence_sync(
    frame_bytes_list: List[bytes],
    *,
    is_context_crop: bool = False,
    sequence_started_at: Optional[float] = None,
    sequence_id: str = "",
    track_id: str = "",
    camera_id: str = "",
    frame_timestamps: Optional[List[float]] = None,
) -> LivenessEvaluation:
    """Evaluate a multi-frame video sequence synchronously on CPU ONNXRuntime."""
    detector_fn = None if is_context_crop else _detect_face_box_for_liveness
    return LIVENESS_ANALYZER.evaluate_jpeg_sequence(
        frame_bytes_list,
        is_context_crop=is_context_crop,
        sequence_started_at=sequence_started_at,
        face_box_detector=detector_fn,
        sequence_id=sequence_id,
        track_id=track_id,
        camera_id=camera_id,
        frame_timestamps=frame_timestamps,
    )


def log_security_event(
    camera_id: str,
    track_id: str,
    event_type: str,
    model_version: str = "",
) -> Optional[Dict[str, Any]]:
    """Persist security metadata (no raw frames/biometrics) with per-track deduplication."""
    clean_cam = str(camera_id or "UNKNOWN_CAM")[:50]
    clean_track = str(track_id or "unknown_track")[:64]
    clean_type = str(event_type or "liveness_uncertain")[:50]
    clean_ver = str(model_version or LIVENESS_CONFIG.model_version)[:100]

    now_ts = time.time()
    dedup_key = f"{clean_cam}:{clean_track}:{clean_type}"
    with SECURITY_EVENT_LOCK:
        last_ts = SECURITY_EVENT_COOLDOWN.get(dedup_key, 0.0)
        if now_ts - last_ts < LIVENESS_CONFIG.spoof_cooldown_seconds:
            return None
        SECURITY_EVENT_COOLDOWN[dedup_key] = now_ts

    created_ist = format_timestamp(get_current_ist())
    event_row: Dict[str, Any] = {
        "id": None,
        "camera_id": clean_cam,
        "track_id": clean_track,
        "event_type": clean_type,
        "model_version": clean_ver,
        "created_at": created_ist,
    }

    conn = None
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO security_events (camera_id, track_id, event_type, model_version)
                   VALUES (%s, %s, %s, %s)""",
                (clean_cam, clean_track, clean_type, clean_ver),
            )
            event_row["id"] = cur.lastrowid
    except Exception as exc:
        print(f"[SECURITY EVENT DB ERROR] -> {exc}")
    finally:
        if conn:
            conn.close()

    with SECURITY_EVENT_LOCK:
        RECENT_SECURITY_EVENTS.insert(0, event_row)
        del RECENT_SECURITY_EVENTS[LIVENESS_CONFIG.max_events_history :]

    return event_row


def get_recent_security_events(limit: int = 50) -> List[Dict[str, Any]]:
    capped = max(1, min(LIVENESS_CONFIG.max_events_history, int(limit)))
    with SECURITY_EVENT_LOCK:
        return list(RECENT_SECURITY_EVENTS[:capped])


def sync_typesense_index() -> Dict[str, Any]:
    """Build primary Typesense indexes directly from MySQL without storing NumPy vectors in memory."""
    conn = None
    emp_rows: List[Dict[str, Any]] = []
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute("SELECT emp_id, name, embedding_json FROM employees")
            emp_rows = list(cur.fetchall() or [])
    except Exception as exc:
        print(f"[TYPESENSE SYNC DB ERROR] -> {exc}")
        return {"enabled": True, "synced": False, "count": 0}
    finally:
        if conn:
            conn.close()

    try:
        TYPESENSE_VECTOR_STORE.ensure_collection()
        count = 0
        for row in emp_rows:
            vec_list = parse_stored_embeddings(row.get("embedding_json", ""))
            if not vec_list:
                continue
            count += TYPESENSE_VECTOR_STORE.upsert_employee_embeddings(
                str(row["emp_id"]),
                str(row.get("name", "")),
                vec_list,
            )
        unknown_count = _sync_active_unknowns_to_typesense()
        print(
            f"[*] Typesense-only index synchronized: {count} employee face embeddings"
            f" (+ {unknown_count} active unknown visitor embeddings). In-memory NumPy vector cache removed."
        )
        return {
            "enabled": True,
            "synced": True,
            "count": count,
            "unknown_count": unknown_count,
        }
    except TypesenseVectorStoreError as error:
        print(f"[TYPESENSE SYNC ERROR] -> {error}")
        return {"enabled": True, "synced": False, "count": 0}


def sync_unknown_visitor_to_typesense(
    record_id: int, login_time: str, embedding: Any
) -> bool:
    """Index one active unknown visitor embedding directly in Typesense."""
    if embedding is None:
        return False
    try:
        TYPESENSE_VECTOR_STORE.upsert_unknown_visitor_embedding(
            record_id, login_time, embedding
        )
        return True
    except TypesenseVectorStoreError as error:
        print(f"[TYPESENSE UNKNOWN INDEX ERROR] -> {error}")
        return False


def remove_unknown_visitor_from_typesense(record_id: int) -> bool:
    """Remove an unknown visitor vector after checkout."""
    try:
        TYPESENSE_VECTOR_STORE.delete_unknown_visitor_embedding(record_id)
        return True
    except TypesenseVectorStoreError as error:
        print(f"[TYPESENSE UNKNOWN DELETE ERROR] -> {error}")
        return False


def clear_unknown_visitors_in_typesense() -> bool:
    """Clear active unknown visitor vectors when dashboard is cleared."""
    try:
        TYPESENSE_VECTOR_STORE.clear_unknown_visitor_embeddings()
        return True
    except TypesenseVectorStoreError as error:
        print(f"[TYPESENSE UNKNOWN CLEAR ERROR] -> {error}")
        return False


def _sync_active_unknowns_to_typesense() -> int:
    """Populate Typesense unknown visitor index on startup for active last-18h records."""
    now_ist = get_current_ist()
    cutoff_str = format_timestamp(now_ist - timedelta(hours=18))
    now_str = format_timestamp(now_ist)
    conn = None
    candidates: List[Dict[str, Any]] = []
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, photo_url, login_time
                   FROM attendance
                   WHERE user_id=%s AND status=%s
                     AND login_time >= %s AND login_time <= %s
                   ORDER BY id DESC LIMIT 100""",
                ("UNKNOWN", "UNAUTHORIZED", cutoff_str, now_str),
            )
            candidates = list(cur.fetchall() or [])
    except Exception as exc:
        print(f"[TYPESENSE UNKNOWN WARMUP SKIP] -> {exc}")
        return 0
    finally:
        if conn:
            conn.close()

    TYPESENSE_VECTOR_STORE.ensure_unknown_collection()
    synced = 0
    for record in candidates:
        vec = _load_unknown_record_embedding(record)
        if vec is None:
            continue
        TYPESENSE_VECTOR_STORE.upsert_unknown_visitor_embedding(
            int(record["id"]), str(record.get("login_time", "")), vec
        )
        synced += 1
    return synced


def sync_employee_to_typesense(
    emp_id: str, embeddings: Optional[List[np.ndarray]] = None
) -> Dict[str, Any]:
    """Index one employee in Typesense directly (reads from MySQL if transient embeddings are not passed)."""
    with REGISTERED_USERS_LOCK:
        employee = dict(REGISTERED_USERS[emp_id]) if emp_id in REGISTERED_USERS else None
    if employee is None:
        return {"enabled": True, "synced": False, "count": 0}

    vec_list = list(embeddings) if embeddings is not None else []
    emp_name = str(employee.get("name", ""))
    if not vec_list:
        conn = None
        try:
            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT name, embedding_json FROM employees WHERE emp_id=%s LIMIT 1",
                    (emp_id,),
                )
                row = cur.fetchone()
                if row:
                    emp_name = str(row.get("name") or emp_name)
                    vec_list = parse_stored_embeddings(row.get("embedding_json", ""))
        except Exception as exc:
            print(f"[TYPESENSE EMPLOYEE FETCH ERROR] -> {exc}")
            return {"enabled": True, "synced": False, "count": 0}
        finally:
            if conn:
                conn.close()

    if not vec_list:
        return {"enabled": True, "synced": False, "count": 0}

    try:
        count = TYPESENSE_VECTOR_STORE.upsert_employee_embeddings(
            emp_id,
            emp_name,
            vec_list,
        )
        return {"enabled": True, "synced": True, "count": count}
    except TypesenseVectorStoreError as error:
        print(f"[TYPESENSE REGISTRATION ERROR] -> {error}")
        return {"enabled": True, "synced": False, "count": 0}


def remove_employee_from_typesense(emp_id: str) -> bool:
    """Remove an employee's Typesense vectors after MySQL deletion."""
    try:
        TYPESENSE_VECTOR_STORE.delete_employee_embeddings(emp_id)
        return True
    except TypesenseVectorStoreError as error:
        print(f"[TYPESENSE DELETE ERROR] -> {error}")
        return False

def parse_stored_embeddings(json_str: str) -> List[np.ndarray]:
    try:
        data = json.loads(json_str)
        vectors = []

        if isinstance(data, list):
            if len(data) > 0 and isinstance(data[0], (int, float)):
                flat = l2_normalize(data)
                if len(flat) == 512:
                    vectors.append(flat)
            else:
                for item in data:
                    flat = l2_normalize(item)
                    if len(flat) == 512:
                        vectors.append(flat)

        return vectors
    except Exception as e:
        print(f"[EMBEDDING PARSE ERROR] -> {e}")
        return []

def init_db_and_load_state():
    global attendance_records, REGISTERED_USERS
    conn = None

    try:
        conn = get_db_connection()

        with conn.cursor() as cur:
            cur.execute("""

                CREATE TABLE IF NOT EXISTS employees (

                    id INT AUTO_INCREMENT PRIMARY KEY,

                    emp_id VARCHAR(50) UNIQUE NOT NULL,

                    name VARCHAR(100) NOT NULL,

                    photo_url VARCHAR(255) DEFAULT '',

                    latest_live_photo VARCHAR(255) DEFAULT '',

                    latest_live_timestamp VARCHAR(50) DEFAULT '',

                    embedding_json LONGTEXT NOT NULL,

                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                    INDEX idx_emp_id (emp_id)

                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

            """)

            cur.execute("""

                CREATE TABLE IF NOT EXISTS attendance (

                    id INT AUTO_INCREMENT PRIMARY KEY,

                    user_id VARCHAR(50) NOT NULL,

                    name VARCHAR(100) NOT NULL,

                    camera_id VARCHAR(50) NOT NULL DEFAULT 'SYSTEM_CAM',

                    photo_url LONGTEXT,

                    live_photo_url LONGTEXT,

                    registered_photo_url VARCHAR(255) DEFAULT '',

                    similarity_score VARCHAR(20) DEFAULT '-',

                    login_time VARCHAR(50),

                    logout_time VARCHAR(50) DEFAULT '-',

                    duration VARCHAR(50) DEFAULT '-',

                    status VARCHAR(50) DEFAULT 'IN OFFICE',

                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                    INDEX idx_user_status (user_id, status),

                    INDEX idx_login_date (login_time)

                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

            """)

            cur.execute("""

                CREATE TABLE IF NOT EXISTS security_events (

                    id INT AUTO_INCREMENT PRIMARY KEY,

                    camera_id VARCHAR(50) NOT NULL,

                    track_id VARCHAR(64) NOT NULL,

                    event_type VARCHAR(50) NOT NULL,

                    model_version VARCHAR(100) NOT NULL DEFAULT '',

                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                    INDEX idx_security_created (created_at),

                    INDEX idx_security_type (event_type, created_at)

                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

            """)

            cur.execute("SELECT emp_id, name, photo_url, latest_live_photo, latest_live_timestamp, embedding_json FROM employees")
            emp_rows = cur.fetchall()

            with REGISTERED_USERS_LOCK:
                REGISTERED_USERS.clear()

                for er in emp_rows:
                    vec_list = parse_stored_embeddings(er["embedding_json"])

                    if vec_list:
                        REGISTERED_USERS[er["emp_id"]] = {
                            "name": er["name"],
                            "photo_url": er.get("photo_url", ""),
                            "latest_live_photo": er.get("latest_live_photo", ""),
                            "latest_live_timestamp": er.get("latest_live_timestamp", ""),
                            "vector_count": len(vec_list),
                        }

            sync_typesense_index()

            cur.execute("""

                SELECT id, user_id, name, camera_id, photo_url, live_photo_url, registered_photo_url,

                       similarity_score, login_time, logout_time, duration, status

                FROM attendance ORDER BY id DESC LIMIT 1000

            """)

            rows = cur.fetchall()
            attendance_records = list(rows) if rows else []
            print(f"[*] Restored {len(attendance_records)} attendance logs from database.")

            cur.execute("""

                SELECT id, camera_id, track_id, event_type, model_version,

                       UNIX_TIMESTAMP(created_at) AS created_epoch

                FROM security_events ORDER BY id DESC LIMIT 100

            """)
            sec_rows = []
            for srow in cur.fetchall() or []:
                epoch_val = srow.pop("created_epoch", None)
                srow["created_at"] = (
                    format_timestamp(datetime.fromtimestamp(float(epoch_val), IST))
                    if epoch_val is not None
                    else format_timestamp(get_current_ist())
                )
                sec_rows.append(srow)
            with SECURITY_EVENT_LOCK:
                RECENT_SECURITY_EVENTS.clear()
                RECENT_SECURITY_EVENTS.extend(sec_rows)
            print(
                f"[*] Liveness engine ready={LIVENESS_ENGINE.is_available} "
                f"(model={LIVENESS_CONFIG.model_version}) | Restored {len(RECENT_SECURITY_EVENTS)} security events."
            )
    except Exception as e:
        print(f"[DB INIT ERROR] -> {traceback.format_exc()}")
    finally:
        if conn: conn.close()

def save_live_punch_photo(image_bytes: bytes, user_id: str) -> str:
    timestamp = int(time.time() * 1000)
    filename = f"{user_id}_live_{timestamp}.jpg"
    dest_dir = UNKNOWN_DIR if user_id == "UNKNOWN" else LIVE_PUNCHES_DIR
    filepath = dest_dir / filename

    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img.save(filepath, "JPEG", quality=95)
        rel_sub = "unknown" if user_id == "UNKNOWN" else "live_punches"
        return f"/captures/{rel_sub}/{filename}"
    except Exception:
        return ""

def _load_unknown_record_embedding(record: Dict[str, Any]) -> Optional[np.ndarray]:
    photo_url = str(record.get("photo_url") or "").strip()
    filename = Path(photo_url.split("?", 1)[0]).name
    if not filename:
        return None

    photo_path = (UNKNOWN_DIR / filename).resolve()
    if photo_path.parent != UNKNOWN_DIR.resolve() or not photo_path.is_file():
        return None

    try:
        embedding, _ = extract_canonical_face_embedding_sync(
            photo_path.read_bytes(), require_face=False
        )
        if embedding is None:
            return None
        return l2_normalize(embedding)
    except Exception as exc:
        record_id = record.get("id")
        print(f"[UNKNOWN MATCH SKIP] Could not encode attendance photo {record_id}: {exc}")
        return None

def _find_active_unknown_match(
    incoming_embedding: Optional[np.ndarray], now_ist: datetime
) -> Optional[Dict[str, Any]]:
    if incoming_embedding is None:
        return None

    incoming = l2_normalize(incoming_embedding)
    cutoff_str = format_timestamp(now_ist - timedelta(hours=18))
    now_str = format_timestamp(now_ist)
    conn = None

    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, user_id, name, camera_id, photo_url, live_photo_url,
                          registered_photo_url, similarity_score, login_time,
                          logout_time, duration, status
                   FROM attendance
                   WHERE user_id=%s AND status=%s
                     AND login_time >= %s AND login_time <= %s
                   ORDER BY id DESC""",
                ("UNKNOWN", "UNAUTHORIZED", cutoff_str, now_str),
            )
            candidates = list(cur.fetchall() or [])
    finally:
        if conn:
            conn.close()

    active_map: Dict[int, Dict[str, Any]] = {}
    for record in candidates:
        try:
            active_map[int(record["id"])] = record
        except (KeyError, TypeError, ValueError):
            continue

    if not active_map:
        return None

    # Pure Typesense unknown visitor vector search (no in-memory NumPy fallback)
    try:
        for record in candidates:
            rid = int(record["id"])
            if not TYPESENSE_VECTOR_STORE.has_unknown_id(rid):
                loaded = _load_unknown_record_embedding(record)
                if loaded is not None:
                    TYPESENSE_VECTOR_STORE.upsert_unknown_visitor_embedding(
                        rid, str(record.get("login_time", "")), loaded
                    )
        ts_hit = TYPESENSE_VECTOR_STORE.search_best_unknown_embedding(
            incoming, set(active_map.keys())
        )
        if ts_hit is not None and float(ts_hit["similarity"]) >= RECOGNITION_THRESHOLD:
            return active_map.get(int(ts_hit["record_id"]))
    except TypesenseVectorStoreError as error:
        print(f"[TYPESENSE UNKNOWN SEARCH ERROR] -> {error}")

    return None

def identify_face_with_engine(incoming_embedding: np.ndarray) -> Tuple[str, str, float, str, str]:
    """Identify face strictly via Typesense at the fixed recognition threshold (no NumPy vector cache)."""
    global _LAST_TYPESENSE_RESYNC_AT
    in_vec = l2_normalize(incoming_embedding)
    best_user_id = "UNKNOWN"
    best_name = "Unknown Visitor"
    highest_score = 0.0
    classification = "UNKNOWN"
    search_engine = "typesense"

    users_snapshot = get_registered_users_snapshot()
    if users_snapshot:
        active_ids = set(users_snapshot)
        try:
            typesense_match = TYPESENSE_VECTOR_STORE.search_best_employee_embedding(
                in_vec,
                active_ids,
            )
            if typesense_match is None:
                should_resync = False
                now_ts = time.time()
                with _TYPESENSE_RESYNC_LOCK:
                    if now_ts - _LAST_TYPESENSE_RESYNC_AT >= 60.0:
                        _LAST_TYPESENSE_RESYNC_AT = now_ts
                        should_resync = True
                if should_resync:
                    sync_typesense_index()
                    typesense_match = TYPESENSE_VECTOR_STORE.search_best_employee_embedding(
                        in_vec,
                        active_ids,
                    )
            if typesense_match is not None:
                best_user_id = typesense_match["emp_id"]
                best_name = users_snapshot.get(best_user_id, {}).get("name", typesense_match.get("name", ""))
                highest_score = float(typesense_match["similarity"])
        except TypesenseVectorStoreError as error:
            search_engine = "typesense_error"
            print(f"[TYPESENSE SEARCH ERROR] -> {error}")

    if highest_score >= RECOGNITION_THRESHOLD:
        classification = "REGISTERED"
    elif UNKNOWN_THRESHOLD < RECOGNITION_THRESHOLD and highest_score >= UNKNOWN_THRESHOLD:
        best_user_id = "UNCERTAIN"
        best_name = "Evaluating..."
        classification = "UNCERTAIN"
    else:
        best_user_id = "UNKNOWN"
        best_name = "Unknown Visitor"
        classification = "UNKNOWN"

    print(
        f"[RECOGNITION LOG | Engine: {search_engine.upper()} | Threshold: {RECOGNITION_THRESHOLD:.2f}] "
        f"Score: {highest_score:.4f} | Class: {classification} | Target: {best_user_id} ({best_name})"
    )
    return best_user_id, best_name, highest_score, classification, search_engine


def identify_face_strict(incoming_embedding: np.ndarray) -> Tuple[str, str, float, str]:
    user_id, name, score, classification, _engine = identify_face_with_engine(incoming_embedding)
    return user_id, name, score, classification

def record_attendance_strict(user_id: str, name: str, camera_id: str, camera_type: str, live_photo_url: str, score: float, classification: str, incoming_embedding: Optional[np.ndarray] = None):
    global attendance_records, ATTENDANCE_PUNCH_COOLDOWN, REGISTERED_USERS
    now_ist = get_current_ist()
    time_str = format_timestamp(now_ist)
    today_str = now_ist.strftime("%Y-%m-%d")
    current_ts = time.time()
    score_display = f"{score:.4f}"

    # 1. HARDWARE GATE SANITY CHECK
    login_only_cameras = {"SYSTEM_CAM", "LAPTOP_CAM", "OFFICE_RTSP_LOGIN"}
    logout_only_cameras = {"OFFICE_RTSP", "OFFICE_RTSP_LOGOUT", "LAPTOP_LOGOUT_CAM"}

    if camera_id in login_only_cameras and camera_type != "LOGIN":
        print(f"[SECURITY REJECT] {camera_id} attempted illegal checkout! Denied.")
        return "illegal_gate_operation", attendance_records, None

    if camera_id in logout_only_cameras and camera_type != "LOGOUT":
        print(f"[SECURITY REJECT] {camera_id} attempted illegal check-in! Denied.")
        return "illegal_gate_operation", attendance_records, None

    if classification == "UNCERTAIN":
        return "uncertain_suppressed", attendance_records, None

    is_unknown = classification == "UNKNOWN" or user_id == "UNKNOWN"
    cooldown_key = f"{camera_id}_{user_id}"

    if not is_unknown and current_ts - ATTENDANCE_PUNCH_COOLDOWN.get(cooldown_key, 0.0) < 10.0:
        return "cooldown_throttled", attendance_records, None

    with REGISTERED_USERS_LOCK:
        registered_photo = REGISTERED_USERS.get(user_id, {}).get("photo_url", "")

    # Update employee's live snapshot link in master state and database
    if classification == "REGISTERED":
        with REGISTERED_USERS_LOCK:
            in_users = user_id in REGISTERED_USERS
            if in_users:
                REGISTERED_USERS[user_id]["latest_live_photo"] = live_photo_url
                REGISTERED_USERS[user_id]["latest_live_timestamp"] = time_str
        if in_users:
            conn_up = None

            try:
                conn_up = get_db_connection()

                with conn_up.cursor() as cur:
                    cur.execute(
                        "UPDATE employees SET latest_live_photo=%s, latest_live_timestamp=%s WHERE emp_id=%s",
                        (live_photo_url, time_str, user_id)
                    )
            except Exception as e:
                print(f"[LIVE PHOTO LINK ERROR] -> {e}")
            finally:
                if conn_up: conn_up.close()

    # -------------------------------------------------------------------------

    # CASE A: UNKNOWN VISITOR LOGIC
    # -------------------------------------------------------------------------

    if classification == "UNKNOWN" or user_id == "UNKNOWN":
        # UNKNOWN is shared by all unregistered people. Match the incoming face
        # to an active login photo before suppressing a login or recording logout.
        active_unknown = _find_active_unknown_match(incoming_embedding, now_ist)

        if camera_type == "LOGOUT":
            if active_unknown:
                try:
                    login_dt = IST.localize(
                        datetime.strptime(
                            str(active_unknown["login_time"]),
                            "%Y-%m-%d %H:%M:%S",
                        )
                    )
                    elapsed_seconds = (now_ist - login_dt).total_seconds()
                except (KeyError, TypeError, ValueError):
                    elapsed_seconds = 45.0

                if 0.0 <= elapsed_seconds < 45.0:
                    print(
                        "[UNKNOWN LOGOUT DEBOUNCED] Ignored matching face "
                        f"{elapsed_seconds:.1f}s after login."
                    )
                    return "cooldown_throttled", attendance_records, None

                duration_calc = calculate_duration(str(active_unknown["login_time"]), now_ist)
                conn = None
                try:
                    conn = get_db_connection()
                    with conn.cursor() as cur:
                        cur.execute(
                            """UPDATE attendance
                               SET logout_time=%s, duration=%s, status=%s,
                                   live_photo_url=%s, camera_id=%s
                               WHERE id=%s AND status=%s""",
                            (
                                time_str,
                                duration_calc,
                                "CHECKED OUT",
                                live_photo_url,
                                camera_id,
                                active_unknown["id"],
                                "UNAUTHORIZED",
                            ),
                        )
                        if cur.rowcount != 1:
                            return "no_active_login_found", attendance_records, None
                finally:
                    if conn: conn.close()

                target_record = next(
                    (
                        record
                        for record in attendance_records
                        if record.get("id") == active_unknown["id"]
                    ),
                    active_unknown,
                )
                target_record["logout_time"] = time_str
                target_record["duration"] = duration_calc
                target_record["status"] = "CHECKED OUT"
                target_record["live_photo_url"] = live_photo_url
                target_record["camera_id"] = camera_id

                if not any(
                    record.get("id") == active_unknown["id"]
                    for record in attendance_records
                ):
                    attendance_records.insert(0, target_record)

                remove_unknown_visitor_from_typesense(int(active_unknown["id"]))
                return "logout_recorded", attendance_records, target_record

            # Reject unknown logout without prior unauthorized login
            print(
                "[UNKNOWN LOGOUT REJECTED] No matching active visitor login "
                "was found."
            )
            return "no_active_login_found", attendance_records, None
        elif camera_type == "LOGIN":
            if active_unknown:
                return "unknown_suppressed", attendance_records, None
            if TYPESENSE_VECTOR_STORE.status().get("last_error"):
                outage_key = f"{camera_id}_UNKNOWN_OUTAGE"
                if current_ts - ATTENDANCE_PUNCH_COOLDOWN.get(outage_key, 0.0) < 15.0:
                    return "unknown_suppressed", attendance_records, None
                ATTENDANCE_PUNCH_COOLDOWN[outage_key] = current_ts

            new_entry = {
                "id": None, "user_id": "UNKNOWN", "name": "Unknown Visitor",
                "camera_id": camera_id, "photo_url": live_photo_url,
                "live_photo_url": live_photo_url, "registered_photo_url": "",
                "similarity_score": score_display,
                "login_time": time_str, "logout_time": "-", "duration": "-",
                "status": "UNAUTHORIZED"
            }

            conn = None

            try:
                conn = get_db_connection()

                with conn.cursor() as cur:
                    cur.execute(
                        """INSERT INTO attendance (user_id, name, camera_id, photo_url, live_photo_url,

                                                   registered_photo_url, similarity_score, login_time,

                                                   logout_time, duration, status)

                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                        ("UNKNOWN", "Unknown Visitor", camera_id, live_photo_url, live_photo_url,
                         "", score_display, time_str, "-", "-", "UNAUTHORIZED")
                    )

                    new_entry["id"] = cur.lastrowid
            finally:
                if conn: conn.close()

            if incoming_embedding is not None and new_entry.get("id") is not None:
                norm_unknown = l2_normalize(incoming_embedding)
                sync_unknown_visitor_to_typesense(
                    int(new_entry["id"]), time_str, norm_unknown
                )
            attendance_records.insert(0, new_entry)
            return "unknown_detected", attendance_records, new_entry

    # -------------------------------------------------------------------------

    # CASE B: REGISTERED EMPLOYEE LOGIC (Option A: 1 fixed daily row per employee)
    # -------------------------------------------------------------------------

    active_record = None
    today_record = None
    for r in attendance_records:
        if r["user_id"] != user_id:
            continue
        login_time_val = str(r.get("login_time", "")).strip()
        if today_record is None and login_time_val.startswith(today_str):
            today_record = r
        if r["status"] == "IN OFFICE":
            if login_time_val and login_time_val != "-":
                try:
                    login_dt = datetime.strptime(login_time_val, "%Y-%m-%d %H:%M:%S")
                    login_dt = IST.localize(login_dt)
                    delta_hours = (now_ist - login_dt).total_seconds() / 3600.0
                    # Shift window: active if checked in within the last 18 hours (handles midnight shift rollover)
                    if 0.0 <= delta_hours <= 18.0:
                        active_record = r
                        break
                except Exception:
                    if login_time_val.startswith(today_str):
                        active_record = r
                        break

    if camera_type == "LOGIN":
        if active_record:
            return "already_logged_in_suppressed", attendance_records, None

        ATTENDANCE_PUNCH_COOLDOWN[cooldown_key] = current_ts

        # Option A: Reuse the same employee's existing daily row (preserve Log ID & initial login date/time)
        if today_record is not None and today_record.get("id") is not None:
            conn = None
            try:
                conn = get_db_connection()
                with conn.cursor() as cur:
                    cur.execute(
                        """UPDATE attendance
                           SET status=%s, logout_time=%s, duration=%s,
                               camera_id=%s, photo_url=%s, live_photo_url=%s,
                               registered_photo_url=%s, similarity_score=%s
                           WHERE id=%s""",
                        (
                            "IN OFFICE", "-", "-", camera_id, live_photo_url,
                            live_photo_url, registered_photo, score_display,
                            today_record["id"],
                        ),
                    )
                today_record["status"] = "IN OFFICE"
                today_record["logout_time"] = "-"
                today_record["duration"] = "-"
                today_record["camera_id"] = camera_id
                today_record["photo_url"] = live_photo_url
                today_record["live_photo_url"] = live_photo_url
                today_record["registered_photo_url"] = registered_photo
                today_record["similarity_score"] = score_display
            finally:
                if conn:
                    conn.close()
            print(f"[RE-LOGIN VERIFIED] Employee {name} ({user_id}) re-entered via {camera_id} on existing Log #{today_record['id']}.")
            return "login_recorded", attendance_records, today_record

        new_entry = {
            "id": None, "user_id": user_id, "name": name,
            "camera_id": camera_id, "photo_url": live_photo_url,
            "live_photo_url": live_photo_url, "registered_photo_url": registered_photo,
            "similarity_score": score_display,
            "login_time": time_str, "logout_time": "-", "duration": "-",
            "status": "IN OFFICE"
        }

        conn = None

        try:
            conn = get_db_connection()

            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO attendance (user_id, name, camera_id, photo_url, live_photo_url,

                                               registered_photo_url, similarity_score, login_time,

                                               logout_time, duration, status)

                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    (user_id, name, camera_id, live_photo_url, live_photo_url,
                     registered_photo, score_display, time_str, "-", "-", "IN OFFICE")
                )

                new_entry["id"] = cur.lastrowid
        finally:
            if conn: conn.close()

        attendance_records.insert(0, new_entry)

        print(f"[LOGIN VERIFIED] Employee {name} ({user_id}) checked in via {camera_id}.")
        return "login_recorded", attendance_records, new_entry
    elif camera_type == "LOGOUT":
        ATTENDANCE_PUNCH_COOLDOWN[cooldown_key] = current_ts

        if active_record:
            duration_calc = calculate_duration(str(active_record["login_time"]), now_ist)
            conn = None
            try:
                conn = get_db_connection()
                with conn.cursor() as cur:
                    cur.execute(
                        """UPDATE attendance SET logout_time=%s, duration=%s, status=%s,
                                                 live_photo_url=%s, camera_id=%s WHERE id=%s""",
                        (time_str, duration_calc, "CHECKED OUT", live_photo_url, camera_id, active_record["id"])
                    )
                active_record["logout_time"] = time_str
                active_record["duration"] = duration_calc
                active_record["status"] = "CHECKED OUT"
                active_record["live_photo_url"] = live_photo_url
                active_record["camera_id"] = camera_id
            finally:
                if conn: conn.close()
            print(f"[LOGOUT VERIFIED] Employee {name} ({user_id}) checked out via {camera_id}. Duration: {duration_calc}")
            return "logout_recorded", attendance_records, active_record

        # NO ACTIVE LOGIN FOUND: Reject checkout and DO NOT insert orphaned row
        print(f"[LOGOUT REJECTED] Employee {name} ({user_id}) has no active IN OFFICE session. Checkout ignored.")
        return "no_active_login_found", attendance_records, None

    return "invalid_request", attendance_records, None

init_db_and_load_state()
