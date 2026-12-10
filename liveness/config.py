"""Centralized configuration for ONNX video-based passive liveness detection."""

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class LivenessStatus(str, Enum):
    LIVE = "LIVE"
    SPOOF = "SPOOF"
    UNCERTAIN = "UNCERTAIN"
    PROCESSING = "PROCESSING"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"


def _env_float(name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        parsed = float(raw)
    except ValueError:
        return default
    return max(min_val, min(max_val, parsed))


def _env_int(name: str, default: int, min_val: int, max_val: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return max(min_val, min(max_val, parsed))


@dataclass(frozen=True)
class LivenessConfig:
    model_path: Path
    model_version: str
    model_license: str
    input_width: int
    input_height: int
    crop_scale: float
    min_frames: int
    max_frames: int
    max_sequence_age_seconds: float
    live_threshold: float
    spoof_threshold: float
    min_frame_real_score: float
    min_live_frame_ratio: float
    min_spoof_frame_ratio: float
    max_score_std: float
    min_frame_sharpness: float
    spoof_cooldown_seconds: float
    ort_intra_threads: int
    max_events_history: int
    enable_diagnostic_logging: bool


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def load_liveness_config(base_dir: Path) -> LivenessConfig:
    default_model = base_dir / "liveness" / "models" / "minifasnetv2.onnx"
    raw_model_path = os.getenv("LIVENESS_MODEL_PATH", "").strip()
    model_path = Path(raw_model_path) if raw_model_path else default_model
    if not model_path.is_absolute():
        model_path = (base_dir / model_path).resolve()

    min_frames = _env_int("LIVENESS_MIN_FRAMES", 5, 2, 15)
    max_frames = _env_int("LIVENESS_MAX_FRAMES", 10, min_frames, 20)

    return LivenessConfig(
        model_path=model_path,
        model_version=os.getenv(
            "LIVENESS_MODEL_VERSION", "MiniFASNetV2-2.7x-80x80"
        ).strip()
        or "MiniFASNetV2-2.7x-80x80",
        model_license="Apache-2.0 (minivision-ai/Silent-Face-Anti-Spoofing)",
        input_width=80,
        input_height=80,
        crop_scale=_env_float("LIVENESS_CROP_SCALE", 2.7, 1.5, 4.5),
        min_frames=min_frames,
        max_frames=max_frames,
        max_sequence_age_seconds=_env_float(
            "LIVENESS_MAX_SEQUENCE_AGE_SECONDS", 5.0, 1.0, 30.0
        ),
        live_threshold=_env_float("LIVENESS_LIVE_THRESHOLD", 0.70, 0.30, 0.99),
        spoof_threshold=_env_float("LIVENESS_SPOOF_THRESHOLD", 0.55, 0.30, 0.99),
        min_frame_real_score=_env_float(
            "LIVENESS_MIN_FRAME_REAL_SCORE", 0.45, 0.05, 0.95
        ),
        min_live_frame_ratio=_env_float(
            "LIVENESS_MIN_LIVE_FRAME_RATIO", 0.60, 0.20, 1.0
        ),
        min_spoof_frame_ratio=_env_float(
            "LIVENESS_MIN_SPOOF_FRAME_RATIO", 0.55, 0.20, 1.0
        ),
        max_score_std=_env_float("LIVENESS_MAX_REAL_SCORE_STD", 0.35, 0.05, 0.50),
        min_frame_sharpness=_env_float(
            "LIVENESS_MIN_FRAME_SHARPNESS", 25.0, 0.0, 500.0
        ),
        spoof_cooldown_seconds=_env_float(
            "LIVENESS_SPOOF_COOLDOWN_SECONDS", 15.0, 1.0, 300.0
        ),
        ort_intra_threads=_env_int("LIVENESS_ORT_INTRA_THREADS", 2, 1, 12),
        max_events_history=_env_int("LIVENESS_MAX_EVENTS_HISTORY", 100, 10, 500),
        enable_diagnostic_logging=_env_bool("LIVENESS_DIAGNOSTIC_LOG", True),
    )
