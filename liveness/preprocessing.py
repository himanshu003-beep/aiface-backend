"""Preprocessing utilities matching verified MiniFASNetV2 ONNX requirements.

Verified against yakhyo/face-anti-spoofing onnx_inference.py & minifasnetv2.onnx:
- Color order: BGR (OpenCV native)
- Crop context scale: 2.7x centered face bounding box
- Target spatial size: 80 x 80 pixels
- Pixel scaling: float32 in range [0.0, 255.0] (NO / 255.0 division)
- Layout: NCHW (1, 3, 80, 80)
"""

from typing import Callable, Optional, Sequence, Tuple

import cv2
import numpy as np


def compute_laplacian_sharpness(bgr_image: Optional[np.ndarray]) -> float:
    """Measure focus sharpness via Laplacian variance on grayscale frame."""
    if bgr_image is None or bgr_image.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def decode_jpeg_bgr(image_bytes: bytes) -> Optional[np.ndarray]:
    """Safely decode encoded image bytes into an OpenCV BGR array."""
    if not image_bytes:
        return None
    arr = np.frombuffer(image_bytes, np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0:
        return None
    return decoded


def crop_context_face_bgr(
    bgr_image: np.ndarray,
    bbox_xyxy: Sequence[float],
    scale: float = 2.7,
    target_size: Tuple[int, int] = (80, 80),
) -> Optional[np.ndarray]:
    """Crop a scale-expanded context patch around [x1, y1, x2, y2] matching MiniFASNet."""
    if bgr_image is None or bgr_image.size == 0:
        return None
    src_h, src_w = bgr_image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    box_w = x2 - x1
    box_h = y2 - y1
    if box_w <= 1.0 or box_h <= 1.0 or src_w < 10 or src_h < 10:
        return None

    clamped_scale = min((src_h - 1) / box_h, (src_w - 1) / box_w, float(scale))
    new_w = box_w * clamped_scale
    new_h = box_h * clamped_scale

    cx = x1 + box_w / 2.0
    cy = y1 + box_h / 2.0

    nx1 = max(0, int(cx - new_w / 2.0))
    ny1 = max(0, int(cy - new_h / 2.0))
    nx2 = min(src_w - 1, int(cx + new_w / 2.0))
    ny2 = min(src_h - 1, int(cy + new_h / 2.0))

    crop = bgr_image[ny1 : ny2 + 1, nx1 : nx2 + 1]
    if crop is None or crop.size == 0:
        return None
    return cv2.resize(crop, target_size, interpolation=cv2.INTER_LINEAR)


def prepare_minifasnet_chw(
    bgr_image: np.ndarray,
    bbox_xyxy: Optional[Sequence[float]] = None,
    *,
    is_context_crop: bool = False,
    scale: float = 2.7,
    target_size: Tuple[int, int] = (80, 80),
    face_box_detector: Optional[Callable[[np.ndarray], Optional[Sequence[float]]]] = None,
) -> Optional[np.ndarray]:
    """Convert one BGR image (pre-cropped 2.7x context or raw frame) into CHW float32 [0..255]."""
    if bgr_image is None or bgr_image.size == 0:
        return None

    patch: Optional[np.ndarray] = None
    if bbox_xyxy is not None:
        patch = crop_context_face_bgr(bgr_image, bbox_xyxy, scale=scale, target_size=target_size)
    elif is_context_crop:
        patch = cv2.resize(bgr_image, target_size, interpolation=cv2.INTER_LINEAR)
    elif face_box_detector is not None:
        detected = face_box_detector(bgr_image)
        if detected is None:
            return None
        patch = crop_context_face_bgr(bgr_image, detected, scale=scale, target_size=target_size)
    else:
        return None

    if patch is None or patch.size == 0:
        return None

    # Verified MiniFASNetV2 ONNX input range: BGR float32 [0..255], CHW order.
    chw = np.transpose(patch.astype(np.float32), (2, 0, 1))
    return chw
