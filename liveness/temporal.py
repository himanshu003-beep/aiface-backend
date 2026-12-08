"""Temporal sequence aggregation for multi-frame video passive liveness."""

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .config import LivenessConfig, LivenessStatus
from .engine import FrameLivenessPrediction, LivenessModelError, MiniFASNetOnnxEngine
from .preprocessing import (
    compute_laplacian_sharpness,
    decode_jpeg_bgr,
    prepare_minifasnet_chw,
)


@dataclass(frozen=True)
class LivenessEvaluation:
    status: LivenessStatus
    real_score: float
    spoof_score: float
    frames_received: int
    frames_evaluated: int
    best_frame_index: int
    model_version: str
    reason: str
    per_frame_real_scores: List[float]

    def to_summary(self) -> Dict[str, object]:
        return {
            "liveness_status": self.status.value,
            "real_score": round(self.real_score, 4),
            "spoof_score": round(self.spoof_score, 4),
            "frames_received": self.frames_received,
            "frames_evaluated": self.frames_evaluated,
            "model_version": self.model_version,
            "reason": self.reason,
        }


class TemporalLivenessAnalyzer:
    """Evaluates bounded multi-frame face sequences with fail-closed semantics."""

    def __init__(self, engine: MiniFASNetOnnxEngine, config: LivenessConfig) -> None:
        self.engine = engine
        self.config = config

    def aggregate_predictions(
        self,
        predictions: Sequence[FrameLivenessPrediction],
        frames_received: int,
        best_frame_index: int = 0,
    ) -> LivenessEvaluation:
        count = len(predictions)
        if count < self.config.min_frames:
            return LivenessEvaluation(
                status=LivenessStatus.UNCERTAIN,
                real_score=0.0,
                spoof_score=0.0,
                frames_received=frames_received,
                frames_evaluated=count,
                best_frame_index=best_frame_index,
                model_version=self.config.model_version,
                reason=f"Insufficient valid frames ({count}/{self.config.min_frames}).",
                per_frame_real_scores=[round(p.real_score, 4) for p in predictions],
            )

        real_scores = [float(p.real_score) for p in predictions]
        spoof_scores = [float(p.spoof_score) for p in predictions]
        avg_real = float(np.mean(real_scores))
        avg_spoof = float(np.mean(spoof_scores))
        min_real = float(np.min(real_scores))
        std_real = float(np.std(real_scores))

        live_votes = sum(1 for s in real_scores if s >= self.config.live_threshold)
        spoof_votes = sum(1 for s in spoof_scores if s >= self.config.spoof_threshold)
        live_ratio = live_votes / count
        spoof_ratio = spoof_votes / count

        if (
            avg_spoof >= self.config.spoof_threshold
            or spoof_ratio >= self.config.min_spoof_frame_ratio
        ):
            return LivenessEvaluation(
                status=LivenessStatus.SPOOF,
                real_score=avg_real,
                spoof_score=avg_spoof,
                frames_received=frames_received,
                frames_evaluated=count,
                best_frame_index=best_frame_index,
                model_version=self.config.model_version,
                reason=(
                    f"Presentation attack suspected (avg_spoof={avg_spoof:.3f}, "
                    f"spoof_votes={spoof_votes}/{count})."
                ),
                per_frame_real_scores=[round(s, 4) for s in real_scores],
            )

        if (
            avg_real >= self.config.live_threshold
            and live_ratio >= self.config.min_live_frame_ratio
            and min_real >= self.config.min_frame_real_score
            and std_real <= self.config.max_score_std
        ):
            return LivenessEvaluation(
                status=LivenessStatus.LIVE,
                real_score=avg_real,
                spoof_score=avg_spoof,
                frames_received=frames_received,
                frames_evaluated=count,
                best_frame_index=best_frame_index,
                model_version=self.config.model_version,
                reason=(
                    f"Verified live video sequence (avg_real={avg_real:.3f}, "
                    f"std={std_real:.3f}, votes={live_votes}/{count})."
                ),
                per_frame_real_scores=[round(s, 4) for s in real_scores],
            )

        return LivenessEvaluation(
            status=LivenessStatus.UNCERTAIN,
            real_score=avg_real,
            spoof_score=avg_spoof,
            frames_received=frames_received,
            frames_evaluated=count,
            best_frame_index=best_frame_index,
            model_version=self.config.model_version,
            reason=(
                f"Inconsistent temporal scores (avg_real={avg_real:.3f}, "
                f"min_real={min_real:.3f}, std={std_real:.3f})."
            ),
            per_frame_real_scores=[round(s, 4) for s in real_scores],
        )

    def evaluate_jpeg_sequence(
        self,
        frame_bytes_list: Sequence[bytes],
        *,
        is_context_crop: bool = False,
        sequence_started_at: Optional[float] = None,
        face_box_detector: Optional[
            Callable[[np.ndarray], Optional[Sequence[float]]]
        ] = None,
    ) -> LivenessEvaluation:
        """Fail-closed evaluation of raw encoded frames for one tracked face."""
        if not self.engine.is_available:
            return LivenessEvaluation(
                status=LivenessStatus.MODEL_UNAVAILABLE,
                real_score=0.0,
                spoof_score=0.0,
                frames_received=len(frame_bytes_list),
                frames_evaluated=0,
                best_frame_index=0,
                model_version=self.config.model_version,
                reason=self.engine.status().get("last_error")
                or "Liveness ONNX model unavailable.",
                per_frame_real_scores=[],
            )

        if sequence_started_at is not None:
            age = time.time() - float(sequence_started_at)
            if age > self.config.max_sequence_age_seconds or age < -1.0:
                return LivenessEvaluation(
                    status=LivenessStatus.UNCERTAIN,
                    real_score=0.0,
                    spoof_score=0.0,
                    frames_received=len(frame_bytes_list),
                    frames_evaluated=0,
                    best_frame_index=0,
                    model_version=self.config.model_version,
                    reason=f"Stale liveness sequence rejected (age={age:.2f}s).",
                    per_frame_real_scores=[],
                )

        bounded = list(frame_bytes_list[: self.config.max_frames])
        if len(bounded) < self.config.min_frames:
            return LivenessEvaluation(
                status=LivenessStatus.UNCERTAIN,
                real_score=0.0,
                spoof_score=0.0,
                frames_received=len(bounded),
                frames_evaluated=0,
                best_frame_index=0,
                model_version=self.config.model_version,
                reason=(
                    f"Single or insufficient frames ({len(bounded)}/{self.config.min_frames}); "
                    "cannot verify temporal liveness."
                ),
                per_frame_real_scores=[],
            )

        chw_tensors: List[np.ndarray] = []
        valid_indices: List[int] = []
        sharpness_scores: List[float] = []

        for idx, raw_bytes in enumerate(bounded):
            bgr = decode_jpeg_bgr(raw_bytes)
            if bgr is None:
                continue
            sharp = compute_laplacian_sharpness(bgr)
            if sharp < self.config.min_frame_sharpness:
                continue
            chw = prepare_minifasnet_chw(
                bgr,
                is_context_crop=is_context_crop,
                scale=self.config.crop_scale,
                target_size=(self.config.input_width, self.config.input_height),
                face_box_detector=face_box_detector,
            )
            if chw is None:
                continue
            chw_tensors.append(chw)
            valid_indices.append(idx)
            sharpness_scores.append(sharp)

        if len(chw_tensors) < self.config.min_frames:
            return LivenessEvaluation(
                status=LivenessStatus.UNCERTAIN,
                real_score=0.0,
                spoof_score=0.0,
                frames_received=len(bounded),
                frames_evaluated=len(chw_tensors),
                best_frame_index=valid_indices[0] if valid_indices else 0,
                model_version=self.config.model_version,
                reason=(
                    f"Insufficient crisp face frames ({len(chw_tensors)}/{self.config.min_frames})."
                ),
                per_frame_real_scores=[],
            )

        best_local = int(np.argmax(sharpness_scores))
        best_frame_index = valid_indices[best_local]
        batch = np.stack(chw_tensors, axis=0)

        try:
            preds = self.engine.predict_batch(batch)
        except LivenessModelError as exc:
            return LivenessEvaluation(
                status=LivenessStatus.MODEL_UNAVAILABLE,
                real_score=0.0,
                spoof_score=0.0,
                frames_received=len(bounded),
                frames_evaluated=0,
                best_frame_index=best_frame_index,
                model_version=self.config.model_version,
                reason=str(exc),
                per_frame_real_scores=[],
            )

        return self.aggregate_predictions(
            preds, frames_received=len(bounded), best_frame_index=best_frame_index
        )
