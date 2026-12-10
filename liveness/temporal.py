"""Temporal sequence aggregation for multi-frame video passive liveness."""

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .config import LivenessConfig, LivenessStatus
from .engine import FrameLivenessPrediction, LivenessModelError, MiniFASNetOnnxEngine
from .preprocessing import (
    compute_laplacian_sharpness,
    decode_jpeg_bgr,
    prepare_minifasnet_chw,
)

_LIVENESS_LOGGER = logging.getLogger("aiface.liveness")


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
    sequence_id: str = ""
    fresh_frame_count: int = 0
    crisp_frame_count: int = 0
    sequence_age_seconds: float = 0.0
    min_real_score: float = 0.0
    score_std: float = 0.0
    live_votes: int = 0
    spoof_votes: int = 0
    avg_real_pass: bool = False
    min_real_pass: bool = False
    live_votes_pass: bool = False
    std_pass: bool = False
    spoof_condition_pass: bool = False
    preprocessing_status: str = "not_run"
    model_inference_status: str = "not_run"
    diagnostics: Dict[str, object] = field(default_factory=dict)

    def to_summary(self) -> Dict[str, object]:
        return {
            "liveness_status": self.status.value,
            "real_score": round(self.real_score, 4),
            "spoof_score": round(self.spoof_score, 4),
            "frames_received": self.frames_received,
            "frames_evaluated": self.frames_evaluated,
            "fresh_frame_count": self.fresh_frame_count,
            "crisp_frame_count": self.crisp_frame_count,
            "sequence_id": self.sequence_id,
            "sequence_age": round(self.sequence_age_seconds, 3),
            "model_version": self.model_version,
            "reason": self.reason,
            "diagnostics": dict(self.diagnostics) if self.diagnostics else {
                "avg_real_pass": self.avg_real_pass,
                "min_real_pass": self.min_real_pass,
                "live_votes_pass": self.live_votes_pass,
                "std_pass": self.std_pass,
                "spoof_condition_pass": self.spoof_condition_pass,
                "preprocessing_status": self.preprocessing_status,
                "model_inference_status": self.model_inference_status,
            },
        }


class TemporalLivenessAnalyzer:
    """Evaluates bounded multi-frame face sequences with fail-closed semantics."""

    def __init__(self, engine: MiniFASNetOnnxEngine, config: LivenessConfig) -> None:
        self.engine = engine
        self.config = config

    def _emit_diagnostic_log(
        self,
        *,
        camera_id: str,
        tracking_id: str,
        eval_result: LivenessEvaluation,
    ) -> None:
        if not getattr(self.config, "enable_diagnostic_logging", True):
            return
        record = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "camera_id": camera_id or "UNKNOWN",
            "tracking_id": tracking_id or "unknown",
            "sequence_id": eval_result.sequence_id or "-",
            "frame_count": eval_result.frames_received,
            "fresh_frame_count": eval_result.fresh_frame_count,
            "sequence_age": round(eval_result.sequence_age_seconds, 3),
            "avg_real": round(eval_result.real_score, 4),
            "avg_spoof": round(eval_result.spoof_score, 4),
            "min_real": round(eval_result.min_real_score, 4),
            "std": round(eval_result.score_std, 4),
            "live_votes": eval_result.live_votes,
            "spoof_votes": eval_result.spoof_votes,
            "crisp_frame_count": eval_result.crisp_frame_count,
            "preprocessing_status": eval_result.preprocessing_status,
            "model_inference_status": eval_result.model_inference_status,
            "final_decision": eval_result.status.value,
            "rejection_reason": eval_result.reason,
        }
        msg = f"[LIVENESS DIAG] {json.dumps(record, separators=(',', ':'))}"
        _LIVENESS_LOGGER.info(msg)
        print(msg)

    def aggregate_predictions(
        self,
        predictions: Sequence[FrameLivenessPrediction],
        frames_received: int,
        best_frame_index: int = 0,
        *,
        sequence_id: str = "",
        fresh_frame_count: Optional[int] = None,
        crisp_frame_count: Optional[int] = None,
        sequence_age_seconds: float = 0.0,
        preprocessing_status: str = "ok",
        model_inference_status: str = "ok",
    ) -> LivenessEvaluation:
        count = len(predictions)
        fresh = count if fresh_frame_count is None else fresh_frame_count
        crisp = count if crisp_frame_count is None else crisp_frame_count

        if count < self.config.min_frames:
            diag = {
                "avg_real_pass": False,
                "min_real_pass": False,
                "live_votes_pass": False,
                "std_pass": False,
                "spoof_condition_pass": False,
                "final_decision": LivenessStatus.UNCERTAIN.value,
                "rejection_reason": f"Insufficient valid frames ({count}/{self.config.min_frames}).",
                "preprocessing_status": preprocessing_status,
                "model_inference_status": model_inference_status,
            }
            return LivenessEvaluation(
                status=LivenessStatus.UNCERTAIN,
                real_score=0.0,
                spoof_score=0.0,
                frames_received=frames_received,
                frames_evaluated=count,
                best_frame_index=best_frame_index,
                model_version=self.config.model_version,
                reason=diag["rejection_reason"],
                per_frame_real_scores=[round(p.real_score, 4) for p in predictions],
                sequence_id=sequence_id,
                fresh_frame_count=fresh,
                crisp_frame_count=crisp,
                sequence_age_seconds=sequence_age_seconds,
                preprocessing_status=preprocessing_status,
                model_inference_status=model_inference_status,
                diagnostics=diag,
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

        avg_real_pass = avg_real >= self.config.live_threshold
        min_real_pass = min_real >= self.config.min_frame_real_score
        live_votes_pass = live_ratio >= self.config.min_live_frame_ratio
        std_pass = std_real <= self.config.max_score_std
        spoof_condition_pass = (
            avg_spoof >= self.config.spoof_threshold
            or spoof_ratio >= self.config.min_spoof_frame_ratio
        )

        if spoof_condition_pass:
            status = LivenessStatus.SPOOF
            reason = (
                f"Presentation attack suspected (avg_spoof={avg_spoof:.3f}, "
                f"spoof_votes={spoof_votes}/{count})."
            )
            rej_reason = reason
        elif avg_real_pass and live_votes_pass and min_real_pass and std_pass:
            status = LivenessStatus.LIVE
            reason = (
                f"Verified live video sequence (avg_real={avg_real:.3f}, "
                f"std={std_real:.3f}, votes={live_votes}/{count})."
            )
            rej_reason = ""
        else:
            status = LivenessStatus.UNCERTAIN
            failed_checks = []
            if not avg_real_pass:
                failed_checks.append(f"avg_real={avg_real:.3f}<{self.config.live_threshold:.2f}")
            if not live_votes_pass:
                failed_checks.append(f"live_votes={live_votes}/{count}<{self.config.min_live_frame_ratio:.2f}")
            if not min_real_pass:
                failed_checks.append(f"min_real={min_real:.3f}<{self.config.min_frame_real_score:.2f}")
            if not std_pass:
                failed_checks.append(f"std={std_real:.3f}>{self.config.max_score_std:.2f}")
            reason = f"Failed temporal checks: {', '.join(failed_checks)}"
            rej_reason = reason

        diag = {
            "avg_real_pass": avg_real_pass,
            "min_real_pass": min_real_pass,
            "live_votes_pass": live_votes_pass,
            "std_pass": std_pass,
            "spoof_condition_pass": spoof_condition_pass,
            "final_decision": status.value,
            "rejection_reason": rej_reason,
            "preprocessing_status": preprocessing_status,
            "model_inference_status": model_inference_status,
        }
        return LivenessEvaluation(
            status=status,
            real_score=avg_real,
            spoof_score=avg_spoof,
            frames_received=frames_received,
            frames_evaluated=count,
            best_frame_index=best_frame_index,
            model_version=self.config.model_version,
            reason=reason,
            per_frame_real_scores=[round(s, 4) for s in real_scores],
            sequence_id=sequence_id,
            fresh_frame_count=fresh,
            crisp_frame_count=crisp,
            sequence_age_seconds=sequence_age_seconds,
            min_real_score=min_real,
            score_std=std_real,
            live_votes=live_votes,
            spoof_votes=spoof_votes,
            avg_real_pass=avg_real_pass,
            min_real_pass=min_real_pass,
            live_votes_pass=live_votes_pass,
            std_pass=std_pass,
            spoof_condition_pass=spoof_condition_pass,
            preprocessing_status=preprocessing_status,
            model_inference_status=model_inference_status,
            diagnostics=diag,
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
        sequence_id: str = "",
        track_id: str = "",
        camera_id: str = "",
        frame_timestamps: Optional[Sequence[float]] = None,
    ) -> LivenessEvaluation:
        """Fail-closed evaluation of raw encoded frames for one tracked face."""
        now_ts = time.time()
        bounded = list(frame_bytes_list[: self.config.max_frames])
        seq_id = sequence_id or f"{track_id or 'seq'}_{int(now_ts * 1000)}"
        seq_age = (
            max(0.0, now_ts - float(sequence_started_at))
            if sequence_started_at is not None
            else 0.0
        )

        def _finish(ev: LivenessEvaluation) -> LivenessEvaluation:
            self._emit_diagnostic_log(
                camera_id=camera_id,
                tracking_id=track_id,
                eval_result=ev,
            )
            return ev

        if not self.engine.is_available:
            err = (
                self.engine.status().get("last_error")
                or "Liveness ONNX model unavailable."
            )
            return _finish(
                LivenessEvaluation(
                    status=LivenessStatus.MODEL_UNAVAILABLE,
                    real_score=0.0,
                    spoof_score=0.0,
                    frames_received=len(bounded),
                    frames_evaluated=0,
                    best_frame_index=0,
                    model_version=self.config.model_version,
                    reason=str(err),
                    per_frame_real_scores=[],
                    sequence_id=seq_id,
                    fresh_frame_count=0,
                    crisp_frame_count=0,
                    sequence_age_seconds=seq_age,
                    preprocessing_status="skipped_model_unavailable",
                    model_inference_status="unavailable",
                    diagnostics={
                        "avg_real_pass": False,
                        "min_real_pass": False,
                        "live_votes_pass": False,
                        "std_pass": False,
                        "spoof_condition_pass": False,
                        "final_decision": LivenessStatus.MODEL_UNAVAILABLE.value,
                        "rejection_reason": str(err),
                    },
                )
            )

        if sequence_started_at is not None:
            age = now_ts - float(sequence_started_at)
            if age > self.config.max_sequence_age_seconds or age < -1.0:
                reason = f"Stale liveness sequence rejected (age={age:.2f}s)."
                return _finish(
                    LivenessEvaluation(
                        status=LivenessStatus.UNCERTAIN,
                        real_score=0.0,
                        spoof_score=0.0,
                        frames_received=len(bounded),
                        frames_evaluated=0,
                        best_frame_index=0,
                        model_version=self.config.model_version,
                        reason=reason,
                        per_frame_real_scores=[],
                        sequence_id=seq_id,
                        sequence_age_seconds=seq_age,
                        preprocessing_status="rejected_stale_sequence",
                        model_inference_status="skipped",
                        diagnostics={"final_decision": "UNCERTAIN", "rejection_reason": reason},
                    )
                )

        if frame_timestamps:
            ts_list = [float(t) for t in frame_timestamps[: len(bounded)]]
            if len(ts_list) != len(bounded):
                reason = f"Timestamp count mismatch ({len(ts_list)} vs {len(bounded)} frames)."
                return _finish(
                    LivenessEvaluation(
                        status=LivenessStatus.UNCERTAIN,
                        real_score=0.0,
                        spoof_score=0.0,
                        frames_received=len(bounded),
                        frames_evaluated=0,
                        best_frame_index=0,
                        model_version=self.config.model_version,
                        reason=reason,
                        per_frame_real_scores=[],
                        sequence_id=seq_id,
                        sequence_age_seconds=seq_age,
                        preprocessing_status="rejected_timestamp_mismatch",
                        model_inference_status="skipped",
                        diagnostics={"final_decision": "UNCERTAIN", "rejection_reason": reason},
                    )
                )
            for i in range(1, len(ts_list)):
                if ts_list[i] < ts_list[i - 1]:
                    reason = "Non-chronological frame timestamps in sequence."
                    return _finish(
                        LivenessEvaluation(
                            status=LivenessStatus.UNCERTAIN,
                            real_score=0.0,
                            spoof_score=0.0,
                            frames_received=len(bounded),
                            frames_evaluated=0,
                            best_frame_index=0,
                            model_version=self.config.model_version,
                            reason=reason,
                            per_frame_real_scores=[],
                            sequence_id=seq_id,
                            sequence_age_seconds=seq_age,
                            preprocessing_status="rejected_non_chronological",
                            model_inference_status="skipped",
                            diagnostics={"final_decision": "UNCERTAIN", "rejection_reason": reason},
                        )
                    )
            oldest_age = now_ts - ts_list[0]
            if oldest_age > self.config.max_sequence_age_seconds or oldest_age < -1.0:
                reason = f"Oldest frame exceeded max age ({oldest_age:.2f}s > {self.config.max_sequence_age_seconds:.1f}s)."
                return _finish(
                    LivenessEvaluation(
                        status=LivenessStatus.UNCERTAIN,
                        real_score=0.0,
                        spoof_score=0.0,
                        frames_received=len(bounded),
                        frames_evaluated=0,
                        best_frame_index=0,
                        model_version=self.config.model_version,
                        reason=reason,
                        per_frame_real_scores=[],
                        sequence_id=seq_id,
                        sequence_age_seconds=oldest_age,
                        preprocessing_status="rejected_stale_frame_timestamp",
                        model_inference_status="skipped",
                        diagnostics={"final_decision": "UNCERTAIN", "rejection_reason": reason},
                    )
                )
            if sequence_started_at is None:
                seq_age = max(0.0, oldest_age)

        if len(bounded) < self.config.min_frames:
            reason = (
                f"Single or insufficient frames ({len(bounded)}/{self.config.min_frames}); "
                "cannot verify temporal liveness."
            )
            return _finish(
                LivenessEvaluation(
                    status=LivenessStatus.UNCERTAIN,
                    real_score=0.0,
                    spoof_score=0.0,
                    frames_received=len(bounded),
                    frames_evaluated=0,
                    best_frame_index=0,
                    model_version=self.config.model_version,
                    reason=reason,
                    per_frame_real_scores=[],
                    sequence_id=seq_id,
                    sequence_age_seconds=seq_age,
                    preprocessing_status="rejected_insufficient_frames",
                    model_inference_status="skipped",
                    diagnostics={"final_decision": "UNCERTAIN", "rejection_reason": reason},
                )
            )

        chw_tensors: List[np.ndarray] = []
        valid_indices: List[int] = []
        sharpness_scores: List[float] = []
        seen_hashes = set()
        fresh_frame_count = 0
        crisp_frame_count = 0

        for idx, raw_bytes in enumerate(bounded):
            digest = hashlib.sha256(raw_bytes).digest()
            is_fresh = digest not in seen_hashes
            if is_fresh:
                seen_hashes.add(digest)
                fresh_frame_count += 1
            else:
                continue

            bgr = decode_jpeg_bgr(raw_bytes)
            if bgr is None:
                continue
            sharp = compute_laplacian_sharpness(bgr)
            if sharp < self.config.min_frame_sharpness:
                continue
            crisp_frame_count += 1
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

        if fresh_frame_count < self.config.min_frames:
            reason = (
                f"Duplicate/frozen frames detected (fresh={fresh_frame_count}/{self.config.min_frames})."
            )
            return _finish(
                LivenessEvaluation(
                    status=LivenessStatus.UNCERTAIN,
                    real_score=0.0,
                    spoof_score=0.0,
                    frames_received=len(bounded),
                    frames_evaluated=len(chw_tensors),
                    best_frame_index=valid_indices[0] if valid_indices else 0,
                    model_version=self.config.model_version,
                    reason=reason,
                    per_frame_real_scores=[],
                    sequence_id=seq_id,
                    fresh_frame_count=fresh_frame_count,
                    crisp_frame_count=crisp_frame_count,
                    sequence_age_seconds=seq_age,
                    preprocessing_status="rejected_duplicate_frames",
                    model_inference_status="skipped",
                    diagnostics={"final_decision": "UNCERTAIN", "rejection_reason": reason},
                )
            )

        if len(chw_tensors) < self.config.min_frames:
            reason = (
                f"Insufficient crisp face frames ({len(chw_tensors)}/{self.config.min_frames})."
            )
            return _finish(
                LivenessEvaluation(
                    status=LivenessStatus.UNCERTAIN,
                    real_score=0.0,
                    spoof_score=0.0,
                    frames_received=len(bounded),
                    frames_evaluated=len(chw_tensors),
                    best_frame_index=valid_indices[0] if valid_indices else 0,
                    model_version=self.config.model_version,
                    reason=reason,
                    per_frame_real_scores=[],
                    sequence_id=seq_id,
                    fresh_frame_count=fresh_frame_count,
                    crisp_frame_count=crisp_frame_count,
                    sequence_age_seconds=seq_age,
                    preprocessing_status="rejected_low_sharpness_or_crop",
                    model_inference_status="skipped",
                    diagnostics={"final_decision": "UNCERTAIN", "rejection_reason": reason},
                )
            )

        best_local = int(np.argmax(sharpness_scores))
        best_frame_index = valid_indices[best_local]
        batch = np.stack(chw_tensors, axis=0)

        try:
            preds = self.engine.predict_batch(batch)
        except LivenessModelError as exc:
            return _finish(
                LivenessEvaluation(
                    status=LivenessStatus.MODEL_UNAVAILABLE,
                    real_score=0.0,
                    spoof_score=0.0,
                    frames_received=len(bounded),
                    frames_evaluated=0,
                    best_frame_index=best_frame_index,
                    model_version=self.config.model_version,
                    reason=str(exc),
                    per_frame_real_scores=[],
                    sequence_id=seq_id,
                    fresh_frame_count=fresh_frame_count,
                    crisp_frame_count=crisp_frame_count,
                    sequence_age_seconds=seq_age,
                    preprocessing_status="ok",
                    model_inference_status="error",
                    diagnostics={"final_decision": "MODEL_UNAVAILABLE", "rejection_reason": str(exc)},
                )
            )

        return _finish(
            self.aggregate_predictions(
                preds,
                frames_received=len(bounded),
                best_frame_index=best_frame_index,
                sequence_id=seq_id,
                fresh_frame_count=fresh_frame_count,
                crisp_frame_count=crisp_frame_count,
                sequence_age_seconds=seq_age,
                preprocessing_status="ok",
                model_inference_status="ok",
            )
        )
