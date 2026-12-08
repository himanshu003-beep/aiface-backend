"""ONNX Runtime CPU execution wrapper for MiniFASNetV2 passive anti-spoofing."""

import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None

from .config import LivenessConfig


class LivenessModelError(RuntimeError):
    """Raised when the liveness ONNX model cannot initialize or evaluate safely."""


@dataclass(frozen=True)
class FrameLivenessPrediction:
    print_score: float
    real_score: float
    replay_score: float
    spoof_score: float
    predicted_class: int


class MiniFASNetOnnxEngine:
    """Thread-safe CPU ONNX Runtime inference engine for MiniFASNetV2."""

    def __init__(self, config: LivenessConfig) -> None:
        self.config = config
        self._session = None
        self._input_name = ""
        self._output_name = ""
        self._lock = threading.Lock()
        self._last_error: Optional[str] = None
        self._last_latency_ms: Optional[float] = None
        self._loaded_at: Optional[float] = None
        self._providers: List[str] = []
        self._try_load()

    def _try_load(self) -> None:
        if ort is None:
            self._last_error = "onnxruntime Python package is not installed."
            self._session = None
            return

        if not self.config.model_path.is_file():
            self._last_error = (
                f"Liveness ONNX model not found at {self.config.model_path}."
            )
            self._session = None
            return

        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.config.ort_intra_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            session = ort.InferenceSession(
                str(self.config.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            if not inputs or not outputs:
                raise LivenessModelError("Invalid ONNX model signature (missing I/O).")

            in_shape = inputs[0].shape
            out_shape = outputs[0].shape
            if len(in_shape) != 4 or list(in_shape[1:]) != [
                3,
                self.config.input_height,
                self.config.input_width,
            ]:
                raise LivenessModelError(
                    f"Unexpected ONNX input shape {in_shape}; expected [*, 3, {self.config.input_height}, {self.config.input_width}]."
                )
            if len(out_shape) != 2 or int(out_shape[1]) != 3:
                raise LivenessModelError(
                    f"Unexpected ONNX output shape {out_shape}; expected [*, 3]."
                )

            self._session = session
            self._input_name = inputs[0].name
            self._output_name = outputs[0].name
            self._providers = session.get_providers()
            self._loaded_at = time.time()
            self._last_error = None
        except Exception as exc:
            self._session = None
            self._last_error = str(exc)

    @property
    def is_available(self) -> bool:
        return self._session is not None

    def reload(self) -> bool:
        with self._lock:
            self._try_load()
            return self.is_available

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

    def predict_batch(self, batch_chw: np.ndarray) -> List[FrameLivenessPrediction]:
        """Run CPU ONNX inference on [N, 3, 80, 80] float32 [0..255] BGR batch."""
        if batch_chw.ndim != 4 or batch_chw.shape[1:] != (
            3,
            self.config.input_height,
            self.config.input_width,
        ):
            raise LivenessModelError(
                f"Invalid liveness batch tensor shape: {batch_chw.shape}."
            )

        with self._lock:
            if self._session is None:
                self._try_load()
            if self._session is None:
                raise LivenessModelError(
                    self._last_error or "Liveness ONNX engine unavailable."
                )

            started = time.perf_counter()
            try:
                raw_outputs = self._session.run(
                    [self._output_name],
                    {self._input_name: np.ascontiguousarray(batch_chw, dtype=np.float32)},
                )[0]
                self._last_latency_ms = round(
                    (time.perf_counter() - started) * 1000.0, 2
                )
                self._last_error = None
            except Exception as exc:
                self._last_error = str(exc)
                raise LivenessModelError(f"ONNX inference failed: {exc}") from exc

        probs = self._softmax(np.asarray(raw_outputs, dtype=np.float32))
        results: List[FrameLivenessPrediction] = []
        for row in probs:
            p_print = float(row[0])
            p_real = float(row[1])
            p_replay = float(row[2])
            p_spoof = max(0.0, min(1.0, p_print + p_replay))
            cls_idx = int(np.argmax(row))
            results.append(
                FrameLivenessPrediction(
                    print_score=p_print,
                    real_score=p_real,
                    replay_score=p_replay,
                    spoof_score=p_spoof,
                    predicted_class=cls_idx,
                )
            )
        return results

    def status(self) -> Dict[str, object]:
        return {
            "available": self.is_available,
            "model_version": self.config.model_version,
            "license": self.config.model_license,
            "model_file": self.config.model_path.name,
            "providers": self._providers or ["CPUExecutionProvider"],
            "last_latency_ms": self._last_latency_ms,
            "last_error": self._last_error,
            "loaded": self._session is not None,
        }
