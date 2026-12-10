"""Unit, ONNX inference, temporal aggregation, concurrency, and fail-closed liveness tests."""

import asyncio
import io
import json
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile

from liveness.config import LivenessConfig, LivenessStatus, load_liveness_config
from liveness.engine import FrameLivenessPrediction, MiniFASNetOnnxEngine
from liveness.preprocessing import crop_context_face_bgr, prepare_minifasnet_chw
from liveness.temporal import LivenessEvaluation, TemporalLivenessAnalyzer
import main as backend_main


def _make_jpeg_bytes(width: int = 216, height: int = 216, textured: bool = True, shift: int = 0) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    if textured:
        ys, xs = np.indices((height, width))
        pattern = ((((xs + shift) // 4) + (ys // 4)) % 2) * 180 + 30
        img[:, :, 0] = pattern
        img[:, :, 1] = np.clip(pattern + 20, 0, 255)
        img[:, :, 2] = np.clip(255 - pattern, 0, 255)
    elif shift:
        img[:, :, :] = (40 + shift * 15) % 256
    ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    return encoded.tobytes()


def _make_upload(filename: str, payload: bytes) -> UploadFile:
    return UploadFile(filename=filename, file=io.BytesIO(payload))


class TestLivenessModelAndPreprocessing(unittest.TestCase):
    def setUp(self):
        self.base_dir = Path(__file__).resolve().parent.parent
        self.config = load_liveness_config(self.base_dir)

    def test_preprocessing_matches_minifasnet_bgr_0_255_nchw(self):
        bgr = np.full((300, 300, 3), 120, dtype=np.uint8)
        crop = crop_context_face_bgr(bgr, [100, 100, 180, 180], scale=2.7, target_size=(80, 80))
        self.assertIsNotNone(crop)
        self.assertEqual(crop.shape, (80, 80, 3))

        chw = prepare_minifasnet_chw(bgr, [100, 100, 180, 180], scale=2.7)
        self.assertIsNotNone(chw)
        self.assertEqual(chw.shape, (3, 80, 80))
        self.assertEqual(chw.dtype, np.float32)
        self.assertGreater(float(chw.max()), 10.0)

    def test_onnx_engine_real_cpu_inference_and_benchmark(self):
        engine = MiniFASNetOnnxEngine(self.config)
        self.assertTrue(engine.is_available, f"Engine error: {engine.status()}")
        batch = np.random.randint(0, 255, (5, 3, 80, 80)).astype(np.float32)

        t0 = time.perf_counter()
        preds = engine.predict_batch(batch)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n[BENCHMARK] 5-frame MiniFASNetV2 ONNX CPU batch latency: {elapsed_ms:.2f} ms")

        self.assertEqual(len(preds), 5)
        for p in preds:
            total = p.print_score + p.real_score + p.replay_score
            self.assertAlmostEqual(total, 1.0, places=4)

    def test_missing_model_fails_closed_model_unavailable(self):
        bad_cfg = LivenessConfig(
            **{
                **self.config.__dict__,
                "model_path": Path("/tmp/non_existent_minifasnet_test.onnx"),
            }
        )
        engine = MiniFASNetOnnxEngine(bad_cfg)
        analyzer = TemporalLivenessAnalyzer(engine, bad_cfg)
        self.assertFalse(engine.is_available)

        seq = [_make_jpeg_bytes() for _ in range(5)]
        res = analyzer.evaluate_jpeg_sequence(seq, is_context_crop=True)
        self.assertEqual(res.status, LivenessStatus.MODEL_UNAVAILABLE)


class TestTemporalAggregation(unittest.TestCase):
    def setUp(self):
        self.base_dir = Path(__file__).resolve().parent.parent
        self.config = load_liveness_config(self.base_dir)
        self.engine = MiniFASNetOnnxEngine(self.config)
        self.analyzer = TemporalLivenessAnalyzer(self.engine, self.config)

    def test_prompt_live_example_scores_pass(self):
        preds = [
            FrameLivenessPrediction(0.05, s, 0.95 - s, 1.0 - s, 1)
            for s in (0.91, 0.89, 0.94, 0.92, 0.90)
        ]
        res = self.analyzer.aggregate_predictions(preds, frames_received=5)
        self.assertEqual(res.status, LivenessStatus.LIVE)
        self.assertGreaterEqual(res.real_score, 0.90)

    def test_spoof_predictions_return_spoof(self):
        preds = [
            FrameLivenessPrediction(0.10, 0.15, 0.75, 0.85, 2)
            for _ in range(5)
        ]
        res = self.analyzer.aggregate_predictions(preds, frames_received=5)
        self.assertEqual(res.status, LivenessStatus.SPOOF)

    def test_high_variance_uncertain_never_treated_as_live(self):
        preds = [
            FrameLivenessPrediction(0.02, 0.95, 0.03, 0.05, 1),
            FrameLivenessPrediction(0.40, 0.15, 0.45, 0.85, 2),
            FrameLivenessPrediction(0.02, 0.94, 0.04, 0.06, 1),
            FrameLivenessPrediction(0.40, 0.18, 0.42, 0.82, 2),
            FrameLivenessPrediction(0.02, 0.92, 0.06, 0.08, 1),
        ]
        res = self.analyzer.aggregate_predictions(preds, frames_received=5)
        self.assertEqual(res.status, LivenessStatus.UNCERTAIN)

    def test_insufficient_or_blurry_or_stale_sequence_returns_uncertain(self):
        crisp_seq = [_make_jpeg_bytes(textured=True, shift=i) for i in range(5)]
        blurry_seq = [_make_jpeg_bytes(textured=False, shift=i + 1) for i in range(5)]

        res_short = self.analyzer.evaluate_jpeg_sequence([crisp_seq[0]], is_context_crop=True)
        self.assertEqual(res_short.status, LivenessStatus.UNCERTAIN)
        self.assertEqual(res_short.preprocessing_status, "rejected_insufficient_frames")

        res_blur = self.analyzer.evaluate_jpeg_sequence(blurry_seq, is_context_crop=True)
        self.assertEqual(res_blur.status, LivenessStatus.UNCERTAIN)
        self.assertEqual(res_blur.preprocessing_status, "rejected_low_sharpness_or_crop")

        res_stale = self.analyzer.evaluate_jpeg_sequence(
            crisp_seq,
            is_context_crop=True,
            sequence_started_at=time.time() - 60.0,
        )
        self.assertEqual(res_stale.status, LivenessStatus.UNCERTAIN)
        self.assertEqual(res_stale.preprocessing_status, "rejected_stale_sequence")


class TestBackendLivenessIntegration(unittest.TestCase):
    def test_liveness_status_and_events_endpoints(self):
        body = asyncio.run(backend_main.get_liveness_status())
        self.assertTrue(body["engine"]["available"])
        self.assertEqual(body["config"]["crop_scale"], 2.7)

        ev_body = asyncio.run(backend_main.get_liveness_events(limit=10))
        self.assertIn("events", ev_body)
        for ev in ev_body["events"]:
            self.assertNotIn("image", ev)
            self.assertNotIn("embedding", ev)

    def test_single_frame_process_fails_closed_uncertain(self):
        jpg = _make_jpeg_bytes()
        with patch.object(backend_main, "identify_face_with_engine") as mock_id, \
             patch.object(backend_main, "log_security_event", return_value={"id": 999, "camera_id": "SYSTEM_CAM", "track_id": "t_single", "event_type": "liveness_uncertain", "model_version": "test", "created_at": "2026-12-08 12:00:00"}):
            res = asyncio.run(
                backend_main.process_attendance(
                    file=_make_upload("face.jpg", jpg),
                    camera_id="SYSTEM_CAM",
                    camera_type="LOGIN",
                    is_clear="true",
                    frames=None,
                    track_id="t_single",
                    context_cropped="false",
                    sequence_started_at="",
                )
            )
            self.assertEqual(res["status"], "liveness_uncertain")
            self.assertEqual(res["liveness_status"], "UNCERTAIN")
            mock_id.assert_not_called()

    def test_spoof_sequence_blocks_recognition_and_attendance(self):
        jpg = _make_jpeg_bytes()
        spoof_eval = LivenessEvaluation(
            status=LivenessStatus.SPOOF,
            real_score=0.12,
            spoof_score=0.88,
            frames_received=5,
            frames_evaluated=5,
            best_frame_index=0,
            model_version="MiniFASNetV2-2.7x-80x80",
            reason="Spoof attack detected",
            per_frame_real_scores=[0.12] * 5,
        )
        with patch.object(backend_main, "evaluate_liveness_sequence_sync", return_value=spoof_eval), \
             patch.object(backend_main, "identify_face_with_engine") as mock_id, \
             patch.object(backend_main, "record_attendance_strict") as mock_rec, \
             patch.object(backend_main, "log_security_event", return_value={"id": 1001, "camera_id": "OFFICE_RTSP_LOGIN", "track_id": "face_spoof", "event_type": "spoof_detected", "model_version": "MiniFASNetV2", "created_at": "2026-12-08 12:00:00"}) as mock_log:
            res = asyncio.run(
                backend_main.process_attendance(
                    file=_make_upload("face.jpg", jpg),
                    frames=[_make_upload(f"f{i}.jpg", jpg) for i in range(5)],
                    camera_id="OFFICE_RTSP_LOGIN",
                    camera_type="LOGIN",
                    is_clear="true",
                    track_id="face_spoof",
                    context_cropped="true",
                    sequence_started_at="",
                )
            )
            self.assertEqual(res["status"], "spoof_detected")
            self.assertEqual(res["liveness_status"], "SPOOF")
            mock_id.assert_not_called()
            mock_rec.assert_not_called()
            mock_log.assert_called_once()

    def test_model_unavailable_returns_503_and_blocks(self):
        jpg = _make_jpeg_bytes()
        err_eval = LivenessEvaluation(
            status=LivenessStatus.MODEL_UNAVAILABLE,
            real_score=0.0,
            spoof_score=0.0,
            frames_received=5,
            frames_evaluated=0,
            best_frame_index=0,
            model_version="MiniFASNetV2-2.7x-80x80",
            reason="Model file missing",
            per_frame_real_scores=[],
        )
        with patch.object(backend_main, "evaluate_liveness_sequence_sync", return_value=err_eval), \
             patch.object(backend_main, "identify_face_with_engine") as mock_id, \
             patch.object(backend_main, "log_security_event", return_value=None):
            res = asyncio.run(
                backend_main.process_attendance(
                    file=_make_upload("face.jpg", jpg),
                    camera_id="OFFICE_RTSP_LOGIN",
                    camera_type="LOGIN",
                    is_clear="true",
                    frames=None,
                    track_id="t_err",
                    context_cropped="false",
                    sequence_started_at="",
                )
            )
            self.assertIsInstance(res, JSONResponse)
            self.assertEqual(res.status_code, 503)
            data = json.loads(res.body.decode("utf-8"))
            self.assertEqual(data["liveness_status"], "MODEL_UNAVAILABLE")
            mock_id.assert_not_called()

    def test_live_enforces_strict_require_face_true_and_handles_concurrent_tracks(self):
        jpg = _make_jpeg_bytes()
        live_eval = LivenessEvaluation(
            status=LivenessStatus.LIVE,
            real_score=0.92,
            spoof_score=0.08,
            frames_received=5,
            frames_evaluated=5,
            best_frame_index=0,
            model_version="MiniFASNetV2-2.7x-80x80",
            reason="Verified live",
            per_frame_real_scores=[0.92] * 5,
        )
        spoof_eval = LivenessEvaluation(
            status=LivenessStatus.SPOOF,
            real_score=0.10,
            spoof_score=0.90,
            frames_received=5,
            frames_evaluated=5,
            best_frame_index=0,
            model_version="MiniFASNetV2-2.7x-80x80",
            reason="Spoof track",
            per_frame_real_scores=[0.10] * 5,
        )
        fake_emb = np.ones(512, dtype=np.float32) / np.sqrt(512.0)

        with patch.object(backend_main, "evaluate_liveness_sequence_sync", return_value=live_eval), \
             patch.object(backend_main, "extract_canonical_face_embedding_sync", side_effect=ValueError("No aligned face")) as mock_align, \
             patch.object(backend_main, "identify_face_with_engine") as mock_id:
            res = asyncio.run(
                backend_main.process_attendance(
                    file=_make_upload("face.jpg", jpg),
                    camera_id="SYSTEM_CAM",
                    camera_type="LOGIN",
                    is_clear="true",
                    frames=None,
                    track_id="t_align_fail",
                    context_cropped="false",
                    sequence_started_at="",
                )
            )
            self.assertEqual(res["status"], "alignment_failed")
            self.assertTrue(mock_align.call_args[0][1])  # require_face=True enforced
            mock_id.assert_not_called()

        def side_eval(seq, **_kwargs):
            return spoof_eval if len(seq) == 6 else live_eval

        async def run_concurrent():
            with patch.object(backend_main, "evaluate_liveness_sequence_sync", side_effect=side_eval), \
                 patch.object(backend_main, "extract_canonical_face_embedding_sync", return_value=(fake_emb, None)) as mock_align2, \
                 patch.object(backend_main, "identify_face_with_engine", return_value=("Emp_01", "Himanshu Shukla", 0.95, "REGISTERED", "typesense")), \
                 patch.object(backend_main, "save_live_punch_photo", return_value="/captures/live_punches/test.jpg"), \
                 patch.object(backend_main, "record_attendance_strict", return_value=("login_recorded", [], {"id": 500, "user_id": "Emp_01", "name": "Himanshu Shukla", "status": "IN OFFICE"})), \
                 patch.object(backend_main, "log_security_event", return_value=None):
                t_live = backend_main.process_attendance(
                    file=_make_upload("face.jpg", jpg),
                    frames=[_make_upload(f"l{i}.jpg", jpg) for i in range(5)],
                    camera_id="OFFICE_RTSP_LOGIN",
                    camera_type="LOGIN",
                    is_clear="true",
                    track_id="login_face_001",
                    context_cropped="true",
                    sequence_started_at="",
                )
                t_spoof = backend_main.process_attendance(
                    file=_make_upload("face.jpg", jpg),
                    frames=[_make_upload(f"s{i}.jpg", jpg) for i in range(6)],
                    camera_id="OFFICE_RTSP_LOGIN",
                    camera_type="LOGIN",
                    is_clear="true",
                    track_id="login_face_002",
                    context_cropped="true",
                    sequence_started_at="",
                )
                res_live, res_spoof = await asyncio.gather(t_live, t_spoof)
                self.assertTrue(mock_align2.call_args[0][1])  # require_face=True enforced
                return res_live, res_spoof

        res_live, res_spoof = asyncio.run(run_concurrent())
        self.assertEqual(res_live["status"], "login_recorded")
        self.assertEqual(res_live["liveness_status"], "LIVE")
        self.assertEqual(res_live["user_id"], "Emp_01")
        self.assertEqual(res_spoof["status"], "spoof_detected")
        self.assertEqual(res_spoof["liveness_status"], "SPOOF")

    def test_process_attendance_propagates_sequence_id_and_timestamps(self):
        jpgs = [_make_jpeg_bytes(shift=i) for i in range(5)]
        t0 = time.time() - 0.5
        ts_list = [round(t0 + i * 0.05, 4) for i in range(5)]
        captured_kwargs = {}

        def capture_eval(seq, **kwargs):
            captured_kwargs.update(kwargs)
            return LivenessEvaluation(
                status=LivenessStatus.UNCERTAIN,
                real_score=0.61,
                spoof_score=0.39,
                frames_received=len(seq),
                frames_evaluated=len(seq),
                best_frame_index=0,
                model_version="MiniFASNetV2-2.7x-80x80",
                reason="Simulated uncertain with diagnostics",
                per_frame_real_scores=[0.61] * len(seq),
                sequence_id=kwargs.get("sequence_id", ""),
            )

        with patch.object(backend_main, "evaluate_liveness_sequence_sync", side_effect=capture_eval), \
             patch.object(backend_main, "log_security_event", return_value=None):
            res = asyncio.run(
                backend_main.process_attendance(
                    file=_make_upload("face.jpg", jpgs[0]),
                    frames=[_make_upload(f"f{i}.jpg", p) for i, p in enumerate(jpgs)],
                    camera_id="OFFICE_RTSP_LOGIN",
                    camera_type="LOGIN",
                    is_clear="true",
                    track_id="track_seq_42",
                    context_cropped="true",
                    sequence_started_at=str(t0),
                    sequence_id="seq_login_0042",
                    frame_timestamps=json.dumps(ts_list),
                )
            )
        self.assertEqual(captured_kwargs["sequence_id"], "seq_login_0042")
        self.assertEqual(captured_kwargs["track_id"], "track_seq_42")
        self.assertEqual(captured_kwargs["camera_id"], "OFFICE_RTSP_LOGIN")
        self.assertEqual(captured_kwargs["frame_timestamps"], ts_list)
        self.assertEqual(res["status"], "liveness_uncertain")
        self.assertEqual(res["sequence_id"], "seq_login_0042")


class TestLivenessDiagnosticsAndSequenceIntegrity(unittest.TestCase):
    def setUp(self):
        self.base_dir = Path(__file__).resolve().parent.parent
        self.config = load_liveness_config(self.base_dir)
        self.engine = MiniFASNetOnnxEngine(self.config)
        self.analyzer = TemporalLivenessAnalyzer(self.engine, self.config)

    def test_section5_diagnostic_booleans_avg_pass_min_fail(self):
        # avg=(0.99+0.99+0.99+0.98+0.30)/5 = 0.85 >= 0.70, live_votes=4/5 (80% >= 60%),
        # min_real=0.30 < 0.45 -> min_real_pass must be False and final decision UNCERTAIN
        preds = [
            FrameLivenessPrediction(0.005, 0.99, 0.005, 0.01, 1),
            FrameLivenessPrediction(0.005, 0.99, 0.005, 0.01, 1),
            FrameLivenessPrediction(0.005, 0.99, 0.005, 0.01, 1),
            FrameLivenessPrediction(0.010, 0.98, 0.010, 0.02, 1),
            FrameLivenessPrediction(0.350, 0.30, 0.350, 0.70, 2),
        ]
        res = self.analyzer.aggregate_predictions(
            preds,
            frames_received=5,
            sequence_id="seq_diag_01",
            fresh_frame_count=5,
            crisp_frame_count=5,
        )
        self.assertEqual(res.status, LivenessStatus.UNCERTAIN)
        self.assertTrue(res.avg_real_pass)
        self.assertTrue(res.live_votes_pass)
        self.assertTrue(res.std_pass)
        self.assertFalse(res.min_real_pass)
        self.assertFalse(res.spoof_condition_pass)
        self.assertEqual(res.live_votes, 4)
        self.assertEqual(res.sequence_id, "seq_diag_01")
        self.assertEqual(res.diagnostics.get("final_decision"), "UNCERTAIN")

    def test_duplicate_frozen_frames_rejected_with_diagnostics(self):
        crisp = _make_jpeg_bytes(textured=True)
        now = time.time()
        res = self.analyzer.evaluate_jpeg_sequence(
            [crisp] * 5,
            is_context_crop=True,
            sequence_id="seq_dup_01",
            track_id="face_dup",
            camera_id="SYSTEM_CAM",
            frame_timestamps=[now - 0.3 + i * 0.05 for i in range(5)],
        )
        self.assertEqual(res.status, LivenessStatus.UNCERTAIN)
        self.assertEqual(res.fresh_frame_count, 1)
        self.assertEqual(res.preprocessing_status, "rejected_duplicate_frames")
        self.assertEqual(res.sequence_id, "seq_dup_01")

    def test_non_chronological_timestamps_rejected(self):
        jpgs = [_make_jpeg_bytes(textured=True, shift=i) for i in range(5)]
        now = time.time()
        res = self.analyzer.evaluate_jpeg_sequence(
            jpgs,
            is_context_crop=True,
            sequence_id="seq_order_01",
            track_id="face_order",
            camera_id="SYSTEM_CAM",
            frame_timestamps=[now - 0.5, now - 0.3, now - 0.4, now - 0.2, now - 0.1],
        )
        self.assertEqual(res.status, LivenessStatus.UNCERTAIN)
        self.assertEqual(res.preprocessing_status, "rejected_non_chronological")
        self.assertEqual(res.sequence_id, "seq_order_01")

    def test_structured_diagnostic_log_excludes_biometric_images(self):
        jpgs = [_make_jpeg_bytes(textured=True, shift=i) for i in range(5)]
        now = time.time()
        fake_preds = [FrameLivenessPrediction(0.02, 0.92, 0.06, 0.08, 1) for _ in range(5)]
        with patch.object(self.engine, "predict_batch", return_value=fake_preds), \
             self.assertLogs(level="INFO") as cm:
            res = self.analyzer.evaluate_jpeg_sequence(
                jpgs,
                is_context_crop=True,
                sequence_id="seq_log_01",
                track_id="face_log",
                camera_id="OFFICE_RTSP_LOGIN",
                frame_timestamps=[now - 0.4 + i * 0.05 for i in range(5)],
            )
        self.assertEqual(res.status, LivenessStatus.LIVE)
        diag_lines = [line for line in cm.output if "[LIVENESS DIAG]" in line]
        self.assertTrue(diag_lines, f"Expected [LIVENESS DIAG] log, got: {cm.output}")
        joined = "\n".join(diag_lines)
        self.assertIn("seq_log_01", joined)
        self.assertIn("OFFICE_RTSP_LOGIN", joined)
        self.assertNotIn("/9j/", joined)
        self.assertNotIn("embedding", joined)

    def test_validate_face_handles_corrupt_bytes_without_500(self):
        res = asyncio.run(
            backend_main.validate_registration_face(
                _make_upload("picture.jpeg", b"corrupted-not-an-image-payload")
            )
        )
        if isinstance(res, JSONResponse):
            self.assertNotEqual(res.status_code, 500)
            body = json.loads(res.body.decode("utf-8"))
        else:
            body = res
        self.assertFalse(body["valid"])
        self.assertFalse(body["face_detected"])
        self.assertIn("reason", body)

    def test_laptop_logout_gate_enforces_logout_only_and_ist_epoch(self):
        import attendance_core as ac
        from datetime import datetime

        action, _logs, rec = ac.record_attendance_strict(
            user_id="Emp_02",
            name="Test",
            camera_id="LAPTOP_LOGOUT_CAM",
            camera_type="LOGIN",
            live_photo_url="",
            score=0.95,
            classification="REGISTERED",
        )
        self.assertEqual(action, "illegal_gate_operation")
        self.assertIsNone(rec)

        ist_str = ac.format_timestamp(datetime.fromtimestamp(1796886547, ac.IST))
        self.assertEqual(ist_str, "2026-12-10 12:39:07")

    def test_register_employee_rolls_back_on_typesense_failure(self):
        from PIL import Image
        fake_emb = np.ones(512, dtype=np.float32)
        fake_emb /= np.linalg.norm(fake_emb)
        fake_pil = Image.new("RGB", (160, 160), (120, 120, 120))
        jpg = _make_jpeg_bytes()

        executed_sql = []

        class FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def execute(self, sql, params=None):
                executed_sql.append((sql.strip(), params))

            def fetchone(self):
                return None

        class FakeConn:
            def cursor(self):
                return FakeCursor()

            def close(self):
                pass

        with patch.object(backend_main, "get_db_connection", return_value=FakeConn()), \
             patch.object(backend_main, "extract_canonical_face_embedding_sync", return_value=(fake_emb, fake_pil)), \
             patch.object(backend_main, "sync_employee_to_typesense", return_value={"enabled": True, "synced": False, "count": 0}):
            resp = asyncio.run(
                backend_main.register_employee(
                    emp_id="Temp_Rollback_99",
                    name="Rollback Check",
                    files=[_make_upload("shot.jpg", jpg)],
                )
            )

        self.assertEqual(resp.status_code, 503)
        self.assertNotIn("Temp_Rollback_99", backend_main.REGISTERED_USERS)
        self.assertTrue(any("DELETE FROM employees" in sql for sql, _ in executed_sql))


if __name__ == "__main__":
    unittest.main(verbosity=2)
