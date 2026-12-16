"""Модульные и интеграционные тесты CV-конвейера (фильтры, ByteTrack, Fail-Closed, ONNX, API) (CP-4/CP-5)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time

import cv2
from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

from src.anonymizer.filters import apply_anonymization
from src.detectors.base import ActionType, BaseDetector, Detection
from src.detectors.yolo_pii import YoloPiiDetector
from src.integration.rpi_client import RpiIngestClient, current_hour_iso
from src.pipeline.actions import ActionRouter
from src.pipeline.processor import AnonymizationPipeline, PolicyConfig
from src.server.stream_api import StreamServiceManager, create_app
from src.tracking.tracker import AntiFlickerTracker


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_IMG_DIR = PROJECT_ROOT / "data" / "pii_dataset" / "images" / "test"


class DummyDetector(BaseDetector):
    """Управляемый mock-детектор для детерминированных тестов логики безопасности."""

    name = "dummy"
    backend = "mock"

    def __init__(self, detections=None, fail: bool = False, delay_sec: float = 0.0) -> None:
        self._detections = detections or []
        self._fail = fail
        self._delay_sec = delay_sec
        self._ready = True

    def load(self) -> None:
        self._ready = True

    def is_ready(self) -> bool:
        return self._ready

    def predict(self, frame: np.ndarray, conf: float = 0.35, iou: float = 0.50, target_classes=None):
        if self._delay_sec > 0:
            time.sleep(self._delay_sec)
        if self._fail:
            raise RuntimeError("GPU OOM simulated inference error")
        return [
            Detection(
                bbox=d.bbox,
                class_id=d.class_id,
                class_code=d.class_code,
                confidence=d.confidence,
                mask=d.mask,
                action=d.action,
            )
            for d in self._detections
        ]


def _make_textured_frame() -> np.ndarray:
    """Создаёт кадр с высококонтрастной текстурой внутри ROI [100:220, 100:220]."""
    frame = np.full((320, 320, 3), 240, dtype=np.uint8)
    for y in range(100, 220, 6):
        for x in range(100, 220, 6):
            color = (15, 25, 200) if ((x // 6 + y // 6) % 2 == 0) else (245, 245, 245)
            frame[y : y + 6, x : x + 6] = color
    return frame


def test_filters_masking_methods_and_boundaries():
    raw = _make_textured_frame()
    det = Detection(bbox=(100, 100, 220, 220), class_id=0, class_code="face", confidence=0.95)

    for method in ("blur", "pixelate", "fill"):
        out_low = apply_anonymization(raw, [det], method=method, strength=1, pad_ratio=0.0, inplace=False)
        out_high = apply_anonymization(raw, [det], method=method, strength=10, pad_ratio=0.0, inplace=False)

        # Исходный кадр не мутируется, область вне бокса остаётся нетронутой
        assert np.array_equal(out_high[:80, :80], raw[:80, :80])
        assert not np.array_equal(out_high[100:220, 100:220], raw[100:220, 100:220])

        # При высокой силе (10) градиент деталей строго ниже (или равен 0 для fill), чем при слабой (1)
        grad_low = float(np.mean(np.abs(np.diff(out_low[100:220, 100:220].astype(np.float32), axis=1))))
        grad_high = float(np.mean(np.abs(np.diff(out_high[100:220, 100:220].astype(np.float32), axis=1))))
        assert grad_high <= grad_low + 1e-3, f"Метод {method}: grad_high={grad_high} > grad_low={grad_low}"


def test_filters_respect_segmentation_mask():
    raw = _make_textured_frame()
    mask = np.zeros((320, 320), dtype=bool)
    mask[130:190, 130:190] = True
    det = Detection(bbox=(100, 100, 220, 220), class_id=0, class_code="face", confidence=0.9, mask=mask)

    out = apply_anonymization(raw, [det], method="fill", strength=10, pad_ratio=0.0)
    # Центр внутри маски закрашен, а угол бокса (102, 102) вне дилатированной маски сохранён
    assert np.all(out[150:170, 150:170] == np.array([20, 24, 30], dtype=np.uint8))
    assert np.array_equal(out[102:112, 102:112], raw[102:112, 102:112])


def test_anti_flicker_tracker_holds_missed_frames():
    tracker = AntiFlickerTracker(high_conf_thresh=0.35, iou_thresh=0.25, hold_frames=4)
    shape = (480, 640, 3)

    # Кадры 0..2: уверенная детекция плавно движется вправо
    tid = None
    for step in range(3):
        x1 = 100 + step * 10
        dets = [Detection(bbox=(x1, 100, x1 + 60, 180), class_id=0, class_code="face", confidence=0.90)]
        tracked = tracker.update(dets, shape)
        assert len(tracked) == 1
        assert tracked[0].is_held is False
        if tid is None:
            tid = tracked[0].track_id
        else:
            assert tracked[0].track_id == tid

    # Кадры 3..5: детектор полностью пропустил объект -> Anti-Flicker удерживает маску без единого пропуска
    for _ in range(3):
        tracked = tracker.update([], shape)
        assert len(tracked) == 1
        assert tracked[0].track_id == tid
        assert tracked[0].is_held is True

    # Кадр 6: детекция вернулась -> тот же track_id восстанавливается
    tracked = tracker.update(
        [Detection(bbox=(140, 100, 200, 180), class_id=0, class_code="face", confidence=0.88)],
        shape,
    )
    assert len(tracked) == 1
    assert tracked[0].track_id == tid
    assert tracked[0].is_held is False

    # 5 пустых кадров подряд (> hold_frames=4) -> трек корректно завершается
    for _ in range(5):
        tracked = tracker.update([], shape)
    assert len(tracked) == 0


def test_action_router_policy_and_uav_extensibility():
    router = ActionRouter()
    dets = [
        Detection(bbox=(10, 10, 50, 50), class_id=0, class_code="face", confidence=0.9),
        Detection(bbox=(60, 10, 140, 40), class_id=1, class_code="license_plate", confidence=0.9),
        Detection(bbox=(200, 20, 250, 60), class_id=9, class_code="uav", confidence=0.8),
    ]
    routed = router.route(dets, target_classes={"face"})
    assert routed[0].action == ActionType.ANONYMIZE
    assert routed[1].action == ActionType.IGNORE
    assert routed[2].action == ActionType.ALERT_HIGHLIGHT


def test_fail_closed_guarantees_zero_raw_leakage():
    raw = _make_textured_frame()

    # 1. Исключение внутри детектора
    det_err = DummyDetector(fail=True)
    pipe = AnonymizationPipeline(detector=det_err, camera_label="CAM-TEST")
    res = pipe.process_frame(raw)
    assert res.fail_closed is True
    assert res.anonymized_ok is False
    # Ни одного яркого пикселя (240,240,240) исходного сырого кадра не должно остаться на выходе
    assert np.mean(np.abs(res.output_frame.astype(np.float32) - raw.astype(np.float32))) > 100.0

    # 2. Неинициализированный детектор
    det_unloaded = DummyDetector()
    det_unloaded._ready = False
    pipe2 = AnonymizationPipeline(detector=det_unloaded)
    res2 = pipe2.process_frame(raw)
    assert res2.fail_closed is True

    # 3. Превышение допустимой задержки инференса (strict timeout)
    det_slow = DummyDetector(delay_sec=0.06)
    pipe3 = AnonymizationPipeline(detector=det_slow, max_latency_ms=10.0, fail_closed_strict=True)
    res3 = pipe3.process_frame(raw)
    assert res3.fail_closed is True

    # 4. Ручная блокировка + восстановление
    det_ok = DummyDetector(detections=[Detection(bbox=(100, 100, 220, 220), class_id=0, class_code="face", confidence=0.95)])
    pipe4 = AnonymizationPipeline(detector=det_ok)
    pipe4.guard.trip("Manual test", manual=True)
    assert pipe4.process_frame(raw).fail_closed is True
    pipe4.guard.reset()
    ok_res = pipe4.process_frame(raw)
    assert ok_res.fail_closed is False
    assert ok_res.anonymized_ok is True
    assert ok_res.objects_count == 1


def test_yolo26_pytorch_and_onnx_real_inference():
    pt_path = PROJECT_ROOT / "weights" / "yolo26n_pii_best.pt"
    onnx_path = PROJECT_ROOT / "weights" / "yolo26n_pii_best.onnx"
    samples = sorted(TEST_IMG_DIR.glob("*.jpg"))
    if not pt_path.exists() or not onnx_path.exists() or not samples:
        pytest.skip("Веса или тестовые изображения отсутствуют")

    img = cv2.imdecode(np.fromfile(str(samples[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
    d_pt = YoloPiiDetector(weights_path=pt_path, device="cuda:0", use_fp16=True)
    d_onnx = YoloPiiDetector(weights_path=onnx_path, device="cpu", use_fp16=False)
    d_pt.load()
    d_onnx.load()
    try:
        pipe_pt = AnonymizationPipeline(detector=d_pt, policy=PolicyConfig(method="blur", strength=6))
        pipe_onnx = AnonymizationPipeline(detector=d_onnx, policy=PolicyConfig(method="pixelate", strength=7))
        r1 = pipe_pt.process_frame(img)
        r2 = pipe_onnx.process_frame(img)
        assert r1.anonymized_ok and r2.anonymized_ok
        assert r1.output_frame.shape == img.shape
        assert r2.output_frame.shape == img.shape
    finally:
        d_pt.close()
        d_onnx.close()


def test_rpi_ingest_client_contract_and_stream_api(tmp_path: Path):
    captured_requests: list[tuple[str, str, dict | None, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        captured_requests.append((request.method, request.url.path, body, request.headers.get("x-api-key")))
        if request.url.path == "/api/ingest/config":
            return httpx.Response(
                200,
                json={
                    "cameras": [
                        {
                            "camera_id": 1,
                            "camera_name": "CAM-01 KPP",
                            "stream_url": "http://localhost:8090/stream/1",
                            "policy_id": 2,
                            "policy_name": "Усиленная",
                            "method": "pixelate",
                            "strength": 8,
                            "target_objects": [{"code": "face", "name": "Лицо"}],
                        }
                    ]
                },
            )
        return httpx.Response(201 if request.method == "POST" else 200, json={"ok": True})

    async def _run_client():
        client = RpiIngestClient("http://localhost:4000", "secret_key_test")
        client._client = httpx.AsyncClient(
            base_url="http://localhost:4000",
            headers={"x-api-key": "secret_key_test"},
            transport=httpx.MockTransport(handler),
        )
        cfg = await client.fetch_config()
        assert len(cfg) == 1
        assert cfg[0].method == "pixelate" and cfg[0].strength == 8
        assert cfg[0].target_objects == {"face"}

        await client.send_event(1, "object_anonymized", objects_count=2, confidence=0.94, snapshot_url="http://localhost:8090/snapshots/test.jpg")
        await client.send_stats(1, frames_total=100, frames_anonymized=100, objects_detected=15, avg_latency_ms=12.4)
        await client.update_camera_status(1, status="online", anonymization_status="active")
        await client.close()

    asyncio.run(_run_client())
    assert len(captured_requests) == 4
    assert all(req[3] == "secret_key_test" for req in captured_requests)
    assert captured_requests[2][2]["period_start"] == current_hour_iso()

    # Проверка FastAPI сервиса потоковой передачи и симуляции сбоя Fail-Closed
    sample_img = tmp_path / "cam_frame.jpg"
    cv2.imwrite(str(sample_img), _make_textured_frame())

    det = DummyDetector(detections=[Detection(bbox=(100, 100, 220, 220), class_id=0, class_code="face", confidence=0.92)])
    manager = StreamServiceManager(
        detector=det,
        camera_sources={1: ("CAM-01 Test", sample_img)},
        rpi_client=None,
        snapshot_dir=tmp_path / "snaps",
        public_base_url="http://localhost:8090",
    )
    app = create_app(manager)
    with TestClient(app) as api_client:
        time.sleep(0.25)
        h_resp = api_client.get("/health")
        assert h_resp.status_code == 200
        assert h_resp.json()["ready"] is True

        st_resp = api_client.get("/status")
        assert st_resp.status_code == 200
        assert st_resp.json()["cameras"]["1"]["fail_closed"] is False

        cap_resp = api_client.post("/cameras/1/capture")
        assert cap_resp.status_code == 200
        snap_name = cap_resp.json()["snapshot_url"].split("/")[-1]
        assert api_client.get(f"/snapshots/{snap_name}").status_code == 200

        # Симуляция сбоя Fail-Closed
        fail_resp = api_client.post("/debug/simulate-failure/1")
        assert fail_resp.status_code == 200 and fail_resp.json()["fail_closed"] is True
        assert api_client.post("/cameras/1/capture").status_code == 423

        rec_resp = api_client.post("/debug/recover/1")
        assert rec_resp.status_code == 200 and rec_resp.json()["fail_closed"] is False


def test_kalman_diou_fast_jump_class_lock_and_no_comet_tail():
    tracker = AntiFlickerTracker(high_conf_thresh=0.24, iou_thresh=0.20, hold_frames=4)
    shape = (1080, 1920, 3)

    # Быстрый номер машины (40x16 px) прыгает на 55 px за кадр (IoU == 0!) рядом с лицом
    tid_plate = None
    for step in range(5):
        x1 = 200 + step * 55
        plate = Detection(bbox=(x1, 500, x1 + 40, 516), class_id=1, class_code="license_plate", confidence=0.82)
        face = Detection(bbox=(x1 + 5, 495, x1 + 45, 535), class_id=0, class_code="face", confidence=0.85)
        out = tracker.update([plate, face], shape)
        plates = [d for d in out if d.class_code == "license_plate"]
        faces = [d for d in out if d.class_code == "face"]
        assert len(plates) == 1 and len(faces) == 1
        assert plates[0].track_id != faces[0].track_id  # class lock
        if tid_plate is None:
            tid_plate = plates[0].track_id
        else:
            assert plates[0].track_id == tid_plate  # fast jump tracked despite IoU == 0
        # Без union min/max ширина маски не раздувается в кометный хвост
        assert plates[0].width <= 52


class SequenceDetector(BaseDetector):
    name = "seq_dummy"
    backend = "mock"

    def __init__(self, seq: list[list[Detection]]) -> None:
        self._seq = seq
        self._idx = 0

    def load(self) -> None:
        return None

    def is_ready(self) -> bool:
        return True

    def predict(self, frame: np.ndarray, conf: float = 0.24, iou: float = 0.50, target_classes=None):
        if self._idx >= len(self._seq):
            return []
        dets = self._seq[self._idx]
        self._idx += 1
        return list(dets)


def test_lookahead_interpolation_exact_exit_and_fp_suppression():
    raw = _make_textured_frame()
    # Кадры 0..17:
    # - Реальный объект (лицо) едет слева направо на кадрах 2..11, но пропущен детектором на кадрах 5, 6, 7 (3 кадра!)
    # - На кадрах 12..17 объекта нет -> на кадре 12 маска должна исчезнуть сразу (0 призраков!)
    # - На кадре 1 и 9 есть 1–2-кадровые ложные срабатывания (conf=0.35) -> должны быть вырезаны ДО показа!
    seq: list[list[Detection]] = []
    for f in range(18):
        dets: list[Detection] = []
        if f in (2, 3, 4, 8, 9, 10, 11):
            x = 40 + (f - 2) * 16
            dets.append(Detection(bbox=(x, 100, x + 40, 150), class_id=0, class_code="face", confidence=0.80))
        if f == 1:
            # 1-кадровый шум
            dets.append(Detection(bbox=(250, 20, 290, 60), class_id=0, class_code="face", confidence=0.38))
        if f in (9, 10):
            # 2-кадровый шум (ниже high_conf_thresh=0.72)
            dets.append(Detection(bbox=(240, 220, 280, 260), class_id=1, class_code="license_plate", confidence=0.40))
        seq.append(dets)

    pipe = AnonymizationPipeline(
        detector=SequenceDetector(seq),
        policy=PolicyConfig(method="blur", strength=5),
        conf_threshold=0.24,
        enable_tracking=True,
        lookahead_frames=8,
        min_track_hits=3,
    )

    emitted = []
    for _ in range(len(seq)):
        r = pipe.process_frame(raw)
        if not r.buffered:
            emitted.append(r)
    emitted.extend(pipe.flush())
    assert len(emitted) == len(seq)

    # 1. Ложные 1- и 2-кадровые срабатывания полностью подавлены
    assert emitted[1].objects_count == 0
    assert all(d.class_code != "license_plate" for d in emitted[9].detections)
    assert all(d.class_code != "license_plate" for d in emitted[10].detections)

    # 2. Пропуск на кадрах 5, 6, 7 полностью закрыт двунаправленной интерполяцией!
    for f in (5, 6, 7):
        assert emitted[f].objects_count == 1
        d = emitted[f].detections[0]
        assert d.is_interpolated is True
        expected_x1 = 40 + (f - 2) * 16
        assert abs(d.bbox[0] - expected_x1) <= 8

    # 3. Точное исчезновение на кадре выхода: кадр 11 ещё закрыт, на 12..17 строго 0 призраков!
    assert emitted[11].objects_count == 1
    for f in range(12, 18):
        assert emitted[f].objects_count == 0

    # 4. Проверка каузального fallback-режима (lookahead_frames=0): выдаёт кадр сразу без буферизации
    causal_pipe = AnonymizationPipeline(
        detector=SequenceDetector(seq),
        conf_threshold=0.24,
        enable_tracking=True,
        lookahead_frames=0,
    )
    r0 = causal_pipe.process_frame(raw)
    assert r0.buffered is False
    assert r0.anonymized_ok is True


def test_taillight_false_positive_filter():
    frame = np.full((200, 300, 3), 40, dtype=np.uint8)
    # Ярко-красная светящаяся фара (BGR: 15, 25, 245)
    frame[50:75, 40:90] = (15, 25, 245)
    # Реальный светлый госномер (BGR: 225, 225, 225) с чёрным текстом
    frame[120:140, 120:190] = (225, 225, 225)
    frame[125:135, 130:180:6] = (20, 20, 20)

    dets = [
        Detection(bbox=(40, 50, 90, 75), class_id=1, class_code="license_plate", confidence=0.52),
        Detection(bbox=(120, 120, 190, 140), class_id=1, class_code="license_plate", confidence=0.40),
    ]
    kept = AnonymizationPipeline._filter_false_positives(frame, dets)
    assert len(kept) == 1
    assert kept[0].bbox == (120, 120, 190, 140)


def test_context_gate_blocks_trashcan_headlights_and_anchors_moving_car_plate():
    from src.pipeline.context import SceneContextGate

    gate = SceneContextGate(stride=1, max_anchor_gap=8, min_anchor_hits=3)
    frame = np.full((600, 1000, 3), 60, dtype=np.uint8)
    # Ярко-белая фара внутри машины на x=[260..300], y=[240..270]
    frame[240:270, 260:300] = (250, 250, 252)
    # Обычный серый госномер
    frame[295:315, 190:250] = (210, 210, 210)
    frame[300:310, 200:240:5] = (30, 30, 30)

    car_det = Detection(bbox=(140, 160, 320, 330), class_id=1, class_code="vehicle", confidence=0.85, action=ActionType.IGNORE)
    gate.update_context(frame, injected_context=[car_det])

    plate_on_trashcan = Detection(bbox=(700, 280, 770, 310), class_id=1, class_code="license_plate", confidence=0.45)
    plate_on_headlight = Detection(bbox=(260, 240, 300, 270), class_id=1, class_code="license_plate", confidence=0.45)
    plate_on_car_roof = Detection(bbox=(190, 170, 250, 190), class_id=1, class_code="license_plate", confidence=0.45)
    plate_real = Detection(bbox=(190, 295, 250, 315), class_id=1, class_code="license_plate", confidence=0.45)

    filtered = gate.filter_detections(frame, [plate_on_trashcan, plate_on_headlight, plate_on_car_roof, plate_real])
    assert len(filtered) == 1
    assert filtered[0].bbox == (190, 295, 250, 315)

    # Привязка номера к движущейся машине: 3 кадра номер виден, потом 4 кадра пропал — якорь ведёт его за машиной!
    for step in range(3):
        dx = step * 25
        c = Detection(bbox=(140 + dx, 160, 320 + dx, 330), class_id=1, class_code="vehicle", confidence=0.85, action=ActionType.IGNORE)
        gate.update_context(frame, injected_context=[c])
        p = Detection(bbox=(190 + dx, 295, 250 + dx, 315), class_id=1, class_code="license_plate", confidence=0.55, track_id=7)
        anchored = gate.apply_vehicle_anchors([p], frame.shape)
        assert len(anchored) == 1

    # Кадр 4: машина проехала ещё +30 px, а номер смазался (не обнаружен) -> якорь держит маску на бампере!
    dx = 3 * 25 + 30
    c_moved = Detection(bbox=(140 + dx, 160, 320 + dx, 330), class_id=1, class_code="vehicle", confidence=0.85, action=ActionType.IGNORE)
    gate.update_context(frame, injected_context=[c_moved])
    anchored_missed = gate.apply_vehicle_anchors([], frame.shape)
    assert len(anchored_missed) == 1
    assert anchored_missed[0].track_id == 7
    assert anchored_missed[0].is_interpolated is True
    assert abs(anchored_missed[0].bbox[0] - (190 + dx)) <= 12

    # Машина выехала из кадра (пустой контекст 6 кадров) -> якорь снимается мгновенно без призраков!
    for _ in range(7):
        gate.update_context(frame, injected_context=[])
    assert gate.apply_vehicle_anchors([], frame.shape) == []


def test_person_head_fallback_covers_hooded_profile_and_skips_top_cropped_legs():
    from src.pipeline.context import SceneContextGate

    gate = SceneContextGate(stride=1, enable_person_head_fallback=True, person_fallback_min_conf=0.26)
    frame = np.zeros((600, 1000, 3), dtype=np.uint8)
    # 1) Идущий человек в капюшоне (лицо не обнаружено) -> fallback обязан закрыть голову вверху бокса
    hooded = Detection(bbox=(120, 100, 210, 260), class_id=0, class_code="person", confidence=0.45, action=ActionType.IGNORE)
    # 2) Обычный человек, у которого лицо уже найдено -> дублирующий fallback НЕ создаётся
    normal = Detection(bbox=(400, 120, 500, 360), class_id=0, class_code="person", confidence=0.88, action=ActionType.IGNORE)
    # 3) Обрезанные ноги в самом верху кадра (py1=0) -> fallback НЕ должен мазать пояс
    top_cropped = Detection(bbox=(700, 0, 780, 140), class_id=0, class_code="person", confidence=0.70, action=ActionType.IGNORE)
    gate.update_context(frame, injected_context=[hooded, normal, top_cropped])

    existing_face = Detection(bbox=(430, 130, 470, 175), class_id=0, class_code="face", confidence=0.82)
    out = gate.append_person_head_fallbacks([existing_face], frame.shape)
    assert len(out) == 2
    fb = [d for d in out if d is not existing_face][0]
    assert fb.class_code == "face"
    assert 120 <= fb.bbox[0] and fb.bbox[2] <= 210
    assert fb.bbox[1] == 100 and fb.bbox[3] <= 150


def test_merge_detections_nms_deduplicates_1stage_and_2stage_plates():
    d1 = Detection(bbox=(100, 200, 180, 224), class_id=1, class_code="license_plate", confidence=0.62)
    d2 = Detection(bbox=(103, 201, 178, 225), class_id=1, class_code="license_plate", confidence=0.78)
    d_face = Detection(bbox=(100, 200, 180, 224), class_id=0, class_code="face", confidence=0.55)
    merged = AnonymizationPipeline._merge_detections_nms([d1, d2, d_face], iou_thresh=0.38)
    assert len(merged) == 2
    plates = [d for d in merged if d.class_code == "license_plate"]
    assert len(plates) == 1 and plates[0].confidence == 0.78
