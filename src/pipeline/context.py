"""Контекстный гейт сцены (COCO person/vehicle) + привязка треков госномеров к автомобилям.

Решает две фундаментальные проблемы 2-классового детектора ПДн (face / license_plate):
  1. Убивает ложные срабатывания на фоне (урны, дорожные знаки, вывески, белые и красные фары):
     - `license_plate` допускается только внутри нижней 72% части обнаруженного автомобиля/автобуса/грузовика
       (плюс фильтр светящихся красных стоп-сигналов и пересвеченных белых/синих фар).
     - `face` допускается внутри верхней 62% части `person` или в салоне `vehicle` (если conf < 0.60).
  2. Устраняет «отмену трекинга» на быстро движущихся машинах:
     - Подтверждённый госномер привязывается в относительных координатах к Kalman-треку родительской машины.
     - Если номер временно смазался на ходу, но сама машина уверенно трекается — маска едет
       на её бампере без выпадения и исчезает мгновенно, как только машина выходит из кадра.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Iterable

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.detectors.base import ActionType, Detection
from src.tracking.tracker import AntiFlickerTracker

COCO_PERSON_ID = 0
COCO_VEHICLE_IDS = (2, 3, 5, 7)  # car, motorcycle, bus, truck
COCO_CONTEXT_CLASSES = [0, 2, 3, 5, 7]


@dataclass(slots=True)
class ContextBox:
    """Отслеживаемый контекстный объект сцены (человек или транспортное средство)."""

    track_id: int
    kind: str  # "person" | "vehicle"
    bbox: tuple[int, int, int, int]
    confidence: float
    is_observed: bool = True


@dataclass(slots=True)
class _PlateAnchor:
    plate_track_id: int
    vehicle_track_id: int
    rel_cx: float
    rel_cy: float
    rel_w: float
    rel_h: float
    class_id: int
    action: ActionType
    last_seen_frame: int
    last_conf: float
    real_hits: int


def is_headlight_or_taillight(raw_frame: np.ndarray, det: Detection) -> bool:
    """Отсекает светящиеся красные стоп-сигналы и пересвеченные бело-синие фары как license_plate."""
    if det.class_code != "license_plate" or det.confidence >= 0.72:
        return False
    fh, fw = raw_frame.shape[:2]
    x1 = max(0, min(fw, det.bbox[0]))
    y1 = max(0, min(fh, det.bbox[1]))
    x2 = max(x1, min(fw, det.bbox[2]))
    y2 = max(y1, min(fh, det.bbox[3]))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return False

    roi = raw_frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 1. Яркие красные/оранжевые стоп-сигналы и габариты
    red_glow = ((h <= 18) | (h >= 162)) & (s >= 145) & (v >= 150)
    if float(np.mean(red_glow)) >= 0.25:
        return True

    # 2. Пересвеченные белые или синие LED-фары встречных машин
    if det.confidence < 0.65:
        white_bloom = (v >= 242) & (s <= 50)
        blue_led = (h >= 95) & (h <= 140) & (s >= 110) & (v >= 175)
        if float(np.mean(white_bloom | blue_led)) >= 0.48:
            return True

    return False


class SceneContextGate:
    """Лёгкий COCO-контекст (yolo26n @ 512 через шаг stride=2) + Kalman-трекинг машин и людей."""

    def __init__(
        self,
        weights_path: str | Path = "weights/yolo26n.pt",
        device: str = "cuda:0",
        use_fp16: bool = True,
        imgsz: int = 640,
        stride: int = 2,
        conf: float = 0.12,
        vehicle_bypass_conf: float = 0.85,
        plate_in_vehicle_conf: float = 0.16,
        face_in_person_conf: float = 0.15,
        face_bypass_conf: float = 0.20,
        max_anchor_gap: int = 12,
        min_anchor_hits: int = 3,
        enable_vehicle_mosaic: bool = True,
        enable_person_head_fallback: bool = True,
        person_fallback_min_conf: float = 0.26,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.use_fp16 = bool(use_fp16 and self.device.startswith("cuda"))
        self.imgsz = int(imgsz)
        self.stride = max(1, int(stride))
        self.conf = float(conf)
        self.vehicle_bypass_conf = float(vehicle_bypass_conf)
        self.plate_in_vehicle_conf = float(plate_in_vehicle_conf)
        self.face_in_person_conf = float(face_in_person_conf)
        self.face_bypass_conf = float(face_bypass_conf)
        self.max_anchor_gap = max(0, int(max_anchor_gap))
        self.min_anchor_hits = max(1, int(min_anchor_hits))
        self.enable_vehicle_mosaic = bool(enable_vehicle_mosaic)
        self.enable_person_head_fallback = bool(enable_person_head_fallback)
        self.person_fallback_min_conf = float(person_fallback_min_conf)

        self._model: YOLO | None = None
        self._lock = threading.Lock()
        self._frame_idx = 0
        self._last_ran_detector = False
        self._ctx_tracker = AntiFlickerTracker(
            high_conf_thresh=conf,
            iou_thresh=0.18,
            hold_frames=max(4, stride * 2),
            track_max_age=max(6, stride * 3),
            max_jump_px=340.0,
            max_jump_diag_mult=2.4,
            emit_held=True,
            min_hits_to_hold=1,
        )
        self._last_persons: list[ContextBox] = []
        self._last_vehicles: list[ContextBox] = []
        self._anchors: dict[int, _PlateAnchor] = {}

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.weights_path.exists():
            raise FileNotFoundError(f"COCO-веса контекстного гейта не найдены: {self.weights_path}")
        self._model = YOLO(str(self.weights_path), task="detect")
        dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self._predict_raw_context(dummy)

    def is_ready(self) -> bool:
        return self._model is not None

    def clone_for_camera(self) -> SceneContextGate:
        """Создаёт легковесный экземпляр гейта для отдельной камеры с общей загруженной COCO-моделью."""
        cloned = SceneContextGate(
            weights_path=self.weights_path,
            device=self.device,
            use_fp16=self.use_fp16,
            imgsz=self.imgsz,
            stride=self.stride,
            conf=self.conf,
            vehicle_bypass_conf=self.vehicle_bypass_conf,
            plate_in_vehicle_conf=self.plate_in_vehicle_conf,
            face_in_person_conf=self.face_in_person_conf,
            face_bypass_conf=self.face_bypass_conf,
            max_anchor_gap=self.max_anchor_gap,
            min_anchor_hits=self.min_anchor_hits,
            enable_vehicle_mosaic=self.enable_vehicle_mosaic,
            enable_person_head_fallback=self.enable_person_head_fallback,
            person_fallback_min_conf=self.person_fallback_min_conf,
        )
        cloned._model = self._model
        cloned._lock = self._lock
        return cloned

    @property
    def ran_detector_last_frame(self) -> bool:
        return self._last_ran_detector

    @property
    def last_vehicles(self) -> list[ContextBox]:
        return list(self._last_vehicles)

    @property
    def last_persons(self) -> list[ContextBox]:
        return list(self._last_persons)

    def close(self) -> None:
        self._model = None

    def reset(self) -> None:
        self._frame_idx = 0
        self._last_ran_detector = False
        self._ctx_tracker.reset()
        self._last_persons.clear()
        self._last_vehicles.clear()
        self._anchors.clear()

    def _predict_raw_context(self, frame: np.ndarray) -> list[Detection]:
        if self._model is None:
            return []
        kwargs: dict = {
            "imgsz": self.imgsz,
            "conf": self.conf,
            "iou": 0.50,
            "classes": COCO_CONTEXT_CLASSES,
            "device": self.device,
            "rect": False,
            "verbose": False,
        }
        if self.use_fp16:
            kwargs["quantize"] = 16
        with self._lock:
            results = self._model.predict(frame, **kwargs)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        res = results[0]
        xyxy = res.boxes.xyxy.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        fh, fw = frame.shape[:2]
        out: list[Detection] = []
        for box, cid_f, score in zip(xyxy, clss, confs):
            cid = int(cid_f)
            kind = "person" if cid == COCO_PERSON_ID else "vehicle"
            det = Detection(
                bbox=(int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))),
                class_id=0 if kind == "person" else 1,
                class_code=kind,
                confidence=float(score),
                action=ActionType.IGNORE,
            ).clipped(fw, fh)
            if det.area > 0:
                out.append(det)
        return out

    def update_context(
        self,
        frame: np.ndarray,
        injected_context: Iterable[Detection] | None = None,
    ) -> tuple[list[ContextBox], list[ContextBox]]:
        """Обновляет контекстные боксы людей и транспорта на текущем кадре (инференс раз в stride кадров)."""
        run_det = (self._frame_idx % self.stride == 0) or (not self._last_persons and not self._last_vehicles)
        if injected_context is not None:
            raw_ctx = list(injected_context)
            tracked = self._ctx_tracker.update(raw_ctx, frame.shape)
            self._last_ran_detector = True
        elif run_det:
            raw_ctx = self._predict_raw_context(frame)
            tracked = self._ctx_tracker.update(raw_ctx, frame.shape)
            self._last_ran_detector = True
        else:
            # На промежуточном кадре прогоняем лёгкий Kalman-предикт без запуска YOLO (~0.1 мс)
            tracked = self._ctx_tracker.update([], frame.shape)
            self._last_ran_detector = False

        self._frame_idx += 1
        persons: list[ContextBox] = []
        vehicles: list[ContextBox] = []
        for d in tracked:
            if d.track_id is None:
                continue
            cb = ContextBox(
                track_id=d.track_id,
                kind=d.class_code,
                bbox=d.bbox,
                confidence=d.confidence,
                is_observed=not d.is_held,
            )
            if d.class_code == "person":
                persons.append(cb)
            else:
                vehicles.append(cb)

        self._last_persons = persons
        self._last_vehicles = vehicles
        return persons, vehicles

    @staticmethod
    def _find_parent_vehicle(det: Detection, vehicles: list[ContextBox]) -> ContextBox | None:
        cx = 0.5 * (det.bbox[0] + det.bbox[2])
        cy = 0.5 * (det.bbox[1] + det.bbox[3])
        best: ContextBox | None = None
        best_area = 1e18
        for v in vehicles:
            vx1, vy1, vx2, vy2 = v.bbox
            vw = max(1.0, float(vx2 - vx1))
            vh = max(1.0, float(vy2 - vy1))
            # Небольшой запас по бокам/низу бампера, но отсекаем верхнюю 28% зону (крыша/табло автобусов)
            if (vx1 - 0.08 * vw) <= cx <= (vx2 + 0.08 * vw) and (vy1 + 0.28 * vh) <= cy <= (vy2 + 0.10 * vh):
                # Номер не может быть крупнее самой машины
                if det.area <= vw * vh * 0.45 and (vw * vh) < best_area:
                    best_area = vw * vh
                    best = v
        return best

    @staticmethod
    def _inside_person_or_vehicle_for_face(
        det: Detection,
        persons: list[ContextBox],
        vehicles: list[ContextBox],
    ) -> bool:
        cx = 0.5 * (det.bbox[0] + det.bbox[2])
        cy = 0.5 * (det.bbox[1] + det.bbox[3])
        for p in persons:
            px1, py1, px2, py2 = p.bbox
            pw = max(1.0, float(px2 - px1))
            ph = max(1.0, float(py2 - py1))
            # Верхние 65% человека (с запасом 15% сверху под шапки/капюшоны)
            if (px1 - 0.12 * pw) <= cx <= (px2 + 0.12 * pw) and (py1 - 0.15 * ph) <= cy <= (py1 + 0.65 * ph):
                return True
        # Водитель/пассажир внутри салона автомобиля (верхние 65% машины)
        for v in vehicles:
            vx1, vy1, vx2, vy2 = v.bbox
            vw = max(1.0, float(vx2 - vx1))
            vh = max(1.0, float(vy2 - vy1))
            if vx1 <= cx <= vx2 and vy1 <= cy <= (vy1 + 0.65 * vh):
                return True
        return False

    def filter_detections(
        self,
        raw_frame: np.ndarray,
        detections: list[Detection],
    ) -> list[Detection]:
        """Двухпороговый контекстный гейт: высокий recall внутри person/vehicle + блокировка фона (урн/фар)."""
        kept: list[Detection] = []
        persons = self._last_persons
        vehicles = self._last_vehicles

        for det in detections:
            if det.class_code == "license_plate":
                if is_headlight_or_taillight(raw_frame, det):
                    continue
                if det.confidence >= self.vehicle_bypass_conf:
                    kept.append(det)
                    continue
                if det.confidence >= self.plate_in_vehicle_conf and self._find_parent_vehicle(det, vehicles) is not None:
                    kept.append(det)
                continue

            if det.class_code == "face":
                # Если лицо подтверждено контекстом person/vehicle -> берём мягкий порог (0.15) для мелких/боковых лиц
                if det.confidence >= self.face_in_person_conf and self._inside_person_or_vehicle_for_face(det, persons, vehicles):
                    kept.append(det)
                    continue
                # Если COCO не заметил дальнего человека в толпе -> всё равно пропускаем лицо при conf >= 0.20
                if det.confidence >= self.face_bypass_conf:
                    kept.append(det)
                continue

            kept.append(det)
        return kept

    def append_person_head_fallbacks(
        self,
        detections: list[Detection],
        frame_shape: tuple[int, ...],
    ) -> list[Detection]:
        """Страховка для пешеходов в капюшонах / в 90°-профиль: если у уверенного person нет face, накрываем зону головы."""
        if not self.enable_person_head_fallback or not self._last_persons:
            return detections

        fh, fw = frame_shape[:2]
        face_centers = [
            (0.5 * (d.bbox[0] + d.bbox[2]), 0.5 * (d.bbox[1] + d.bbox[3]))
            for d in detections
            if d.class_code == "face"
        ]
        result = list(detections)
        for p in self._last_persons:
            if not p.is_observed or p.confidence < self.person_fallback_min_conf:
                continue
            px1, py1, px2, py2 = p.bbox
            # Если бокс упирается в самый верхний край кадра (обрезанные ноги/торс) — голова за кадром
            if py1 <= 6:
                continue
            pw = float(px2 - px1)
            ph = float(py2 - py1)
            # Отсекаем мелкий шум и горизонтальные артефакты (силуэт стоящего/идущего человека)
            if pw < 22.0 or ph < 44.0 or (ph / max(pw, 1.0)) < 0.75:
                continue
            # Если этот person целиком вложен внутрь более крупного person (дубль на торсе/ногах) — пропускаем
            p_area = max(1.0, pw * ph)
            nested_in_larger = False
            for other in self._last_persons:
                if other is p or not other.is_observed:
                    continue
                ox1, oy1, ox2, oy2 = other.bbox
                o_area = max(1.0, float((ox2 - ox1) * (oy2 - oy1)))
                if o_area <= p_area * 1.15:
                    continue
                ix1, iy1 = max(px1, ox1), max(py1, oy1)
                ix2, iy2 = min(px2, ox2), min(py2, oy2)
                if ix2 > ix1 and iy2 > iy1:
                    if float((ix2 - ix1) * (iy2 - iy1)) / p_area >= 0.55 and oy1 < py1 - 10:
                        nested_in_larger = True
                        break
            if nested_in_larger:
                continue
            has_face = any(
                (px1 - 0.15 * pw) <= cx <= (px2 + 0.15 * pw)
                and (py1 - 0.12 * ph) <= cy <= (py1 + 0.58 * ph)
                for (cx, cy) in face_centers
            )
            if has_face:
                continue

            # Верхние 24% бокса человека — строго область головы (никогда не съезжает на туловище)
            head_h = max(16.0, min(ph * 0.24, pw * 0.85))
            head_w = max(16.0, min(pw * 0.54, head_h * 1.15))
            hcx = 0.5 * (px1 + px2)
            hx1 = int(round(hcx - 0.5 * head_w))
            hy1 = int(round(py1))
            hx2 = int(round(hcx + 0.5 * head_w))
            hy2 = int(round(py1 + head_h))
            fb = Detection(
                bbox=(hx1, hy1, hx2, hy2),
                class_id=0,
                class_code="face",
                confidence=min(0.45, p.confidence * 0.85),
                mask=None,
                action=ActionType.ANONYMIZE,
            ).clipped(fw, fh)
            if fb.area > 0:
                result.append(fb)
                face_centers.append((0.5 * (fb.bbox[0] + fb.bbox[2]), 0.5 * (fb.bbox[1] + fb.bbox[3])))
        return result

    def apply_vehicle_anchors(
        self,
        tracked_dets: list[Detection],
        frame_shape: tuple[int, ...],
    ) -> list[Detection]:
        """Привязывает подтверждённые госномера к Kalman-треку родительской машины и удерживает при смазе."""
        if self.max_anchor_gap <= 0:
            return tracked_dets

        fh, fw = frame_shape[:2]
        now_f = self._frame_idx
        vehicles_by_id = {v.track_id: v for v in self._last_vehicles}
        present_plate_tids: set[int] = set()

        # 1. Обновляем привязки для всех реально видимых номеров текущего кадра
        for det in tracked_dets:
            if det.class_code != "license_plate" or det.track_id is None or det.is_held:
                continue
            present_plate_tids.add(det.track_id)
            parent = self._find_parent_vehicle(det, self._last_vehicles)
            if parent is None:
                continue
            vx1, vy1, vx2, vy2 = parent.bbox
            vw = max(1.0, float(vx2 - vx1))
            vh = max(1.0, float(vy2 - vy1))
            cx = 0.5 * (det.bbox[0] + det.bbox[2])
            cy = 0.5 * (det.bbox[1] + det.bbox[3])
            rel_cx = (cx - vx1) / vw
            rel_cy = (cy - vy1) / vh
            rel_w = det.width / vw
            rel_h = det.height / vh

            anc = self._anchors.get(det.track_id)
            if anc is None or anc.vehicle_track_id != parent.track_id:
                self._anchors[det.track_id] = _PlateAnchor(
                    plate_track_id=det.track_id,
                    vehicle_track_id=parent.track_id,
                    rel_cx=rel_cx,
                    rel_cy=rel_cy,
                    rel_w=rel_w,
                    rel_h=rel_h,
                    class_id=det.class_id,
                    action=det.action,
                    last_seen_frame=now_f,
                    last_conf=det.confidence,
                    real_hits=1 if anc is None else anc.real_hits + 1,
                )
            else:
                a = 0.35
                anc.rel_cx = (1.0 - a) * anc.rel_cx + a * rel_cx
                anc.rel_cy = (1.0 - a) * anc.rel_cy + a * rel_cy
                anc.rel_w = (1.0 - a) * anc.rel_w + a * rel_w
                anc.rel_h = (1.0 - a) * anc.rel_h + a * rel_h
                anc.last_seen_frame = now_f
                anc.last_conf = max(anc.last_conf * 0.9, det.confidence)
                anc.real_hits += 1

        # 2. Для временно пропавших номеров, чья машина всё ещё уверенно в кадре — проецируем маску на бампер
        result = list(tracked_dets)
        dead_anchors: list[int] = []
        for pid, anc in self._anchors.items():
            if pid in present_plate_tids:
                continue
            age = now_f - anc.last_seen_frame
            parent = vehicles_by_id.get(anc.vehicle_track_id)
            # Если родительская машина вышла из кадра или пропуск слишком длинный — мгновенно снимаем якорь (0 призраков!)
            if parent is None or age > self.max_anchor_gap:
                dead_anchors.append(pid)
                continue
            if anc.real_hits < self.min_anchor_hits:
                continue

            vx1, vy1, vx2, vy2 = parent.bbox
            vw = max(1.0, float(vx2 - vx1))
            vh = max(1.0, float(vy2 - vy1))
            pcx = vx1 + anc.rel_cx * vw
            pcy = vy1 + anc.rel_cy * vh
            pw = max(10.0, anc.rel_w * vw)
            ph = max(6.0, anc.rel_h * vh)
            proj = Detection(
                bbox=(
                    int(round(pcx - 0.5 * pw)),
                    int(round(pcy - 0.5 * ph)),
                    int(round(pcx + 0.5 * pw)),
                    int(round(pcy + 0.5 * ph)),
                ),
                class_id=anc.class_id,
                class_code="license_plate",
                confidence=anc.last_conf,
                mask=None,
                track_id=pid,
                is_held=False,
                is_interpolated=True,
                action=anc.action,
            ).clipped(fw, fh)
            if proj.area > 0:
                result.append(proj)

        for pid in dead_anchors:
            self._anchors.pop(pid, None)
        return result
