"""Единый конвейер обработки видеокадров (Детекция -> Трекер -> Действие -> Маскирование -> Fail-Closed)."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Iterable

import cv2
import numpy as np

from src.anonymizer.filters import apply_anonymization
from src.detectors.base import ActionType, BaseDetector, Detection
from src.pipeline.actions import ActionRouter
from src.pipeline.context import SceneContextGate, is_headlight_or_taillight
from src.pipeline.fail_closed import FailClosedGuard
from src.tracking.lookahead import LookaheadTemporalBuffer
from src.tracking.tracker import AntiFlickerTracker


@dataclass(slots=True)
class PolicyConfig:
    """Активная политика анонимизации камеры (синхронизируется с БД РПИ)."""

    method: str = "blur"  # blur | pixelate | fill
    strength: int = 5     # 1..10
    target_objects: set[str] = field(default_factory=lambda: {"face", "license_plate"})
    policy_name: str = "Стандартная"


@dataclass(slots=True)
class FrameResult:
    """Результат обработки одного кадра конвейером."""

    output_frame: np.ndarray
    detections: list[Detection]
    latency_ms: float
    anonymized_ok: bool
    fail_closed: bool
    fail_reason: str | None = None
    objects_count: int = 0
    avg_confidence: float = 0.0
    buffered: bool = False
    raw_frame: np.ndarray | None = None


class AnonymizationPipeline:
    """Модульный CV-конвейер реального времени с защитой от утечки ПДн и мерцания рамок."""

    def __init__(
        self,
        detector: BaseDetector,
        policy: PolicyConfig | None = None,
        conf_threshold: float = 0.24,
        iou_threshold: float = 0.50,
        enable_tracking: bool = True,
        anti_flicker_hold_frames: int = 5,
        lookahead_frames: int = 0,
        min_track_hits: int = 3,
        context_gate: SceneContextGate | None = None,
        max_latency_ms: float = 500.0,
        fail_closed_strict: bool = True,
        camera_label: str = "CAM-01",
    ) -> None:
        self.detector = detector
        self.policy = policy or PolicyConfig()
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.enable_tracking = enable_tracking
        self.lookahead_frames = max(0, int(lookahead_frames)) if enable_tracking else 0
        self.min_track_hits = max(1, int(min_track_hits))
        self.context_gate = context_gate
        use_lookahead = self.lookahead_frames > 0
        self.tracker = (
            AntiFlickerTracker(
                high_conf_thresh=conf_threshold,
                iou_thresh=0.20,
                hold_frames=anti_flicker_hold_frames,
                track_max_age=max(anti_flicker_hold_frames, self.lookahead_frames + 2),
                emit_held=not use_lookahead,
                allow_low_conf_init=use_lookahead,
            )
            if enable_tracking
            else None
        )
        self.lookahead = (
            LookaheadTemporalBuffer(
                lookahead_frames=self.lookahead_frames,
                min_track_hits=self.min_track_hits,
                confirm_conf_thresh=conf_threshold,
                max_interp_gap=self.lookahead_frames,
            )
            if use_lookahead
            else None
        )
        self.router = ActionRouter()
        self.guard = FailClosedGuard(
            max_latency_ms=max_latency_ms,
            strict=fail_closed_strict,
            camera_label=camera_label,
        )

    def reset(self) -> None:
        """Сбрасывает трекер, контекстный гейт и Lookahead-буфер (при смене источника или восстановлении)."""
        if self.tracker is not None:
            self.tracker.reset()
        if self.context_gate is not None:
            self.context_gate.reset()
        if self.lookahead is not None:
            self.lookahead.reset()

    def update_policy(self, method: str, strength: int, target_objects: Iterable[str], policy_name: str = "") -> None:
        self.policy = PolicyConfig(
            method=method,
            strength=strength,
            target_objects=set(target_objects),
            policy_name=policy_name or self.policy.policy_name,
        )

    def _render_resolved(
        self,
        raw_frame: np.ndarray,
        active_dets: list[Detection],
        latency_ms: float,
        draw_hud: bool,
    ) -> FrameResult:
        anonymized = apply_anonymization(
            raw_frame,
            active_dets,
            method=self.policy.method,
            strength=self.policy.strength,
            inplace=False,
        )
        anon_dets = [d for d in active_dets if d.action == ActionType.ANONYMIZE]
        avg_conf = float(np.mean([d.confidence for d in anon_dets])) if anon_dets else 0.0
        if draw_hud:
            self._draw_hud(anonymized, anon_dets, latency_ms)
        return FrameResult(
            output_frame=anonymized,
            detections=active_dets,
            latency_ms=latency_ms,
            anonymized_ok=True,
            fail_closed=False,
            objects_count=len(anon_dets),
            avg_confidence=avg_conf,
            buffered=False,
            raw_frame=raw_frame,
        )

    def flush(self, draw_hud: bool = False) -> list[FrameResult]:
        """Довыдаёт оставшиеся кадры из Lookahead-буфера (для конца файла и бенчмарков)."""
        if self.lookahead is None:
            return []
        out: list[FrameResult] = []
        for bf, dets in self.lookahead.flush():
            out.append(self._render_resolved(bf.raw_frame, dets, bf.latency_ms, draw_hud=draw_hud))
        return out

    @staticmethod
    def _filter_false_positives(raw_frame: np.ndarray, detections: list[Detection]) -> list[Detection]:
        """Отсекает характерные ложные срабатывания (светящиеся красные/бело-синие фары как license_plate)."""
        return [det for det in detections if not is_headlight_or_taillight(raw_frame, det)]

    @staticmethod
    def _merge_detections_nms(detections: list[Detection], iou_thresh: float = 0.38) -> list[Detection]:
        """Class-aware NMS для объединения 1-stage и 2-stage (мозаичных) детекций без дублей."""
        if len(detections) <= 1:
            return detections
        ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
        kept: list[Detection] = []
        for cand in ordered:
            ax1, ay1, ax2, ay2 = cand.bbox
            a_area = max(1.0, float((ax2 - ax1) * (ay2 - ay1)))
            dup = False
            for k in kept:
                if k.class_code != cand.class_code:
                    continue
                bx1, by1, bx2, by2 = k.bbox
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = float((ix2 - ix1) * (iy2 - iy1))
                    b_area = max(1.0, float((bx2 - bx1) * (by2 - by1)))
                    if inter / max(a_area + b_area - inter, 1e-6) >= iou_thresh:
                        dup = True
                        break
            if not dup:
                kept.append(cand)
        return kept

    def process_frame(self, raw_frame: np.ndarray | None, draw_hud: bool = False) -> FrameResult:
        """Обрабатывает один кадр. При любом сбое гарантирует Fail-Closed без утечки сырого кадра."""
        if raw_frame is None or raw_frame.size == 0:
            self.reset()
            self.guard.record_error("Empty or corrupted input frame")
            placeholder = self.guard.safe_output(None)
            return FrameResult(
                output_frame=placeholder,
                detections=[],
                latency_ms=0.0,
                anonymized_ok=False,
                fail_closed=True,
                fail_reason=self.guard.status.reason,
            )

        fh, fw = raw_frame.shape[:2]
        if self.guard.status.tripped and self.guard._manual_trip:
            self.reset()
            placeholder = self.guard.safe_output(None, width=fw, height=fh)
            return FrameResult(
                output_frame=placeholder,
                detections=[],
                latency_ms=0.0,
                anonymized_ok=False,
                fail_closed=True,
                fail_reason=self.guard.status.reason,
            )

        t0 = time.perf_counter()
        try:
            if not self.detector.is_ready():
                raise RuntimeError(f"Детектор {self.detector.name} не загружен")

            # Передаём в детектор чуть более низкий порог при включённом ByteTrack/ContextGate,
            # чтобы второй этап ассоциации и контекстный буст ловили мелкие/смазанные лица и номера.
            det_conf = max(0.12, self.conf_threshold * 0.65) if self.tracker is not None else self.conf_threshold
            raw_dets = self.detector.predict(
                raw_frame,
                conf=det_conf,
                iou=self.iou_threshold,
                target_classes=self.policy.target_objects or None,
            )
            if self.context_gate is not None:
                _, vehicles = self.context_gate.update_context(raw_frame)
                if (
                    self.context_gate.enable_vehicle_mosaic
                    and self.context_gate.ran_detector_last_frame
                    and vehicles
                    and ("license_plate" in self.policy.target_objects)
                    and hasattr(self.detector, "predict_vehicle_mosaic")
                ):
                    mosaic_plates = self.detector.predict_vehicle_mosaic(
                        raw_frame,
                        [v.bbox for v in vehicles],
                        conf=det_conf,
                        iou=self.iou_threshold,
                    )
                    if mosaic_plates:
                        raw_dets = self._merge_detections_nms(raw_dets + mosaic_plates, iou_thresh=0.38)
                raw_dets = self.context_gate.filter_detections(raw_frame, raw_dets)
                if "face" in self.policy.target_objects:
                    raw_dets = self.context_gate.append_person_head_fallbacks(raw_dets, raw_frame.shape)
            else:
                raw_dets = self._filter_false_positives(raw_frame, raw_dets)

            routed = self.router.route(raw_dets, target_classes=self.policy.target_objects)
            if self.tracker is not None:
                active_dets = self.tracker.update(routed, raw_frame.shape)
                if self.context_gate is not None:
                    active_dets = self.context_gate.apply_vehicle_anchors(active_dets, raw_frame.shape)
            else:
                active_dets = [d for d in routed if d.confidence >= self.conf_threshold]

            if self.lookahead is not None:
                det_latency_ms = (time.perf_counter() - t0) * 1000.0
                if not self.guard.record_success(det_latency_ms):
                    self.reset()
                    placeholder = self.guard.safe_output(None, width=fw, height=fh)
                    return FrameResult(
                        output_frame=placeholder,
                        detections=[],
                        latency_ms=det_latency_ms,
                        anonymized_ok=False,
                        fail_closed=True,
                        fail_reason=self.guard.status.reason,
                    )
                popped = self.lookahead.push(raw_frame, active_dets, latency_ms=det_latency_ms)
                if popped is None:
                    # Прогрев Lookahead-окна (первые lookahead_frames кадров)
                    return FrameResult(
                        output_frame=np.empty((0, 0, 3), dtype=np.uint8),
                        detections=[],
                        latency_ms=det_latency_ms,
                        anonymized_ok=True,
                        fail_closed=False,
                        buffered=True,
                    )
                bf, resolved_dets = popped
                t_mask0 = time.perf_counter()
                res = self._render_resolved(bf.raw_frame, resolved_dets, bf.latency_ms, draw_hud=draw_hud)
                res.latency_ms = det_latency_ms + (time.perf_counter() - t_mask0) * 1000.0
                return res

            anonymized = apply_anonymization(
                raw_frame,
                active_dets,
                method=self.policy.method,
                strength=self.policy.strength,
                inplace=False,
            )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            if not self.guard.record_success(latency_ms):
                placeholder = self.guard.safe_output(None, width=fw, height=fh)
                return FrameResult(
                    output_frame=placeholder,
                    detections=[],
                    latency_ms=latency_ms,
                    anonymized_ok=False,
                    fail_closed=True,
                    fail_reason=self.guard.status.reason,
                )

            anon_dets = [d for d in active_dets if d.action == ActionType.ANONYMIZE]
            avg_conf = float(np.mean([d.confidence for d in anon_dets])) if anon_dets else 0.0

            if draw_hud:
                self._draw_hud(anonymized, anon_dets, latency_ms)

            return FrameResult(
                output_frame=anonymized,
                detections=active_dets,
                latency_ms=latency_ms,
                anonymized_ok=True,
                fail_closed=False,
                objects_count=len(anon_dets),
                avg_confidence=avg_conf,
                buffered=False,
                raw_frame=raw_frame,
            )
        except Exception as exc:
            self.reset()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.guard.record_error(exc)
            placeholder = self.guard.safe_output(None, width=fw, height=fh)
            return FrameResult(
                output_frame=placeholder,
                detections=[],
                latency_ms=latency_ms,
                anonymized_ok=False,
                fail_closed=True,
                fail_reason=self.guard.status.reason,
            )

    def _draw_hud(self, frame: np.ndarray, detections: list[Detection], latency_ms: float) -> None:
        """Накладывает аккуратные угловые маркеры детекции без громоздкого OpenCV-текста."""
        _ = latency_ms
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            corner = max(6, min(18, int(min(w, h) * 0.24)))
            # Спокойная нейтрально-тёплая нейтрально-тёплая палитра (BGR)
            if det.is_held:
                color = (140, 185, 225)
            elif det.class_code == "face":
                color = (214, 225, 232)
            else:
                color = (115, 163, 212)
            thickness = 2
            # Четыре аккуратных уголка вместо тяжёлой сплошной рамки
            cv2.line(frame, (x1, y1), (x1 + corner, y1), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x1, y1), (x1, y1 + corner), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x2, y1), (x2 - corner, y1), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x2, y1), (x2, y1 + corner), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x1, y2), (x1 + corner, y2), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x1, y2), (x1, y2 - corner), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x2, y2), (x2 - corner, y2), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x2, y2), (x2, y2 - corner), color, thickness, cv2.LINE_AA)
