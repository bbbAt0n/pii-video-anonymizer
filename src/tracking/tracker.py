"""Межкадровый трекер на базе 2D Фильтра Калмана и DIoU/Center-Distance сопоставления.

Ключевые свойства:
  - 2D Фильтр Калмана постоянного ускорения/скорости [cx, cy, w, h, vx, vy, vw, vh] с затуханием
    скорости (без union-растягивания min/max, вызывавшего «кометный хвост» за машинами).
  - Двухступенчатая ByteTrack-ассоциация (high-conf -> low-conf) по комбинированной метрике
    DIoU + нормированная дистанция центров со строгой блокировкой класса (class lock)
    и радиусом максимального прыжка (max-jump radius).
  - Работает как в паре с Lookahead-буфером (emit_held=False, трекинг без слепых призраков),
    так и в каузальном fallback-режиме без буфера (emit_held=True).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import lap
import numpy as np

from src.detectors.base import ActionType, Detection


def _xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    w = max(1.0, float(box[2] - box[0]))
    h = max(1.0, float(box[3] - box[1]))
    cx = float(box[0]) + 0.5 * w
    cy = float(box[1]) + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float32)


def _cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    cx, cy, w, h = float(state[0]), float(state[1]), max(2.0, float(state[2])), max(2.0, float(state[3]))
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)


class _KalmanBox:
    """Компактный 8D линейный фильтр Калмана [cx, cy, w, h, vx, vy, vw, vh] для 2D-боксов."""

    _H = np.eye(4, 8, dtype=np.float32)
    _I8 = np.eye(8, dtype=np.float32)

    def __init__(self, bbox_xyxy: np.ndarray) -> None:
        z = _xyxy_to_cxcywh(bbox_xyxy)
        self.x = np.zeros(8, dtype=np.float32)
        self.x[:4] = z
        scale = max(10.0, float(np.hypot(z[2], z[3])))
        std = np.array(
            [
                2.0 * 0.05 * scale,
                2.0 * 0.05 * scale,
                2.0 * 0.05 * scale,
                2.0 * 0.05 * scale,
                10.0 * 0.015 * scale,
                10.0 * 0.015 * scale,
                10.0 * 0.01 * scale,
                10.0 * 0.01 * scale,
            ],
            dtype=np.float32,
        )
        self.P = np.diag(std * std)

    def _transition_matrix(self, vel_damp: float = 0.94, size_vel_damp: float = 0.72) -> np.ndarray:
        F = np.eye(8, dtype=np.float32)
        F[0, 4] = 1.0
        F[1, 5] = 1.0
        F[2, 6] = 1.0
        F[3, 7] = 1.0
        F[4, 4] = vel_damp
        F[5, 5] = vel_damp
        F[6, 6] = size_vel_damp
        F[7, 7] = size_vel_damp
        return F

    def predict(self, missed: bool = False) -> np.ndarray:
        vel_damp = 0.80 if missed else 0.94
        F = self._transition_matrix(vel_damp=vel_damp, size_vel_damp=0.65 if missed else 0.75)
        scale = max(10.0, float(np.hypot(self.x[2], self.x[3])))
        q_std = np.array(
            [
                0.05 * scale,
                0.05 * scale,
                0.04 * scale,
                0.04 * scale,
                0.025 * scale,
                0.025 * scale,
                0.012 * scale,
                0.012 * scale,
            ],
            dtype=np.float32,
        )
        Q = np.diag(q_std * q_std)
        self.x = F @ self.x
        # Защита от вырождения размеров бокса
        self.x[2] = max(4.0, float(self.x[2]))
        self.x[3] = max(4.0, float(self.x[3]))
        self.P = F @ self.P @ F.T + Q
        return _cxcywh_to_xyxy(self.x)

    def peek_next_xyxy(self, missed: bool = False) -> np.ndarray:
        vel_damp = 0.80 if missed else 0.94
        F = self._transition_matrix(vel_damp=vel_damp, size_vel_damp=0.65 if missed else 0.75)
        x_next = F @ self.x
        x_next[2] = max(4.0, float(x_next[2]))
        x_next[3] = max(4.0, float(x_next[3]))
        return _cxcywh_to_xyxy(x_next)

    def update(self, bbox_xyxy: np.ndarray) -> np.ndarray:
        z = _xyxy_to_cxcywh(bbox_xyxy)
        scale = max(10.0, float(np.hypot(z[2], z[3])))
        r_std = np.array([0.045 * scale, 0.045 * scale, 0.045 * scale, 0.045 * scale], dtype=np.float32)
        R = np.diag(r_std * r_std)

        y = z - (self._H @ self.x)
        S = self._H @ self.P @ self._H.T + R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        self.x[2] = max(4.0, float(self.x[2]))
        self.x[3] = max(4.0, float(self.x[3]))
        self.P = (self._I8 - K @ self._H) @ self.P
        return _cxcywh_to_xyxy(self.x)

    @property
    def xyxy(self) -> np.ndarray:
        return _cxcywh_to_xyxy(self.x)

    @property
    def speed(self) -> float:
        return float(np.hypot(self.x[4], self.x[5]))


def _compute_iou_and_diou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Вычисляет матрицы (IoU, DIoU, center_dist) размером (N, M) между двумя наборами xyxy."""
    n, m = len(boxes_a), len(boxes_b)
    if n == 0 or m == 0:
        z = np.zeros((n, m), dtype=np.float32)
        return z, z, z

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(1.0, (bx2 - bx1) * (by2 - by1))
    union = np.maximum(1.0, area_a + area_b - inter)
    iou = (inter / union).astype(np.float32)

    acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
    bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    dist_sq = (acx - bcx) ** 2 + (acy - bcy) ** 2
    center_dist = np.sqrt(dist_sq).astype(np.float32)

    cx1 = np.minimum(ax1, bx1)
    cy1 = np.minimum(ay1, by1)
    cx2 = np.maximum(ax2, bx2)
    cy2 = np.maximum(ay2, by2)
    enc_diag_sq = np.maximum(1.0, (cx2 - cx1) ** 2 + (cy2 - cy1) ** 2)
    diou = (iou - dist_sq / enc_diag_sq).astype(np.float32)
    return iou, diou, center_dist


@dataclass(slots=True)
class _TrackState:
    track_id: int
    class_id: int
    class_code: str
    kf: _KalmanBox
    bbox: np.ndarray  # float32 [x1, y1, x2, y2] — текущее состояние Калмана (без union-шлейфа!)
    confidence: float
    action: ActionType
    mask: np.ndarray | None
    missed_frames: int = 0
    hits: int = 1
    max_confidence: float = 0.0


class AntiFlickerTracker:
    """Kalman + DIoU/Center-Distance ByteTrack-трекер с class lock и max-jump radius."""

    def __init__(
        self,
        high_conf_thresh: float = 0.24,
        iou_thresh: float = 0.20,
        hold_frames: int = 5,
        track_max_age: int | None = None,
        max_jump_px: float = 260.0,
        max_jump_diag_mult: float = 2.6,
        emit_held: bool = True,
        min_hits_to_hold: int = 2,
        allow_low_conf_init: bool = False,
        smooth_alpha: float = 0.72,  # сохранён для обратной совместимости сигнатуры
    ) -> None:
        self.high_conf_thresh = float(high_conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.hold_frames = max(0, int(hold_frames))
        self.track_max_age = max(self.hold_frames, int(track_max_age)) if track_max_age is not None else max(self.hold_frames, 8)
        self.max_jump_px = float(max_jump_px)
        self.max_jump_diag_mult = float(max_jump_diag_mult)
        self.emit_held = bool(emit_held)
        self.min_hits_to_hold = max(1, int(min_hits_to_hold))
        self.allow_low_conf_init = bool(allow_low_conf_init)
        self.smooth_alpha = smooth_alpha
        self._next_id = 1
        self._tracks: dict[int, _TrackState] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def _associate(
        self,
        tracks: list[_TrackState],
        detections: list[Detection],
        iou_thresh: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        t_boxes = np.array([t.bbox for t in tracks], dtype=np.float32)
        d_boxes = np.array([d.bbox for d in detections], dtype=np.float32)
        iou_mat, diou_mat, dist_mat = _compute_iou_and_diou(t_boxes, d_boxes)

        t_diags = np.hypot(np.maximum(1.0, t_boxes[:, 2] - t_boxes[:, 0]), np.maximum(1.0, t_boxes[:, 3] - t_boxes[:, 1]))
        d_diags = np.hypot(np.maximum(1.0, d_boxes[:, 2] - d_boxes[:, 0]), np.maximum(1.0, d_boxes[:, 3] - d_boxes[:, 1]))
        t_areas = np.maximum(1.0, (t_boxes[:, 2] - t_boxes[:, 0]) * (t_boxes[:, 3] - t_boxes[:, 1]))
        d_areas = np.maximum(1.0, (d_boxes[:, 2] - d_boxes[:, 0]) * (d_boxes[:, 3] - d_boxes[:, 1]))

        cost_limit = 0.88
        cost = np.full((len(tracks), len(detections)), 10.0, dtype=np.float32)

        for ti, tr in enumerate(tracks):
            dt = tr.missed_frames + 1
            speed = tr.kf.speed
            for di, det in enumerate(detections):
                # Жёсткая блокировка класса (class lock): лицо никогда не сшивается с номером
                if tr.class_code != det.class_code:
                    continue

                # Защита от склейки объектов радикально разного масштаба
                area_ratio = max(t_areas[ti] / d_areas[di], d_areas[di] / t_areas[ti])
                if area_ratio > 6.5:
                    continue

                ref_diag = float(max(t_diags[ti], d_diags[di]))
                # Радиус допустимого прыжка учитывает размер объекта, скорость и длину пропуска
                jump_r = min(
                    self.max_jump_px * (1.0 + 0.25 * min(dt - 1, 4)),
                    max(48.0, ref_diag * self.max_jump_diag_mult + speed * dt * 1.6) * (1.0 + 0.22 * (dt - 1)),
                )
                iou_v = float(iou_mat[ti, di])
                dist_v = float(dist_mat[ti, di])

                if iou_v < iou_thresh and dist_v > jump_r:
                    continue

                diou_v = float(diou_mat[ti, di])
                diou_cost = 0.5 * (1.0 - max(-1.0, min(1.0, diou_v)))  # [0, 1]
                dist_cost = min(1.0, dist_v / max(1.0, jump_r))         # [0, 1]
                # При наличии пересечения доминирует DIoU, при быстром прыжке (IoU=0) — дистанция центров
                c = 0.55 * diou_cost + 0.45 * dist_cost if iou_v > 0.0 else 0.30 * diou_cost + 0.70 * dist_cost
                if c <= cost_limit:
                    cost[ti, di] = c

        _, x_idx, _ = lap.lapjv(cost, extend_cost=True, cost_limit=cost_limit)

        matches: list[tuple[int, int]] = []
        unmatched_tracks: list[int] = []
        matched_det_set: set[int] = set()

        for ti, di in enumerate(x_idx):
            if di >= 0 and cost[ti, di] <= cost_limit:
                matches.append((ti, int(di)))
                matched_det_set.add(int(di))
            else:
                unmatched_tracks.append(ti)

        unmatched_dets = [di for di in range(len(detections)) if di not in matched_det_set]
        return matches, unmatched_tracks, unmatched_dets

    def _spawn_track(self, d: Detection) -> None:
        tid = self._next_id
        self._next_id += 1
        arr = np.array(d.bbox, dtype=np.float32)
        kf = _KalmanBox(arr)
        self._tracks[tid] = _TrackState(
            track_id=tid,
            class_id=d.class_id,
            class_code=d.class_code,
            kf=kf,
            bbox=arr,
            confidence=d.confidence,
            action=d.action,
            mask=d.mask,
            missed_frames=0,
            hits=1,
            max_confidence=d.confidence,
        )

    def update(self, detections: Iterable[Detection], frame_shape: tuple[int, ...]) -> list[Detection]:
        """Обновляет треки Калмана на текущем кадре и возвращает активные детекции."""
        fh, fw = frame_shape[:2]
        det_list = [d.clipped(fw, fh) for d in detections if d.area > 0]

        high_dets = [d for d in det_list if d.confidence >= self.high_conf_thresh]
        low_dets = [d for d in det_list if d.confidence < self.high_conf_thresh]

        active_tracks = list(self._tracks.values())
        # Шаг 0: предикт Фильтра Калмана для всех живых треков на текущий кадр
        for tr in active_tracks:
            tr.bbox = tr.kf.predict(missed=(tr.missed_frames > 0))

        # Шаг 1 ByteTrack: сопоставление уверенных детекций
        matches_hi, unmatched_t_idx, unmatched_hi_idx = self._associate(
            active_tracks, high_dets, self.iou_thresh
        )
        for ti, di in matches_hi:
            self._update_track(active_tracks[ti], high_dets[di])

        # Шаг 2 ByteTrack: восстановление оставшихся треков по низкоуверенным детекциям
        rem_tracks = [active_tracks[ti] for ti in unmatched_t_idx]
        matches_lo, unmatched_rem_idx, unmatched_lo_idx = self._associate(
            rem_tracks, low_dets, max(0.10, self.iou_thresh - 0.08)
        )
        for rti, di in matches_lo:
            self._update_track(rem_tracks[rti], low_dets[di])

        # Шаг 3: старение несопоставленных треков
        still_unmatched_tracks = [rem_tracks[rti] for rti in unmatched_rem_idx]
        for tr in still_unmatched_tracks:
            tr.missed_frames += 1
            # В каузальном режиме не держим 1-кадровый шум дольше, чем нужно
            max_allowed = self.track_max_age
            if self.emit_held and tr.hits < self.min_hits_to_hold:
                max_allowed = min(max_allowed, 2)
            if tr.missed_frames > max_allowed:
                self._tracks.pop(tr.track_id, None)

        # Шаг 4: рождение новых треков
        for di in unmatched_hi_idx:
            self._spawn_track(high_dets[di])
        if self.allow_low_conf_init:
            for di in unmatched_lo_idx:
                if low_dets[di].confidence >= max(0.15, self.high_conf_thresh * 0.65):
                    self._spawn_track(low_dets[di])

        # Шаг 5: формирование выходного списка детекций
        output: list[Detection] = []
        for tr in self._tracks.values():
            if tr.missed_frames > 0:
                if not self.emit_held:
                    continue
                if tr.hits < self.min_hits_to_hold:
                    continue
                if tr.missed_frames > self.hold_frames:
                    continue

            bx1, by1, bx2, by2 = [int(round(v)) for v in tr.bbox]
            det = Detection(
                bbox=(bx1, by1, bx2, by2),
                class_id=tr.class_id,
                class_code=tr.class_code,
                confidence=tr.confidence,
                mask=tr.mask if tr.missed_frames == 0 else None,
                track_id=tr.track_id,
                is_held=(tr.missed_frames > 0),
                is_interpolated=False,
                action=tr.action,
            ).clipped(fw, fh)
            if det.area > 0:
                output.append(det)

        return output

    def _update_track(self, tr: _TrackState, det: Detection) -> None:
        new_box = np.array(det.bbox, dtype=np.float32)
        # Обновляем Фильтр Калмана напрямую — никакого union min/max, никакого шлейфа!
        tr.bbox = tr.kf.update(new_box)
        tr.confidence = det.confidence
        tr.max_confidence = max(tr.max_confidence, det.confidence)
        tr.mask = det.mask
        tr.action = det.action
        tr.missed_frames = 0
        tr.hits += 1
