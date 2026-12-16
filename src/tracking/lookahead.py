"""Конфигурируемый Lookahead-буфер с двунаправленной интерполяцией и подавлением призраков.

Механика работы (при lookahead_frames=8, ~267 мс на 30 FPS):
  1. На вход поступает кадр N с реальными (наблюдёнными) треками из Kalman+DIoU трекера.
  2. Кадр N буферизуется, пока в окне не накопится `lookahead_frames` будущих кадров.
  3. Перед показом кадра t = N - lookahead_frames известна вся траектория в окне [.. t .. t+K]:
     - 1–2-кадровые ложные срабатывания (hits < min_track_hits) отсекаются ДО показа оператору.
     - После последнего реального кадра трека маска исчезает ровно в кадр выхода (0 призраков).
     - Пропуски внутри траектории (1..max_interp_gap кадров) заполняются точной линейной
       двунаправленной интерполяцией между предыдущим и будущим реальными боксами.
     - На смежных реальных кадрах применяется симметричное 3-точечное сглаживание [0.2, 0.6, 0.2]
       с нулевой фазовой задержкой (zero-lag).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from src.detectors.base import ActionType, Detection


@dataclass(slots=True)
class _TrackObs:
    frame_idx: int
    bbox: np.ndarray  # float32 [x1, y1, x2, y2]
    confidence: float
    mask: np.ndarray | None


@dataclass(slots=True)
class _TrackMeta:
    track_id: int
    class_id: int
    class_code: str
    action: ActionType
    first_frame: int
    last_frame: int
    total_hits: int
    max_conf: float


@dataclass(slots=True)
class BufferedFrame:
    frame_idx: int
    raw_frame: np.ndarray
    latency_ms: float
    frame_shape: tuple[int, ...]


class LookaheadTemporalBuffer:
    """Кольцевой Lookahead-буфер для стабильного маскирования без призраков и выпадений."""

    def __init__(
        self,
        lookahead_frames: int = 8,
        min_track_hits: int = 3,
        high_conf_min_hits: int = 2,
        high_conf_thresh: float = 0.72,
        confirm_conf_thresh: float = 0.24,
        max_interp_gap: int | None = None,
        zero_lag_smooth: bool = True,
    ) -> None:
        self.lookahead_frames = max(0, int(lookahead_frames))
        self.min_track_hits = max(1, int(min_track_hits))
        self.high_conf_min_hits = max(1, min(self.min_track_hits, int(high_conf_min_hits)))
        self.high_conf_thresh = float(high_conf_thresh)
        self.confirm_conf_thresh = float(confirm_conf_thresh)
        self.max_interp_gap = int(max_interp_gap) if max_interp_gap is not None else max(1, self.lookahead_frames)
        self.zero_lag_smooth = bool(zero_lag_smooth)

        self._frame_counter = 0
        self._queue: deque[BufferedFrame] = deque()
        self._obs: dict[int, list[_TrackObs]] = {}
        self._meta: dict[int, _TrackMeta] = {}

    def reset(self) -> None:
        self._frame_counter = 0
        self._queue.clear()
        self._obs.clear()
        self._meta.clear()

    @property
    def pending_count(self) -> int:
        return len(self._queue)

    def push(
        self,
        raw_frame: np.ndarray,
        observed_detections: Iterable[Detection],
        latency_ms: float,
    ) -> tuple[BufferedFrame, list[Detection]] | None:
        """Добавляет кадр N и возвращает готовый к показу кадр (N - lookahead) или None при прогреве."""
        fidx = self._frame_counter
        self._frame_counter += 1

        for det in observed_detections:
            if det.is_held or det.area <= 0:
                continue
            tid = det.track_id
            if tid is None:
                continue
            box_arr = np.array(det.bbox, dtype=np.float32)
            obs = _TrackObs(frame_idx=fidx, bbox=box_arr, confidence=det.confidence, mask=det.mask)
            if tid not in self._meta:
                self._meta[tid] = _TrackMeta(
                    track_id=tid,
                    class_id=det.class_id,
                    class_code=det.class_code,
                    action=det.action,
                    first_frame=fidx,
                    last_frame=fidx,
                    total_hits=1,
                    max_conf=det.confidence,
                )
                self._obs[tid] = [obs]
            else:
                meta = self._meta[tid]
                meta.last_frame = fidx
                meta.total_hits += 1
                if det.confidence > meta.max_conf:
                    meta.max_conf = det.confidence
                meta.action = det.action
                self._obs[tid].append(obs)

        self._queue.append(
            BufferedFrame(
                frame_idx=fidx,
                raw_frame=raw_frame,
                latency_ms=latency_ms,
                frame_shape=raw_frame.shape,
            )
        )

        if len(self._queue) <= self.lookahead_frames:
            return None

        return self._pop_resolved()

    def flush(self) -> list[tuple[BufferedFrame, list[Detection]]]:
        """Довыдаёт оставшиеся в буфере кадры (в конце видеофайла / бенчмарка)."""
        out: list[tuple[BufferedFrame, list[Detection]]] = []
        while self._queue:
            out.append(self._pop_resolved())
        return out

    def _pop_resolved(self) -> tuple[BufferedFrame, list[Detection]]:
        bf = self._queue.popleft()
        dets = self._resolve_frame(bf.frame_idx, bf.frame_shape)
        self._prune(bf.frame_idx)
        return bf, dets

    def _resolve_frame(self, t: int, frame_shape: tuple[int, ...]) -> list[Detection]:
        fh, fw = frame_shape[:2]
        resolved: list[Detection] = []

        for tid, meta in self._meta.items():
            # 1. Требуем хотя бы одну уверенную детекцию выше порога (чтобы низкоуверенный шум не накапливался)
            if meta.max_conf < self.confirm_conf_thresh:
                continue

            # 2. Убиваем 1–2-кадровые ложные срабатывания ДО показа оператору
            req_hits = self.high_conf_min_hits if meta.max_conf >= self.high_conf_thresh else self.min_track_hits
            if meta.total_hits < req_hits:
                continue

            # 3. Точные границы входа и выхода: после last_frame маска исчезает сразу (0 призраков!)
            if t < meta.first_frame or t > meta.last_frame:
                continue

            obs_list = self._obs.get(tid)
            if not obs_list:
                continue

            # Поиск наблюдения на кадре t или ближайших соседей (prev < t < next)
            exact_idx = -1
            prev_obs: _TrackObs | None = None
            next_obs: _TrackObs | None = None
            for idx, ob in enumerate(obs_list):
                if ob.frame_idx == t:
                    exact_idx = idx
                    break
                if ob.frame_idx < t:
                    prev_obs = ob
                elif ob.frame_idx > t:
                    next_obs = ob
                    break

            if exact_idx >= 0:
                cur = obs_list[exact_idx]
                box = cur.bbox
                # Нулевая фазовая задержка: симметричное сглаживание [0.2, 0.6, 0.2] по соседям (t-1, t, t+1)
                if (
                    self.zero_lag_smooth
                    and exact_idx > 0
                    and exact_idx + 1 < len(obs_list)
                    and obs_list[exact_idx - 1].frame_idx == t - 1
                    and obs_list[exact_idx + 1].frame_idx == t + 1
                ):
                    box = (
                        0.20 * obs_list[exact_idx - 1].bbox
                        + 0.60 * cur.bbox
                        + 0.20 * obs_list[exact_idx + 1].bbox
                    )

                det = Detection(
                    bbox=(int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))),
                    class_id=meta.class_id,
                    class_code=meta.class_code,
                    confidence=cur.confidence,
                    mask=cur.mask,
                    track_id=tid,
                    is_held=False,
                    is_interpolated=False,
                    action=meta.action,
                ).clipped(fw, fh)
                if det.area > 0:
                    resolved.append(det)
            elif prev_obs is not None and next_obs is not None:
                gap = next_obs.frame_idx - prev_obs.frame_idx
                if gap <= self.max_interp_gap + 1:
                    alpha = (t - prev_obs.frame_idx) / float(gap)
                    interp = (1.0 - alpha) * prev_obs.bbox + alpha * next_obs.bbox
                    # Небольшой запас (+4%) на длинных пропусках (>=3 кадров) для криволинейного движения
                    if gap >= 4:
                        w = max(1.0, float(interp[2] - interp[0]))
                        h = max(1.0, float(interp[3] - interp[1]))
                        pad_x, pad_y = 0.04 * w, 0.04 * h
                        interp = np.array(
                            [interp[0] - pad_x, interp[1] - pad_y, interp[2] + pad_x, interp[3] + pad_y],
                            dtype=np.float32,
                        )
                    det = Detection(
                        bbox=(int(round(interp[0])), int(round(interp[1])), int(round(interp[2])), int(round(interp[3]))),
                        class_id=meta.class_id,
                        class_code=meta.class_code,
                        confidence=min(prev_obs.confidence, next_obs.confidence),
                        mask=None,
                        track_id=tid,
                        is_held=False,
                        is_interpolated=True,
                        action=meta.action,
                    ).clipped(fw, fh)
                    if det.area > 0:
                        resolved.append(det)

        return self._deduplicate(resolved, iou_thresh=0.35)

    @staticmethod
    def _deduplicate(detections: list[Detection], iou_thresh: float = 0.35) -> list[Detection]:
        """Подавляет дублирующиеся перекрывающиеся треки одного класса на одном объекте."""
        if len(detections) <= 1:
            return detections
        ranked = sorted(
            detections,
            key=lambda d: (not d.is_held, not d.is_interpolated, d.confidence),
            reverse=True,
        )
        kept: list[Detection] = []
        for cand in ranked:
            ax1, ay1, ax2, ay2 = cand.bbox
            area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
            dup = False
            for prev in kept:
                if prev.class_code != cand.class_code:
                    continue
                bx1, by1, bx2, by2 = prev.bbox
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter <= 0:
                    continue
                area_b = max(1, (bx2 - bx1) * (by2 - by1))
                iou = inter / float(area_a + area_b - inter)
                if iou >= iou_thresh:
                    dup = True
                    break
            if not dup:
                kept.append(cand)
        return kept

    def _prune(self, emitted_frame_idx: int) -> None:
        """Удаляет устаревшие наблюдения и завершённые треки, чтобы память была строго O(active)."""
        keep_from = emitted_frame_idx - 2
        expire_before = emitted_frame_idx - max(16, self.lookahead_frames * 2 + 4)
        dead_tids: list[int] = []
        for tid, meta in self._meta.items():
            if meta.last_frame < expire_before:
                dead_tids.append(tid)
                continue
            obs_list = self._obs.get(tid)
            if obs_list and len(obs_list) > 4:
                # Оставляем последнее наблюдение <= emitted_frame_idx (на случай интерполяции) и всё новее keep_from
                cut = 0
                for idx, ob in enumerate(obs_list):
                    if ob.frame_idx < keep_from:
                        cut = idx
                    else:
                        break
                if cut > 1:
                    self._obs[tid] = obs_list[cut - 1 :]
        for tid in dead_tids:
            self._meta.pop(tid, None)
            self._obs.pop(tid, None)
