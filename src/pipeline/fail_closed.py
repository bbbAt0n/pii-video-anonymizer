"""Сторожевой модуль защитного отказа Fail-Closed (152-ФЗ, CP-4).

Гарантирует: при любом сбое детектора, превышении допустимой задержки инференса,
повреждении кадра или ручной активации отказа сырой кадр физически блокируется
и заменяется аварийной заглушкой.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
import cv2
import numpy as np


@dataclass(slots=True)
class FailClosedStatus:
    tripped: bool
    reason: str | None = None
    tripped_at: float | None = None
    consecutive_errors: int = 0


def build_fail_closed_placeholder(
    width: int = 1280,
    height: int = 720,
    camera_label: str = "CAMERA",
    reason: str = "Сбой модуля анонимизации",
) -> np.ndarray:
    """Генерирует контрастную аварийную заглушку без единого пикселя исходного видеопотока."""
    w = max(320, int(width))
    h = max(240, int(height))
    frame = np.full((h, w, 3), (24, 20, 42), dtype=np.uint8)

    # Аварийная рамка по периметру
    cv2.rectangle(frame, (12, 12), (w - 12, h - 12), (48, 56, 220), 3)

    cx, cy = w // 2, h // 2
    # Знак блокировки в центре
    cv2.circle(frame, (cx, cy - 48), 38, (48, 56, 220), 3)
    cv2.line(frame, (cx - 22, cy - 70), (cx + 22, cy - 26), (48, 56, 220), 3)

    # Используем ASCII-надписи для гарантированной отрисовки встроенными шрифтами OpenCV
    title = "FAIL-CLOSED :: STREAM BLOCKED (152-FZ)"
    sub = f"{camera_label} | RAW VIDEO SUPPRESSED"
    detail = f"REASON: {reason[:64]}"

    for text, y_off, scale, color, thick in [
        (title, 18, 0.9, (255, 255, 255), 2),
        (sub, 56, 0.62, (190, 200, 215), 1),
        (detail, 92, 0.55, (120, 140, 245), 1),
    ]:
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(
            frame,
            text,
            (max(24, cx - tw // 2), cy + y_off),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thick,
            cv2.LINE_AA,
        )
    return frame


class FailClosedGuard:
    """Контроллер безопасности, предотвращающий утечку необработанных кадров."""

    def __init__(
        self,
        max_latency_ms: float = 500.0,
        strict: bool = True,
        camera_label: str = "CAM-01",
    ) -> None:
        self.max_latency_ms = float(max_latency_ms)
        self.strict = strict
        self.camera_label = camera_label
        self._tripped = False
        self._manual_trip = False
        self._reason: str | None = None
        self._tripped_at: float | None = None
        self._consecutive_errors = 0

    @property
    def status(self) -> FailClosedStatus:
        return FailClosedStatus(
            tripped=self._tripped or self._manual_trip,
            reason=self._reason,
            tripped_at=self._tripped_at,
            consecutive_errors=self._consecutive_errors,
        )

    def trip(self, reason: str, manual: bool = False) -> None:
        if manual:
            self._manual_trip = True
        self._tripped = True
        self._reason = reason
        if self._tripped_at is None:
            self._tripped_at = time.time()

    def reset(self) -> None:
        self._tripped = False
        self._manual_trip = False
        self._reason = None
        self._tripped_at = None
        self._consecutive_errors = 0

    def record_success(self, latency_ms: float) -> bool:
        """Проверяет допустимость задержки. В strict-режиме при таймауте активирует блокировку."""
        if self._manual_trip:
            return False
        if self.strict and latency_ms > self.max_latency_ms:
            self._consecutive_errors += 1
            self.trip(f"Inference timeout {latency_ms:.1f} ms > {self.max_latency_ms:.1f} ms")
            return False
        self._consecutive_errors = 0
        self._tripped = False
        self._reason = None
        self._tripped_at = None
        return True

    def record_error(self, exc_or_msg: Exception | str) -> None:
        self._consecutive_errors += 1
        self.trip(str(exc_or_msg))

    def safe_output(self, anonymized_frame: np.ndarray | None, width: int = 1280, height: int = 720) -> np.ndarray:
        """Возвращает обезличенный кадр только при отсутствии блокировки; иначе — заглушку."""
        if self.status.tripped or anonymized_frame is None or anonymized_frame.size == 0:
            h, w = (anonymized_frame.shape[:2] if anonymized_frame is not None and anonymized_frame.size > 0 else (height, width))
            return build_fail_closed_placeholder(
                width=w,
                height=h,
                camera_label=self.camera_label,
                reason=self._reason or "Pipeline unavailable",
            )
        return anonymized_frame
