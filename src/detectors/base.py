"""Базовый интерфейс детекторов и унифицированные структуры детекции (CP-4)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

import numpy as np


class ActionType(str, Enum):
    """Маршрутизируемое действие конвейера над обнаруженным объектом."""

    ANONYMIZE = "anonymize"
    ALERT_HIGHLIGHT = "alert_highlight"  # Зарезервировано под будущий модуль БПЛА/FPV (ВКР)
    IGNORE = "ignore"


@dataclass(slots=True)
class Detection:
    """Единый формат обнаруженного объекта в кадре."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) в пикселях кадра
    class_id: int
    class_code: str
    confidence: float
    mask: np.ndarray | None = field(default=None, repr=False)
    track_id: int | None = None
    is_held: bool = False
    is_interpolated: bool = False
    action: ActionType = ActionType.ANONYMIZE

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> int:
        return self.width * self.height

    def clipped(self, frame_width: int, frame_height: int) -> Detection:
        """Возвращает копию детекции с координатами, обрезанными по границам кадра."""
        x1 = max(0, min(frame_width, int(self.bbox[0])))
        y1 = max(0, min(frame_height, int(self.bbox[1])))
        x2 = max(x1, min(frame_width, int(self.bbox[2])))
        y2 = max(y1, min(frame_height, int(self.bbox[3])))
        return Detection(
            bbox=(x1, y1, x2, y2),
            class_id=self.class_id,
            class_code=self.class_code,
            confidence=self.confidence,
            mask=self.mask,
            track_id=self.track_id,
            is_held=self.is_held,
            is_interpolated=self.is_interpolated,
            action=self.action,
        )


class BaseDetector(ABC):
    """Абстрактный базовый класс для всех CV-детекторов системы."""

    name: str = "base"
    backend: str = "unknown"

    @abstractmethod
    def load(self) -> None:
        """Инициализирует модель и прогревает веса."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Возвращает True, если модель загружена и готова к инференсу."""

    @abstractmethod
    def predict(
        self,
        frame: np.ndarray,
        conf: float = 0.35,
        iou: float = 0.50,
        target_classes: Iterable[str] | None = None,
    ) -> list[Detection]:
        """Выполняет детекцию объектов на BGR-кадре OpenCV."""

    def close(self) -> None:
        """Освобождает ресурсы детектора."""
        return None
