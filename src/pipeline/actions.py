"""Маршрутизация действий над обнаруженными объектами (CP-4 + задел под БПЛА в ВКР)."""

from __future__ import annotations

from typing import Iterable

from src.detectors.base import ActionType, Detection


DEFAULT_CLASS_ACTIONS: dict[str, ActionType] = {
    "face": ActionType.ANONYMIZE,
    "license_plate": ActionType.ANONYMIZE,
    # Зарезервированные классы для будущего контура мониторинга (ВКР):
    "uav": ActionType.ALERT_HIGHLIGHT,
    "fpv_drone": ActionType.ALERT_HIGHLIGHT,
}


class ActionRouter:
    """Определяет действие для каждой детекции с учётом активной политики камеры."""

    def __init__(self, class_actions: dict[str, ActionType] | None = None) -> None:
        self.class_actions = dict(DEFAULT_CLASS_ACTIONS)
        if class_actions:
            self.class_actions.update(class_actions)

    def route(
        self,
        detections: Iterable[Detection],
        target_classes: set[str] | None = None,
    ) -> list[Detection]:
        """Проставляет ActionType детекциям согласно политике защищаемых объектов."""
        routed: list[Detection] = []
        for det in detections:
            base_action = self.class_actions.get(det.class_code, ActionType.IGNORE)
            if base_action == ActionType.ANONYMIZE and target_classes is not None:
                det.action = ActionType.ANONYMIZE if det.class_code in target_classes else ActionType.IGNORE
            else:
                det.action = base_action
            routed.append(det)
        return routed
