"""Асинхронный клиент интеграции с Backend АРМ оператора (РПИ /api/ingest/*) (CP-5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)


def current_hour_iso() -> str:
    """Возвращает начало текущего часа в UTC ISO 8601 для UPSERT в processing_stat."""
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    return now.isoformat()


@dataclass(slots=True)
class RemoteCameraConfig:
    camera_id: int
    camera_name: str
    stream_url: str
    policy_id: int
    policy_name: str
    method: str
    strength: int
    target_objects: set[str] = field(default_factory=lambda: {"face", "license_plate"})


class RpiIngestClient:
    """HTTP-клиент для взаимодействия CV-модуля с Express Backend АРМ оператора."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_sec: float = 4.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"x-api-key": self.api_key},
            timeout=timeout_sec,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def fetch_config(self) -> list[RemoteCameraConfig]:
        """Запрашивает GET /api/ingest/config и разбирает актуальные политики камер."""
        resp = await self._client.get("/api/ingest/config")
        resp.raise_for_status()
        payload = resp.json()
        configs: list[RemoteCameraConfig] = []
        for row in payload.get("cameras", []):
            targets = {
                str(obj["code"])
                for obj in (row.get("target_objects") or [])
                if isinstance(obj, dict) and obj.get("code")
            }
            if not targets:
                targets = {"face", "license_plate"}
            configs.append(
                RemoteCameraConfig(
                    camera_id=int(row["camera_id"]),
                    camera_name=str(row.get("camera_name", f"CAM-{row['camera_id']}")),
                    stream_url=str(row.get("stream_url", "")),
                    policy_id=int(row["policy_id"]),
                    policy_name=str(row.get("policy_name", "Стандартная")),
                    method=str(row.get("method", "blur")),
                    strength=int(row.get("strength", 5)),
                    target_objects=targets,
                )
            )
        return configs

    async def send_event(
        self,
        camera_id: int,
        event_type_code: str = "object_anonymized",
        objects_count: int = 1,
        confidence: float = 0.95,
        snapshot_url: str | None = None,
    ) -> dict[str, Any]:
        """Отправляет событие детекции/сбоя в POST /api/ingest/events."""
        body: dict[str, Any] = {
            "camera_id": int(camera_id),
            "event_type_code": event_type_code,
            "objects_count": max(0, int(objects_count)),
            "confidence": round(max(0.0, min(1.0, float(confidence))), 3),
        }
        if snapshot_url:
            body["snapshot_url"] = snapshot_url
        resp = await self._client.post("/api/ingest/events", json=body)
        resp.raise_for_status()
        return resp.json()

    async def send_stats(
        self,
        camera_id: int,
        frames_total: int,
        frames_anonymized: int,
        objects_detected: int,
        avg_latency_ms: float,
        period_start: str | None = None,
    ) -> dict[str, Any]:
        """Отправляет почасовую статистику обработки в POST /api/ingest/stats."""
        total = max(0, int(frames_total))
        anon = max(0, min(total, int(frames_anonymized)))
        body = {
            "camera_id": int(camera_id),
            "period_start": period_start or current_hour_iso(),
            "frames_total": total,
            "frames_anonymized": anon,
            "objects_detected": max(0, int(objects_detected)),
            "avg_latency_ms": round(max(0.0, float(avg_latency_ms)), 2),
        }
        resp = await self._client.post("/api/ingest/stats", json=body)
        resp.raise_for_status()
        return resp.json()

    async def update_camera_status(
        self,
        camera_id: int,
        status: str | None = None,
        anonymization_status: str | None = None,
    ) -> dict[str, Any]:
        """Обновляет статус доступности и анонимизации в POST /api/ingest/camera-status."""
        body: dict[str, Any] = {"camera_id": int(camera_id)}
        if status is not None:
            body["status"] = status
        if anonymization_status is not None:
            body["anonymization_status"] = anonymization_status
        resp = await self._client.post("/api/ingest/camera-status", json=body)
        resp.raise_for_status()
        return resp.json()
