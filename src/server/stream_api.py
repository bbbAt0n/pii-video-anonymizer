"""FastAPI стриминг-сервер обезличенного видеопотока (WebSocket + MJPEG + YouTube Live + HLS + Fail-Closed)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
import time
from typing import Any, AsyncGenerator

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
import numpy as np
from pydantic import BaseModel, Field

from src.config import settings
from src.detectors.base import BaseDetector
from src.integration.rpi_client import RemoteCameraConfig, RpiIngestClient, current_hour_iso
from src.pipeline.capture import VideoSource, is_remote_url
from src.pipeline.context import SceneContextGate
from src.pipeline.fail_closed import build_fail_closed_placeholder
from src.pipeline.processor import AnonymizationPipeline, PolicyConfig

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
ALLOWED_VIDEO_EXTS = {".mp4", ".webm", ".avi", ".mov", ".mkv"}
MAX_UPLOAD_BYTES = 150 * 1024 * 1024  # 150 MB


class PolicyUpdateBody(BaseModel):
    method: str = Field(default="blur", pattern="^(blur|pixelate|fill)$")
    strength: int = Field(default=6, ge=1, le=10)
    target_objects: list[str] = Field(default_factory=lambda: ["face", "license_plate"])
    compare_mode: bool | None = None
    draw_hud: bool | None = None


class SourceUpdateBody(BaseModel):
    source: str = Field(min_length=1, max_length=2048)
    label: str | None = Field(default=None, max_length=160)


def build_source_presets() -> list[dict[str, Any]]:
    """Каталог проверенных YouTube Live (Full HD 1080p), открытых HLS и локальных CCTV видео."""
    presets: list[dict[str, Any]] = [
        {
            "id": "yt_venice_beach",
            "label": "YouTube LIVE: Venice Beach, LA (1080p)",
            "kind": "live",
            "source": "https://www.youtube.com/watch?v=EO_1LWqsCNE",
            "description": "Набережная Лос-Анджелеса в Full HD: прохожие, велосипедисты, светлый день",
        },
        {
            "id": "yt_dublin_temple_bar",
            "label": "YouTube LIVE: Dublin, Temple Bar (1080p)",
            "kind": "live",
            "source": "https://www.youtube.com/watch?v=3nyPER2kzqk",
            "description": "Пешеходная улица Дублина (EarthCam Full HD): плотный поток людей",
        },
        {
            "id": "yt_nevskiy_spb",
            "label": "YouTube LIVE: Невский проспект, СПб (1080p)",
            "kind": "live",
            "source": "https://www.youtube.com/watch?v=w_Dg2vC0tUE",
            "description": "Прямой эфир из Санкт-Петербурга: транспорт РФ и пешеходы",
        },
        {
            "id": "live_delaware_street",
            "label": "HLS LIVE: Перекрёсток 2nd & King St (720p)",
            "kind": "live",
            "source": "https://video.deldot.gov:443/live/NCAM201.stream/playlist.m3u8",
            "description": "Открытая городская камера DelDOT (без YouTube)",
        },
    ]

    local_candidates = [
        ("usa_traffic_4k_10min", "4K Тест: USA Traffic (10 мин)", "data/demo/usa_traffic_4k_10min.webm", "4K 60fps уличный трафик (авто и грузовики) для теста детекции"),
        ("real_cctv_people", "CCTV: Прохожие в коридоре", "data/demo/real_cctv_people.mp4", "Реальная съёмка людей в движении"),
        ("real_cctv_parking", "CCTV: Автомобили и парковка", "data/demo/real_cctv_parking.mp4", "Реальная съёмка транспорта на парковке"),
    ]
    for pid, label, rel_path, desc in local_candidates:
        full = PROJECT_ROOT / rel_path
        if full.exists():
            presets.append(
                {
                    "id": pid,
                    "label": label,
                    "kind": "video",
                    "source": rel_path,
                    "description": desc,
                }
            )
    return presets


@dataclass(slots=True)
class QueuedEvent:
    camera_id: int
    event_type_code: str
    objects_count: int
    confidence: float
    snapshot_url: str | None = None


@dataclass
class CameraRuntime:
    camera_id: int
    name: str
    source_path: str | int | Path
    pipeline: AnonymizationPipeline
    snapshot_dir: Path
    public_base_url: str
    target_fps: float = 25.0
    event_cooldown_sec: float = 8.0

    source_label: str = ""
    compare_mode: bool = False
    draw_hud: bool = False
    manual_policy_override: bool = False
    active_viewers: int = 0
    _dirty: bool = True

    lock: threading.Lock = field(default_factory=threading.Lock)
    latest_frame: np.ndarray | None = None
    latest_jpeg: bytes | None = None
    frame_seq: int = 0
    last_objects_count: int = 0
    last_confidence: float = 0.0
    last_latency_ms: float = 0.0
    measured_fps: float = 0.0
    last_snapshot_url: str | None = None
    is_online: bool = True

    hour_iso: str = field(default_factory=current_hour_iso)
    frames_total: int = 0
    frames_anonymized: int = 0
    objects_detected_sum: int = 0
    latency_sum_ms: float = 0.0

    _last_event_ts: float = 0.0
    _stop_event: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None
    _source: VideoSource | None = None
    _source_lock: threading.Lock = field(default_factory=threading.Lock)
    _event_callback: Any = None

    def __post_init__(self) -> None:
        if not self.source_label:
            self.source_label = Path(str(self.source_path)).name if not is_remote_url(self.source_path) else str(self.source_path)

    def start(self, event_callback: Any = None) -> None:
        if self._thread is not None:
            return
        self._event_callback = event_callback
        self._stop_event.clear()
        self._open_source_locked(self.source_path, self.source_label)
        self._thread = threading.Thread(target=self._run_loop, name=f"cam-worker-{self.camera_id}", daemon=True)
        self._thread.start()

    def _open_source_locked(self, source: str | int | Path, label: str | None = None) -> None:
        resolved_src: str | int | Path = source
        if isinstance(source, str) and not is_remote_url(source) and not source.isdigit():
            p = Path(source)
            if not p.is_absolute() and (PROJECT_ROOT / p).exists():
                resolved_src = PROJECT_ROOT / p

        new_src = VideoSource(resolved_src, loop=True, target_fps=self.target_fps)
        try:
            new_src.open()
            new_src.start_background_reader()
        except Exception as exc:
            logger.error("Камера #%s (%s) недоступна: %s", self.camera_id, source, exc)
            new_src.close()
            raise

        # Заменяем источник только после успешного открытия нового (если новый упал — старый не ломается!)
        old = self._source
        self._source = new_src
        self.source_path = source
        self.source_label = label or new_src.resolved_title or str(source)
        self.target_fps = min(30.0, max(12.0, new_src.target_fps))
        self.is_online = True
        self.pipeline.reset()
        if not self.pipeline.guard._manual_trip:
            self.pipeline.guard.reset()
        if old is not None:
            old.close()

    def switch_source(self, source: str | int | Path, label: str | None = None) -> str:
        """Переключает источник видеопотока камеры без перезапуска и без зависания при сетевом подключении."""
        # Открытие сети делаем вне _source_lock, чтобы текущий поток не замирал пока yt-dlp тянет URL!
        resolved_src: str | int | Path = source
        if isinstance(source, str) and not is_remote_url(source) and not source.isdigit():
            p = Path(source)
            if not p.is_absolute() and (PROJECT_ROOT / p).exists():
                resolved_src = PROJECT_ROOT / p

        new_src = VideoSource(resolved_src, loop=True, target_fps=25.0)
        try:
            new_src.open()
            new_src.start_background_reader()
        except Exception as exc:
            new_src.close()
            raise RuntimeError(str(exc)) from exc

        with self._source_lock:
            old = self._source
            self._source = new_src
            self.source_path = source
            self.source_label = label or new_src.resolved_title or str(source)
            self.target_fps = min(30.0, max(12.0, new_src.target_fps))
            self.is_online = True
            self.pipeline.reset()
            if not self.pipeline.guard._manual_trip:
                self.pipeline.guard.reset()
            self._dirty = True
        if old is not None:
            old.close()
        return self.source_label

    def on_viewer_join(self) -> None:
        was_idle = self.active_viewers == 0
        self.active_viewers += 1
        self._dirty = True
        if was_idle:
            with self._source_lock:
                if self._source is not None:
                    self._source.mark_reanchor()

    def on_viewer_leave(self) -> None:
        self.active_viewers = max(0, self.active_viewers - 1)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._source_lock:
            if self._source is not None:
                self._source.close()
                self._source = None

    def _reset_hour_if_needed(self) -> None:
        cur = current_hour_iso()
        if cur != self.hour_iso:
            self.hour_iso = cur
            self.frames_total = 0
            self.frames_anonymized = 0
            self.objects_detected_sum = 0
            self.latency_sum_ms = 0.0

    def _save_snapshot(self, frame: np.ndarray, prefix: str = "ev") -> str:
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        ts_ms = int(time.time() * 1000)
        fname = f"cam{self.camera_id}_{prefix}_{ts_ms}.jpg"
        fpath = self.snapshot_dir / fname
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            fpath.write_bytes(buf.tobytes())
        return f"{self.public_base_url.rstrip('/')}/snapshots/{fname}"

    def _get_current_jpeg(self) -> tuple[int, bytes | None]:
        with self.lock:
            tripped = self.pipeline.guard.status.tripped
            reason = self.pipeline.guard.status.reason
            seq = self.frame_seq
            if not tripped:
                return seq, self.latest_jpeg
        ph = build_fail_closed_placeholder(camera_label=self.name, reason=reason or "Fail-Closed active")
        ok, buf = cv2.imencode(".jpg", ph, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return seq, (buf.tobytes() if ok else None)

    def _run_loop(self) -> None:
        fps_window_t0 = time.perf_counter()
        fps_window_frames = 0
        prev_src_seq = -1
        last_live_frame: np.ndarray | None = None
        next_file_tick = time.perf_counter()

        while not self._stop_event.is_set():
            # Не сжигаем GPU на камерах без зрителей (но первый кадр / обновление политики обрабатываем сразу)
            if self.active_viewers == 0 and self.frames_total > 0 and not self._dirty:
                self._stop_event.wait(0.2)
                next_file_tick = time.perf_counter()
                continue

            is_live_src = False
            raw_frame: np.ndarray | None = None
            src_seq = -1
            with self._source_lock:
                if self._source is not None and self.is_online:
                    is_live_src = self._source._is_live
                    ok, raw_frame = self._source.read()
                    src_seq = self._source.last_returned_seq
                    if not ok:
                        raw_frame = None

            # Для live-потоков VideoSource сам отмеряет точный темп 1.0x:
            # никогда не проталкиваем один и тот же кадр повторно в Lookahead-буфер!
            if is_live_src and raw_frame is not None and src_seq == prev_src_seq:
                if not self._dirty or self.frames_total == 0:
                    self._stop_event.wait(0.006)
                    continue

            if raw_frame is None and not self.pipeline.guard.status.tripped:
                if self.is_online:
                    self._stop_event.wait(0.04)
                    continue
                self.pipeline.guard.record_error("Video source unavailable")

            prev_src_seq = src_seq
            self._dirty = False
            if raw_frame is not None:
                last_live_frame = raw_frame
            elif last_live_frame is not None and self.pipeline.guard.status.tripped:
                raw_frame = last_live_frame

            res = self.pipeline.process_frame(raw_frame, draw_hud=self.draw_hud)
            if res.buffered:
                # Идёт прогрев Lookahead-окна (первые lookahead_frames кадров)
                if is_live_src:
                    self._stop_event.wait(0.004)
                continue
            out_img = res.output_frame
            aligned_raw = res.raw_frame if res.raw_frame is not None else raw_frame
            if self.compare_mode and res.anonymized_ok and not res.fail_closed and aligned_raw is not None:
                left = aligned_raw.copy()
                if left.shape[:2] != out_img.shape[:2]:
                    left = cv2.resize(left, (out_img.shape[1], out_img.shape[0]))
                divider = np.full((out_img.shape[0], 2, 3), (72, 70, 64), dtype=np.uint8)
                out_img = np.hstack([left, divider, out_img])

            # Отдаём Full HD (до 1920px) без лишнего даунскейла, чтобы картинка в UI была максимально чёткой
            max_w = 1920
            if out_img.shape[1] > max_w:
                scale = max_w / float(out_img.shape[1])
                out_img = cv2.resize(out_img, (max_w, int(round(out_img.shape[0] * scale))), interpolation=cv2.INTER_AREA)

            ok_jpg, jpg_buf = cv2.imencode(".jpg", out_img, [cv2.IMWRITE_JPEG_QUALITY, 82])
            jpg_bytes = jpg_buf.tobytes() if ok_jpg else b""

            now = time.time()
            fps_window_frames += 1
            now_perf = time.perf_counter()
            if now_perf - fps_window_t0 >= 1.0:
                self.measured_fps = round(fps_window_frames / (now_perf - fps_window_t0), 1)
                fps_window_t0 = now_perf
                fps_window_frames = 0

            with self.lock:
                self._reset_hour_if_needed()
                self.frames_total += 1
                if res.anonymized_ok:
                    self.frames_anonymized += 1
                self.objects_detected_sum += res.objects_count
                self.latency_sum_ms += res.latency_ms
                self.latest_frame = res.output_frame
                if jpg_bytes:
                    self.latest_jpeg = jpg_bytes
                self.frame_seq += 1
                self.last_objects_count = res.objects_count
                self.last_confidence = res.avg_confidence
                self.last_latency_ms = res.latency_ms

            if (
                self._event_callback is not None
                and res.anonymized_ok
                and res.objects_count > 0
                and (now - self._last_event_ts) >= self.event_cooldown_sec
            ):
                self._last_event_ts = now
                snap_url = self._save_snapshot(res.output_frame, prefix="anon")
                self.last_snapshot_url = snap_url
                self._event_callback(
                    QueuedEvent(
                        camera_id=self.camera_id,
                        event_type_code="object_anonymized",
                        objects_count=res.objects_count,
                        confidence=res.avg_confidence,
                        snapshot_url=snap_url,
                    )
                )

            if is_live_src:
                self._stop_event.wait(0.002)
            else:
                interval = 1.0 / max(1.0, self.target_fps)
                next_file_tick += interval
                sleep_for = next_file_tick - time.perf_counter()
                if sleep_for < -0.25:
                    next_file_tick = time.perf_counter()
                    sleep_for = 0.002
                self._stop_event.wait(max(0.002, sleep_for))


class StreamServiceManager:
    """Управляет пулом камер, детектором и двусторонней синхронизацией с РПИ Backend."""

    def __init__(
        self,
        detector: BaseDetector,
        camera_sources: dict[int, tuple[str, str | int | Path]],
        rpi_client: RpiIngestClient | None = None,
        snapshot_dir: Path | None = None,
        public_base_url: str | None = None,
        context_gate: SceneContextGate | None = None,
    ) -> None:
        self.detector = detector
        self.context_gate = context_gate
        self.rpi_client = rpi_client
        self.snapshot_dir = snapshot_dir or settings.snapshot_dir
        self.public_base_url = public_base_url or settings.public_stream_base_url
        self.cameras: dict[int, CameraRuntime] = {}
        self._event_queue: asyncio.Queue[QueuedEvent] = asyncio.Queue(maxsize=200)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._sync_task: asyncio.Task[None] | None = None
        self._last_reported_fail: dict[int, bool] = {}

        for cam_id, (cam_name, src) in camera_sources.items():
            cam_ctx = self.context_gate.clone_for_camera() if self.context_gate is not None else None
            pipeline = AnonymizationPipeline(
                detector=self.detector,
                policy=PolicyConfig(),
                conf_threshold=settings.conf_threshold,
                iou_threshold=settings.iou_threshold,
                enable_tracking=settings.enable_tracking,
                anti_flicker_hold_frames=settings.anti_flicker_hold_frames,
                lookahead_frames=settings.lookahead_frames,
                min_track_hits=settings.min_track_hits,
                context_gate=cam_ctx,
                max_latency_ms=settings.max_inference_latency_ms,
                fail_closed_strict=settings.fail_closed_strict,
                camera_label=cam_name,
            )
            self.cameras[cam_id] = CameraRuntime(
                camera_id=cam_id,
                name=cam_name,
                source_path=src,
                pipeline=pipeline,
                snapshot_dir=self.snapshot_dir,
                public_base_url=self.public_base_url,
            )

    def _enqueue_event_threadsafe(self, ev: QueuedEvent) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        try:
            self._loop.call_soon_threadsafe(self._try_put_event, ev)
        except Exception:
            pass

    def _try_put_event(self, ev: QueuedEvent) -> None:
        if self._event_queue.full():
            try:
                self._event_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self._event_queue.put_nowait(ev)

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        if not self.detector.is_ready():
            self.detector.load()
        if self.context_gate is not None and not self.context_gate.is_ready():
            self.context_gate.load()
            for cam in self.cameras.values():
                if cam.pipeline.context_gate is not None:
                    cam.pipeline.context_gate._model = self.context_gate._model
                    cam.pipeline.context_gate._lock = self.context_gate._lock
        for cam in self.cameras.values():
            try:
                cam.start(event_callback=self._enqueue_event_threadsafe)
            except Exception as exc:
                logger.warning("Стартовый источник камеры #%s не открыт: %s", cam.camera_id, exc)
        if self.rpi_client is not None:
            self._sync_task = loop.create_task(self._rpi_sync_loop())

    async def stop(self) -> None:
        if self._sync_task is not None:
            self._sync_task.cancel()
            try:
                await self._sync_task
            except asyncio.CancelledError:
                pass
            self._sync_task = None
        for cam in self.cameras.values():
            cam.stop()
        if self.rpi_client is not None:
            await self.rpi_client.close()
        if self.context_gate is not None:
            self.context_gate.close()
        self.detector.close()

    async def apply_remote_config(self, force: bool = False) -> list[RemoteCameraConfig]:
        if self.rpi_client is None:
            return []
        configs = await self.rpi_client.fetch_config()
        for cfg in configs:
            cam = self.cameras.get(cfg.camera_id)
            if cam is not None:
                cam.name = cfg.camera_name
                cam.pipeline.guard.camera_label = cfg.camera_name
                if force:
                    cam.manual_policy_override = False
                if not cam.manual_policy_override:
                    cam.pipeline.update_policy(
                        method=cfg.method,
                        strength=cfg.strength,
                        target_objects=cfg.target_objects,
                        policy_name=cfg.policy_name,
                    )
        return configs

    async def _rpi_sync_loop(self) -> None:
        assert self.rpi_client is not None
        last_cfg = 0.0
        last_hb = 0.0
        last_stats = 0.0
        rpi_unreachable_until = 0.0
        warned_offline = False

        while True:
            now = time.monotonic()
            if now < rpi_unreachable_until:
                await asyncio.sleep(1.0)
                continue
            try:
                if now - last_cfg >= settings.config_poll_interval_sec:
                    await self.apply_remote_config(force=False)
                    last_cfg = now
                    warned_offline = False

                if now - last_hb >= settings.heartbeat_interval_sec:
                    for cam_id, cam in self.cameras.items():
                        tripped = cam.pipeline.guard.status.tripped
                        await self.rpi_client.update_camera_status(
                            camera_id=cam_id,
                            status="online" if cam.is_online else "offline",
                            anonymization_status="failed" if tripped else "active",
                        )
                        self._last_reported_fail[cam_id] = tripped
                    last_hb = now

                for cam_id, cam in self.cameras.items():
                    tripped = cam.pipeline.guard.status.tripped
                    if self._last_reported_fail.get(cam_id) != tripped:
                        await self.rpi_client.update_camera_status(
                            camera_id=cam_id,
                            status="online" if cam.is_online else "offline",
                            anonymization_status="failed" if tripped else "active",
                        )
                        self._last_reported_fail[cam_id] = tripped

                if now - last_stats >= settings.stats_flush_interval_sec:
                    for cam_id, cam in self.cameras.items():
                        with cam.lock:
                            ft = cam.frames_total
                            fa = cam.frames_anonymized
                            od = cam.objects_detected_sum
                            avg_l = (cam.latency_sum_ms / ft) if ft > 0 else 0.0
                            p_iso = cam.hour_iso
                        if ft > 0:
                            await self.rpi_client.send_stats(
                                camera_id=cam_id,
                                period_start=p_iso,
                                frames_total=ft,
                                frames_anonymized=fa,
                                objects_detected=od,
                                avg_latency_ms=avg_l,
                            )
                    last_stats = now

                while not self._event_queue.empty():
                    ev = self._event_queue.get_nowait()
                    await self.rpi_client.send_event(
                        camera_id=ev.camera_id,
                        event_type_code=ev.event_type_code,
                        objects_count=ev.objects_count,
                        confidence=ev.confidence,
                        snapshot_url=ev.snapshot_url,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not warned_offline:
                    logger.info("РПИ Backend (%s) не запущен — автономный режим (повтор через 30с): %s", settings.rpi_api_url, exc)
                    warned_offline = True
                # Сбрасываем старые события, чтобы очередь не росла без РПИ
                while not self._event_queue.empty():
                    try:
                        self._event_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                rpi_unreachable_until = time.monotonic() + 30.0

            await asyncio.sleep(0.5)


def create_app(manager: StreamServiceManager) -> FastAPI:
    """Создаёт экземпляр FastAPI с WebSocket-стримингом, MJPEG, снимками и управлением источниками."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        loop = asyncio.get_running_loop()
        manager.start(loop)
        try:
            yield
        finally:
            await manager.stop()

    app = FastAPI(
        title="CV Anonymizer Stream Service (152-FZ)",
        version="1.2.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        cards = "".join(
            f"""
            <div style="border:1px solid #30363d;background:#161b22;padding:12px;border-radius:8px;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <strong>CAM #{cid}: {cam.name}</strong>
                <span>
                  <button onclick="fetch('/debug/simulate-failure/{cid}',{{method:'POST'}})">Sim Fail-Closed</button>
                  <button onclick="fetch('/debug/recover/{cid}',{{method:'POST'}})">Recover</button>
                </span>
              </div>
              <img src="/stream/{cid}" style="width:100%;border-radius:4px;background:#0d1117;" />
            </div>
            """
            for cid, cam in manager.cameras.items()
        )
        return f"""<!doctype html>
        <html lang="ru"><head><meta charset="utf-8"><title>CV Stream Monitor</title></head>
        <body style="margin:0;padding:20px;background:#0d1117;color:#e6edf3;font-family:Consolas,monospace;">
          <h2>152-ФЗ CV Anonymizer · Detector: {manager.detector.name} ({manager.detector.backend})</h2>
          <p><a href="/status" style="color:#58a6ff">/status</a> | <a href="/presets" style="color:#58a6ff">/presets</a> | <a href="/docs" style="color:#58a6ff">/docs</a></p>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:16px;">{cards}</div>
        </body></html>"""

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "detector": manager.detector.name,
            "backend": manager.detector.backend,
            "ready": manager.detector.is_ready(),
            "cameras_count": len(manager.cameras),
            "rpi_integration": manager.rpi_client is not None,
        }

    @app.get("/presets")
    async def presets() -> dict[str, Any]:
        return {"presets": build_source_presets()}

    @app.get("/status")
    async def status() -> dict[str, Any]:
        cams_out = {}
        for cid, cam in manager.cameras.items():
            g = cam.pipeline.guard.status
            cams_out[cid] = {
                "camera_id": cid,
                "name": cam.name,
                "online": cam.is_online,
                "fail_closed": g.tripped,
                "fail_reason": g.reason,
                "source_label": cam.source_label,
                "source_url": str(cam.source_path),
                "compare_mode": cam.compare_mode,
                "draw_hud": cam.draw_hud,
                "policy": {
                    "name": cam.pipeline.policy.policy_name,
                    "method": cam.pipeline.policy.method,
                    "strength": cam.pipeline.policy.strength,
                    "target_objects": sorted(cam.pipeline.policy.target_objects),
                },
                "frames_total": cam.frames_total,
                "frames_anonymized": cam.frames_anonymized,
                "objects_detected": cam.objects_detected_sum,
                "last_latency_ms": round(cam.last_latency_ms, 2),
                "lookahead_frames": cam.pipeline.lookahead_frames,
                "buffer_delay_ms": round(cam.pipeline.lookahead_frames * (1000.0 / max(1.0, cam.target_fps)), 1),
                "context_gate": cam.pipeline.context_gate is not None,
                "fps": cam.measured_fps,
                "last_objects_count": cam.last_objects_count,
                "last_snapshot_url": cam.last_snapshot_url,
                "stream_url": f"/stream/{cid}",
            }
        return {
            "detector": manager.detector.name,
            "backend": manager.detector.backend,
            "cameras": cams_out,
        }

    @app.get("/frame/{camera_id}")
    async def single_frame(camera_id: int) -> Response:
        cam = manager.cameras.get(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Камера #{camera_id} не найдена")
        _, jpg = cam._get_current_jpeg()
        if not jpg:
            raise HTTPException(status_code=503, detail="Кадр ещё не готов")
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.websocket("/ws/stream/{camera_id}")
    async def ws_stream_camera(websocket: WebSocket, camera_id: int) -> None:
        cam = manager.cameras.get(camera_id)
        if cam is None:
            await websocket.close(code=1008)
            return
        await websocket.accept()
        cam.on_viewer_join()
        last_seq = -1
        try:
            while True:
                seq, jpg = cam._get_current_jpeg()
                if jpg and seq != last_seq:
                    await websocket.send_bytes(jpg)
                    last_seq = seq
                    await asyncio.sleep(0.004)
                else:
                    await asyncio.sleep(0.006)
        except (WebSocketDisconnect, Exception):
            pass
        finally:
            cam.on_viewer_leave()

    async def _mjpeg_generator(cam: CameraRuntime) -> AsyncGenerator[bytes, None]:
        cam.on_viewer_join()
        last_seq = -1
        try:
            while True:
                seq, jpg = cam._get_current_jpeg()
                if jpg and seq != last_seq:
                    last_seq = seq
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n"
                    )
                else:
                    await asyncio.sleep(0.01)
        finally:
            cam.on_viewer_leave()

    @app.get("/stream/{camera_id}")
    async def stream_camera(camera_id: int) -> StreamingResponse:
        cam = manager.cameras.get(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Камера #{camera_id} не найдена")
        return StreamingResponse(
            _mjpeg_generator(cam),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.post("/cameras/{camera_id}/policy")
    async def update_camera_policy(camera_id: int, body: PolicyUpdateBody) -> dict[str, Any]:
        cam = manager.cameras.get(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Камера #{camera_id} не найдена")
        cam.manual_policy_override = True
        cam.pipeline.update_policy(
            method=body.method,
            strength=body.strength,
            target_objects=body.target_objects,
            policy_name=f"Ручная ({body.method})",
        )
        if body.compare_mode is not None:
            cam.compare_mode = body.compare_mode
        if body.draw_hud is not None:
            cam.draw_hud = body.draw_hud
        cam._dirty = True
        return {
            "camera_id": camera_id,
            "policy": {
                "name": cam.pipeline.policy.policy_name,
                "method": cam.pipeline.policy.method,
                "strength": cam.pipeline.policy.strength,
                "target_objects": sorted(cam.pipeline.policy.target_objects),
            },
            "compare_mode": cam.compare_mode,
            "draw_hud": cam.draw_hud,
        }

    @app.post("/cameras/{camera_id}/source")
    async def set_camera_source(camera_id: int, body: SourceUpdateBody) -> dict[str, Any]:
        cam = manager.cameras.get(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Камера #{camera_id} не найдена")
        try:
            label = await asyncio.to_thread(cam.switch_source, body.source.strip(), body.label)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "camera_id": camera_id,
            "source": body.source.strip(),
            "source_label": label,
            "online": cam.is_online,
        }

    @app.post("/cameras/{camera_id}/upload")
    async def upload_camera_video(camera_id: int, file: UploadFile = File(...)) -> dict[str, Any]:
        cam = manager.cameras.get(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Камера #{camera_id} не найдена")
        orig_name = Path(file.filename or "upload.mp4").name
        ext = Path(orig_name).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTS:
            raise HTTPException(status_code=400, detail=f"Поддерживаются видеоформаты: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}")

        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        dest = UPLOADS_DIR / f"cam{camera_id}_{int(time.time())}{ext}"
        total = 0
        try:
            with open(dest, "wb") as out_f:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Видеофайл превышает лимит 150 МБ")
                    out_f.write(chunk)
        except Exception:
            dest.unlink(missing_ok=True)
            raise

        try:
            label = await asyncio.to_thread(cam.switch_source, str(dest), f"Файл: {orig_name}")
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Не удалось открыть видеофайл: {exc}") from exc
        return {
            "camera_id": camera_id,
            "filename": orig_name,
            "size_bytes": total,
            "source_label": label,
        }

    @app.get("/snapshots/{filename}")
    async def get_snapshot(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        target = (manager.snapshot_dir / safe_name).resolve()
        root = manager.snapshot_dir.resolve()
        if root not in target.parents or not target.exists():
            raise HTTPException(status_code=404, detail="Снимок не найден")
        return FileResponse(str(target), media_type="image/jpeg")

    @app.post("/cameras/{camera_id}/capture")
    async def capture_snapshot(camera_id: int) -> dict[str, Any]:
        cam = manager.cameras.get(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Камера #{camera_id} не найдена")
        if cam.pipeline.guard.status.tripped:
            raise HTTPException(status_code=423, detail="Заблокировано протоколом Fail-Closed")
        with cam.lock:
            frame = cam.latest_frame.copy() if cam.latest_frame is not None else None
            cnt = cam.last_objects_count
            conf = cam.last_confidence
        if frame is None:
            raise HTTPException(status_code=503, detail="Кадр ещё не готов")
        snap_url = cam._save_snapshot(frame, prefix="manual")
        cam.last_snapshot_url = snap_url
        if manager.rpi_client is not None:
            try:
                await manager.rpi_client.send_event(
                    camera_id=camera_id,
                    event_type_code="object_anonymized",
                    objects_count=cnt,
                    confidence=conf if cnt > 0 else 1.0,
                    snapshot_url=snap_url,
                )
            except Exception as exc:
                logger.warning("Не удалось отправить событие снимка в РПИ: %s", exc)
        return {"camera_id": camera_id, "snapshot_url": snap_url, "objects_count": cnt}

    @app.post("/debug/simulate-failure/{camera_id}")
    async def simulate_failure(camera_id: int, reason: str = "Simulated operator Fail-Closed fault") -> dict[str, Any]:
        cam = manager.cameras.get(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Камера #{camera_id} не найдена")
        cam.pipeline.guard.trip(reason, manual=True)
        cam._dirty = True
        if manager.rpi_client is not None:
            try:
                await manager.rpi_client.update_camera_status(camera_id=camera_id, anonymization_status="failed")
            except Exception as exc:
                logger.warning("РПИ недоступен при simulate-failure: %s", exc)
        return {"camera_id": camera_id, "fail_closed": True, "reason": reason}

    @app.post("/debug/recover/{camera_id}")
    async def recover_camera(camera_id: int) -> dict[str, Any]:
        cam = manager.cameras.get(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Камера #{camera_id} не найдена")
        cam.pipeline.guard.reset()
        cam._dirty = True
        if manager.rpi_client is not None:
            try:
                await manager.rpi_client.update_camera_status(
                    camera_id=camera_id,
                    status="online" if cam.is_online else "offline",
                    anonymization_status="active",
                )
            except Exception as exc:
                logger.warning("РПИ недоступен при recover: %s", exc)
        return {"camera_id": camera_id, "fail_closed": False}

    @app.post("/policies/sync")
    async def force_policy_sync() -> dict[str, Any]:
        configs = await manager.apply_remote_config(force=True)
        return {"synced": len(configs)}

    return app
