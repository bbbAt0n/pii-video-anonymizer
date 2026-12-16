"""Централизованная конфигурация сервиса анонимизации ПДн."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Интеграция с Backend АРМ оператора (РПИ)
    rpi_api_url: str = "http://127.0.0.1:4000"
    ingest_api_key: str = "cctv_ingest_secret_key_831_71"
    config_poll_interval_sec: float = 5.0
    stats_flush_interval_sec: float = 60.0
    heartbeat_interval_sec: float = 10.0

    # Модели и инференс
    detector_backend: str = "yolo26s_pii"  # yolo26s_pii | yolo26n_pii | yolo26_onnx | yoloe_seg
    yolo_pii_weights: Path = Path("weights/yolo26s_pii_best.pt")
    yolo_pii_fallback_weights: Path = Path("weights/yolo26n_pii_best.pt")
    yoloe_seg_weights: Path = Path("weights/yoloe-26m-seg.pt")
    device: str = "cuda:0"
    use_fp16: bool = True
    inference_imgsz: int = 1280
    conf_threshold: float = 0.17
    iou_threshold: float = 0.50

    # Трекинг, контекстный гейт (COCO person/vehicle), 2-stage ROI-мозаика и Lookahead-буфер
    enable_tracking: bool = True
    enable_context_gate: bool = True
    enable_vehicle_mosaic: bool = True
    enable_person_head_fallback: bool = True
    context_model_weights: Path = Path("weights/yolo26n.pt")
    context_imgsz: int = 640
    context_stride: int = 2
    anti_flicker_hold_frames: int = 5
    lookahead_frames: int = 8  # ~267 мс при 30 FPS (0 = каузальный режим без буфера)
    min_track_hits: int = 3    # отсекает 1–2-кадровые ложные срабатывания до показа оператору

    # Fail-Closed (Защитный отказ)
    max_inference_latency_ms: float = 500.0
    fail_closed_strict: bool = True

    # Локальный видеосервер (WebSocket + MJPEG + снимки)
    stream_host: str = "0.0.0.0"
    stream_port: int = 8091
    public_stream_base_url: str = "http://localhost:8091"
    snapshot_dir: Path = Path("snapshots")
    yt_cookies_file: Path = Path("data/youtube_cookies.txt")


settings = Settings()
