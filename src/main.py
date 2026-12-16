"""CLI-точка входа CV-системы автоматической анонимизации ПДн (CP-4 + CP-5)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import time

import cv2
import numpy as np
import uvicorn

from src.config import settings
from src.detectors.base import BaseDetector
from src.detectors.yolo_pii import YoloPiiDetector
from src.detectors.yoloe_seg import YoloeSegDetector
from src.integration.rpi_client import RpiIngestClient
from src.pipeline.capture import VideoSource
from src.pipeline.context import SceneContextGate
from src.pipeline.processor import AnonymizationPipeline, PolicyConfig
from src.server.stream_api import StreamServiceManager, create_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("anonymizer")


def build_detector(backend: str | None = None, weights: str | None = None) -> BaseDetector:
    selected = (backend or settings.detector_backend).lower().strip()
    if selected == "yoloe_seg":
        return YoloeSegDetector(
            weights_path=weights or settings.yoloe_seg_weights,
            device=settings.device,
            use_fp16=settings.use_fp16,
        )
    if selected in ("yolo26s_pii", "yolo26n_pii", "yolo26_pii", "yolo26_onnx", "yolov8_pii"):
        if weights:
            chosen_w = Path(weights)
        elif selected == "yolo26_onnx":
            chosen_w = Path("weights/yolo26n_pii_best.onnx")
        elif selected == "yolo26n_pii":
            chosen_w = settings.yolo_pii_fallback_weights
        elif selected == "yolov8_pii":
            chosen_w = Path("weights/yolov8n_pii_best.pt")
        else:
            # Основная модель YOLO26s-PII с автоматическим fallback на YOLO26n-PII, если веса S отсутствуют
            chosen_w = (
                settings.yolo_pii_weights
                if settings.yolo_pii_weights.exists()
                else settings.yolo_pii_fallback_weights
            )
        return YoloPiiDetector(
            weights_path=chosen_w,
            device=settings.device,
            use_fp16=settings.use_fp16,
            imgsz=settings.inference_imgsz,
            name=selected,
        )
    raise ValueError(f"Неизвестный backend детектора: {selected}")


def build_context_gate() -> SceneContextGate | None:
    if not settings.enable_context_gate:
        return None
    w = settings.context_model_weights
    if not w.exists():
        logger.warning("COCO-веса %s не найдены — контекстный гейт отключён", w)
        return None
    return SceneContextGate(
        weights_path=w,
        device=settings.device,
        use_fp16=settings.use_fp16,
        imgsz=settings.context_imgsz,
        stride=settings.context_stride,
        enable_vehicle_mosaic=settings.enable_vehicle_mosaic,
        enable_person_head_fallback=settings.enable_person_head_fallback,
    )


def cmd_process(args: argparse.Namespace) -> int:
    """Автономная обработка видеофайла / камеры / папки с генерацией видео До/После."""
    detector = build_detector(args.backend, args.weights)
    detector.load()
    ctx_gate = build_context_gate() if not args.no_context else None
    if ctx_gate is not None:
        ctx_gate.load()
    src = VideoSource(args.input, loop=False)
    src.open()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    targets = {c.strip() for c in args.targets.split(",") if c.strip()}
    pipeline = AnonymizationPipeline(
        detector=detector,
        policy=PolicyConfig(method=args.method, strength=args.strength, target_objects=targets),
        conf_threshold=settings.conf_threshold,
        iou_threshold=settings.iou_threshold,
        enable_tracking=not args.no_tracking,
        anti_flicker_hold_frames=settings.anti_flicker_hold_frames,
        lookahead_frames=args.lookahead,
        min_track_hits=settings.min_track_hits,
        context_gate=ctx_gate,
        max_latency_ms=settings.max_inference_latency_ms,
        fail_closed_strict=settings.fail_closed_strict,
    )

    writer: cv2.VideoWriter | None = None
    processed = 0
    latencies: list[float] = []
    objects_total = 0

    def _write_result(res) -> None:
        nonlocal writer, processed, objects_total
        out_img = res.output_frame
        if args.compare and res.raw_frame is not None:
            left = res.raw_frame.copy()
            divider = np.full((out_img.shape[0], 2, 3), (72, 70, 64), dtype=np.uint8)
            out_img = np.hstack([left, divider, out_img])
        if writer is None:
            h, w = out_img.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, src.target_fps, (w, h))
        writer.write(out_img)
        processed += 1
        latencies.append(res.latency_ms)
        objects_total += res.objects_count

    try:
        for frame in src.frames():
            if args.max_frames and processed >= args.max_frames:
                break
            res = pipeline.process_frame(frame, draw_hud=not args.no_hud)
            if not res.buffered:
                _write_result(res)
        for res in pipeline.flush(draw_hud=not args.no_hud):
            if args.max_frames and processed >= args.max_frames:
                break
            _write_result(res)
    finally:
        if writer is not None:
            writer.release()
        src.close()
        if ctx_gate is not None:
            ctx_gate.close()
        detector.close()

    avg_ms = float(np.mean(latencies)) if latencies else 0.0
    print(
        f"[OK] Обработано кадров: {processed}, обнаружено ПДн: {objects_total}, "
        f"средняя задержка: {avg_ms:.2f} ms ({1000.0 / avg_ms:.1f} FPS) -> {out_path}"
    )
    return 0


def _parse_sources(spec: str | None) -> dict[int, tuple[str, str | int | Path]]:
    if not spec:
        real_people = Path("data/demo/real_cctv_people.mp4")
        real_parking = Path("data/demo/real_cctv_parking.mp4")
        if real_people.exists() and real_parking.exists():
            return {
                1: ("CCTV: Прохожие в коридоре", real_people),
                2: ("CCTV: Автомобили и парковка", real_parking),
            }
        demo1 = Path("data/demo/cam1_entrance_kpp.mp4")
        demo2 = Path("data/demo/cam2_parking_gates.mp4")
        if demo1.exists() and demo2.exists():
            return {
                1: ("CAM-01 КПП вход", demo1),
                2: ("CAM-02 Цех 1", demo2),
            }
        test_dir = Path("data/pii_dataset/images/test")
        return {
            1: ("CAM-01 КПП вход", test_dir),
            2: ("CAM-02 Цех 1", test_dir),
        }

    mapping: dict[int, tuple[str, str | int | Path]] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        cid = int(k.strip())
        mapping[cid] = (f"CAM-{cid:02d}", v.strip())
    return mapping


def cmd_serve(args: argparse.Namespace) -> int:
    """Запускает FastAPI WebSocket/MJPEG-сервер с интеграцией в Backend АРМ оператора (РПИ)."""
    detector = build_detector(args.backend, args.weights)
    ctx_gate = build_context_gate() if not args.no_context else None
    sources = _parse_sources(args.sources)
    rpi_client = (
        None
        if args.standalone
        else RpiIngestClient(base_url=settings.rpi_api_url, api_key=settings.ingest_api_key)
    )
    manager = StreamServiceManager(
        detector=detector,
        camera_sources=sources,
        rpi_client=rpi_client,
        snapshot_dir=settings.snapshot_dir,
        public_base_url=f"http://localhost:{args.port}",
        context_gate=ctx_gate,
    )
    app = create_app(manager)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Система автоматической анонимизации ПДн (YOLO26n-PII)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_proc = sub.add_parser("process", help="Обработать видеофайл/папку/камеру в MP4")
    p_proc.add_argument("--input", "-i", required=True, help="Путь к видео, папке кадров, индексу камеры или RTSP")
    p_proc.add_argument("--output", "-o", default="output/anonymized_demo.mp4", help="Выходной MP4")
    p_proc.add_argument("--method", default="blur", choices=["blur", "pixelate", "fill"])
    p_proc.add_argument("--strength", type=int, default=6)
    p_proc.add_argument("--targets", default="face,license_plate")
    p_proc.add_argument("--backend", default=None)
    p_proc.add_argument("--weights", default=None)
    p_proc.add_argument("--compare", action="store_true", help="Сохранить видео До | После рядом")
    p_proc.add_argument("--no-tracking", action="store_true")
    p_proc.add_argument("--no-context", action="store_true", help="Отключить COCO контекстный гейт (person/vehicle)")
    p_proc.add_argument("--lookahead", type=int, default=settings.lookahead_frames, help="Глубина Lookahead-буфера (0 = каузальный режим)")
    p_proc.add_argument("--no-hud", action="store_true")
    p_proc.add_argument("--max-frames", type=int, default=0)

    p_srv = sub.add_parser("serve", help="Запустить MJPEG-сервер и интеграцию с АРМ РПИ")
    p_srv.add_argument("--sources", default=None, help="Назначение источников, например '1=data/demo/cam1_entrance_kpp.mp4,2=0'")
    p_srv.add_argument("--host", default=settings.stream_host)
    p_srv.add_argument("--port", type=int, default=settings.stream_port)
    p_srv.add_argument("--backend", default=None)
    p_srv.add_argument("--weights", default=None)
    p_srv.add_argument("--no-context", action="store_true", help="Отключить COCO контекстный гейт (person/vehicle)")
    p_srv.add_argument("--standalone", action="store_true", help="Запуск без подключения к Backend РПИ")

    args = parser.parse_args()
    if args.command == "process":
        return cmd_process(args)
    return cmd_serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
