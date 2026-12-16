"""Модуль проверки ML-окружения, GPU CUDA и базовых весов YOLO26 / YOLOv8 / YOLOE-26."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"
LOCAL_YOLOE_PATH = Path(r"weights/yoloe-26m-seg.pt")


def print_section(title: str) -> None:
    print(f"\n{'=' * 60}\n  {title}\n{'=' * 60}")


def ensure_base_weight(filename: str) -> Path:
    """Загружает базовые веса Ultralytics в папку weights/ при отсутствии."""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    target = WEIGHTS_DIR / filename
    if target.exists():
        print(f"[OK] Веса уже на месте: {target} ({target.stat().st_size / 1e6:.1f} MB)")
        return target

    print(f"[DL] Загрузка {filename}...")
    model = YOLO(filename)
    downloaded = Path(model.ckpt_path)
    if downloaded.exists() and downloaded.resolve() != target.resolve():
        shutil.move(str(downloaded), str(target))
    print(f"[OK] Сохранено в: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def smoke_test_yolo(weight_path: Path, device: str, use_fp16: bool) -> float:
    """Прогоняет прогрев + тестовый инференс на кадре 640x640, возвращает latency (ms)."""
    model = YOLO(str(weight_path))
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)

    # Warmup
    model.predict(dummy, device=device, half=use_fp16, verbose=False)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    runs = 10
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(dummy, device=device, half=use_fp16, verbose=False)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    avg_ms = (time.perf_counter() - t0) * 1000.0 / runs
    print(f"[OK] {weight_path.name:20s} -> avg inference: {avg_ms:6.2f} ms ({1000.0 / avg_ms:6.1f} FPS)")
    return avg_ms


def smoke_test_yoloe(weight_path: Path, device: str, use_fp16: bool) -> None:
    """Проверяет open-vocabulary модель YOLOE-26m-seg с текстовыми промптами ПДн."""
    if not weight_path.exists():
        print(f"[WARN] Локальная YOLOE-26m-seg не найдена по пути: {weight_path}")
        return

    from ultralytics import YOLOE

    model = YOLOE(str(weight_path))
    classes = ["human face", "license plate"]
    model.set_classes(classes, model.get_text_pe(classes))
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)

    # Warmup
    model.predict(dummy, device=device, half=use_fp16, verbose=False)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    runs = 5
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(dummy, device=device, half=use_fp16, verbose=False)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    avg_ms = (time.perf_counter() - t0) * 1000.0 / runs
    print(f"[OK] {weight_path.name:20s} -> avg inference (open-vocab): {avg_ms:6.2f} ms ({1000.0 / avg_ms:6.1f} FPS)")


def main() -> int:
    print_section("1. Системная информация и CUDA")
    print(f"Python:      {sys.version.split()[0]}")
    print(f"PyTorch:     {torch.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"OpenCV:      {cv2.__version__}")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA ready:  {cuda_ok}")

    device = "cuda:0" if cuda_ok else "cpu"
    use_fp16 = cuda_ok
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        print(f"GPU:         {props.name} ({props.total_memory / (1024**3):.1f} GB VRAM)")

    print_section("2. Проверка дополнительных пакетов")
    for pkg in ("fastapi", "uvicorn", "httpx", "lap", "onnx", "onnxruntime", "seaborn", "docx", "pytest"):
        try:
            __import__(pkg)
            print(f"[OK] import {pkg}")
        except ImportError as exc:
            print(f"[FAIL] import {pkg}: {exc}")
            return 1

    print_section("3. Базовые веса и Smoke-тест инференса (FP16 GPU)")
    w_yolo26 = ensure_base_weight("yolo26n.pt")
    w_yolov8 = ensure_base_weight("yolov8n.pt")

    smoke_test_yolo(w_yolo26, device, use_fp16)
    smoke_test_yolo(w_yolov8, device, use_fp16)
    smoke_test_yoloe(LOCAL_YOLOE_PATH, device, use_fp16)

    print_section("CP-0 Проверка успешно завершена")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
