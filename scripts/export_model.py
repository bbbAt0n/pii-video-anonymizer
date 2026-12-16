"""Экспорт дообученных моделей YOLO26n-PII и YOLOv8n-PII в формат ONNX и проверка паритета с PyTorch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"
TEST_IMG_DIR = PROJECT_ROOT / "data" / "pii_dataset" / "images" / "test"
EXPORT_META_PATH = PROJECT_ROOT / "benchmarks" / "onnx_export_summary.json"


def export_to_onnx(pt_path: Path, imgsz: int = 640, simplify: bool = True) -> dict:
    """Экспортирует .pt веса в ONNX и проверяет валидность графа и паритет детекций."""
    if not pt_path.exists():
        raise FileNotFoundError(f"Веса не найдены: {pt_path}")

    model = YOLO(str(pt_path))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            simplify=simplify,
            opset=17,
            dynamic=False,
        )
    )
    target_onnx = pt_path.with_suffix(".onnx")
    if exported.resolve() != target_onnx.resolve():
        exported.replace(target_onnx)

    onnx_model = onnx.load(str(target_onnx))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(target_onnx), providers=["CPUExecutionProvider"])
    in_meta = session.get_inputs()[0]
    out_meta = session.get_outputs()[0]

    # Проверка паритета на реальном тестовом кадре через Ultralytics ONNX backend и PyTorch
    sample_imgs = sorted(TEST_IMG_DIR.glob("*.jpg"))[:3]
    pt_model = YOLO(str(pt_path))
    ort_yolo = YOLO(str(target_onnx), task="detect")

    max_count_diff = 0
    mean_iou_parity = []
    for img_path in sample_imgs:
        img = cv2.imread(str(img_path))
        r_pt = pt_model.predict(img, imgsz=imgsz, conf=0.35, verbose=False)[0]
        r_ort = ort_yolo.predict(img, imgsz=imgsz, conf=0.35, verbose=False)[0]
        pt_boxes = r_pt.boxes.xyxy.cpu().numpy() if r_pt.boxes is not None else np.empty((0, 4))
        ort_boxes = r_ort.boxes.xyxy.cpu().numpy() if r_ort.boxes is not None else np.empty((0, 4))
        max_count_diff = max(max_count_diff, abs(len(pt_boxes) - len(ort_boxes)))
        if len(pt_boxes) > 0 and len(ort_boxes) > 0:
            # Считаем средний max IoU между ближайшими боксами
            ious = []
            for b in pt_boxes:
                ix1 = np.maximum(b[0], ort_boxes[:, 0])
                iy1 = np.maximum(b[1], ort_boxes[:, 1])
                ix2 = np.minimum(b[2], ort_boxes[:, 2])
                iy2 = np.minimum(b[3], ort_boxes[:, 3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                area_b = (b[2] - b[0]) * (b[3] - b[1])
                area_o = (ort_boxes[:, 2] - ort_boxes[:, 0]) * (ort_boxes[:, 3] - ort_boxes[:, 1])
                union = np.maximum(1e-6, area_b + area_o - inter)
                ious.append(float(np.max(inter / union)))
            mean_iou_parity.append(float(np.mean(ious)))

    return {
        "pt_path": str(pt_path.relative_to(PROJECT_ROOT)),
        "onnx_path": str(target_onnx.relative_to(PROJECT_ROOT)),
        "pt_size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2),
        "onnx_size_mb": round(target_onnx.stat().st_size / (1024 * 1024), 2),
        "input_name": in_meta.name,
        "input_shape": in_meta.shape,
        "output_name": out_meta.name,
        "output_shape": out_meta.shape,
        "max_count_diff_on_samples": max_count_diff,
        "mean_box_iou_parity": round(float(np.mean(mean_iou_parity)) if mean_iou_parity else 1.0, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    results = {}
    for name in ("yolo26n_pii_best.pt", "yolov8n_pii_best.pt"):
        pt_file = WEIGHTS_DIR / name
        if pt_file.exists():
            print(f"[EXPORT] Конвертация {pt_file.name} -> ONNX (imgsz={args.imgsz})...")
            info = export_to_onnx(pt_file, imgsz=args.imgsz)
            results[pt_file.stem] = info
            print(
                f"  -> {info['onnx_path']} ({info['onnx_size_mb']} MB), "
                f"out={info['output_shape']}, IoU-паритет={info['mean_box_iou_parity']}"
            )

    EXPORT_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXPORT_META_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Сводка экспорта сохранена: {EXPORT_META_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
