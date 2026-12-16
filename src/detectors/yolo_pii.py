"""Быстрый детектор персональных данных YOLO26n-PII / YOLOv8n-PII (PyTorch & ONNX)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Iterable

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.detectors.base import ActionType, BaseDetector, Detection


CLASS_ID_TO_CODE = {
    0: "face",
    1: "license_plate",
}


class YoloPiiDetector(BaseDetector):
    """Детектор ПДн (лица и госномера) на базе дообученных весов .pt или .onnx."""

    def __init__(
        self,
        weights_path: str | Path = "weights/yolo26n_pii_best.pt",
        device: str = "cuda:0",
        use_fp16: bool = True,
        imgsz: int = 1280,
        name: str = "yolo26n-pii",
    ) -> None:
        self.weights_path = Path(weights_path)
        self.requested_device = device
        self.device = self._resolve_device(device)
        self.is_onnx = self.weights_path.suffix.lower() == ".onnx"
        self.use_fp16 = bool(use_fp16 and not self.is_onnx and self.device.startswith("cuda"))
        # Статический ONNX экспортирован на 640x640, а PyTorch CUDA свободно работает на 1280 для мелких лиц/номеров
        self.imgsz = 640 if self.is_onnx else imgsz
        self.name = name
        self.backend = "onnxruntime" if self.is_onnx else f"pytorch ({self.device})"
        self._model: YOLO | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device.startswith("cuda") and torch.cuda.is_available():
            return device
        return "cpu"

    def load(self) -> None:
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Веса модели не найдены: {self.weights_path}")
        self._model = YOLO(str(self.weights_path), task="detect")
        # Прогрев модели + CUDA NMS ядра torchvision (иначе первый кадр с объектом ждёт ~700 ms)
        if self.device.startswith("cuda"):
            import torchvision
            b = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], device=self.device)
            s = torch.tensor([0.9, 0.8], device=self.device)
            torchvision.ops.nms(b, s, 0.5)
        for shape in ((1080, 1920, 3), (720, 1280, 3)):
            dummy = np.zeros(shape, dtype=np.uint8)
            self.predict(dummy, conf=0.01, iou=0.5)
        if not self.is_onnx:
            self.predict_vehicle_mosaic(np.zeros((720, 1280, 3), dtype=np.uint8), [(100, 100, 300, 260)], conf=0.05)

    def is_ready(self) -> bool:
        return self._model is not None

    def predict(
        self,
        frame: np.ndarray,
        conf: float = 0.35,
        iou: float = 0.50,
        target_classes: Iterable[str] | None = None,
    ) -> list[Detection]:
        if self._model is None:
            raise RuntimeError("Детектор YoloPiiDetector не инициализирован (вызовите load())")

        allowed = set(target_classes) if target_classes is not None else None
        predict_device = "cpu" if self.is_onnx else self.device
        kwargs: dict = {
            "imgsz": self.imgsz,
            "conf": conf,
            "iou": iou,
            "device": predict_device,
            "rect": False,
            "verbose": False,
        }
        if self.use_fp16:
            kwargs["quantize"] = 16
        with self._lock:
            results = self._model.predict(frame, **kwargs)
        if not results:
            return []

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        xyxy = res.boxes.xyxy.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        names = getattr(res, "names", None) or CLASS_ID_TO_CODE

        fh, fw = frame.shape[:2]
        detections: list[Detection] = []
        for box, cid_f, score in zip(xyxy, clss, confs):
            cid = int(cid_f)
            code = CLASS_ID_TO_CODE.get(cid, str(names.get(cid, cid)))
            if allowed is not None and code not in allowed:
                continue
            det = Detection(
                bbox=(int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))),
                class_id=cid,
                class_code=code,
                confidence=float(score),
                mask=None,
                action=ActionType.ANONYMIZE,
            ).clipped(fw, fh)
            if det.area > 0:
                detections.append(det)
        return detections

    def predict_vehicle_mosaic(
        self,
        frame: np.ndarray,
        vehicle_bboxes: Iterable[tuple[int, int, int, int]],
        conf: float = 0.16,
        iou: float = 0.50,
        mosaic_imgsz: int = 640,
        max_vehicles: int = 9,
    ) -> list[Detection]:
        """2-стадийный ROI-зум госномеров: пакует до 9 кропов авто в одну 2x2/3x3 мозаику за 1 проход GPU."""
        if self._model is None or self.is_onnx:
            return []

        fh, fw = frame.shape[:2]
        valid: list[tuple[int, int, int, int, int]] = []
        for (x1, y1, x2, y2) in vehicle_bboxes:
            bw, bh = x2 - x1, y2 - y1
            if bw < 28 or bh < 22:
                continue
            cx1 = max(0, int(x1 - bw * 0.06))
            cy1 = max(0, int(y1 - bh * 0.06))
            cx2 = min(fw, int(x2 + bw * 0.06))
            cy2 = min(fh, int(y2 + bh * 0.06))
            if (cx2 - cx1) >= 20 and (cy2 - cy1) >= 16:
                valid.append((cx1, cy1, cx2, cy2, (cx2 - cx1) * (cy2 - cy1)))
        if not valid:
            return []

        valid.sort(key=lambda t: t[4], reverse=True)
        chunk = valid[:max_vehicles]
        grid = 2 if len(chunk) <= 4 else 3
        cell_sz = mosaic_imgsz // grid
        canvas_sz = cell_sz * grid
        canvas = np.full((canvas_sz, canvas_sz, 3), 114, dtype=np.uint8)

        meta: list[tuple[int, int, int, int, int, int, int, int, float]] = []
        for idx, (cx1, cy1, cx2, cy2, _) in enumerate(chunk):
            r, col = divmod(idx, grid)
            crop = frame[cy1:cy2, cx1:cx2]
            ch, cw = crop.shape[:2]
            if cw <= 0 or ch <= 0:
                continue
            scale = min(cell_sz / cw, cell_sz / ch)
            nw = max(1, int(round(cw * scale)))
            nh = max(1, int(round(ch * scale)))
            resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
            ox = col * cell_sz + (cell_sz - nw) // 2
            oy = r * cell_sz + (cell_sz - nh) // 2
            canvas[oy:oy + nh, ox:ox + nw] = resized
            meta.append((ox, oy, ox + nw, oy + nh, cx1, cy1, cx2, cy2, scale))

        if not meta:
            return []

        kwargs: dict = {
            "imgsz": mosaic_imgsz,
            "conf": conf,
            "iou": iou,
            "classes": [1],  # только license_plate
            "device": self.device,
            "rect": False,
            "verbose": False,
        }
        if self.use_fp16:
            kwargs["quantize"] = 16
        with self._lock:
            results = self._model.predict(canvas, **kwargs)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        res = results[0]
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        detections: list[Detection] = []
        for box, score in zip(xyxy, confs):
            px1, py1, px2, py2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
            for (ox, oy, ox2, oy2, cx1, cy1, cx2, cy2, scale) in meta:
                if ox <= pcx <= ox2 and oy <= pcy <= oy2:
                    bx1 = cx1 + (max(ox, px1) - ox) / scale
                    by1 = cy1 + (max(oy, py1) - oy) / scale
                    bx2 = cx1 + (min(ox2, px2) - ox) / scale
                    by2 = cy1 + (min(oy2, py2) - oy) / scale
                    pw, ph = bx2 - bx1, by2 - by1
                    rel_cy = (0.5 * (by1 + by2) - cy1) / max(1.0, float(cy2 - cy1))
                    # Отсекаем вертикальные полосы/габариты и верхние 24% крыши машины
                    if pw >= 8.0 and ph >= 4.0 and (pw / max(ph, 1.0)) >= 1.15 and rel_cy >= 0.24:
                        det = Detection(
                            bbox=(int(round(bx1)), int(round(by1)), int(round(bx2)), int(round(by2))),
                            class_id=1,
                            class_code="license_plate",
                            confidence=float(score),
                            mask=None,
                            action=ActionType.ANONYMIZE,
                        ).clipped(fw, fh)
                        if det.area > 0:
                            detections.append(det)
                    break
        return detections

    def close(self) -> None:
        self._model = None
