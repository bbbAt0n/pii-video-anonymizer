"""Опциональный сегментационный open-vocabulary детектор YOLOE-26m-seg (CP-4)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Iterable

import cv2
import numpy as np
import torch
from ultralytics import YOLOE

from src.detectors.base import ActionType, BaseDetector, Detection


PROMPT_TO_CLASS = [
    ("human face", "face"),
    ("license plate", "license_plate"),
]


class YoloeSegDetector(BaseDetector):
    """Open-vocabulary детектор с пиксельными масками сегментации (YOLOE-26m-seg)."""

    def __init__(
        self,
        weights_path: str | Path = r"weights/yoloe-26m-seg.pt",
        device: str = "cuda:0",
        use_fp16: bool = True,
        imgsz: int = 640,
        prompts: list[tuple[str, str]] | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.use_fp16 = bool(use_fp16 and self.device.startswith("cuda"))
        self.imgsz = imgsz
        self.prompts = prompts or PROMPT_TO_CLASS
        self.name = "yoloe-26m-seg"
        self.backend = f"pytorch-open-vocab ({self.device})"
        self._model: YOLOE | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Веса YOLOE-26m-seg не найдены: {self.weights_path}")
        model = YOLOE(str(self.weights_path))
        prompt_texts = [p[0] for p in self.prompts]
        model.set_classes(prompt_texts, model.get_text_pe(prompt_texts))
        self._model = model
        if self.device.startswith("cuda"):
            import torchvision
            b = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], device=self.device)
            s = torch.tensor([0.9, 0.8], device=self.device)
            torchvision.ops.nms(b, s, 0.5)
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.predict(dummy, conf=0.45, iou=0.5)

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
            raise RuntimeError("Детектор YoloeSegDetector не инициализирован (вызовите load())")

        allowed = set(target_classes) if target_classes is not None else None
        kwargs: dict = {
            "imgsz": self.imgsz,
            "conf": conf,
            "iou": iou,
            "device": self.device,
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

        fh, fw = frame.shape[:2]
        xyxy = res.boxes.xyxy.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()

        raw_masks = None
        if res.masks is not None and res.masks.data is not None:
            raw_masks = res.masks.data.cpu().numpy()

        detections: list[Detection] = []
        for idx, (box, cid_f, score) in enumerate(zip(xyxy, clss, confs)):
            cid = int(cid_f)
            code = self.prompts[cid][1] if 0 <= cid < len(self.prompts) else str(cid)
            if allowed is not None and code not in allowed:
                continue

            mask_bin: np.ndarray | None = None
            if raw_masks is not None and idx < len(raw_masks):
                m = raw_masks[idx]
                if m.shape != (fh, fw):
                    m = cv2.resize(m.astype(np.float32), (fw, fh), interpolation=cv2.INTER_NEAREST)
                mask_bin = m > 0.5

            det = Detection(
                bbox=(int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))),
                class_id=cid,
                class_code=code,
                confidence=float(score),
                mask=mask_bin,
                action=ActionType.ANONYMIZE,
            ).clipped(fw, fh)
            if det.area > 0:
                detections.append(det)
        return detections

    def close(self) -> None:
        self._model = None
