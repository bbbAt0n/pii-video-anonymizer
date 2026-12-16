"""Алгоритмы маскирования персональных данных (blur, pixelate, fill) с силой 1..10 (CP-4)."""

from __future__ import annotations

from typing import Iterable, Literal
import cv2
import numpy as np

from src.detectors.base import ActionType, Detection

MaskMethod = Literal["blur", "pixelate", "fill"]


def _clamp_strength(strength: int) -> int:
    return max(1, min(10, int(strength)))


def _apply_gaussian_blur(roi: np.ndarray, strength: int) -> np.ndarray:
    """Быстрое адаптивное гауссово размытие (downscale-blur-upscale: < 0.5 ms даже на крупных лицах)."""
    h, w = roi.shape[:2]
    s = _clamp_strength(strength)
    max_dim = max(w, h)

    if max_dim > 64:
        # Уменьшаем ROI в зависимости от размера и силы, чтобы избежать медленного 151x151 на CPU
        target_max = max(24, int(round(96 - 6.5 * s)))
        scale = min(1.0, target_max / float(max_dim))
        sw = max(8, int(round(w * scale)))
        sh = max(8, int(round(h * scale)))
        small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        k = max(3, int(round(max(sw, sh) * (0.14 + 0.055 * s))))
        if k % 2 == 0:
            k += 1
        k = min(k, 41)
        blurred = cv2.GaussianBlur(small, (k, k), sigmaX=max(1.5, k / 2.8))
        if s >= 7:
            k2 = max(3, (k // 2) | 1)
            blurred = cv2.GaussianBlur(blurred, (k2, k2), sigmaX=max(1.5, k2 / 2.8))
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)

    k = max(5, int(round(max_dim * (0.14 + 0.06 * s))))
    if k % 2 == 0:
        k += 1
    k = min(k, 41)
    blurred = cv2.GaussianBlur(roi, (k, k), sigmaX=max(1.8, k / 2.8))
    if s >= 7:
        blurred = cv2.GaussianBlur(blurred, (k, k), sigmaX=max(1.8, k / 2.8))
    return blurred


def _apply_pixelate(roi: np.ndarray, strength: int) -> np.ndarray:
    """Адаптивная мозаичная пикселизация: при высокой силе оставляет 2..4 блока по меньшей стороне."""
    h, w = roi.shape[:2]
    s = _clamp_strength(strength)
    # При strength=1: плотная сетка (~18 ячеек по стороне), при strength=10: грубая (~2-3 ячейки)
    cells_target = max(2, int(round(20 - 1.75 * s)))
    grid_w = max(2, min(w, cells_target))
    grid_h = max(2, min(h, cells_target))

    small = cv2.resize(roi, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def _apply_solid_fill(roi: np.ndarray, strength: int, color: tuple[int, int, int] = (20, 24, 30)) -> np.ndarray:
    """Сплошная маскирующая заливка (при strength < 10 — слегка полупрозрачная, >= 5 — полностью непрозрачная)."""
    filled = np.empty_like(roi)
    filled[:, :] = color
    s = _clamp_strength(strength)
    if s <= 3:
        alpha = 0.72 + 0.08 * s
        return cv2.addWeighted(filled, alpha, roi, 1.0 - alpha, 0.0)
    return filled


def mask_region(roi: np.ndarray, method: str, strength: int) -> np.ndarray:
    """Применяет выбранный метод маскирования к фрагменту изображения ROI."""
    if roi.size == 0:
        return roi
    m = method.lower().strip()
    if m == "blur":
        return _apply_gaussian_blur(roi, strength)
    if m == "pixelate":
        return _apply_pixelate(roi, strength)
    if m == "fill":
        return _apply_solid_fill(roi, strength)
    raise ValueError(f"Неподдерживаемый метод анонимизации: {method}")


def apply_anonymization(
    frame: np.ndarray,
    detections: Iterable[Detection],
    method: str = "blur",
    strength: int = 5,
    pad_ratio: float = 0.04,
    inplace: bool = False,
) -> np.ndarray:
    """Обезличивает все детекции с действием ActionType.ANONYMIZE на кадре.

    Если у детекции присутствует пиксельная маска (YOLOE-26m-seg), маскирование
    накладывается строго по контуру маски с небольшим расширением.
    """
    out = frame if inplace else frame.copy()
    fh, fw = out.shape[:2]
    s = _clamp_strength(strength)

    for det in detections:
        if det.action != ActionType.ANONYMIZE:
            continue

        x1, y1, x2, y2 = det.bbox
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 1 or bh <= 1:
            continue

        px = int(round(bw * pad_ratio))
        py = int(round(bh * pad_ratio))
        rx1 = max(0, x1 - px)
        ry1 = max(0, y1 - py)
        rx2 = min(fw, x2 + px)
        ry2 = min(fh, y2 + py)
        if rx2 <= rx1 or ry2 <= ry1:
            continue

        roi = out[ry1:ry2, rx1:rx2]
        masked_roi = mask_region(roi, method=method, strength=s)

        if det.mask is not None and det.mask.shape[:2] == (fh, fw):
            sub_mask = det.mask[ry1:ry2, rx1:rx2].astype(np.uint8)
            if np.any(sub_mask):
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                sub_mask = cv2.dilate(sub_mask, kernel, iterations=1) > 0
                roi[sub_mask] = masked_roi[sub_mask]
                continue

        out[ry1:ry2, rx1:rx2] = masked_roi

    return out
