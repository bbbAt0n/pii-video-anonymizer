"""Генератор реалистичных тестовых видеороликов CCTV из отложенной выборки test (люди + транспорт).

Создаёт плавные HD (1280x720, 25 FPS) видеоролики с имитацией движения камеры и смены сцен
в data/demo/, чтобы CV-конвейер, ByteTrack и MJPEG-сервер могли работать «из коробки»
без подключения физической RTSP-камеры.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_IMG_DIR = PROJECT_ROOT / "data" / "pii_dataset" / "images" / "test"
TEST_LBL_DIR = PROJECT_ROOT / "data" / "pii_dataset" / "labels" / "test"
DEMO_DIR = PROJECT_ROOT / "data" / "demo"


def _pick_rich_scenes(target_class: int | None, limit: int = 8) -> list[Path]:
    """Выбирает чёткие кадры из test с нужным классом объектов (0=face, 1=license_plate)."""
    scored: list[tuple[int, Path]] = []
    for img_path in sorted(TEST_IMG_DIR.glob("*.jpg")):
        lbl_path = TEST_LBL_DIR / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        lines = [ln.strip().split() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        classes = [int(float(p[0])) for p in lines]
        if target_class is not None and target_class not in classes:
            continue
        # Предпочитаем сцены с 2..8 объектами среднего/крупного размера
        count = len(classes)
        if 1 <= count <= 10:
            scored.append((count, img_path))
    # Берём равномерно распределённую подборку
    if not scored:
        return []
    step = max(1, len(scored) // limit)
    picked = [p for _, p in scored[::step][:limit]]
    return picked


def _render_pan_video(
    image_paths: list[Path],
    out_path: Path,
    cam_label: str,
    width: int = 1280,
    height: int = 720,
    fps: int = 25,
    sec_per_scene: float = 2.4,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Не удалось создать видеофайл: {out_path}")

    frames_per_scene = int(round(sec_per_scene * fps))
    frame_global = 0

    try:
        for scene_idx, img_path in enumerate(image_paths):
            img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            ih, iw = img.shape[:2]
            # Масштабируем чуть крупнее целевого окна (1.15x), чтобы делать плавное панорамирование
            base_scale = max(width / iw, height / ih) * 1.14
            sw, sh = max(width + 40, int(iw * base_scale)), max(height + 40, int(ih * base_scale))
            scaled = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_LINEAR)

            max_dx = sw - width
            max_dy = sh - height
            direction = 1 if scene_idx % 2 == 0 else -1

            for f in range(frames_per_scene):
                alpha = f / max(1, frames_per_scene - 1)
                if direction < 0:
                    alpha = 1.0 - alpha
                ox = int(alpha * max_dx)
                oy = int((0.5 + 0.35 * np.sin(alpha * np.pi)) * max_dy)
                crop = scaled[oy : oy + height, ox : ox + width].copy()

                # Лёгкая CCTV-телеметрия в углу (сырой поток до анонимизации)
                ts_sec = frame_global / fps
                mm, ss = divmod(int(ts_sec), 60)
                stamp = f"{cam_label} | RAW FEED | 00:{mm:02d}:{ss:02d}"
                cv2.rectangle(crop, (12, height - 38), (340, height - 10), (15, 18, 22), -1)
                cv2.putText(crop, stamp, (20, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (215, 220, 225), 1, cv2.LINE_AA)

                writer.write(crop)
                frame_global += 1
    finally:
        writer.release()

    return out_path


def ensure_demo_videos(force: bool = False) -> tuple[Path, Path]:
    cam1 = DEMO_DIR / "cam1_entrance_kpp.mp4"
    cam2 = DEMO_DIR / "cam2_parking_gates.mp4"
    if not force and cam1.exists() and cam2.exists():
        return cam1, cam2

    face_scenes = _pick_rich_scenes(target_class=0, limit=6)
    plate_scenes = _pick_rich_scenes(target_class=1, limit=6)
    # Смешиваем лица и номера, чтобы на каждой камере встречались оба класса ПДн
    cam1_scenes = [x for pair in zip(face_scenes[:4], plate_scenes[:2] + face_scenes[4:6]) for x in pair]
    cam2_scenes = [x for pair in zip(plate_scenes[:4], face_scenes[:2] + plate_scenes[4:6]) for x in pair]

    _render_pan_video(cam1_scenes, cam1, cam_label="CAM-01 KPP")
    _render_pan_video(cam2_scenes, cam2, cam_label="CAM-02 CEH-1")
    return cam1, cam2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    c1, c2 = ensure_demo_videos(force=args.force)
    print(f"[OK] Демо-видео готовы:\n  - {c1} ({c1.stat().st_size / 1e6:.2f} MB)\n  - {c2} ({c2.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
