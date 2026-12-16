"""Сбор разнообразных реальных 1080p CCTV-кадров для Teacher-Student дистилляции YOLO26s-PII v2.

Берёт кадры:
  1. Параллельно с 5 живых уличных камер (Venice Beach, Dublin Temple Bar, Kensington,
     Невский проспект СПб, перекрёсток DelDOT) с фильтрацией почти одинаковых кадров.
  2. Из локальных CCTV-роликов (real_cctv_people.mp4, real_cctv_parking.mp4 и записанных
     live-фрагментов) с разрежением (каждый N-й кадр) для максимального разнообразия.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.capture import _resolve_media_info

OUT_DIR = PROJECT_ROOT / "data" / "cctv_harvest" / "raw_frames"

LIVE_SOURCES = {
    "venice": "https://www.youtube.com/watch?v=EO_1LWqsCNE",
    "dublin": "https://www.youtube.com/watch?v=3nyPER2kzqk",
    "kensington": "https://www.youtube.com/watch?v=Ik2-31u5fow",
    "nevskiy": "https://www.youtube.com/watch?v=w_Dg2vC0tUE",
    "deldot": "https://video.deldot.gov/live/NCAM201.stream/playlist.m3u8",
}

LOCAL_CLIPS = {
    "cctv_people": PROJECT_ROOT / "data" / "demo" / "real_cctv_people.mp4",
    "cctv_parking": PROJECT_ROOT / "data" / "demo" / "real_cctv_parking.mp4",
    "clip_nevskiy": Path(r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\scratch\stability_eval\nevskiy_raw.mp4"),
    "clip_kensington": Path(r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\scratch\stability_eval\kensington_raw.mp4"),
    "clip_venice": Path(r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\scratch\stability_eval\venice_raw.mp4"),
    "clip_dublin": Path(r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\scratch\stability_eval\dublin_raw.mp4"),
}


def frame_diff_score(prev_small: np.ndarray | None, frame: np.ndarray) -> tuple[float, np.ndarray]:
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if prev_small is None:
        return 999.0, gray
    diff = float(np.mean(cv2.absdiff(prev_small, gray)))
    return diff, gray


def harvest_live(name: str, url: str, target_frames: int = 110, max_sec: float = 95.0) -> tuple[str, int]:
    saved = 0
    t0 = time.monotonic()
    try:
        resolved, _, _ = _resolve_media_info(url)
    except Exception as exc:
        print(f"[WARN] {name}: resolve failed: {exc}")
        return name, 0

    cap = cv2.VideoCapture(resolved, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print(f"[WARN] {name}: VideoCapture open failed")
        return name, 0

    prev_small = None
    last_save_ts = 0.0
    read_idx = 0
    try:
        while saved < target_frames and (time.monotonic() - t0) < max_sec:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.15)
                continue
            read_idx += 1
            now = time.monotonic()
            # Keep ~1 frame per 0.65s or every ~20 decoded frames, ensuring visual change
            if (now - last_save_ts) < 0.55 and (read_idx % 18 != 0):
                continue
            diff, gray = frame_diff_score(prev_small, frame)
            if diff < 1.6 and saved > 0:
                continue
            # Ensure max 1920x1080
            h, w = frame.shape[:2]
            if w > 1920:
                scale = 1920.0 / w
                frame = cv2.resize(frame, (1920, int(round(h * scale))), interpolation=cv2.INTER_AREA)
            out_path = OUT_DIR / f"live_{name}_{saved:04d}.jpg"
            cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
            prev_small = gray
            last_save_ts = now
            saved += 1
    finally:
        cap.release()
    print(f"[OK] live_{name}: saved {saved} frames in {time.monotonic() - t0:.1f}s")
    return name, saved


def harvest_local(name: str, path: Path, step: int = 12, max_frames: int = 45) -> tuple[str, int]:
    if not path.exists():
        print(f"[SKIP] {name}: missing {path}")
        return name, 0
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return name, 0
    saved = 0
    idx = 0
    prev_small = None
    try:
        while saved < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            idx += 1
            if (idx - 1) % step != 0:
                continue
            diff, gray = frame_diff_score(prev_small, frame)
            if diff < 1.2 and saved > 0:
                continue
            out_path = OUT_DIR / f"loc_{name}_{saved:04d}.jpg"
            cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
            prev_small = gray
            saved += 1
    finally:
        cap.release()
    print(f"[OK] loc_{name}: saved {saved} frames")
    return name, saved


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Clean old harvest if re-running
    for old in OUT_DIR.glob("*.jpg"):
        old.unlink()

    stats: dict[str, int] = {}
    for name, path in LOCAL_CLIPS.items():
        k, n = harvest_local(name, path, step=12, max_frames=40)
        stats[f"loc_{k}"] = n

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(LIVE_SOURCES)) as ex:
        futs = [ex.submit(harvest_live, name, url, 110, 95.0) for name, url in LIVE_SOURCES.items()]
        for fut in concurrent.futures.as_completed(futs):
            k, n = fut.result()
            stats[f"live_{k}"] = n

    total = sum(stats.values())
    meta_path = OUT_DIR.parent / "harvest_summary.json"
    meta_path.write_text(json.dumps({"total": total, "sources": stats}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Harvested {total} unique CCTV frames -> {OUT_DIR}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
