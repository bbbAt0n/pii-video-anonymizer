"""Шаг 2: Дообучение YOLO26s-PII (imgsz=960) с аугментациями ночи/слабого света и motion-blur.

Что делает скрипт:
  1. Обучает YOLO26s (weights/yolo26s.pt) на едином датасете data/pii_dataset/dataset.yaml
     при imgsz=960 с усиленными CCTV-аугментациями:
     - сильное направленное смазывание движения (MotionBlur 5..17 px)
     - ночное затемнение и нелинейные тени (RandomBrightnessContrast до -55%, RandomGamma)
     - высокочувствительный шум матрицы ночью (ISONoise), сдвиг цветовой температуры (ColorJitter)
     - артефакты видеосжатия HLS/RTSP (ImageCompression) и Ч/Б ИК-режим (ToGray)
  2. Сохраняет лучшие веса в weights/yolo26s_pii_best.pt (не трогая fallback weights/yolo26n_pii_best.pt!).
  3. Проводит честную оценку на отложенной тестовой выборке test (406 кадров) при imgsz=960 и 1280,
     а также замеряет инференс FP16 на Full HD 1080p и сохраняет сводку в benchmarks/training/yolo26s_night_summary.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_YAML = PROJECT_ROOT / "data" / "pii_dataset" / "dataset.yaml"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
RUNS_DIR = PROJECT_ROOT / "runs" / "step2_yolo26s"
BENCH_DIR = PROJECT_ROOT / "benchmarks" / "training"


def build_night_motion_augmentations() -> list[A.BasicTransform]:
    """Физически реалистичные аугментации для ночного CCTV и быстрого движения машин."""
    return [
        A.MotionBlur(blur_limit=(5, 17), allow_shifted=False, p=0.35),
        A.RandomBrightnessContrast(
            brightness_limit=(-0.55, 0.20),
            contrast_limit=(-0.30, 0.35),
            p=0.55,
        ),
        A.RandomGamma(gamma_limit=(55, 160), p=0.40),
        A.ISONoise(color_shift=(0.01, 0.06), intensity=(0.15, 0.55), p=0.35),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.35, hue=0.04, p=0.25),
        A.ImageCompression(quality_range=(35, 85), p=0.25),
        A.ToGray(p=0.10),
    ]


def eval_on_test(weights_path: Path, imgsz: int, batch: int, workers: int, run_tag: str) -> dict[str, Any]:
    model = YOLO(str(weights_path))
    val_res = model.val(
        data=str(DATASET_YAML),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=workers,
        project=str(RUNS_DIR),
        name=run_tag,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    p_all = float(val_res.box.mp)
    r_all = float(val_res.box.mr)
    f1_all = (2 * p_all * r_all / (p_all + r_all)) if (p_all + r_all) > 0 else 0.0

    per_class: dict[str, Any] = {}
    for cid, cname in val_res.names.items():
        pc, rc, ap50c, apc = val_res.box.class_result(cid)
        f1c = (2 * pc * rc / (pc + rc)) if (pc + rc) > 0 else 0.0
        per_class[cname] = {
            "precision": round(float(pc), 4),
            "recall": round(float(rc), 4),
            "f1": round(float(f1c), 4),
            "map50": round(float(ap50c), 4),
            "map50_95": round(float(apc), 4),
        }

    # Бенчмарк реальной скорости на 1080p кадре (FP16 CUDA)
    frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
    for _ in range(5):
        model.predict(frame, imgsz=imgsz, device="cuda:0", quantize=16, rect=False, verbose=False)
    torch.cuda.synchronize()
    ts = []
    for _ in range(40):
        t0 = time.perf_counter()
        model.predict(frame, imgsz=imgsz, device="cuda:0", quantize=16, rect=False, verbose=False)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)

    return {
        "imgsz": imgsz,
        "overall": {
            "precision": round(p_all, 4),
            "recall": round(r_all, 4),
            "f1": round(f1_all, 4),
            "map50": round(float(val_res.box.map50), 4),
            "map50_95": round(float(val_res.box.map), 4),
        },
        "per_class": per_class,
        "speed_1080p_fp16": {
            "mean_ms": round(float(np.mean(ts)), 2),
            "p95_ms": round(float(np.percentile(ts, 95)), 2),
            "fps": round(1000.0 / float(np.mean(ts)), 1),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO26s-PII (imgsz=960, night + motion-blur)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base", type=Path, default=WEIGHTS_DIR / "yolo26s.pt")
    parser.add_argument("--name", type=str, default="yolo26s_pii_960_night")
    args = parser.parse_args()

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"{'=' * 72}")
    print(f"  STEP 2: FINE-TUNING {args.name} | base={args.base.name} | imgsz={args.imgsz} | batch={args.batch}")
    print(f"{'=' * 72}")

    t_start = time.perf_counter()
    model = YOLO(str(args.base))
    custom_augs = build_night_motion_augmentations()

    model.train(
        data=str(DATASET_YAML),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        device=0,
        workers=args.workers,
        amp=True,
        cos_lr=True,
        seed=args.seed,
        deterministic=True,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=True,
        # Кастомные ночные/motion-blur аугментации Albumentations
        augmentations=custom_augs,
        # Геометрия, перепады освещения и перекрытия для уличного CCTV
        hsv_h=0.015,
        hsv_s=0.60,
        hsv_v=0.50,
        degrees=8.0,
        translate=0.10,
        scale=0.55,
        fliplr=0.50,
        mosaic=0.85,
        close_mosaic=10,
        erasing=0.20,
        plots=True,
        verbose=True,
    )

    train_sec = time.perf_counter() - t_start
    run_dir = RUNS_DIR / args.name
    best_src = run_dir / "weights" / "best.pt"
    best_dst = WEIGHTS_DIR / "yolo26s_pii_best.pt"
    shutil.copy2(best_src, best_dst)
    print(f"\n[OK] Веса сохранены: {best_dst} ({best_dst.stat().st_size / 1e6:.2f} MB) за {train_sec / 60:.1f} мин")

    csv_src = run_dir / "results.csv"
    if csv_src.exists():
        shutil.copy2(csv_src, BENCH_DIR / f"{args.name}_results.csv")

    print("\n--- Оценка YOLO26s-PII на отложенном TEST (imgsz=960 и imgsz=1280) ---")
    eval_960 = eval_on_test(best_dst, imgsz=960, batch=args.batch, workers=args.workers, run_tag=f"{args.name}_test_960")
    eval_1280 = eval_on_test(best_dst, imgsz=1280, batch=max(4, args.batch // 2), workers=args.workers, run_tag=f"{args.name}_test_1280")

    summary = {
        "run_name": args.name,
        "base_weights": args.base.name,
        "best_weights": str(best_dst.relative_to(PROJECT_ROOT)),
        "weights_size_mb": round(best_dst.stat().st_size / 1e6, 2),
        "train_imgsz": args.imgsz,
        "epochs": args.epochs,
        "train_duration_sec": round(train_sec, 1),
        "train_duration_min": round(train_sec / 60.0, 2),
        "augmentations": [t.__class__.__name__ for t in custom_augs],
        "test_960": eval_960,
        "test_1280": eval_1280,
    }
    out_json = BENCH_DIR / "yolo26s_night_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Сводка сохранена в {out_json}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
