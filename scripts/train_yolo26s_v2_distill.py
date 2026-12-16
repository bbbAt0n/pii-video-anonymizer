"""Этап 3 (Вариант А): Дообучение собственной модели YOLO26s-PII v2 (Teacher-Student CCTV Distillation).

Стартует с наших весов weights/yolo26s_pii_best.pt (v1, night+blur) и дообучает модель на
расширенном датасете data/pii_dataset_v2/dataset.yaml (базовый датасет + реальные уличные CCTV,
толпы CrowdHuman/WIDER-FACE, российские дорожные камеры и 2-stage кропы машин), размеченном
офлайн Teacher-ансамблем.

Сохраняет:
  - weights/yolo26s_pii_v1_night.pt (резервная копия v1, если ещё не создана)
  - weights/yolo26s_pii_v2_best.pt (лучшие веса v2)
  - benchmarks/training/yolo26s_pii_v2_distill_results.csv (кривые обучения для 3D-визуализации)
  - benchmarks/training/yolo26s_v2_distill_summary.json (метрики на Clean Test + Night/Blur Test + FPS)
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
V2_DATASET_YAML = PROJECT_ROOT / "data" / "pii_dataset_v2" / "dataset.yaml"
ORIG_TEST_YAML = PROJECT_ROOT / "data" / "pii_dataset" / "dataset.yaml"
NIGHT_TEST_YAML = Path(
    r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\scratch\night_test_ds\dataset.yaml"
)
WEIGHTS_DIR = PROJECT_ROOT / "weights"
RUNS_DIR = PROJECT_ROOT / "runs" / "step3_yolo26s_v2"
BENCH_DIR = PROJECT_ROOT / "benchmarks" / "training"


def build_cctv_distill_augmentations() -> list[A.BasicTransform]:
    """Аугментации для уличного CCTV: ночь, смазывание, шум матрицы, сжатие HLS."""
    return [
        A.MotionBlur(blur_limit=(3, 15), allow_shifted=False, p=0.30),
        A.RandomBrightnessContrast(
            brightness_limit=(-0.50, 0.20),
            contrast_limit=(-0.28, 0.32),
            p=0.50,
        ),
        A.RandomGamma(gamma_limit=(58, 155), p=0.35),
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.12, 0.50), p=0.30),
        A.ColorJitter(brightness=0.14, contrast=0.14, saturation=0.35, hue=0.05, p=0.25),
        A.ImageCompression(quality_range=(35, 88), p=0.25),
        A.ToGray(p=0.08),
    ]


def eval_split(weights_path: Path, data_yaml: Path, split: str, imgsz: int, batch: int, workers: int, run_tag: str) -> dict[str, Any]:
    model = YOLO(str(weights_path))
    val_res = model.val(
        data=str(data_yaml),
        split=split,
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
    }


def benchmark_speed(weights_path: Path, imgsz: int) -> dict[str, float]:
    model = YOLO(str(weights_path))
    frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
    for _ in range(5):
        model.predict(frame, imgsz=imgsz, device="cuda:0", rect=False, verbose=False)
    torch.cuda.synchronize()
    ts = []
    for _ in range(40):
        t0 = time.perf_counter()
        model.predict(frame, imgsz=imgsz, device="cuda:0", rect=False, verbose=False)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(ts)), 2),
        "p95_ms": round(float(np.percentile(ts, 95)), 2),
        "fps": round(1000.0 / float(np.mean(ts)), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO26s-PII v2 via Teacher-Student CCTV Distillation")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr0", type=float, default=0.0025)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base", type=Path, default=WEIGHTS_DIR / "yolo26s_pii_best.pt")
    parser.add_argument("--name", type=str, default="yolo26s_pii_v2_distill")
    args = parser.parse_args()

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    # Backup v1 weights before training
    v1_backup = WEIGHTS_DIR / "yolo26s_pii_v1_night.pt"
    if not v1_backup.exists() and (WEIGHTS_DIR / "yolo26s_pii_best.pt").exists():
        shutil.copy2(WEIGHTS_DIR / "yolo26s_pii_best.pt", v1_backup)
        print(f"[BACKUP] Saved v1 weights -> {v1_backup.name}")

    print(f"{'=' * 74}")
    print(f"  STEP 3 (VARIANT A): FINE-TUNING {args.name}")
    print(f"  base={args.base.name} | data={V2_DATASET_YAML} | imgsz={args.imgsz} | epochs={args.epochs} | lr0={args.lr0}")
    print(f"{'=' * 74}")

    t_start = time.perf_counter()
    model = YOLO(str(args.base))
    custom_augs = build_cctv_distill_augmentations()

    model.train(
        data=str(V2_DATASET_YAML),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        lrf=0.01,
        warmup_epochs=2.0,
        device=0,
        workers=args.workers,
        amp=True,
        cos_lr=True,
        seed=args.seed,
        deterministic=True,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=True,
        augmentations=custom_augs,
        hsv_h=0.015,
        hsv_s=0.55,
        hsv_v=0.45,
        degrees=6.0,
        translate=0.10,
        scale=0.55,
        fliplr=0.50,
        mosaic=0.80,
        close_mosaic=6,
        erasing=0.15,
        plots=True,
        verbose=True,
    )

    train_sec = time.perf_counter() - t_start
    run_dir = RUNS_DIR / args.name
    best_src = run_dir / "weights" / "best.pt"
    v2_dst = WEIGHTS_DIR / "yolo26s_pii_v2_best.pt"
    shutil.copy2(best_src, v2_dst)
    print(f"\n[OK] V2 weights saved: {v2_dst} ({v2_dst.stat().st_size / 1e6:.2f} MB) in {train_sec / 60:.1f} min")

    csv_src = run_dir / "results.csv"
    if csv_src.exists():
        shutil.copy2(csv_src, BENCH_DIR / f"{args.name}_results.csv")

    print("\n--- Evaluating YOLO26s-PII v2 on original held-out TEST (406 images) ---")
    test_960 = eval_split(v2_dst, ORIG_TEST_YAML, "test", 960, args.batch, args.workers, f"{args.name}_test_960")
    test_1280 = eval_split(v2_dst, ORIG_TEST_YAML, "test", 1280, max(4, args.batch // 2), args.workers, f"{args.name}_test_1280")

    night_960 = None
    night_1280 = None
    if NIGHT_TEST_YAML.exists():
        print("\n--- Evaluating YOLO26s-PII v2 on NIGHT + MOTION-BLUR stress test (406 images) ---")
        night_960 = eval_split(v2_dst, NIGHT_TEST_YAML, "test", 960, args.batch, args.workers, f"{args.name}_night_960")
        night_1280 = eval_split(v2_dst, NIGHT_TEST_YAML, "test", 1280, max(4, args.batch // 2), args.workers, f"{args.name}_night_1280")

    speed_960 = benchmark_speed(v2_dst, 960)
    speed_1280 = benchmark_speed(v2_dst, 1280)

    summary = {
        "run_name": args.name,
        "base_weights": args.base.name,
        "best_weights": str(v2_dst.relative_to(PROJECT_ROOT)),
        "weights_size_mb": round(v2_dst.stat().st_size / 1e6, 2),
        "train_imgsz": args.imgsz,
        "epochs": args.epochs,
        "lr0": args.lr0,
        "train_duration_sec": round(train_sec, 1),
        "train_duration_min": round(train_sec / 60.0, 2),
        "clean_test_960": test_960,
        "clean_test_1280": test_1280,
        "night_blur_test_960": night_960,
        "night_blur_test_1280": night_1280,
        "speed_960_1080p": speed_960,
        "speed_1280_1080p": speed_1280,
    }
    out_json = BENCH_DIR / "yolo26s_v2_distill_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Summary written -> {out_json}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
