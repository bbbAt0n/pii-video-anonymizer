"""CP-2: Дообучение YOLO26n-PII и бейзлайна YOLOv8n-PII на RTX 4070 с полной записью телеметрии.

Что делает скрипт:
  1. Обучает YOLO26n-PII (weights/yolo26n.pt) и бейзлайн YOLOv8n-PII (weights/yolov8n.pt)
     на едином датасете data/pii_dataset/dataset.yaml с CCTV-аугментациями и AMP FP16.
  2. Пишет высокочастотную телеметрию (каждые 5 батчей + каждая эпоха + температура/Вт RTX 4070)
     в benchmarks/training/<run>_telemetry.jsonl — для последующего Replay и записи 60 FPS таймлапса.
  3. На контрольных эпохах (1, 5, 10, 20, 35, 50) сохраняет реальные детекции на 4 кадрах val.
  4. Оценивает лучшие веса обеих моделей на отложенной тестовой выборке test (406 кадров)
     и сохраняет итоговый протокол benchmarks/training/cp2_summary.json.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pynvml
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_YAML = PROJECT_ROOT / "data" / "pii_dataset" / "dataset.yaml"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
RUNS_DIR = PROJECT_ROOT / "runs" / "cp2"
BENCH_DIR = PROJECT_ROOT / "benchmarks" / "training"
EVOL_DIR = BENCH_DIR / "evolution"
VAL_SAMPLES_DIR = PROJECT_ROOT / "src" / "viz" / "previews" / "assets"

EPOCHS = 50
PATIENCE = 15
BATCH_SIZE = 16
IMGSZ = 640
WORKERS = 4
SEED = 42
BATCH_LOG_EVERY = 5
EVOL_EPOCHS = {1, 5, 10, 20, 35, 50}


class GpuMonitor:
    def __init__(self) -> None:
        self.handle = None
        try:
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.handle = None

    def read(self) -> dict[str, float]:
        if self.handle is None:
            return {"gpu_temp": 0.0, "gpu_watts": 0.0, "vram_gb": 0.0}
        try:
            temp = float(pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU))
            watts = float(pynvml.nvmlDeviceGetPowerUsage(self.handle)) / 1000.0
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            vram_gb = float(mem.used) / (1024**3)
            return {
                "gpu_temp": round(temp, 1),
                "gpu_watts": round(watts, 1),
                "vram_gb": round(vram_gb, 2),
            }
        except Exception:
            return {"gpu_temp": 0.0, "gpu_watts": 0.0, "vram_gb": 0.0}


def save_evolution_grid(model_path: Path, run_name: str, epoch: int) -> None:
    """Сохраняет 2x2 композит реальных детекций текущей эпохи на 4 фиксированных кадрах val."""
    imgs = [VAL_SAMPLES_DIR / f"val_sample_{i}.jpg" for i in range(1, 5)]
    if not all(p.exists() for p in imgs) or not model_path.exists():
        return
    try:
        EVOL_DIR.mkdir(parents=True, exist_ok=True)
        eval_model = YOLO(str(model_path))
        results = eval_model.predict([str(p) for p in imgs], device="0", imgsz=IMGSZ, conf=0.25, verbose=False)
        tiles = []
        colors = {0: (126, 168, 46), 1: (86, 154, 201)}  # BGR: emerald for face, amber for plate
        names = {0: "face", 1: "plate"}

        for img_path, res in zip(imgs, results):
            raw = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            h, w = raw.shape[:2]
            scale = min(480 / w, 280 / h)
            nw, nh = int(w * scale), int(h * scale)
            resized = cv2.resize(raw, (nw, nh))
            canvas = np.full((280, 480, 3), 18, dtype=np.uint8)
            ox, oy = (480 - nw) // 2, (280 - nh) // 2
            canvas[oy : oy + nh, ox : ox + nw] = resized

            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for bb, c, cf in zip(xyxy, clss, confs):
                    cid = int(c)
                    x1 = int(ox + bb[0] * scale)
                    y1 = int(oy + bb[1] * scale)
                    x2 = int(ox + bb[2] * scale)
                    y2 = int(oy + bb[3] * scale)
                    col = colors.get(cid, (200, 200, 200))
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
                    txt = f"{names.get(cid, cid)} {cf:.2f}"
                    cv2.putText(canvas, txt, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            tiles.append(canvas)

        top = np.hstack([tiles[0], tiles[1]])
        bot = np.hstack([tiles[2], tiles[3]])
        grid = np.vstack([top, bot])
        header = np.full((34, grid.shape[1], 3), 21, dtype=np.uint8)
        cv2.putText(
            header,
            f"{run_name}  |  Epoch {epoch:02d}/{EPOCHS}  |  Fixed Val Evolution (conf>=0.25)",
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (197, 214, 220),
            1,
            cv2.LINE_AA,
        )
        full = np.vstack([header, grid])
        out_path = EVOL_DIR / f"{run_name}_ep{epoch:02d}.jpg"
        ok, buf = cv2.imencode(".jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            out_path.write_bytes(buf.tobytes())
        del eval_model
    except Exception as exc:
        print(f"[WARN] Evolution snapshot skipped at ep {epoch}: {exc}")


class TelemetryRecorder:
    def __init__(self, run_name: str, gpu: GpuMonitor) -> None:
        self.run_name = run_name
        self.gpu = gpu
        self.t0 = time.perf_counter()
        self.batch_idx = 0
        self.total_batches = 191
        self.last_lr = 0.01
        BENCH_DIR.mkdir(parents=True, exist_ok=True)
        self.log_path = BENCH_DIR / f"{run_name}_telemetry.jsonl"
        self.log_path.write_text("", encoding="utf-8")

    def _write(self, record: dict[str, Any]) -> None:
        record["run"] = self.run_name
        record["t_sec"] = round(time.perf_counter() - self.t0, 2)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def on_train_epoch_start(self, trainer: Any) -> None:
        try:
            self.batch_idx = 0
            self.total_batches = len(trainer.train_loader)
        except Exception:
            pass

    def on_train_batch_end(self, trainer: Any) -> None:
        try:
            self.batch_idx += 1
            if self.batch_idx != 1 and self.batch_idx != self.total_batches and (self.batch_idx % BATCH_LOG_EVERY != 0):
                return

            loss_vals = []
            if getattr(trainer, "tloss", None) is not None:
                tloss = trainer.tloss
                loss_vals = [float(x) for x in (tloss.tolist() if hasattr(tloss, "tolist") else [tloss])]
            elif getattr(trainer, "loss_items", None) is not None:
                li = trainer.loss_items
                loss_vals = [float(x) for x in (li.tolist() if hasattr(li, "tolist") else [li])]

            box_l = loss_vals[0] if len(loss_vals) >= 1 else 0.0
            cls_l = loss_vals[1] if len(loss_vals) >= 2 else 0.0
            dfl_l = loss_vals[2] if len(loss_vals) >= 3 else 0.0
            total_l = box_l + cls_l + dfl_l

            lr = self.last_lr
            if getattr(trainer, "optimizer", None) is not None and trainer.optimizer.param_groups:
                lr = float(trainer.optimizer.param_groups[0].get("lr", lr))
                self.last_lr = lr

            rec = {
                "type": "batch",
                "epoch": int(getattr(trainer, "epoch", 0)) + 1,
                "total_epochs": int(getattr(trainer, "epochs", EPOCHS)),
                "batch": self.batch_idx,
                "total_batches": self.total_batches,
                "box_loss": round(box_l, 4),
                "cls_loss": round(cls_l, 4),
                "dfl_loss": round(dfl_l, 4),
                "total_loss": round(total_l, 4),
                "lr": round(lr, 6),
                **self.gpu.read(),
            }
            self._write(rec)
        except Exception:
            pass

    def on_fit_epoch_end(self, trainer: Any) -> None:
        try:
            ep = int(getattr(trainer, "epoch", 0)) + 1
            metrics = getattr(trainer, "metrics", {}) or {}
            m50 = float(metrics.get("metrics/mAP50(B)", 0.0))
            m5095 = float(metrics.get("metrics/mAP50-95(B)", 0.0))
            prec = float(metrics.get("metrics/precision(B)", 0.0))
            rec_v = float(metrics.get("metrics/recall(B)", 0.0))
            v_box = float(metrics.get("val/box_loss", 0.0))
            v_cls = float(metrics.get("val/cls_loss", 0.0))
            v_dfl = float(metrics.get("val/dfl_loss", 0.0))

            loss_vals = []
            if getattr(trainer, "tloss", None) is not None:
                tloss = trainer.tloss
                loss_vals = [float(x) for x in (tloss.tolist() if hasattr(tloss, "tolist") else [tloss])]
            t_box = loss_vals[0] if len(loss_vals) >= 1 else 0.0
            t_cls = loss_vals[1] if len(loss_vals) >= 2 else 0.0
            t_dfl = loss_vals[2] if len(loss_vals) >= 3 else 0.0

            lr = self.last_lr
            if getattr(trainer, "optimizer", None) is not None and trainer.optimizer.param_groups:
                lr = float(trainer.optimizer.param_groups[0].get("lr", lr))
                self.last_lr = lr

            self._write(
                {
                    "type": "epoch",
                    "epoch": ep,
                    "total_epochs": int(getattr(trainer, "epochs", EPOCHS)),
                    "map50": round(m50, 5),
                    "map50_95": round(m5095, 5),
                    "precision": round(prec, 5),
                    "recall": round(rec_v, 5),
                    "train_box_loss": round(t_box, 4),
                    "train_cls_loss": round(t_cls, 4),
                    "train_dfl_loss": round(t_dfl, 4),
                    "train_total_loss": round(t_box + t_cls + t_dfl, 4),
                    "val_box_loss": round(v_box, 4),
                    "val_cls_loss": round(v_cls, 4),
                    "val_dfl_loss": round(v_dfl, 4),
                    "val_total_loss": round(v_box + v_cls + v_dfl, 4),
                    "lr": round(lr, 6),
                    **self.gpu.read(),
                }
            )

            # Сохраняем реальную визуальную эволюцию на контрольных эпохах (для YOLO26n-PII)
            if self.run_name == "yolo26n_pii" and ep in EVOL_EPOCHS:
                last_pt = Path(trainer.last)
                if last_pt.exists():
                    save_evolution_grid(last_pt, self.run_name, ep)
        except Exception as exc:
            print(f"[WARN] on_fit_epoch_end telemetry error: {exc}")

    def mark_done(self, duration_sec: float) -> None:
        self._write({"type": "done", "duration_sec": round(duration_sec, 1), **self.gpu.read()})


def train_and_evaluate(run_name: str, base_weights: Path, gpu: GpuMonitor) -> dict[str, Any]:
    print(f"\n{'=' * 70}\n  ОБУЧЕНИЕ МОДЕЛИ: {run_name} ({base_weights.name})\n{'=' * 70}")
    t_start = time.perf_counter()

    model = YOLO(str(base_weights))
    recorder = TelemetryRecorder(run_name, gpu)
    model.add_callback("on_train_epoch_start", recorder.on_train_epoch_start)
    model.add_callback("on_train_batch_end", recorder.on_train_batch_end)
    model.add_callback("on_fit_epoch_end", recorder.on_fit_epoch_end)

    model.train(
        data=str(DATASET_YAML),
        epochs=EPOCHS,
        patience=PATIENCE,
        batch=BATCH_SIZE,
        imgsz=IMGSZ,
        device=0,
        workers=WORKERS,
        amp=True,
        cos_lr=True,
        seed=SEED,
        deterministic=True,
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
        # CCTV-аугментации (перепады освещения, масштаб, повороты камеры, перекрытия)
        hsv_h=0.015,
        hsv_s=0.60,
        hsv_v=0.45,
        degrees=8.0,
        translate=0.10,
        scale=0.45,
        fliplr=0.50,
        mosaic=0.80,
        close_mosaic=10,
        erasing=0.20,
        plots=True,
        verbose=True,
    )

    train_time_sec = time.perf_counter() - t_start
    recorder.mark_done(train_time_sec)

    run_dir = RUNS_DIR / run_name
    best_src = run_dir / "weights" / "best.pt"
    best_dst = WEIGHTS_DIR / f"{run_name}_best.pt"
    shutil.copy2(best_src, best_dst)
    print(f"[OK] Лучшие веса скопированы: {best_dst} ({best_dst.stat().st_size / 1e6:.2f} MB)")

    # Сохраняем копию results.csv в benchmarks/training/
    csv_src = run_dir / "results.csv"
    if csv_src.exists():
        shutil.copy2(csv_src, BENCH_DIR / f"{run_name}_results.csv")

    # Финальный кадр эволюции для лучших весов
    save_evolution_grid(best_dst, run_name, EPOCHS)

    # Честная оценка на отложенной тестовой выборке (test, 406 изображений)
    print(f"\n--- Оценка {run_name} на отложенной выборке TEST (406 изображений) ---")
    eval_model = YOLO(str(best_dst))
    val_res = eval_model.val(
        data=str(DATASET_YAML),
        split="test",
        imgsz=IMGSZ,
        batch=BATCH_SIZE,
        device=0,
        workers=WORKERS,
        project=str(RUNS_DIR),
        name=f"{run_name}_test_eval",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    p_all = float(val_res.box.mp)
    r_all = float(val_res.box.mr)
    f1_all = (2 * p_all * r_all / (p_all + r_all)) if (p_all + r_all) > 0 else 0.0

    per_class = {}
    names = val_res.names
    for cid, cname in names.items():
        pc, rc, ap50c, apc = val_res.box.class_result(cid)
        f1c = (2 * pc * rc / (pc + rc)) if (pc + rc) > 0 else 0.0
        per_class[cname] = {
            "precision": round(float(pc), 4),
            "recall": round(float(rc), 4),
            "f1": round(float(f1c), 4),
            "map50": round(float(ap50c), 4),
            "map50_95": round(float(apc), 4),
        }

    summary = {
        "run_name": run_name,
        "base_weights": base_weights.name,
        "best_weights": str(best_dst.relative_to(PROJECT_ROOT)),
        "weights_size_mb": round(best_dst.stat().st_size / 1e6, 2),
        "train_duration_sec": round(train_time_sec, 1),
        "train_duration_min": round(train_time_sec / 60.0, 2),
        "telemetry_file": str(recorder.log_path.relative_to(PROJECT_ROOT)),
        "test_overall": {
            "precision": round(p_all, 4),
            "recall": round(r_all, 4),
            "f1": round(f1_all, 4),
            "map50": round(float(val_res.box.map50), 4),
            "map50_95": round(float(val_res.box.map), 4),
        },
        "test_per_class": per_class,
        "test_speed_ms": {k: round(float(v), 2) for k, v in (val_res.speed or {}).items()},
    }

    del model, eval_model
    torch.cuda.empty_cache()
    return summary


def main() -> int:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    gpu = GpuMonitor()

    results = {}
    results["yolo26n_pii"] = train_and_evaluate("yolo26n_pii", WEIGHTS_DIR / "yolo26n.pt", gpu)
    results["yolov8n_pii"] = train_and_evaluate("yolov8n_pii", WEIGHTS_DIR / "yolov8n.pt", gpu)

    out_json = BENCH_DIR / "cp2_summary.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'=' * 70}\n  CP-2 ЗАВЕРШЁН! Итоговая сводка (TEST split, 406 изображений)\n{'=' * 70}")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
