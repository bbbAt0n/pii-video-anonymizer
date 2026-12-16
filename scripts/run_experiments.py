"""CP-6: Экспериментальное исследование стойкости анонимизации, анти-мерцания и Fail-Closed."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.anonymizer.filters import apply_anonymization
from src.detectors.base import ActionType, BaseDetector, Detection
from src.detectors.yolo_pii import YoloPiiDetector
from src.pipeline.processor import AnonymizationPipeline, PolicyConfig
from src.tracking.tracker import AntiFlickerTracker

TEST_IMG_DIR = PROJECT_ROOT / "data" / "pii_dataset" / "images" / "test"
DEMO_VIDEO = PROJECT_ROOT / "data" / "demo" / "cam1_entrance_kpp.mp4"
OUT_DIR = PROJECT_ROOT / "benchmarks" / "experiments"
PLOTS_DIR = OUT_DIR / "plots"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def run_privacy_utility_experiment(
    mask_detector: YoloPiiDetector,
    probe_detector: YoloPiiDetector,
    sample_count: int = 100,
) -> dict[str, Any]:
    """Эксперимент 1: повторная детекция независимой моделью (YOLOv8n-PII) после маскирования."""
    print("\n--- [CP-6 Exp 1] Стойкость анонимизации (blur / pixelate / fill, strength 1..10) ---")
    img_paths = sorted(TEST_IMG_DIR.glob("*.jpg"))[:sample_count]
    frames = [cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR) for p in img_paths]

    # Базовые детекции для маскирования и эталонный отклик независимого зонда
    baseline_masks: list[list[Detection]] = []
    probe_raw_boxes: list[list[Detection]] = []
    raw_count = 0
    for fr in frames:
        dets_m = mask_detector.predict(fr, conf=0.35, iou=0.50)
        dets_p = probe_detector.predict(fr, conf=0.35, iou=0.50)
        baseline_masks.append(dets_m)
        probe_raw_boxes.append(dets_p)
        raw_count += len(dets_p)

    strengths = [1, 3, 5, 8, 10]
    methods = ["blur", "pixelate", "fill"]
    grid: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}

    for method in methods:
        for strength in strengths:
            t_filter_ms = []
            re_detected = 0
            for fr, mask_dets, raw_probes in zip(frames, baseline_masks, probe_raw_boxes):
                t0 = time.perf_counter()
                anon_fr = apply_anonymization(fr, mask_dets, method=method, strength=strength, inplace=False)
                t_filter_ms.append((time.perf_counter() - t0) * 1000.0)

                after_probes = probe_detector.predict(anon_fr, conf=0.35, iou=0.50)
                # Считаем оставшиеся распознанными объекты, совпадающие с исходными (IoU >= 0.30)
                for rb in raw_probes:
                    if any(_iou(rb.bbox, ab.bbox) >= 0.30 for ab in after_probes):
                        re_detected += 1

            concealment = (1.0 - re_detected / max(1, raw_count)) * 100.0
            row = {
                "method": method,
                "strength": strength,
                "raw_objects": raw_count,
                "leaked_redetections": re_detected,
                "concealment_rate_pct": round(concealment, 2),
                "avg_filter_ms": round(float(np.mean(t_filter_ms)), 3),
            }
            grid[method].append(row)
            print(
                f"  {method:8s} s={strength:2d}: скрыто {concealment:6.2f}% "
                f"(утечек {re_detected}/{raw_count}), фильтр={row['avg_filter_ms']:.3f} ms/кадр"
            )

    return {"sample_images": len(frames), "raw_probe_objects": raw_count, "results": grid}


class PerturbedDetector(BaseDetector):
    """Обёртка над реальным детектором, имитирующая кратковременные срывы/смаз CCTV (20% кадров)."""

    name = "perturbed"
    backend = "wrapper"

    def __init__(self, inner: BaseDetector, drop_every_n: int = 5) -> None:
        self.inner = inner
        self.drop_every_n = drop_every_n
        self.step = 0

    def load(self) -> None:
        return None

    def is_ready(self) -> bool:
        return self.inner.is_ready()

    def predict(self, frame: np.ndarray, conf: float = 0.35, iou: float = 0.50, target_classes=None):
        self.step += 1
        # На каждом N-м кадре моделируем кратковременное перекрытие / смаз движения (пропуск детекции)
        if self.step % self.drop_every_n == 0:
            return []
        return self.inner.predict(frame, conf=conf, iou=iou, target_classes=target_classes)


def run_antiflicker_experiment(detector: YoloPiiDetector, max_frames: int = 200) -> dict[str, Any]:
    """Эксперимент 2: сравнение «Только детекция» vs «Детекция + ByteTrack + Anti-Flicker Hold»."""
    print("\n--- [CP-6 Exp 2] Эффективность трекинга ByteTrack + Anti-Flicker Hold ---")
    cap = cv2.VideoCapture(str(DEMO_VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"Демо-видео не найдено: {DEMO_VIDEO}")

    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()

    # Эталонная последовательность детекций без сбоев на тех же кадрах
    gt_per_frame = [detector.predict(fr, conf=0.40, iou=0.50) for fr in frames]
    total_gt_objs = sum(len(x) for x in gt_per_frame)

    def _eval_mode(hold_frames: int | None) -> dict[str, Any]:
        tracker = AntiFlickerTracker(high_conf_thresh=0.35, iou_thresh=0.25, hold_frames=hold_frames) if hold_frames is not None else None
        leaked_objs = 0
        flicker_frames = 0
        t0 = time.perf_counter()

        for idx, (fr, gt_dets) in enumerate(zip(frames, gt_per_frame)):
            # Моделируем кратковременный срыв детекции на каждом 5-м кадре (имитация смаза/перекрытия)
            cur_dets = [] if ((idx + 1) % 5 == 0) else gt_dets
            out_dets = tracker.update(cur_dets, fr.shape) if tracker is not None else cur_dets

            missed_this_frame = 0
            for g in gt_dets:
                if not any(_iou(g.bbox, d.bbox) >= 0.25 for d in out_dets):
                    missed_this_frame += 1
            leaked_objs += missed_this_frame
            if missed_this_frame > 0:
                flicker_frames += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        leakage_pct = (leaked_objs / max(1, total_gt_objs)) * 100.0
        coverage_pct = 100.0 - leakage_pct
        return {
            "frames": len(frames),
            "gt_objects": total_gt_objs,
            "leaked_objects": leaked_objs,
            "flicker_frames": flicker_frames,
            "leakage_rate_pct": round(leakage_pct, 2),
            "mask_continuity_pct": round(coverage_pct, 2),
            "tracking_overhead_ms": round(elapsed_ms / max(1, len(frames)), 3),
        }

    res_no_track = _eval_mode(hold_frames=None)
    res_track_0 = _eval_mode(hold_frames=0)
    res_track_5 = _eval_mode(hold_frames=5)
    print(f"  Без трекинга      : утечка {res_no_track['leakage_rate_pct']:5.2f}%, непрерывность {res_no_track['mask_continuity_pct']:5.2f}%")
    print(f"  ByteTrack (hold=0): утечка {res_track_0['leakage_rate_pct']:5.2f}%, непрерывность {res_track_0['mask_continuity_pct']:5.2f}%")
    print(f"  ByteTrack (hold=5): утечка {res_track_5['leakage_rate_pct']:5.2f}%, непрерывность {res_track_5['mask_continuity_pct']:5.2f}%")
    return {
        "detection_only": res_no_track,
        "bytetrack_hold_0": res_track_0,
        "bytetrack_hold_5": res_track_5,
    }


class FaultyDetector(BaseDetector):
    name = "fault_injector"
    backend = "sim"

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self._ready = mode != "unloaded"

    def load(self) -> None:
        self._ready = True

    def is_ready(self) -> bool:
        return self._ready

    def predict(self, frame: np.ndarray, conf: float = 0.35, iou: float = 0.50, target_classes=None):
        if self.mode == "exception":
            raise RuntimeError("Simulated CUDA fault")
        if self.mode == "timeout":
            time.sleep(0.018)
            return []
        return []


def run_fail_closed_experiment(trials: int = 50) -> dict[str, Any]:
    """Эксперимент 3: тестирование отказоустойчивости Fail-Closed (0% утечки сырых кадров)."""
    print("\n--- [CP-6 Exp 3] Тестирование отказоустойчивости Fail-Closed ---")
    raw = np.full((720, 1280, 3), 235, dtype=np.uint8)
    cv2.rectangle(raw, (200, 150), (450, 450), (20, 40, 220), -1)

    scenarios = {
        "inference_exception": ("exception", 500.0, raw),
        "detector_uninitialized": ("unloaded", 500.0, raw),
        "latency_timeout": ("timeout", 5.0, raw),
        "corrupted_empty_frame": ("none", 500.0, None),
    }

    report: dict[str, Any] = {}
    for s_name, (mode, max_lat, inp) in scenarios.items():
        det = FaultyDetector(mode)
        pipe = AnonymizationPipeline(detector=det, max_latency_ms=max_lat, fail_closed_strict=True)
        leaks = 0
        rx_times_ms = []
        for _ in range(trials):
            t0 = time.perf_counter()
            res = pipe.process_frame(inp)
            rx_times_ms.append((time.perf_counter() - t0) * 1000.0)
            if not res.fail_closed or res.anonymized_ok:
                leaks += 1
            if inp is not None and np.array_equal(res.output_frame, inp):
                leaks += 1
        leak_pct = (leaks / trials) * 100.0
        report[s_name] = {
            "trials": trials,
            "raw_frame_leaks": leaks,
            "raw_leakage_pct": round(leak_pct, 2),
            "avg_reaction_ms": round(float(np.mean(rx_times_ms)), 2),
            "max_reaction_ms": round(float(np.max(rx_times_ms)), 2),
        }
        print(
            f"  {s_name:24s}: утечек={leaks}/{trials} ({leak_pct:.1f}%), "
            f"время реакции={report[s_name]['avg_reaction_ms']:.2f} ms"
        )
    return report


def generate_cp6_plots(exp: dict[str, Any]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")

    # 1. График стойкости (Concealment Rate %) и скорости наложения фильтра
    priv = exp["experiment_1_privacy_utility"]["results"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    styles = {
        "blur": ("Гауссово размытие (blur)", "#2563EB", "o-"),
        "pixelate": ("Мозаичная пикселизация (pixelate)", "#059669", "s--"),
        "fill": ("Сплошная заливка (fill)", "#7C3AED", "^-."),
    }
    for m, (lbl, col, fmt) in styles.items():
        rows = priv[m]
        xs = [r["strength"] for r in rows]
        ys = [r["concealment_rate_pct"] for r in rows]
        lats = [r["avg_filter_ms"] for r in rows]
        ax1.plot(xs, ys, fmt, color=col, lw=2.3, markersize=6, label=lbl)
        ax2.plot(xs, lats, fmt, color=col, lw=2.1, markersize=6, label=lbl)

    ax1.set_title("Стойкость скрытия ПДн от повторной детекции", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Интенсивность политики (strength, 1..10)")
    ax1.set_ylabel("Доля скрытых объектов (Concealment Rate, %)")
    ax1.set_xticks([1, 3, 5, 8, 10])
    ax1.set_ylim(0, 106)
    ax1.legend(frameon=True, loc="lower right", fontsize=9)

    ax2.set_title("Задержка наложения фильтра маскирования", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Интенсивность политики (strength, 1..10)")
    ax2.set_ylabel("Среднее время на кадр (мс)")
    ax2.set_xticks([1, 3, 5, 8, 10])
    ax2.legend(frameon=True, loc="upper right", fontsize=9)

    fig.suptitle("Эксперимент 1: Компромисс стойкости анонимизации и вычислительной задержки", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_privacy_utility_tradeoff.png", bbox_inches="tight")
    plt.close(fig)

    # 2. График эффективности ByteTrack + Anti-Flicker
    af = exp["experiment_2_antiflicker"]
    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=300)
    cats = ["Только детекция\n(без трекера)", "ByteTrack\n(hold=0 кадров)", "ByteTrack + Anti-Flicker\n(hold=5 кадров)"]
    leaks = [af["detection_only"]["leakage_rate_pct"], af["bytetrack_hold_0"]["leakage_rate_pct"], af["bytetrack_hold_5"]["leakage_rate_pct"]]
    conts = [af["detection_only"]["mask_continuity_pct"], af["bytetrack_hold_0"]["mask_continuity_pct"], af["bytetrack_hold_5"]["mask_continuity_pct"]]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, conts, w, label="Непрерывность маскирования (%)", color="#059669", alpha=0.9)
    b2 = ax.bar(x + w / 2, leaks, w, label="Процент «проблесков» / утечек (%)", color="#DC2626", alpha=0.88)
    for bar in list(b1) + list(b2):
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Доля объектов (%)", fontsize=10.5)
    ax.set_title("Эксперимент 2: Подавление межкадрового мерцания при 20% пропусках детектора", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_antiflicker_effectiveness.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    d_mask = YoloPiiDetector("weights/yolo26n_pii_best.pt", device="cuda:0", use_fp16=True)
    d_probe = YoloPiiDetector("weights/yolov8n_pii_best.pt", device="cuda:0", use_fp16=True, name="yolov8n-probe")
    d_mask.load()
    d_probe.load()
    try:
        exp1 = run_privacy_utility_experiment(d_mask, d_probe, sample_count=100)
        exp2 = run_antiflicker_experiment(d_mask, max_frames=200)
        exp3 = run_fail_closed_experiment(trials=50)
    finally:
        d_mask.close()
        d_probe.close()

    summary = {
        "experiment_1_privacy_utility": exp1,
        "experiment_2_antiflicker": exp2,
        "experiment_3_fail_closed": exp3,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "cp6_experiments.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    generate_cp6_plots(summary)
    print(f"\n[OK] CP-6 эксперименты завершены: {out_json}")
    print(f"[OK] Графики сохранены в: {PLOTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
