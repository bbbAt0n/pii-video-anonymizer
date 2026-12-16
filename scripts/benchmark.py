"""CP-3: Трёхсторонний бенчмарк (YOLO26n-PII vs YOLOv8n-PII vs YOLOE-26m-seg) и профилирование инференса."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import psutil
import seaborn as sns
import torch
from ultralytics import YOLO, YOLOE
from ultralytics.utils.metrics import DetMetrics, box_iou

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"
DATA_YAML = PROJECT_ROOT / "data" / "pii_dataset" / "dataset.yaml"
TEST_IMG_DIR = PROJECT_ROOT / "data" / "pii_dataset" / "images" / "test"
TEST_LBL_DIR = PROJECT_ROOT / "data" / "pii_dataset" / "labels" / "test"
CP2_SUMMARY_PATH = PROJECT_ROOT / "benchmarks" / "training" / "cp2_summary.json"
YOLOE_WEIGHTS = Path(r"weights/yoloe-26m-seg.pt")

OUT_JSON = PROJECT_ROOT / "benchmarks" / "cp3_benchmark.json"
PLOTS_DIR = PROJECT_ROOT / "benchmarks" / "plots"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def _match_predictions(
    pred_classes: np.ndarray,
    iou: np.ndarray,
    true_classes: np.ndarray,
    iouv: np.ndarray,
) -> np.ndarray:
    """Вычисляет матрицу корректных совпадений (N_pred, N_iou_thresholds) по стандарту COCO/Ultralytics."""
    correct = np.zeros((len(pred_classes), len(iouv)), dtype=bool)
    if len(true_classes) == 0 or len(pred_classes) == 0:
        return correct
    correct_class = true_classes[:, None] == pred_classes
    iou_masked = iou * correct_class
    for i, threshold in enumerate(iouv):
        matches = np.nonzero(iou_masked >= threshold)
        if matches[0].shape[0] > 0:
            matches_arr = np.concatenate(
                (np.stack(matches, 1), iou_masked[matches[0], matches[1]][:, None]), axis=1
            )
            if matches_arr.shape[0] > 1:
                matches_arr = matches_arr[matches_arr[:, 2].argsort()[::-1]]
                matches_arr = matches_arr[np.unique(matches_arr[:, 1], return_index=True)[1]]
                matches_arr = matches_arr[np.unique(matches_arr[:, 0], return_index=True)[1]]
            correct[matches_arr[:, 1].astype(int), i] = True
    return correct


def evaluate_yoloe_on_test(imgsz: int = 640) -> dict[str, Any]:
    """Оценивает zero-shot модель YOLOE-26m-seg на том же test-сплите (406 изображений)."""
    if not YOLOE_WEIGHTS.exists():
        raise FileNotFoundError(f"Веса YOLOE-26m-seg не найдены: {YOLOE_WEIGHTS}")

    print("\n--- [CP-3] Оценка YOLOE-26m-seg (zero-shot) на TEST split (406 кадров) ---")
    model = YOLOE(str(YOLOE_WEIGHTS))
    prompts = ["human face", "license plate"]
    model.set_classes(prompts, model.get_text_pe(prompts))

    img_paths = sorted(TEST_IMG_DIR.glob("*.jpg"))
    iouv = np.linspace(0.5, 0.95, 10)
    metrics = DetMetrics(names={0: "face", 1: "license_plate"})

    t_pre, t_inf, t_post = [], [], []

    for idx, img_path in enumerate(img_paths):
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]

        # Загружаем ground-truth YOLO-разметку
        lbl_path = TEST_LBL_DIR / f"{img_path.stem}.txt"
        gt_cls_list, gt_boxes_list = [], []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = (xc - bw / 2.0) * w
                y1 = (yc - bh / 2.0) * h
                x2 = (xc + bw / 2.0) * w
                y2 = (yc + bh / 2.0) * h
                gt_cls_list.append(cid)
                gt_boxes_list.append([x1, y1, x2, y2])

        gt_cls = np.array(gt_cls_list, dtype=np.float32)
        gt_boxes = np.array(gt_boxes_list, dtype=np.float32) if gt_boxes_list else np.zeros((0, 4), dtype=np.float32)

        res = model.predict(img, imgsz=imgsz, conf=0.001, iou=0.70, device="0", half=True, verbose=False)[0]
        if res.speed:
            t_pre.append(res.speed.get("preprocess", 0.0))
            t_inf.append(res.speed.get("inference", 0.0))
            t_post.append(res.speed.get("postprocess", 0.0))

        if res.boxes is not None and len(res.boxes) > 0:
            p_boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            p_conf = res.boxes.conf.cpu().numpy().astype(np.float32)
            p_cls = res.boxes.cls.cpu().numpy().astype(np.float32)
        else:
            p_boxes = np.zeros((0, 4), dtype=np.float32)
            p_conf = np.zeros((0,), dtype=np.float32)
            p_cls = np.zeros((0,), dtype=np.float32)

        if len(gt_boxes) > 0 and len(p_boxes) > 0:
            iou_mat = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(p_boxes)).numpy()
            tp = _match_predictions(p_cls, iou_mat, gt_cls, iouv)
        else:
            tp = np.zeros((len(p_boxes), len(iouv)), dtype=bool)

        metrics.stats["tp"].append(tp)
        metrics.stats["conf"].append(p_conf)
        metrics.stats["pred_cls"].append(p_cls)
        metrics.stats["target_cls"].append(gt_cls)
        metrics.stats["target_img"].append(np.full(len(gt_cls), idx))

    metrics.process()

    p_all = float(metrics.box.mp)
    r_all = float(metrics.box.mr)
    f1_all = (2 * p_all * r_all / (p_all + r_all)) if (p_all + r_all) > 0 else 0.0

    per_class = {}
    for cid, cname in {0: "face", 1: "license_plate"}.items():
        pc, rc, ap50c, apc = metrics.box.class_result(cid)
        f1c = (2 * pc * rc / (pc + rc)) if (pc + rc) > 0 else 0.0
        per_class[cname] = {
            "precision": round(float(pc), 4),
            "recall": round(float(rc), 4),
            "f1": round(float(f1c), 4),
            "map50": round(float(ap50c), 4),
            "map50_95": round(float(apc), 4),
        }

    out = {
        "model_name": "YOLOE-26m-seg (Zero-Shot)",
        "weights_size_mb": round(YOLOE_WEIGHTS.stat().st_size / (1024 * 1024), 2),
        "prompts": prompts,
        "test_overall": {
            "precision": round(p_all, 4),
            "recall": round(r_all, 4),
            "f1": round(f1_all, 4),
            "map50": round(float(metrics.box.map50), 4),
            "map50_95": round(float(metrics.box.map), 4),
        },
        "test_per_class": per_class,
        "test_speed_ms": {
            "preprocess": round(float(np.mean(t_pre)) if t_pre else 0.0, 2),
            "inference": round(float(np.mean(t_inf)) if t_inf else 0.0, 2),
            "postprocess": round(float(np.mean(t_post)) if t_post else 0.0, 2),
        },
    }
    del model
    torch.cuda.empty_cache()
    print(f"  [OK] YOLOE-26m-seg test mAP@50 = {out['test_overall']['map50']}, F1 = {out['test_overall']['f1']}")
    return out


def _benchmark_config(
    label: str,
    model: Any,
    frames: list[np.ndarray],
    device: str,
    half: bool,
    imgsz: int = 640,
    warmup: int = 5,
) -> dict[str, Any]:
    """Прогоняет прогрев и замер задержки (preprocess / inference / postprocess + e2e FPS)."""
    if torch.cuda.is_available() and str(device).startswith(("cuda", "0")):
        torch.cuda.reset_peak_memory_stats()

    for i in range(warmup):
        model.predict(frames[i % len(frames)], imgsz=imgsz, device=device, half=half, verbose=False)
    if torch.cuda.is_available() and str(device).startswith(("cuda", "0")):
        torch.cuda.synchronize()

    proc = psutil.Process(os.getpid())
    e2e_ms, pre_ms, inf_ms, post_ms = [], [], [], []
    runs = len(frames)
    for frame in frames:
        t0 = time.perf_counter()
        res = model.predict(frame, imgsz=imgsz, device=device, half=half, verbose=False)[0]
        if torch.cuda.is_available() and str(device).startswith(("cuda", "0")):
            torch.cuda.synchronize()
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)
        if res.speed:
            pre_ms.append(float(res.speed.get("preprocess", 0.0)))
            inf_ms.append(float(res.speed.get("inference", 0.0)))
            post_ms.append(float(res.speed.get("postprocess", 0.0)))

    avg_e2e = float(np.mean(e2e_ms))
    vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if (torch.cuda.is_available() and str(device).startswith(("cuda", "0")))
        else 0.0
    )
    ram_mb = round(proc.memory_info().rss / (1024 * 1024), 1)

    return {
        "label": label,
        "runs": runs,
        "preprocess_ms": round(float(np.mean(pre_ms)) if pre_ms else 0.0, 2),
        "inference_ms": round(float(np.mean(inf_ms)) if inf_ms else 0.0, 2),
        "postprocess_ms": round(float(np.mean(post_ms)) if post_ms else 0.0, 2),
        "total_e2e_ms": round(avg_e2e, 2),
        "p95_e2e_ms": round(float(np.percentile(e2e_ms, 95)), 2),
        "fps": round(1000.0 / avg_e2e, 1) if avg_e2e > 0 else 0.0,
        "peak_vram_mb": vram_mb,
        "rss_ram_mb": ram_mb,
    }


def run_latency_benchmarks() -> dict[str, Any]:
    """Замеряет FPS и задержку при 720p и 1080p на GPU (FP16/FP32), CPU и ONNX Runtime."""
    print("\n--- [CP-3] Профилирование инференса (720p / 1080p, GPU / CPU / ONNX) ---")
    sample_paths = sorted(TEST_IMG_DIR.glob("*.jpg"))[:30]
    raw_imgs = [cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR) for p in sample_paths]

    frames_720p = [cv2.resize(im, (1280, 720)) for im in raw_imgs]
    frames_1080p = [cv2.resize(im, (1920, 1080)) for im in raw_imgs]

    results: dict[str, dict[str, Any]] = {"720p": {}, "1080p": {}}

    configs = [
        ("yolo26n_gpu_fp16", "YOLO26n-PII (GPU FP16)", lambda: YOLO(str(WEIGHTS_DIR / "yolo26n_pii_best.pt")), "0", True),
        ("yolo26n_gpu_fp32", "YOLO26n-PII (GPU FP32)", lambda: YOLO(str(WEIGHTS_DIR / "yolo26n_pii_best.pt")), "0", False),
        ("yolo26n_onnx_cpu", "YOLO26n-PII (ONNX CPU)", lambda: YOLO(str(WEIGHTS_DIR / "yolo26n_pii_best.onnx"), task="detect"), "cpu", False),
        ("yolo26n_pt_cpu", "YOLO26n-PII (PyTorch CPU)", lambda: YOLO(str(WEIGHTS_DIR / "yolo26n_pii_best.pt")), "cpu", False),
        ("yolov8n_gpu_fp16", "YOLOv8n-PII (GPU FP16)", lambda: YOLO(str(WEIGHTS_DIR / "yolov8n_pii_best.pt")), "0", True),
        ("yolov8n_onnx_cpu", "YOLOv8n-PII (ONNX CPU)", lambda: YOLO(str(WEIGHTS_DIR / "yolov8n_pii_best.onnx"), task="detect"), "cpu", False),
    ]

    if YOLOE_WEIGHTS.exists():
        def _load_yoloe() -> YOLOE:
            m = YOLOE(str(YOLOE_WEIGHTS))
            m.set_classes(["human face", "license plate"], m.get_text_pe(["human face", "license plate"]))
            return m

        configs.append(("yoloe_gpu_fp16", "YOLOE-26m-seg (GPU FP16)", _load_yoloe, "0", True))

    for key, label, loader, dev, half in configs:
        model = loader()
        for res_name, frame_set in (("720p", frames_720p), ("1080p", frames_1080p)):
            # Для CPU берём 15 кадров, для GPU — все 30
            subset = frame_set[:15] if dev == "cpu" else frame_set
            stat = _benchmark_config(label, model, subset, device=dev, half=half)
            results[res_name][key] = stat
            print(
                f"  [{res_name}] {label:28s}: {stat['total_e2e_ms']:6.2f} ms e2e "
                f"(inf={stat['inference_ms']:5.2f} ms) -> {stat['fps']:6.1f} FPS"
            )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def generate_cp3_plots(data: dict[str, Any]) -> None:
    """Генерирует 300 DPI диаграммы для анализа в отчёте."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")

    acc = data["accuracy_three_way"]
    lat1080 = data["latency"]["1080p"]
    lat720 = data["latency"]["720p"]

    # 1. Трёхстороннее сравнение точности (mAP@50, Precision, Recall, F1)
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=300)
    models = ["YOLO26n-PII\n(предлагаемая)", "YOLOv8n-PII\n(бейзлайн)", "YOLOE-26m-seg\n(Zero-Shot)"]
    keys_order = ["yolo26n_pii", "yolov8n_pii", "yoloe_26m_seg"]
    metric_names = ["mAP@50", "Precision", "Recall", "F1-мера"]
    metric_fields = ["map50", "precision", "recall", "f1"]
    palette = ["#059669", "#0891B2", "#2563EB", "#7C3AED"]

    x = np.arange(len(models))
    width = 0.19
    for idx, (m_name, m_field, col) in enumerate(zip(metric_names, metric_fields, palette)):
        vals = [acc[k]["test_overall"][m_field] for k in keys_order]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=m_name, color=col, alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Значение метрики (Test split, 406 кадров)", fontsize=10.5)
    ax.set_title("Трёхсторонний бенчмарк точности детекции персональных данных на отложенной выборке", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, ncol=4, loc="upper right", fontsize=9.5)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_three_way_accuracy_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Задержка и FPS по рантаймам (720p vs 1080p)
    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=300)
    runtime_keys = ["yolo26n_gpu_fp16", "yolo26n_gpu_fp32", "yolov8n_gpu_fp16", "yolo26n_onnx_cpu", "yolo26n_pt_cpu"]
    if "yoloe_gpu_fp16" in lat1080:
        runtime_keys.append("yoloe_gpu_fp16")
    labels = [lat1080[k]["label"] for k in runtime_keys]
    y = np.arange(len(runtime_keys))
    h = 0.36

    fps_720 = [lat720[k]["fps"] for k in runtime_keys]
    fps_1080 = [lat1080[k]["fps"] for k in runtime_keys]

    b1 = ax.barh(y - h / 2, fps_720, h, label="720p (1280×720)", color="#0891B2", alpha=0.90)
    b2 = ax.barh(y + h / 2, fps_1080, h, label="1080p (1920×1080)", color="#059669", alpha=0.90)
    ax.axvline(25.0, color="#DC2626", linestyle="--", linewidth=1.4, label="Порог Real-Time CCTV (25 FPS)")

    for bar in list(b1) + list(b2):
        w_val = bar.get_width()
        ax.text(w_val + 2.5, bar.get_y() + bar.get_height() / 2, f"{w_val:.1f} FPS", va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Пропускная способность (кадров в секунду, больше — лучше)", fontsize=10.5)
    ax.set_title("Производительность инференса по бэкендам: PyTorch GPU (FP16/FP32) vs ONNX CPU vs PyTorch CPU", fontsize=11.5, fontweight="bold")
    ax.set_xlim(0, max(fps_720 + fps_1080) * 1.18)
    ax.legend(frameon=True, loc="lower right", fontsize=9.5)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_runtime_fps_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Pareto: Точность mAP@50 vs Скорость FPS (1080p GPU FP16 + ONNX CPU)
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=300)
    points = [
        ("YOLO26n-PII (GPU FP16)", lat1080["yolo26n_gpu_fp16"]["fps"], acc["yolo26n_pii"]["test_overall"]["map50"], acc["yolo26n_pii"]["weights_size_mb"], "#059669"),
        ("YOLOv8n-PII (GPU FP16)", lat1080["yolov8n_gpu_fp16"]["fps"], acc["yolov8n_pii"]["test_overall"]["map50"], acc["yolov8n_pii"]["weights_size_mb"], "#D97706"),
        ("YOLO26n-PII (ONNX CPU)", lat1080["yolo26n_onnx_cpu"]["fps"], acc["yolo26n_pii"]["test_overall"]["map50"], 9.4, "#2563EB"),
    ]
    if "yoloe_gpu_fp16" in lat1080:
        points.append(("YOLOE-26m-seg (Zero-Shot GPU)", lat1080["yoloe_gpu_fp16"]["fps"], acc["yoloe_26m_seg"]["test_overall"]["map50"], acc["yoloe_26m_seg"]["weights_size_mb"], "#7C3AED"))

    for name, fps_v, map_v, sz_mb, col in points:
        ax.scatter([fps_v], [map_v], s=max(120, sz_mb * 18), color=col, alpha=0.85, edgecolors="#111827", linewidth=1.2)
        ax.annotate(f"{name}\n(mAP@50={map_v:.3f}, {fps_v:.0f} FPS, {sz_mb:.1f} MB)", xy=(fps_v, map_v), xytext=(10, -14), textcoords="offset points", fontsize=8.8, fontweight="bold", color=col)

    ax.axvline(25.0, color="#DC2626", linestyle=":", linewidth=1.3, label="Порог Real-Time (25 FPS)")
    ax.set_xlabel("Скорость обработки Full HD 1080p (FPS)", fontsize=10.5)
    ax.set_ylabel("Точность mAP@50 (Test split)", fontsize=10.5)
    ax.set_title("Баланс «Точность — Скорость — Размер весов» (Pareto Frontier)", fontsize=12, fontweight="bold")
    ax.set_ylim(0.0, 1.08)
    ax.set_xlim(0, max(p[1] for p in points) * 1.35)
    ax.legend(frameon=True, loc="lower right")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_accuracy_vs_fps_pareto.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cp2 = json.loads(CP2_SUMMARY_PATH.read_text(encoding="utf-8"))
    yoloe_eval = evaluate_yoloe_on_test(imgsz=640)
    latency_data = run_latency_benchmarks()

    benchmark_data = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only",
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "accuracy_three_way": {
            "yolo26n_pii": cp2["yolo26n_pii"],
            "yolov8n_pii": cp2["yolov8n_pii"],
            "yoloe_26m_seg": yoloe_eval,
        },
        "latency": latency_data,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(benchmark_data, indent=2, ensure_ascii=False), encoding="utf-8")
    generate_cp3_plots(benchmark_data)
    print(f"\n[OK] CP-3 бенчмарк завершён: {OUT_JSON}")
    print(f"[OK] Графики сохранены в: {PLOTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
