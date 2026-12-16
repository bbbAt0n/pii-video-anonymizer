"""Генерация чистовых русскоязычных 300 DPI графиков CP-2 для глав 4–5 пояснительной записки."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = PROJECT_ROOT / "benchmarks" / "training"
PLOTS_DIR = BENCH_DIR / "plots"
TEST_IMG_DIR = PROJECT_ROOT / "data" / "pii_dataset" / "images" / "test"
TEST_LBL_DIR = PROJECT_ROOT / "data" / "pii_dataset" / "labels" / "test"


def load_csv(name: str) -> pd.DataFrame:
    df = pd.read_csv(BENCH_DIR / f"{name}_results.csv")
    df.columns = [c.strip() for c in df.columns]
    return df


def load_telemetry(name: str) -> pd.DataFrame:
    rows = []
    p = BENCH_DIR / f"{name}_telemetry.jsonl"
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return pd.DataFrame(rows)


def plot_training_curves() -> None:
    df26 = load_csv("yolo26n_pii")
    df8 = load_csv("yolov8n_pii")

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=300)

    c26, c8 = "#10B981", "#D97706"

    # 1. Box Loss (val)
    axes[0, 0].plot(df26["epoch"], df26["val/box_loss"], label="YOLO26n-PII (val)", color=c26, lw=2.2)
    axes[0, 0].plot(df8["epoch"], df8["val/box_loss"], label="YOLOv8n-PII (val)", color=c8, lw=2.0, ls="--")
    axes[0, 0].plot(df26["epoch"], df26["train/box_loss"], label="YOLO26n-PII (train)", color=c26, lw=1.2, alpha=0.45)
    axes[0, 0].set_title("Функция потерь локализации (Box Loss)", fontsize=11.5, fontweight="bold")
    axes[0, 0].set_xlabel("Эпоха")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend(frameon=True, fontsize=9)

    # 2. Cls Loss (val)
    axes[0, 1].plot(df26["epoch"], df26["val/cls_loss"], label="YOLO26n-PII (val)", color=c26, lw=2.2)
    axes[0, 1].plot(df8["epoch"], df8["val/cls_loss"], label="YOLOv8n-PII (val)", color=c8, lw=2.0, ls="--")
    axes[0, 1].plot(df26["epoch"], df26["train/cls_loss"], label="YOLO26n-PII (train)", color=c26, lw=1.2, alpha=0.45)
    axes[0, 1].set_title("Функция потерь классификации (Cls Loss)", fontsize=11.5, fontweight="bold")
    axes[0, 1].set_xlabel("Эпоха")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend(frameon=True, fontsize=9)

    # 3. mAP@50
    axes[1, 0].plot(df26["epoch"], df26["metrics/mAP50(B)"], label="YOLO26n-PII", color=c26, lw=2.4)
    axes[1, 0].plot(df8["epoch"], df8["metrics/mAP50(B)"], label="YOLOv8n-PII (baseline)", color=c8, lw=2.0, ls="--")
    best26_idx = df26["metrics/mAP50(B)"].idxmax()
    axes[1, 0].scatter([df26.loc[best26_idx, "epoch"]], [df26.loc[best26_idx, "metrics/mAP50(B)"]], color=c26, s=55, zorder=5)
    axes[1, 0].annotate(
        f"Макс: {df26.loc[best26_idx, 'metrics/mAP50(B)']:.3f} (ep {int(df26.loc[best26_idx, 'epoch'])})",
        xy=(df26.loc[best26_idx, "epoch"], df26.loc[best26_idx, "metrics/mAP50(B)"]),
        xytext=(-95, -24),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="#047857",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1),
    )
    axes[1, 0].set_title("Точность детекции mAP@50 (валидационная выборка)", fontsize=11.5, fontweight="bold")
    axes[1, 0].set_xlabel("Эпоха")
    axes[1, 0].set_ylabel("mAP@50")
    axes[1, 0].set_ylim(0, 1.0)
    axes[1, 0].legend(frameon=True, fontsize=9)

    # 4. mAP@50-95
    axes[1, 1].plot(df26["epoch"], df26["metrics/mAP50-95(B)"], label="YOLO26n-PII", color=c26, lw=2.4)
    axes[1, 1].plot(df8["epoch"], df8["metrics/mAP50-95(B)"], label="YOLOv8n-PII (baseline)", color=c8, lw=2.0, ls="--")
    best26_95 = df26["metrics/mAP50-95(B)"].idxmax()
    axes[1, 1].scatter([df26.loc[best26_95, "epoch"]], [df26.loc[best26_95, "metrics/mAP50-95(B)"]], color=c26, s=55, zorder=5)
    axes[1, 1].set_title("Строгая точность локализации mAP@50-95 (val)", fontsize=11.5, fontweight="bold")
    axes[1, 1].set_xlabel("Эпоха")
    axes[1, 1].set_ylabel("mAP@50-95")
    axes[1, 1].set_ylim(0, 0.85)
    axes[1, 1].legend(frameon=True, fontsize=9)

    fig.suptitle("Сравнение кривых обучения: YOLO26n-PII против базовой YOLOv8n-PII", fontsize=13.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_training_curves_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_test_metrics_bar() -> None:
    summary = json.loads((BENCH_DIR / "cp2_summary.json").read_text(encoding="utf-8"))
    s26 = summary["yolo26n_pii"]
    s8 = summary["yolov8n_pii"]

    metrics_keys = ["mAP@50", "mAP@50-95", "Precision", "Recall", "F1-мера"]
    map_field = ["map50", "map50_95", "precision", "recall", "f1"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=300, sharey=True)
    sns.set_style("whitegrid")
    x = np.arange(len(metrics_keys))
    w = 0.36

    panels = [
        ("Итого (оба класса)", s26["test_overall"], s8["test_overall"]),
        ("Класс 0: Лица (face)", s26["test_per_class"]["face"], s8["test_per_class"]["face"]),
        ("Класс 1: Госномера (license_plate)", s26["test_per_class"]["license_plate"], s8["test_per_class"]["license_plate"]),
    ]

    for ax, (title, d26, d8) in zip(axes, panels):
        v26 = [d26[k] for k in map_field]
        v8 = [d8[k] for k in map_field]
        b1 = ax.bar(x - w / 2, v26, w, label="YOLO26n-PII", color="#10B981", edgecolor="white")
        b2 = ax.bar(x + w / 2, v8, w, label="YOLOv8n-PII", color="#F59E0B", edgecolor="white")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_keys, rotation=18, fontsize=8.5)
        ax.set_ylim(0, 1.08)
        ax.legend(frameon=True, fontsize=8.5, loc="lower right")

    axes[0].set_ylabel("Значение метрики (0..1)")
    fig.suptitle("Сравнение качества моделей на отложенной тестовой выборке (test, 406 изображений)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_test_metrics_per_class.png", bbox_inches="tight")
    plt.close(fig)


def plot_gpu_telemetry() -> None:
    df = load_telemetry("yolo26n_pii")
    df_b = df[df["type"] == "batch"].copy()
    if df_b.empty:
        return

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), dpi=300)

    t_min = df_b["t_sec"] / 60.0
    axes[0].plot(t_min, df_b["gpu_temp"], color="#E07A5F", lw=1.6, label="Температура GPU (°C)")
    axes[0].axhline(df_b["gpu_temp"].mean(), color="#8C3D35", ls="--", lw=1.1, label=f"Средняя: {df_b['gpu_temp'].mean():.1f} °C")
    axes[0].set_title("Тепловой режим RTX 4070 при обучении YOLO26n-PII", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Время обучения, мин")
    axes[0].set_ylabel("Температура, °C")
    axes[0].set_ylim(30, 85)
    axes[0].legend(frameon=True)

    axes[1].plot(t_min, df_b["gpu_watts"], color="#2E86AB", lw=1.5, label="Потребление (Вт)")
    axes[1].axhline(200, color="#6B7280", ls=":", lw=1.2, label="Лимит TDP RTX 4070 (200 Вт)")
    axes[1].axhline(df_b["gpu_watts"].mean(), color="#1D4ED8", ls="--", lw=1.1, label=f"Среднее: {df_b['gpu_watts'].mean():.1f} Вт")
    axes[1].set_title("Энергопотребление RTX 4070 (AMP FP16, batch=16)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Время обучения, мин")
    axes[1].set_ylabel("Мощность, Вт")
    axes[1].set_ylim(0, 225)
    axes[1].legend(frameon=True)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_gpu_telemetry.png", bbox_inches="tight")
    plt.close(fig)


def plot_test_anonymization_preview() -> None:
    """Строит 3x2 сетку на отложенных кадрах TEST: слева детекция YOLO26n-PII, справа анонимизация."""
    model = YOLO(str(PROJECT_ROOT / "weights" / "yolo26n_pii_best.pt"))

    # Берём 1 совместный кадр, 1 РФ-номер на реальной машине (с 1 номером, не таблица), 1 групповое фото WIDER FACE из test
    picked = []
    for p in sorted(TEST_IMG_DIR.glob("*.jpg")):
        lbl = [ln for ln in (TEST_LBL_DIR / f"{p.stem}.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        clss = {int(ln.split()[0]) for ln in lbl}
        if len(clss) == 2:
            picked.append(p)
            break
    for p in sorted(TEST_IMG_DIR.glob("ru_*.jpg")):
        lbl = [ln for ln in (TEST_LBL_DIR / f"{p.stem}.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lbl) == 1 and p not in picked:
            picked.append(p)
            break
    for p in sorted(TEST_IMG_DIR.glob("wf_*.jpg")):
        lbl = [ln for ln in (TEST_LBL_DIR / f"{p.stem}.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        if 3 <= len(lbl) <= 7 and p not in picked:
            picked.append(p)
            break

    fig, axes = plt.subplots(len(picked), 2, figsize=(12, 4.1 * len(picked)), dpi=240)
    if len(picked) == 1:
        axes = np.array([axes])

    for row_idx, img_path in enumerate(picked):
        raw = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        det_vis = raw.copy()
        anon_vis = raw.copy()
        res = model.predict(raw, device="0", imgsz=640, conf=0.35, verbose=False)[0]
        h, w = raw.shape[:2]

        if res.boxes is not None:
            for bb, cid, cf in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.cls.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
            ):
                x1, y1, x2, y2 = map(int, bb)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                c = int(cid)
                col = (126, 168, 46) if c == 0 else (86, 154, 201)
                lbl = f"{'face' if c == 0 else 'plate'} {cf:.2f}"
                cv2.rectangle(det_vis, (x1, y1), (x2, y2), col, max(2, min(w, h) // 220))
                cv2.putText(det_vis, lbl, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

                roi = anon_vis[y1:y2, x1:x2]
                if roi.size > 0:
                    k = max(15, (min(x2 - x1, y2 - y1) // 2) | 1)
                    anon_vis[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)

        axes[row_idx, 0].imshow(cv2.cvtColor(det_vis, cv2.COLOR_BGR2RGB))
        axes[row_idx, 0].set_title(f"Детекция YOLO26n-PII ({img_path.name})", fontsize=10, fontweight="bold")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(cv2.cvtColor(anon_vis, cv2.COLOR_BGR2RGB))
        axes[row_idx, 1].set_title("Результат анонимизации (Gaussian Blur)", fontsize=10, fontweight="bold")
        axes[row_idx, 1].axis("off")

    fig.suptitle("Примеры работы обученной модели YOLO26n-PII на отложенной тестовой выборке (test)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "04_test_predictions_anonymized.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_training_curves()
    plot_test_metrics_bar()
    plot_gpu_telemetry()
    plot_test_anonymization_preview()
    print(f"[OK] Все 300 DPI графики CP-2 сохранены в: {PLOTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
