"""Валидация собранного датасета data/pii_dataset и генерация графиков для 4-й главы ПЗ."""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "pii_dataset"
OUT_DIR = PROJECT_ROOT / "benchmarks" / "dataset"

CLASS_NAMES_RU = {0: "Лицо (face)", 1: "Госномер (license_plate)"}
CLASS_COLORS_BGR = {0: (110, 210, 40), 1: (0, 165, 255)}


def validate_and_collect() -> dict:
    records = []
    errors = []

    for split in ("train", "val", "test"):
        img_dir = DATASET_DIR / "images" / split
        lbl_dir = DATASET_DIR / "labels" / split
        imgs = sorted(img_dir.glob("*.jpg"))

        for img_path in imgs:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                errors.append(f"Missing label: {lbl_path}")
                continue
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
            except Exception as exc:
                errors.append(f"Corrupted image {img_path}: {exc}")
                continue

            prefix = img_path.stem.split("_")[0]
            source = {"wf": "WIDER FACE", "ru": "РФ-номера", "kb": "Keremberke Plates"}.get(prefix, prefix)
            boxes = []
            for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                parts = ln.split()
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    errors.append(f"Out of bounds bbox in {lbl_path}: {ln}")
                    continue
                boxes.append((cls_id, xc, yc, bw, bh))

            records.append(
                {
                    "split": split,
                    "source": source,
                    "img_path": img_path,
                    "width": w,
                    "height": h,
                    "boxes": boxes,
                }
            )

    return {"records": records, "errors": errors}


def plot_split_distribution(records: list[dict]) -> None:
    splits = ["train", "val", "test"]
    split_labels = ["Обучающая\n(train, 75%)", "Валидационная\n(val, 15%)", "Тестовая\n(test, 10%)"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=220)
    sns.set_style("whitegrid")

    # 1. Изображения по источникам
    sources = ["WIDER FACE", "РФ-номера", "Keremberke Plates"]
    colors = ["#2E86AB", "#E07A5F", "#3D405B"]
    bottom = np.zeros(len(splits))
    for src, col in zip(sources, colors):
        counts = np.array([sum(1 for r in records if r["split"] == sp and r["source"] == src) for sp in splits])
        bars = axes[0].bar(split_labels, counts, bottom=bottom, label=src, color=col, edgecolor="white", width=0.58)
        for bar, cnt, btm in zip(bars, counts, bottom):
            if cnt >= 120:
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2,
                    btm + cnt / 2,
                    str(cnt),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
        bottom += counts
    for i, total in enumerate(bottom):
        axes[0].text(i, total + 45, f"Всего: {int(total)}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[0].set_title("Распределение изображений по сплитам и источникам", fontsize=11.5, fontweight="bold", pad=12)
    axes[0].set_ylabel("Количество изображений")
    axes[0].set_ylim(0, max(bottom) * 1.15)
    axes[0].legend(frameon=True)

    # 2. Экземпляры объектов по классам
    x = np.arange(len(splits))
    width = 0.34
    face_counts = [sum(1 for r in records if r["split"] == sp for b in r["boxes"] if b[0] == 0) for sp in splits]
    plate_counts = [sum(1 for r in records if r["split"] == sp for b in r["boxes"] if b[0] == 1) for sp in splits]

    b1 = axes[1].bar(x - width / 2, face_counts, width, label=CLASS_NAMES_RU[0], color="#10B981", edgecolor="white")
    b2 = axes[1].bar(x + width / 2, plate_counts, width, label=CLASS_NAMES_RU[1], color="#F59E0B", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 60, f"{int(h)}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(split_labels)
    axes[1].set_title("Количество размеченных объектов (экземпляров) по классам", fontsize=11.5, fontweight="bold", pad=12)
    axes[1].set_ylabel("Количество bounding boxes")
    axes[1].set_ylim(0, max(face_counts + plate_counts) * 1.16)
    axes[1].legend(frameon=True)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "01_split_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_bbox_sizes(records: list[dict]) -> dict:
    face_areas, plate_areas = [], []
    face_scale = {"Мелкие (<1%)": 0, "Средние (1–5%)": 0, "Крупные (>5%)": 0}
    plate_scale = {"Мелкие (<1%)": 0, "Средние (1–5%)": 0, "Крупные (>5%)": 0}

    for r in records:
        for cls_id, _, _, bw, bh in r["boxes"]:
            area_pct = bw * bh * 100.0
            bucket = "Мелкие (<1%)" if area_pct < 1.0 else ("Средние (1–5%)" if area_pct <= 5.0 else "Крупные (>5%)")
            if cls_id == 0:
                face_areas.append(area_pct)
                face_scale[bucket] += 1
            else:
                plate_areas.append(area_pct)
                plate_scale[bucket] += 1

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=220)
    sns.set_style("whitegrid")

    # 1. Распределение относительной площади (лог-шкала)
    bins = np.logspace(np.log10(0.02), np.log10(45.0), 36)
    axes[0].hist(face_areas, bins=bins, alpha=0.65, label=f"Лица (медиана {np.median(face_areas):.2f}%)", color="#10B981", edgecolor="white")
    axes[0].hist(plate_areas, bins=bins, alpha=0.65, label=f"Госномера (медиана {np.median(plate_areas):.2f}%)", color="#F59E0B", edgecolor="white")
    axes[0].set_xscale("log")
    axes[0].set_title("Распределение относительной площади объектов (% кадра)", fontsize=11.5, fontweight="bold", pad=12)
    axes[0].set_xlabel("Площадь bounding box, % от площади кадра (лог. шкала)")
    axes[0].set_ylabel("Число объектов")
    axes[0].legend(frameon=True)

    # 2. Категории масштабов (%)
    cats = ["Мелкие (<1%)", "Средние (1–5%)", "Крупные (>5%)"]
    x = np.arange(len(cats))
    w = 0.35
    f_pct = [100.0 * face_scale[c] / max(len(face_areas), 1) for c in cats]
    p_pct = [100.0 * plate_scale[c] / max(len(plate_areas), 1) for c in cats]

    b1 = axes[1].bar(x - w / 2, f_pct, w, label="Лица (face)", color="#10B981", edgecolor="white")
    b2 = axes[1].bar(x + w / 2, p_pct, w, label="Госномера (license_plate)", color="#F59E0B", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cats)
    axes[1].set_ylim(0, max(f_pct + p_pct) * 1.18)
    axes[1].set_title("Доля объектов по масштабу в кадре", fontsize=11.5, fontweight="bold", pad=12)
    axes[1].set_ylabel("Доля объектов, %")
    axes[1].legend(frameon=True)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "02_bbox_size_distribution.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "face_median_area_pct": round(float(np.median(face_areas)), 3),
        "plate_median_area_pct": round(float(np.median(plate_areas)), 3),
        "face_scale_buckets": face_scale,
        "plate_scale_buckets": plate_scale,
    }


def plot_spatial_heatmap(records: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=220)
    for ax, cls_id, cmap, title in (
        (axes[0], 0, "Greens", "Пространственное распределение центров: Лица (face)"),
        (axes[1], 1, "Oranges", "Пространственное распределение центров: Госномера (license_plate)"),
    ):
        xs = [b[1] for r in records for b in r["boxes"] if b[0] == cls_id]
        ys = [b[2] for r in records for b in r["boxes"] if b[0] == cls_id]
        h2d, _, _ = np.histogram2d(xs, ys, bins=25, range=[[0, 1], [0, 1]])
        im = ax.imshow(h2d.T, origin="upper", extent=[0, 1, 1, 0], cmap=cmap, interpolation="gaussian")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel("Относительная координата X")
        ax.set_ylabel("Относительная координата Y")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_spatial_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_sample_grid(records: list[dict]) -> None:
    rng = random.Random(42)
    joint = [r for r in records if len({b[0] for b in r["boxes"]}) == 2 and min(r["width"], r["height"]) >= 360]
    ru_only = [r for r in records if r["source"] == "РФ-номера" and len({b[0] for b in r["boxes"]}) == 1]
    wf_only = [r for r in records if r["source"] == "WIDER FACE" and 1 <= len(r["boxes"]) <= 6]
    kb_only = [r for r in records if r["source"] == "Keremberke Plates" and len({b[0] for b in r["boxes"]}) == 1]

    rng.shuffle(joint)
    rng.shuffle(ru_only)
    rng.shuffle(wf_only)
    rng.shuffle(kb_only)

    picked = joint[:3] + wf_only[:2] + ru_only[:2] + kb_only[:2]
    picked = picked[:9]

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 10.5), dpi=200)
    for ax, r in zip(axes.flat, picked):
        arr = np.fromfile(str(r["img_path"]), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        for cls_id, xc, yc, bw, bh in r["boxes"]:
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            color = CLASS_COLORS_BGR[cls_id]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, max(2, int(min(w, h) / 220)))
            label = "face" if cls_id == 0 else "plate"
            cv2.putText(img, label, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        n_f = sum(1 for b in r["boxes"] if b[0] == 0)
        n_p = sum(1 for b in r["boxes"] if b[0] == 1)
        ax.set_title(f"{r['source']} | face: {n_f}, plate: {n_p}", fontsize=9.5, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Примеры размеченных изображений объединённого датасета (pii_dataset)", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "04_sample_grid.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = validate_and_collect()
    records, errors = res["records"], res["errors"]
    print(f"Проверено изображений: {len(records)} | Ошибок валидации: {len(errors)}")
    if errors:
        for e in errors[:10]:
            print("  [ERR]", e)
        return 1

    plot_split_distribution(records)
    size_stats = plot_bbox_sizes(records)
    plot_spatial_heatmap(records)
    plot_sample_grid(records)

    total_faces = sum(1 for r in records for b in r["boxes"] if b[0] == 0)
    total_plates = sum(1 for r in records for b in r["boxes"] if b[0] == 1)
    joint_imgs = sum(1 for r in records if len({b[0] for b in r["boxes"]}) == 2)

    report = {
        "total_images": len(records),
        "total_boxes": total_faces + total_plates,
        "total_faces": total_faces,
        "total_plates": total_plates,
        "joint_face_and_plate_images": joint_imgs,
        "validation_errors": len(errors),
        "scale_stats": size_stats,
    }
    (OUT_DIR / "dataset_stats.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n[OK] Графики сохранены в: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
