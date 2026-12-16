"""
Единый воспроизводимый генератор графиков, QR-кода, Пояснительной записки
(docs/Курсовая_МО_Анонимизация_ПДн.docx) и отдельного печатного листа с QR-кодом
(docs/Лист_QR_Git_Репозиторий.docx) по образцу ФГБОУ ВО «КНИТУ» и ГОСТ 7.32-2017.

Использование:
    python scripts/build_coursework_docx.py
    python scripts/build_coursework_docx.py --repo-url https://github.com/your/repo --dropbox-url https://dropbox.com/...
    python scripts/build_coursework_docx.py --only-assets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import qrcode
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = PROJECT_ROOT / "benchmarks"
PLOTS_DIR = BENCH_DIR / "plots"
DOCS_DIR = PROJECT_ROOT / "docs"

DEFAULT_REPO_URL = "https://github.com/AbdullinRI/ml-coursework-pii-anonymizer"
DEFAULT_DROPBOX_URL = ""

# Точные верифицированные метрики Night+Blur Stress Test (406 кадров) на RTX 4070:
# Stage 1 (YOLO26n-PII @ 640) и Stage 2 (YOLO26s-PII v1 @ 960) замерены на том же night_test_ds,
# что и Stage 3 (YOLO26s-PII v2 Distill @ 960) из benchmarks/training/yolo26s_v2_distill_summary.json.
NIGHT_STRESS_VERIFIED = {
    "stage1_yolo26n_640": {
        "precision": 0.8243,
        "recall": 0.3413,
        "f1": 0.4827,
        "map50": 0.4062,
        "map50_95": 0.2043,
        "face_map50": 0.4137,
        "plate_map50": 0.3987,
    },
    "stage2_yolo26s_v1_960": {
        "precision": 0.8568,
        "recall": 0.5894,
        "f1": 0.6984,
        "map50": 0.6725,
        "map50_95": 0.3889,
        "face_map50": 0.6789,
        "plate_map50": 0.6662,
    },
}


def load_metrics() -> dict[str, Any]:
    """Загружает все верифицированные JSON-метрики напрямую из репозитория."""
    def _j(rel: str) -> dict[str, Any]:
        with open(PROJECT_ROOT / rel, encoding="utf-8") as f:
            return json.load(f)

    return {
        "dataset_stats": _j("benchmarks/dataset/dataset_stats.json"),
        "build_summary": _j("benchmarks/dataset/build_summary.json"),
        "distill_summary": _j("data/pii_dataset_v2/distill_summary.json"),
        "cp2": _j("benchmarks/training/cp2_summary.json"),
        "stage2": _j("benchmarks/training/yolo26s_night_summary.json"),
        "stage3": _j("benchmarks/training/yolo26s_v2_distill_summary.json"),
        "cp3": _j("benchmarks/cp3_benchmark.json"),
        "onnx": _j("benchmarks/onnx_export_summary.json"),
        "cp6": _j("benchmarks/experiments/cp6_experiments.json"),
    }


def generate_qr_png(url: str, out_path: Path) -> Path:
    """Генерирует высококонтрастный QR-код (1000x1000 px, ECC H) для отдельного листа."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=24,
        border=4,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#111827", back_color="#FFFFFF").convert("RGB")
    img = img.resize((1000, 1000), Image.Resampling.NEAREST)
    img.save(out_path, format="PNG", dpi=(300, 300))
    return out_path


def generate_three_stage_evolution_plot(m: dict[str, Any], out_path: Path) -> Path:
    """Строит 3-панельный график эволюции Stage 1 -> Stage 2 -> Stage 3 (Clean Test, Night+Blur Stress, FPS)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })

    stages = [
        "Этап 1\nYOLO26n-PII\n(640, 5.4 МБ)",
        "Этап 2\nYOLO26s-PII v1\nNight+Blur (960)",
        "Этап 3\nYOLO26s-PII v2\nCCTV Distill (960)",
    ]

    clean_map50 = [
        m["cp2"]["yolo26n_pii"]["test_overall"]["map50"],
        m["stage2"]["test_960"]["overall"]["map50"],
        m["stage3"]["clean_test_960"]["overall"]["map50"],
    ]
    clean_f1 = [
        m["cp2"]["yolo26n_pii"]["test_overall"]["f1"],
        m["stage2"]["test_960"]["overall"]["f1"],
        m["stage3"]["clean_test_960"]["overall"]["f1"],
    ]

    night_map50 = [
        NIGHT_STRESS_VERIFIED["stage1_yolo26n_640"]["map50"],
        NIGHT_STRESS_VERIFIED["stage2_yolo26s_v1_960"]["map50"],
        m["stage3"]["night_blur_test_960"]["overall"]["map50"],
    ]
    night_recall = [
        NIGHT_STRESS_VERIFIED["stage1_yolo26n_640"]["recall"],
        NIGHT_STRESS_VERIFIED["stage2_yolo26s_v1_960"]["recall"],
        m["stage3"]["night_blur_test_960"]["overall"]["recall"],
    ]

    fps_1080p = [
        m["cp3"]["latency"]["1080p"]["yolo26n_gpu_fp16"]["fps"],
        m["stage2"]["test_960"]["speed_1080p_fp16"]["fps"],
        m["stage3"]["speed_960_1080p"]["fps"],
    ]
    latency_ms = [
        m["cp3"]["latency"]["1080p"]["yolo26n_gpu_fp16"]["total_e2e_ms"],
        m["stage2"]["test_960"]["speed_1080p_fp16"]["mean_ms"],
        m["stage3"]["speed_960_1080p"]["mean_ms"],
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    x = np.arange(len(stages))
    w = 0.34

    ax = axes[0]
    b1 = ax.bar(x - w / 2, clean_map50, w, label="mAP@50", color="#0F766E", edgecolor="#FFFFFF", linewidth=0.8)
    b2 = ax.bar(x + w / 2, clean_f1, w, label="F1-мера", color="#2563EB", edgecolor="#FFFFFF", linewidth=0.8)
    ax.set_title("Чистая тестовая выборка\n(Clean Test, 406 кадров)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.set_ylabel("Значение метрики (0..1)", fontsize=10, color="#334155")
    ax.set_ylim(0.75, 1.03)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.8, color="#1E293B")
    ax.grid(axis="y", linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0F172A")

    ax = axes[1]
    b3 = ax.bar(x - w / 2, night_map50, w, label="mAP@50 (Ночь+Смаз)", color="#7C3AED", edgecolor="#FFFFFF", linewidth=0.8)
    b4 = ax.bar(x + w / 2, night_recall, w, label="Recall (Полнота)", color="#D97706", edgecolor="#FFFFFF", linewidth=0.8)
    ax.set_title("Стресс-тест «Ночь + Motion Blur»\n(406 деградированных кадров)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.set_ylabel("Значение метрики (0..1)", fontsize=10, color="#334155")
    ax.set_ylim(0.0, 0.98)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.8, color="#1E293B")
    ax.grid(axis="y", linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.4)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0F172A")
    ax.annotate(
        "+26.6 п.п. mAP@50\n(+65.6% отн.)",
        xy=(1 - w / 2 - 0.04, night_map50[1] + 0.01),
        xytext=(-0.38, 0.67),
        fontsize=8.1,
        fontweight="bold",
        color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F5F3FF", edgecolor="#8B5CF6", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.2, connectionstyle="arc3,rad=-0.15"),
    )

    ax = axes[2]
    colors_fps = ["#0284C7", "#059669", "#0F766E"]
    b5 = ax.bar(x, fps_1080p, 0.50, color=colors_fps, edgecolor="#FFFFFF", linewidth=0.8)
    ax.axhline(25.0, color="#DC2626", linestyle="--", linewidth=1.4, label="Порог Real-Time CCTV (25 FPS)")
    ax.set_title("Производительность на Full HD 1080p\n(RTX 4070, CUDA FP16)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.set_ylabel("Скорость инференса (FPS)", fontsize=10, color="#334155")
    ax.set_ylim(0, 128)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.8, color="#1E293B")
    ax.grid(axis="y", linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.6)
    for bar, lat in zip(b5, latency_ms):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 2.2,
            f"{h:.1f} FPS\n({lat:.1f} мс)",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
        )

    fig.suptitle(
        "Эволюция 3 этапов обучения моделей ПДн: качество на чистом тесте, ночная стойкость и скорость",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def generate_system_architecture_diagram(out_path: Path) -> Path:
    """Генерирует чистую векторно-чёткую схему модульной архитектуры CV-системы и интеграции."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    fig, ax = plt.subplots(figsize=(15.5, 8.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def draw_group(x, y, w, h, title, bg="#F8FAFC", border="#CBD5E1", title_color="#334155"):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.4,rounding_size=1.2",
            facecolor=bg, edgecolor=border, linewidth=1.2, linestyle="--", zorder=1
        )
        ax.add_patch(patch)
        ax.text(x + 1.2, y + h - 1.5, title, fontsize=9.2, fontweight="bold", color=title_color, va="top", ha="left", zorder=2)

    def draw_box(x, y, w, h, title, subtitle="", fill="#FFFFFF", border="#0F766E", title_color="#0F172A", sub_color="#475569", lw=1.6):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            facecolor=fill, edgecolor=border, linewidth=lw, zorder=3
        )
        ax.add_patch(patch)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.64, title, fontsize=9.1, fontweight="bold", color=title_color, ha="center", va="center", zorder=4)
            ax.text(x + w / 2, y + h * 0.28, subtitle, fontsize=7.6, color=sub_color, ha="center", va="center", zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, fontsize=9.2, fontweight="bold", color=title_color, ha="center", va="center", zorder=4)

    def draw_arrow(p1, p2, color="#334155", label="", rad=0.0, ls="-", label_offset=(0, 0)):
        arr = FancyArrowPatch(
            p1, p2,
            arrowstyle="-|>,head_length=6,head_width=3.5",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=1.5, linestyle=ls, zorder=5
        )
        ax.add_patch(arr)
        if label:
            mx = (p1[0] + p2[0]) / 2 + label_offset[0]
            my = (p1[1] + p2[1]) / 2 + label_offset[1]
            ax.text(mx, my, label, fontsize=7.5, fontweight="bold", color=color, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.9), zorder=6)

    ax.text(50, 59.8, "Модульная архитектура системы автоматической анонимизации ПДн в видеопотоке",
            fontsize=13.5, fontweight="bold", color="#0F172A", ha="center", va="center")
    ax.text(50, 57.5, "Ядро CV-конвейера (Python / PyTorch CUDA / FastAPI) ↔ АРМ оператора (Express / PostgreSQL) ↔ Веб-интерфейс оператора",
            fontsize=9.3, color="#475569", ha="center", va="center")

    draw_group(1.5, 36.5, 16.5, 18.5, "1. Источники видео", bg="#F0F9FF", border="#7DD3FC", title_color="#0369A1")
    draw_box(2.8, 46.5, 13.9, 5.2, "VideoSource", "RTSP / HLS / YouTube Live\n4K-файлы / Web-камера", fill="#FFFFFF", border="#0284C7")
    draw_box(2.8, 38.2, 13.9, 5.8, "Буфер захвата", "Фоновый поток без\nнакопления задержки", fill="#E0F2FE", border="#0284C7")
    draw_arrow((9.75, 46.5), (9.75, 44.0), color="#0284C7")

    draw_group(20.5, 22.5, 57.5, 32.5, "2. Ядро видеоконвейера — AnonymizationPipeline (src/pipeline/processor.py)", bg="#F0FDF4", border="#86EFAC", title_color="#166534")

    draw_box(22.2, 43.2, 17.0, 8.2, "BaseDetector", "YOLO26s-PII v2 (960/1280)\nYOLO26n-PII / ONNX\nYOLOE-26m-seg (опц.)", fill="#FFFFFF", border="#0F766E")
    draw_box(41.6, 43.2, 17.4, 8.2, "SceneContextGate", "COCO person/vehicle (stride=2)\n2-Stage Vehicle Mosaic (3×3)\nHSV-фильтр фар + Head Fallback", fill="#FFFFFF", border="#0F766E")
    draw_box(61.4, 43.2, 15.0, 8.2, "AntiFlickerTracker", "8D Фильтр Калмана\nByteTrack + DIoU\nClass Lock + Anchors", fill="#FFFFFF", border="#0F766E")

    draw_box(61.4, 31.8, 15.0, 8.0, "LookaheadBuffer", "Окно K=8 (~267 мс)\nДвунапр. интерполяция\n0 призраков, zero-lag", fill="#ECFDF5", border="#059669")
    draw_box(41.6, 31.8, 17.4, 8.0, "ActionRouter", "face / license_plate → ANONYMIZE\nПолитики: blur / pixelate / fill\nИнтенсивность s=1..10", fill="#FEFCE8", border="#CA8A04")
    draw_box(22.2, 31.8, 17.0, 8.0, "Маскирование ПДн", "blur (адапт. Гаусс)\npixelate (мозаика)\nfill (заливка), s=1..10", fill="#FFFFFF", border="#0F766E")

    draw_box(22.2, 23.8, 54.2, 5.4, "FailClosedGuard — Защитный отказ (152-ФЗ, 0.0% утечки сырых кадров)",
             "Контроль исключений, таймаута > 500 мс и пустых кадров → мгновенная подмена аварийной заглушкой",
             fill="#FEF2F2", border="#DC2626", title_color="#991B1B", sub_color="#7F1D1D", lw=1.9)

    draw_arrow((16.7, 41.1), (22.2, 47.0), color="#0F766E", label="BGR")
    draw_arrow((39.2, 47.3), (41.6, 47.3), color="#0F766E")
    draw_arrow((59.0, 47.3), (61.4, 47.3), color="#0F766E")
    draw_arrow((68.9, 43.2), (68.9, 39.8), color="#059669")
    draw_arrow((61.4, 35.8), (59.0, 35.8), color="#059669")
    draw_arrow((41.6, 35.8), (39.2, 35.8), color="#0F766E")
    draw_arrow((30.7, 31.8), (30.7, 29.2), color="#DC2626")

    draw_group(80.5, 22.5, 18.0, 32.5, "3. Сервер (:8091)", bg="#F5F3FF", border="#C4B5FD", title_color="#5B21B6")
    draw_box(81.8, 43.2, 15.4, 8.2, "stream_api.py", "FastAPI + Uvicorn\n/ws/stream/{id}\n/stream/{id} (MJPEG)", fill="#FFFFFF", border="#7C3AED")
    draw_box(81.8, 32.2, 15.4, 7.6, "Управление", "Смена политик, пресеты\n/snapshots/{file}\n/debug/simulate-failure", fill="#FFFFFF", border="#7C3AED")
    draw_box(81.8, 23.8, 15.4, 5.8, "RpiIngestClient", "Асинхронный httpx\nЗаголовок x-api-key", fill="#EDE9FE", border="#6D28D9")

    draw_arrow((76.4, 26.5), (81.8, 46.8), color="#7C3AED", rad=-0.06, label="Обезличенный\nпоток", label_offset=(0.0, 1.5))
    draw_arrow((89.5, 43.2), (89.5, 39.8), color="#7C3AED")
    draw_arrow((89.5, 32.2), (89.5, 29.6), color="#6D28D9")

    draw_group(1.5, 1.5, 97.0, 17.0, "4. Клиентские приложения, хранилище данных и визуализация обучения", bg="#F8FAFC", border="#94A3B8", title_color="#334155")

    draw_box(3.2, 3.6, 26.5, 11.0, "Веб-интерфейс WebWorkspace (React + TS)",
             "PrivacyWorkspace.tsx\nБинарный WebSocket → <canvas>\nSplit-View До/После, 4K и YouTube Live",
             fill="#FFFFFF", border="#2563EB", title_color="#1E3A8A")

    draw_box(33.0, 3.6, 31.0, 11.0, "АРМ оператора РПИ (Express + PostgreSQL)",
             "REST /api/ingest/{config,events,stats,camera-status}\nТаблицы: privacy_policies, video_sources, audit_logs\nТриггеры Fail-Closed и отчётность по 152-ФЗ",
             fill="#FFFFFF", border="#0D9488", title_color="#115E59")

    draw_box(67.3, 3.6, 29.5, 11.0, "3D-студия обучения (Mycelial Cortex)",
             "src/viz/pointcloud_studio/ (:8095)\nРеальная телеметрия 3 этапов (JSONL / CSV)\nСинхронный рост 3D-графа + экспорт 1080p MP4",
             fill="#FFFFFF", border="#9333EA", title_color="#581C87")

    ax.plot([97.2, 99.1, 99.1, 16.5], [47.3, 47.3, 20.1, 20.1], color="#2563EB", lw=1.6, ls="--", zorder=5)
    draw_arrow((16.5, 20.1), (16.5, 14.8), color="#2563EB", ls="--")
    ax.text(28.5, 20.1, "WebSocket (binary JPEG) + REST API", fontsize=7.6, fontweight="bold", color="#1D4ED8",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#BFDBFE", lw=0.8), zorder=6)

    ax.plot([89.5, 89.5, 48.5], [23.8, 21.4, 21.4], color="#0D9488", lw=1.6, ls="-", zorder=5)
    draw_arrow((48.5, 21.4), (48.5, 14.8), color="#0D9488")
    ax.text(68.5, 21.4, "Политики / События / Статистика (x-api-key)", fontsize=7.6, fontweight="bold", color="#0F766E",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#99F6E4", lw=0.8), zorder=6)

    draw_box(1.8, 22.8, 16.0, 11.2, "Модель YOLO26s-PII v2",
             "Веса .pt / ONNX CPU\nTeacher–Student Distill\nNight+Blur (imgsz 960)",
             fill="#F0FDFA", border="#0D9488", title_color="#115E59", sub_color="#134E4A")
    draw_arrow((17.8, 28.4), (22.2, 44.5), color="#0D9488", ls="--", rad=-0.10)

    plt.tight_layout(pad=0.4)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def generate_cp6_reliability_plot(m: dict[str, Any], out_path: Path) -> Path:
    """Строит чистую 2-панельную диаграмму CP-6 (анти-мерцание и время реакции Fail-Closed)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })

    exp2 = m["cp6"]["experiment_2_antiflicker"]
    exp3 = m["cp6"]["experiment_3_fail_closed"]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    ax = axes[0]
    modes = ["Только детекция\n(без трекера)", "ByteTrack\n(hold=0 кадров)", "ByteTrack +\nAnti-Flicker (hold=5)"]
    cont = [
        exp2["detection_only"]["mask_continuity_pct"],
        exp2["bytetrack_hold_0"]["mask_continuity_pct"],
        exp2["bytetrack_hold_5"]["mask_continuity_pct"],
    ]
    leak = [
        exp2["detection_only"]["leakage_rate_pct"],
        exp2["bytetrack_hold_0"]["leakage_rate_pct"],
        exp2["bytetrack_hold_5"]["leakage_rate_pct"],
    ]
    x = np.arange(len(modes))
    w = 0.35
    b1 = ax.bar(x - w / 2, cont, w, label="Непрерывность маскирования (%)", color="#059669", edgecolor="#FFFFFF")
    b2 = ax.bar(x + w / 2, leak, w, label="Процент «проблесков» / утечек (%)", color="#DC2626", edgecolor="#FFFFFF")
    ax.set_title("Эксперимент 2: Анти-мерцание (20% пропуски детектора)", fontsize=11.2, fontweight="bold", color="#0F172A", pad=10)
    ax.set_ylabel("Доля объектов (%)", fontsize=10, color="#334155")
    ax.set_ylim(0, 118)
    ax.set_xticks(x)
    ax.set_xticklabels(modes, fontsize=9.2, color="#1E293B")
    ax.grid(axis="y", linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.4)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A")

    ax = axes[1]
    sc_keys = ["corrupted_empty_frame", "inference_exception", "detector_uninitialized", "latency_timeout"]
    sc_labels = ["Пустой /\nбитый кадр", "Исключение\nинференса", "Модель не\nзагружена", "Таймаут\n(> 500 мс)"]
    avg_ms = [exp3[k]["avg_reaction_ms"] for k in sc_keys]
    max_ms = [exp3[k]["max_reaction_ms"] for k in sc_keys]
    x2 = np.arange(len(sc_keys))
    b3 = ax.bar(x2 - w / 2, avg_ms, w, label="Средняя реакция (мс)", color="#2563EB", edgecolor="#FFFFFF")
    b4 = ax.bar(x2 + w / 2, max_ms, w, label="Макс. реакция (мс)", color="#7C3AED", edgecolor="#FFFFFF")
    ax.set_title("Эксперимент 3: Реакция Fail-Closed (0.0% утечки в 200 тестах)", fontsize=11.2, fontweight="bold", color="#0F172A", pad=10)
    ax.set_ylabel("Время блокировки кадра (мс)", fontsize=10, color="#334155")
    ax.set_ylim(0, 38)
    ax.set_xticks(x2)
    ax.set_xticklabels(sc_labels, fontsize=9.2, color="#1E293B")
    ax.grid(axis="y", linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.6)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0F172A")
    ax.text(
        0.53, 0.94, "Утечка сырых кадров:\n0 из 200 (0.0%)",
        transform=ax.transAxes, ha="center", va="top", fontsize=9.0, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#10B981", lw=1.0),
    )

    plt.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def generate_all_assets(m: dict[str, Any], repo_url: str) -> dict[str, Path]:
    paths = {
        "qr": generate_qr_png(repo_url, DOCS_DIR / "git_repo_qr.png"),
        "evolution": generate_three_stage_evolution_plot(m, PLOTS_DIR / "04_three_stage_evolution.png"),
        "architecture": generate_system_architecture_diagram(PLOTS_DIR / "05_system_architecture.png"),
        "cp6_reliability": generate_cp6_reliability_plot(m, PLOTS_DIR / "05_cp6_reliability.png"),
    }
    for k, p in paths.items():
        print(f"[ASSET OK] {k}: {p} ({p.stat().st_size} bytes)")
    return paths


# =============================================================================
# DOCX STYLING, STANDARD WORD TOC (<w:sdt>) & KNITU / GOST 7.32-2017 HELPERS
# =============================================================================
import docx
from docx.shared import Pt, Mm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

# Печатная область A4: 210 - 30 - 15 = 165 мм = 9355 dxa
PRINT_WIDTH_DXA = 9355


def _set_run_font(run, name="Times New Roman", size_pt=14, bold=None, italic=None, color_rgb=(0, 0, 0)):
    run.font.name = name
    run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    run.font.color.rgb = RGBColor(*color_rgb)
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), name)


def _clean_style_fonts_and_outline(style, *, font_name="Times New Roman", size_pt=14, bold=True, outline_lvl=None):
    style.font.name = font_name
    style.font.size = Pt(size_pt)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    el = style.element
    rPr = el.find(qn("w:rPr"))
    if rPr is None:
        rPr = OxmlElement("w:rPr")
        el.append(rPr)
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if qn(attr) in rFonts.attrib:
            del rFonts.attrib[qn(attr)]
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), font_name)
    color_el = rPr.find(qn("w:color"))
    if color_el is None:
        color_el = OxmlElement("w:color")
        rPr.append(color_el)
    for attr in list(color_el.attrib.keys()):
        del color_el.attrib[attr]
    color_el.set(qn("w:val"), "000000")

    if outline_lvl is not None:
        pPr = el.find(qn("w:pPr"))
        if pPr is None:
            pPr = OxmlElement("w:pPr")
            el.insert(0, pPr)
        ol = pPr.find(qn("w:outlineLvl"))
        if ol is None:
            ol = OxmlElement("w:outlineLvl")
            pPr.append(ol)
        ol.set(qn("w:val"), str(outline_lvl))


def _ensure_toc_styles(doc: docx.Document):
    """Создаёт или настраивает стили TOC 1, TOC 2 и Hyperlink для чистого Содержания в Word."""
    styles = doc.styles
    for style_id, name, left_dxa in (("TOC1", "toc 1", 0), ("TOC2", "toc 2", 709)):
        try:
            st = styles[name]
        except KeyError:
            st = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.element.set(qn("w:styleId"), style_id)
        st.font.name = "Times New Roman"
        st.font.size = Pt(14)
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.paragraph_format.line_spacing = 1.25
        st.paragraph_format.space_before = Pt(2)
        st.paragraph_format.space_after = Pt(2)
        st.paragraph_format.first_line_indent = Mm(0)
        pPr = st.element.get_or_add_pPr()
        if left_dxa:
            ind = pPr.find(qn("w:ind"))
            if ind is None:
                ind = OxmlElement("w:ind")
                pPr.append(ind)
            ind.set(qn("w:left"), str(left_dxa))
            ind.set(qn("w:firstLine"), "0")
        tabs = pPr.find(qn("w:tabs"))
        if tabs is not None:
            pPr.remove(tabs)
        tabs = parse_xml(f'<w:tabs {nsdecls("w")}><w:tab w:val="right" w:leader="dot" w:pos="{PRINT_WIDTH_DXA}"/></w:tabs>')
        pPr.append(tabs)
        _clean_style_fonts_and_outline(st, size_pt=14, bold=False)

    # Характер-стиль Hyperlink (без синего подчёркивания в оглавлении)
    try:
        hst = styles["Hyperlink"]
    except KeyError:
        hst = styles.add_style("Hyperlink", WD_STYLE_TYPE.CHARACTER)
    hst.font.name = "Times New Roman"
    hst.font.size = Pt(14)
    hst.font.color.rgb = RGBColor(0, 0, 0)
    hst.font.underline = False


def _enable_update_fields(doc: docx.Document):
    settings_el = doc.settings.element
    if settings_el.find(qn("w:updateFields")) is None:
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings_el.append(uf)


def _add_page_number_footer(section):
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Mm(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    _set_run_font(run, size_pt=12)
    for tag, attr in [
        ("fldChar", {"w:fldCharType": "begin"}),
        ("instrText", {}),
        ("fldChar", {"w:fldCharType": "separate"}),
        ("fldChar", {"w:fldCharType": "end"}),
    ]:
        el = OxmlElement(f"w:{tag}")
        for k, v in attr.items():
            el.set(qn(k), v)
        if tag == "instrText":
            el.set(qn("xml:space"), "preserve")
            el.text = " PAGE "
        run._r.append(el)


def _set_cell_margins(cell, top=65, bottom=65, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_cell_shading(cell, hex_color):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def _set_table_borders(table, color="64748B", sz="4"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def _set_table_borderless(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


RPI_TEMPLATE_PATH = Path(r"C:\Studies\RPI\coursework\Курсовая_РПИ_АРМ_видеонаблюдения_с_диаграммами.docx")


def _replace_para_text(par_el, text: str, *, bold: bool | None = None, underline: bool | None = None):
    """Аккуратно заменяет текст в первом <w:r> параграфа, сохраняя шрифт и свойства из РПИ-шаблона."""
    runs = par_el.findall(qn("w:r"))
    if not runs:
        return
    r0 = runs[0]
    for extra in runs[1:]:
        par_el.remove(extra)
    for child in list(r0):
        if child.tag != qn("w:rPr"):
            r0.remove(child)
    rPr = r0.find(qn("w:rPr"))
    if rPr is None:
        rPr = OxmlElement("w:rPr")
        r0.insert(0, rPr)
    if bold is not None:
        b = rPr.find(qn("w:b"))
        if bold:
            if b is None:
                b = OxmlElement("w:b")
                rPr.append(b)
            elif qn("w:val") in b.attrib:
                del b.attrib[qn("w:val")]
        else:
            if b is None:
                b = OxmlElement("w:b")
                rPr.append(b)
            b.set(qn("w:val"), "0")
    if underline is not None:
        u = rPr.find(qn("w:u"))
        if underline:
            if u is None:
                u = OxmlElement("w:u")
                rPr.append(u)
            u.set(qn("w:val"), "single")
        elif u is not None:
            rPr.remove(u)
    t_el = OxmlElement("w:t")
    t_el.set(qn("xml:space"), "preserve")
    t_el.text = text
    r0.append(t_el)


def _set_split_underline_line(par_el, left_text: str, right_text: str, *, use_tab: bool = True, underline_right: bool = True):
    """Форматирует строку подписи с левым текстом и правым ФИО/должностью в стиле титульника РПИ."""
    runs = par_el.findall(qn("w:r"))
    if not runs:
        return
    base_rPr = runs[0].find(qn("w:rPr"))
    for extra in runs[1:]:
        par_el.remove(extra)
    for child in list(runs[0]):
        if child.tag != qn("w:rPr"):
            runs[0].remove(child)
    t1 = OxmlElement("w:t")
    t1.set(qn("xml:space"), "preserve")
    t1.text = left_text
    runs[0].append(t1)
    if use_tab:
        runs[0].append(OxmlElement("w:tab"))

    r2 = OxmlElement("w:r")
    if base_rPr is not None:
        rPr2 = parse_xml(base_rPr.xml) if hasattr(base_rPr, "xml") else OxmlElement("w:rPr")
        from copy import deepcopy
        rPr2 = deepcopy(base_rPr)
    else:
        rPr2 = OxmlElement("w:rPr")
    if underline_right:
        u = rPr2.find(qn("w:u"))
        if u is None:
            u = OxmlElement("w:u")
            rPr2.append(u)
        u.set(qn("w:val"), "single")
    r2.append(rPr2)
    t2 = OxmlElement("w:t")
    t2.set(qn("xml:space"), "preserve")
    t2.text = right_text
    r2.append(t2)
    par_el.append(r2)


class GostDoc:
    """Обёртка над python-docx на базе эталонного РПИ-шаблона КНИТУ (ГОСТ 7.32-2017)."""

    def __init__(self):
        if not RPI_TEMPLATE_PATH.exists():
            raise FileNotFoundError(f"Не найден шаблон КНИТУ/РПИ: {RPI_TEMPLATE_PATH}")
        self.doc = docx.Document(str(RPI_TEMPLATE_PATH))
        _enable_update_fields(self.doc)

        sec = self.doc.sections[0]
        sec.page_width = Mm(210)
        sec.page_height = Mm(297)
        sec.left_margin = Mm(30)
        sec.right_margin = Mm(15)
        sec.top_margin = Mm(20)
        sec.bottom_margin = Mm(20)
        sec.different_first_page_header_footer = True

        self.figures_embedded: list[str] = []
        self.toc_entries: list[tuple[int, str, str, int]] = []
        self._bm_seq = 500
        self._first_after_normo = True

        body = self.doc.element.body
        children = list(body)
        # Удаляем содержимое РПИ начиная с [80] (после [79] page break после Листа нормоконтролёра), оставляя sectPr
        for el in children[80:]:
            if el.tag != qn("w:sectPr"):
                body.remove(el)

        # Забираем актуальный список элементов 0..79 после удаления хвоста
        front = list(body)
        self._toc_sdt = front[34]
        self._intro_heading_p = front[36]
        self._zadanie_heading_p = front[47]
        self._normo_heading_p = front[62]

        # 1) Обновляем Титульный лист ([13], [14], [15], [20], [22])
        _replace_para_text(front[13], "КУРСОВОЙ ПРОЕКТ", bold=True)
        _replace_para_text(front[14], "по дисциплине «Машинное обучение»", bold=False)
        _replace_para_text(
            front[15],
            "на тему «Разработка системы автоматической анонимизации персональных данных "
            "в видеопотоке с использованием методов компьютерного зрения»",
            bold=False,
        )
        _set_split_underline_line(
            front[20],
            "Руководитель______________",
            " доцент кафедры ИСУИР   Ахметшин Д.А.",
            use_tab=True,
            underline_right=True,
        )
        _set_split_underline_line(
            front[22],
            "Нормоконтролер_____________",
            " доцент кафедры ИСУИР   Ахметшин Д.А.",
            use_tab=True,
            underline_right=True,
        )

        # 2) Заменяем абзацы ВВЕДЕНИЯ РПИ ([37..45]) на пустую закладку; реальное Введение вставится до [46]
        self._intro_anchor_p = front[36]
        for idx in range(37, 46):
            body.remove(front[idx])

        # 3) Обновляем поля З А Д А Н И Е ([48..60], чтобы строго осталось на 1 странице)
        _replace_para_text(
            front[48],
            "на курсовой проект студенту кафедры ИСУИР Абдуллину Руслану Ильшатовичу",
        )
        _replace_para_text(
            front[50],
            "Тема проекта: разработка системы автоматической анонимизации персональных данных "
            "в видеопотоке с использованием методов компьютерного зрения",
        )
        _replace_para_text(
            front[52],
            "Исходные данные к проекту: требования Федерального закона № 152-ФЗ «О персональных данных», "
            "ГОСТ Р 50577-2018, наборы WIDER FACE / Russian Plates / CCTV",
        )
        _replace_para_text(
            front[54],
            "Содержание расчетно-пояснительной записки (перечень подлежащих разработке вопросов): "
            "анализ предметной области и выбор стека; архитектура и алгоритмы (YOLO26s-PII v2, "
            "8D Kalman+DIoU, Lookahead=8, 2-Stage Mosaic, Person-Head Fallback, Fail-Closed); "
            "3-табличная БД PostgreSQL; эксперименты CP-3 и CP-6; заключение; список литературы",
        )
        _replace_para_text(
            front[56],
            "Перечень графического материала (схемной документации): схема архитектуры, схемы данных, "
            "графики обучения и экспериментов, сравнение «До / После», презентация",
        )
        _replace_para_text(
            front[60],
            "Руководитель проекта _________________(    Ахметшин Д.А.    )",
        )
        _replace_para_text(
            front[77],
            "Нормоконтролер __________________          Ахметшин Д.А.",
        )

        # 4) Вешаем закладки для ВВЕДЕНИЯ, З А Д А Н И Е, ЛИСТ НОРМОКОНТРОЛЕРА
        for el_p, bm, title_txt, approx_pg in (
            (self._intro_heading_p, "_Toc2026001", "ВВЕДЕНИЕ", 4),
            (self._zadanie_heading_p, "_Toc2026002", "З А Д А Н И Е", 5),
            (self._normo_heading_p, "_Toc2026003", "ЛИСТ НОРМОКОНТРОЛЕРА", 6),
        ):
            self._rebind_bookmark(el_p, bm)
            self.toc_entries.append((1, title_txt, bm, approx_pg))

    def _rebind_bookmark(self, p_el, bm_name: str):
        for old in list(p_el.findall(qn("w:bookmarkStart"))) + list(p_el.findall(qn("w:bookmarkEnd"))):
            p_el.remove(old)
        self._bm_seq += 1
        bm_id = str(self._bm_seq)
        b_start = OxmlElement("w:bookmarkStart")
        b_start.set(qn("w:id"), bm_id)
        b_start.set(qn("w:name"), bm_name)
        b_end = OxmlElement("w:bookmarkEnd")
        b_end.set(qn("w:id"), bm_id)
        pPr = p_el.find(qn("w:pPr"))
        insert_idx = list(p_el).index(pPr) + 1 if pPr is not None else 0
        p_el.insert(insert_idx, b_start)
        p_el.append(b_end)

    def _attach_bookmark(self, par, bm_name: str):
        self._bm_seq += 1
        bm_id = str(self._bm_seq)
        b_start = OxmlElement("w:bookmarkStart")
        b_start.set(qn("w:id"), bm_id)
        b_start.set(qn("w:name"), bm_name)
        b_end = OxmlElement("w:bookmarkEnd")
        b_end.set(qn("w:id"), bm_id)
        p_el = par._p
        pPr = p_el.find(qn("w:pPr"))
        insert_idx = list(p_el).index(pPr) + 1 if pPr is not None else 0
        p_el.insert(insert_idx, b_start)
        p_el.append(b_end)

    def p(self, text: str, *, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
          indent=True, size=14, line_spacing=1.5, space_before=0, space_after=0,
          keep_with_next=False, page_break_before=False):
        par = self.doc.add_paragraph()
        par.alignment = align
        par.paragraph_format.first_line_indent = Mm(12.5) if indent else Mm(0)
        par.paragraph_format.line_spacing = line_spacing
        par.paragraph_format.space_before = Pt(space_before)
        par.paragraph_format.space_after = Pt(space_after)
        par.paragraph_format.keep_with_next = keep_with_next
        par.paragraph_format.page_break_before = page_break_before
        run = par.add_run(text)
        _set_run_font(run, size_pt=size, bold=bold, italic=italic)
        return par

    def bullet(self, text: str):
        return self.p("— " + text, indent=True, space_after=1)

    def h1(self, text: str, *, center=False, page_break=True, approx_page: int = 7):
        title = text.upper()
        if self._first_after_normo:
            page_break = False
            self._first_after_normo = False
        par = self.doc.add_paragraph(style="Heading 1")
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
        par.paragraph_format.first_line_indent = Mm(0)
        par.paragraph_format.page_break_before = page_break
        par.paragraph_format.space_before = Pt(0)
        par.paragraph_format.space_after = Pt(10)
        par.paragraph_format.keep_with_next = True
        run = par.add_run(title)
        _set_run_font(run, size_pt=14, bold=True)
        bm_name = f"_Toc2026{len(self.toc_entries) + 1:03d}"
        self._attach_bookmark(par, bm_name)
        self.toc_entries.append((1, title.replace("\n", " "), bm_name, approx_page))
        return par

    def h2(self, text: str, *, approx_page: int = 5):
        par = self.doc.add_paragraph(style="Heading 2")
        par.alignment = WD_ALIGN_PARAGRAPH.LEFT
        par.paragraph_format.first_line_indent = Mm(12.5)
        par.paragraph_format.space_before = Pt(10)
        par.paragraph_format.space_after = Pt(4)
        par.paragraph_format.keep_with_next = True
        run = par.add_run(text)
        _set_run_font(run, size_pt=14, bold=True)
        bm_name = f"_Toc2026{len(self.toc_entries) + 1:03d}"
        self._attach_bookmark(par, bm_name)
        self.toc_entries.append((2, text, bm_name, approx_page))
        return par

    def table(self, caption: str, headers: list[str], rows: list[list[str]],
              col_widths_cm: list[float] | None = None, font_pt: int = 11,
              page_break_before_caption: bool = False):
        self.p(
            caption,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            indent=False,
            size=13,
            space_before=6,
            space_after=4,
            keep_with_next=True,
            page_break_before=page_break_before_caption,
        )
        tbl = self.doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        _set_table_borders(tbl)

        hdr_row = tbl.rows[0]
        trPr = hdr_row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:tblHeader"))
        trPr.append(OxmlElement("w:cantSplit"))
        for ci, text in enumerate(headers):
            cell = hdr_row.cells[ci]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(cell, "E2E8F0")
            _set_cell_margins(cell, 55, 55, 85, 85)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Mm(0)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(text)
            _set_run_font(r, size_pt=font_pt, bold=True)

        for ri, rdata in enumerate(rows):
            row = tbl.rows[ri + 1]
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            bg = "F8FAFC" if ri % 2 == 1 else "FFFFFF"
            for ci, val in enumerate(rdata):
                cell = row.cells[ci]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                if bg != "FFFFFF":
                    _set_cell_shading(cell, bg)
                _set_cell_margins(cell, 45, 45, 80, 80)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.first_line_indent = Mm(0)
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(str(val))
                _set_run_font(r, size_pt=font_pt, bold=(ri == len(rows) - 1 and str(val).startswith("Итого")))

        if col_widths_cm:
            for row in tbl.rows:
                for ci, w_cm in enumerate(col_widths_cm):
                    row.cells[ci].width = Mm(w_cm * 10.0)

        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(4)
        sp.paragraph_format.line_spacing = 1.0
        return tbl

    def figure(self, img_path: Path, caption: str, width_cm: float = 13.8):
        if not img_path.exists():
            raise FileNotFoundError(f"Отсутствует изображение для вставки: {img_path}")
        p_img = self.doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.first_line_indent = Mm(0)
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(3)
        p_img.paragraph_format.line_spacing = 1.0
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(str(img_path), width=Mm(width_cm * 10.0))

        self.p(caption, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=12,
               line_spacing=1.15, space_before=0, space_after=8)
        self.figures_embedded.append(str(img_path.relative_to(PROJECT_ROOT)))

    def code_block(self, lines: list[str]):
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_table_borders(tbl, color="CBD5E1", sz="4")
        tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        cell = tbl.rows[0].cells[0]
        cell.width = Mm(165)
        _set_cell_shading(cell, "F8FAFC")
        _set_cell_margins(cell, 70, 70, 120, 120)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Mm(0)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run("\n".join(lines))
        _set_run_font(r, name="Consolas", size_pt=10)
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(3)
        sp.paragraph_format.line_spacing = 1.0

    def populate_rpi_toc_sdt(self):
        """Заполняет родной <w:sdt> РПИ-шаблона БЕЗ строки «СОДЕРЖАНИЕ» внутри, на стилях 12 (toc 1) и 23 (toc 2)."""
        sdtContent = self._toc_sdt.find(qn("w:sdtContent"))
        for child in list(sdtContent):
            sdtContent.remove(child)

        if not self.toc_entries:
            raise RuntimeError("TOC entries must be collected before populating SDT")

        for idx, (lvl, title, bm_name, approx_pg) in enumerate(self.toc_entries):
            style_id = "12" if lvl == 1 else "23"
            ind_left = 'w:left="425"' if lvl == 2 else 'w:left="0"'
            p = OxmlElement("w:p")
            p.append(parse_xml(
                f'<w:pPr {nsdecls("w")}>'
                f'<w:pStyle w:val="{style_id}"/>'
                f'<w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{PRINT_WIDTH_DXA}"/></w:tabs>'
                f'<w:spacing w:before="0" w:after="40" w:line="320" w:lineRule="auto"/>'
                f'<w:ind {ind_left} w:firstLine="0"/>'
                f'<w:jc w:val="left"/>'
                f'</w:pPr>'
            ))

            r_pr_xml = (
                '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"/>'
                '<w:b w:val="0"/><w:i w:val="0"/><w:noProof/><w:color w:val="000000"/><w:u w:val="none"/>'
                '<w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr>'
            )

            if idx == 0:
                p.append(parse_xml(f'<w:r {nsdecls("w")}>{r_pr_xml}<w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'))
                p.append(parse_xml(f'<w:r {nsdecls("w")}>{r_pr_xml}<w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r>'))
                p.append(parse_xml(f'<w:r {nsdecls("w")}>{r_pr_xml}<w:fldChar w:fldCharType="separate"/></w:r>'))

            hl = OxmlElement("w:hyperlink")
            hl.set(qn("w:anchor"), bm_name)
            hl.set(qn("w:history"), "1")

            r_title = parse_xml(f'<w:r {nsdecls("w")}>{r_pr_xml}<w:t xml:space="preserve"></w:t></w:r>')
            r_title.find(qn("w:t")).text = title
            hl.append(r_title)

            hl.append(parse_xml(f'<w:r {nsdecls("w")}>{r_pr_xml}<w:tab/></w:r>'))
            hl.append(parse_xml(f'<w:r {nsdecls("w")}>{r_pr_xml}<w:fldChar w:fldCharType="begin"/></w:r>'))
            hl.append(parse_xml(f'<w:r {nsdecls("w")}>{r_pr_xml}<w:instrText xml:space="preserve"> PAGEREF {bm_name} \\h </w:instrText></w:r>'))
            hl.append(parse_xml(f'<w:r {nsdecls("w")}>{r_pr_xml}<w:fldChar w:fldCharType="separate"/></w:r>'))
            hl.append(parse_xml(f'<w:r {nsdecls("w")}>{r_pr_xml}<w:t>{approx_pg}</w:t></w:r>'))
            hl.append(parse_xml(f'<w:r {nsdecls("w")}>{r_pr_xml}<w:fldChar w:fldCharType="end"/></w:r>'))
            p.append(hl)

            if idx == len(self.toc_entries) - 1:
                p.append(parse_xml(f'<w:r {nsdecls("w")}>{r_pr_xml}<w:fldChar w:fldCharType="end"/></w:r>'))

            sdtContent.append(p)


# =============================================================================
# FRONT MATTER: TITLE PAGE, З А Д А Н И Е, ЛИСТ НОРМОКОНТРОЛЕРА, СОДЕРЖАНИЕ
# =============================================================================

def _add_title_page(g: GostDoc):
    """Титульный лист строго по образцу ФГБОУ ВО «КНИТУ» (кафедра ИСУИР, гр. 831-71)."""
    for line in (
        "МИНОБРНАУКИ РОССИИ",
        "федеральное государственное бюджетное",
        "образовательное учреждение высшего образования",
        "«Казанский национальный исследовательский",
        "технологический университет»",
        "(ФГБОУ ВО «КНИТУ»)",
    ):
        g.p(line, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=14, line_spacing=1.15)

    g.p("", indent=False, size=10, line_spacing=1.0, space_after=8)

    for line in (
        "Кафедра Интеллектуальных систем и управления информационными ресурсами",
        "Направление (специальность) 01.03.02 «Прикладная математика и информатика»",
        "Направленность (профиль, специализации) Прикладная математика и информатика",
        "Группа 831-71",
    ):
        g.p(line, align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=14, line_spacing=1.25)

    g.p("", indent=False, size=14, line_spacing=1.0, space_after=14)
    g.p("КУРСОВАЯ РАБОТА", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=16, line_spacing=1.2, space_after=4)
    g.p("по дисциплине «Машинное обучение»", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=14, line_spacing=1.2, space_after=6)
    g.p(
        "на тему «Разработка системы автоматической анонимизации персональных данных "
        "в видеопотоке с использованием методов компьютерного зрения»",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=14, line_spacing=1.3, space_after=22
    )

    tbl = g.doc.add_table(rows=6, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borderless(tbl)
    sig_rows = [
        ("Исполнитель ______________", "Абдуллин Р.И."),
        ("(дата, подпись)", "(Ф.И.О.)"),
        ("Руководитель ______________", "доцент кафедры ИСУИР Ахметшин Д.А."),
        ("(дата, подпись)", "(должность, Ф.И.О.)"),
        ("Нормоконтролер ______________", "доцент кафедры ИСУИР Ахметшин Д.А."),
        ("(дата, подпись)", "(должность, Ф.И.О.)"),
    ]
    for ri, (left_t, right_t) in enumerate(sig_rows):
        is_hint = ri % 2 == 1
        sz = 10 if is_hint else 13
        row = tbl.rows[ri]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for ci, (txt, w_mm) in enumerate(((left_t, 82), (right_t, 83))):
            cell = row.cells[ci]
            cell.width = Mm(w_mm)
            _set_cell_margins(cell, 15 if is_hint else 65, 50 if is_hint else 10, 15, 15)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if ci == 1 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Mm(0)
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(txt)
            _set_run_font(r, size_pt=sz, italic=is_hint)

    g.p("", indent=False, size=12, line_spacing=1.0, space_after=14)
    g.p("Работа (проект) защищена с оценкой ________________________", align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=14, line_spacing=1.3)
    g.p("Руководитель _____________________________________________", align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=14, line_spacing=1.15)
    g.p("(дата, подпись)", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=10, italic=True, line_spacing=1.0, space_after=22)
    g.p("Казань, 2026 г.", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=14, line_spacing=1.15)


def _add_zadanie_page(g: GostDoc):
    """Страница 2: З А Д А Н И Е на курсовую работу по образцу КНИТУ."""
    g.p("З А Д А Н И Е", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=14,
        line_spacing=1.2, space_after=12, page_break_before=True)
    g.p("на курсовую работу студенту кафедры ИСУИР гр. 831-71 Абдуллину Руслану Ильшатовичу",
        align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=13, line_spacing=1.35, space_after=8)

    items = [
        ("Тема работы: ",
         "разработка системы автоматической анонимизации персональных данных в видеопотоке с использованием методов компьютерного зрения."),
        ("Исходные данные к работе: ",
         "требования Федерального закона № 152-ФЗ «О персональных данных» и ГОСТ Р 50577-2018; открытые выборки изображений WIDER FACE, Russian License Plates, Keremberke License Plates и публичные видеопотоки CCTV / RTSP / HLS."),
        ("Содержание расчётно-пояснительной записки: ",
         "введение; анализ предметной области, аналогов и выбор технологического стека; проектирование модульной архитектуры, алгоритмов стабилизации (8D Kalman+DIoU, Lookahead=8, 2-Stage Vehicle Mosaic, Person-Head Fallback, Fail-Closed) и БД (3 проектные таблицы в PostgreSQL 16); формирование pii_dataset / pii_dataset_v2 (Teacher–Student CCTV-дистилляция) и трёхэтапное обучение моделей (YOLO26n-PII, YOLO26s-PII v1/v2); экспериментальное исследование (CP-3, Night+Blur Stress Test, CP-6); заключение; список использованных источников; приложение А."),
        ("Перечень графического материала: ",
         "мультимедийная презентация (8 слайдов с демонстрационным видеороликом), схема архитектуры системы, графики обучения и бенчмарков, визуализация Split-View «До / После»."),
        ("Консультанты по работе: ", "—"),
    ]
    for label, body in items:
        par = g.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        par.paragraph_format.first_line_indent = Mm(0)
        par.paragraph_format.line_spacing = 1.35
        par.paragraph_format.space_before = Pt(2)
        par.paragraph_format.space_after = Pt(6)
        _set_run_font(par.add_run(label), size_pt=13, bold=True)
        _set_run_font(par.add_run(body), size_pt=13, bold=False)

    g.p("", indent=False, size=12, line_spacing=1.0, space_after=14)
    g.p("Дата выдачи задания «_____» ___________________ 2026 г.", align=WD_ALIGN_PARAGRAPH.LEFT,
        indent=False, size=13, line_spacing=1.3, space_after=12)
    g.p("Руководитель работы ___________________   (доцент каф. ИСУИР Ахметшин Д.А.)",
        align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=13, line_spacing=1.3)
    g.p("                                      (подпись)                                     (должность, Ф.И.О.)",
        align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=10, italic=True, line_spacing=1.0)


def _add_normocontrol_page(g: GostDoc):
    """Страница 3: ЛИСТ НОРМОКОНТРОЛЕРА по образцу КНИТУ."""
    g.p("ЛИСТ НОРМОКОНТРОЛЁРА", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=14,
        line_spacing=1.2, space_after=10, page_break_before=True)
    for line in (
        "1. Лист является обязательным приложением к пояснительной записке курсовой работы.",
        "2. Нормоконтролёр имеет право возвращать документацию без рассмотрения в случаях:",
        "   — нарушения установленной комплектности;",
        "   — отсутствия обязательных подписей;",
        "   — нечёткого выполнения текстового и графического материала.",
        "3. Устранение ошибок, указанных нормоконтролёром, обязательно.",
    ):
        g.p(line, align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=12, line_spacing=1.25, space_after=2)

    g.p("П е р е ч е н ь", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=13,
        line_spacing=1.2, space_before=8, space_after=2)
    g.p("замечаний и предложений нормоконтролёра по курсовой работе студента",
        align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=12, line_spacing=1.2, space_after=2)
    g.p("гр. 831-71 Р.И. Абдуллина", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=13,
        line_spacing=1.2, space_after=0)
    g.p("(группа, инициалы, фамилия)", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=10,
        italic=True, line_spacing=1.0, space_after=6)

    tbl = g.doc.add_table(rows=7, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl, color="334155", sz="4")
    headers = [
        "Лист\n(страница)",
        "Условное обозначение\n(код ошибки)",
        "Содержание замечаний и предложений со ссылкой на нормативный документ, стандарт или типовую документацию",
    ]
    widths_mm = [26, 36, 103]
    hdr_row = tbl.rows[0]
    hdr_row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    hdr_row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for ci, h_txt in enumerate(headers):
        c = hdr_row.cells[ci]
        c.width = Mm(widths_mm[ci])
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(c, "E2E8F0")
        _set_cell_margins(c, 50, 50, 70, 70)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Mm(0)
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.space_after = Pt(0)
        _set_run_font(p.add_run(h_txt), size_pt=10.5, bold=True)

    for ri in range(1, 7):
        row = tbl.rows[ri]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        trH = OxmlElement("w:trHeight")
        trH.set(qn("w:val"), "520")
        trH.set(qn("w:hRule"), "atLeast")
        trPr.append(trH)
        for ci in range(3):
            c = row.cells[ci]
            c.width = Mm(widths_mm[ci])
            _set_cell_margins(c, 40, 40, 70, 70)
            p = c.paragraphs[0]
            p.paragraph_format.first_line_indent = Mm(0)
            p.paragraph_format.space_after = Pt(0)
            _set_run_font(p.add_run(""), size_pt=11)

    g.p("", indent=False, size=12, line_spacing=1.0, space_after=10)
    g.p("Дата «_____» ___________________ 2026 г.", align=WD_ALIGN_PARAGRAPH.LEFT,
        indent=False, size=13, line_spacing=1.25, space_after=10)
    g.p("Нормоконтролёр ___________________   Ахметшин Д.А.",
        align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=13, line_spacing=1.25)
    g.p("                              (подпись)                           (инициалы, фамилия)",
        align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=10, italic=True, line_spacing=1.0)


# =============================================================================
# BODY CHAPTERS (CONCISE ~3,300–3,700 WORDS, 10 SHARP FIGURES, ~28–32 PAGES)
# =============================================================================

def _add_intro(g: GostDoc, m: dict[str, Any]):
    g.h1("ВВЕДЕНИЕ", center=True, approx_page=5)
    g.p(
        "Актуальность темы. Расширение систем городского, дорожного и объектового видеонаблюдения (CCTV) "
        "приводит к массовой фиксации биометрических персональных данных (изображений лиц) и государственных "
        "регистрационных знаков транспортных средств (ПДн). Согласно ст. 11 и ст. 19 Федерального закона "
        "№ 152-ФЗ «О персональных данных» [1], передача и отображение необработанного видеопотока требуют "
        "автоматического обезличивания в реальном времени до записи в архив или вывода на экран оператора [13]."
    )
    g.p(
        "Типовые предобученные детекторы оказываются несостоятельными в реальных CCTV-сценах по трём причинам: "
        "большинство лиц занимает менее 1% площади кадра, ночью возникает смаз движения (motion blur) и засветка "
        "фарами, а покадровая детекция создаёт опасные «проблески» неразмытых объектов и не гарантирует защиту "
        "при сбое модели. Таким образом, недостаточно просто запустить готовую модель YOLO — требуется "
        "комплексный инженерный конвейер стабилизации, дообучения и защитного отказа."
    )
    g.p(
        "Целью курсовой работы является проектирование, обучение и исследование системы автоматической "
        "нейросетевой анонимизации персональных данных в видеопотоке реального времени с межкадровой "
        "стабилизацией, механизмом Fail-Closed и интеграцией с веб-интерфейсом и БД."
    )
    g.p("Для достижения цели решены следующие задачи:")
    for task in (
        "проведён анализ предметной области, требований 152-ФЗ и аналогов, выбран стек технологий;",
        "сформирован датасет pii_dataset (4 065 кадров) и расширен до pii_dataset_v2 (4 327 обучающих кадров) методом Teacher–Student CCTV-дистилляции;",
        "реализовано трёхэтапное обучение (YOLO26n-PII → YOLO26s-PII v1 Night+Blur → YOLO26s-PII v2 Distill) и сравнение с YOLOv8n-PII и YOLOE-26m-seg;",
        "разработано ядро стабилизации и защиты (2-Stage Vehicle Mosaic, SceneContextGate + HSV-фильтр фар, Person-Head Fallback, 8D Kalman+DIoU, Lookahead=8, FailClosedGuard) и спроектирована 3-табличная схема БД в PostgreSQL 16;",
        "проведены эксперименты CP-3 и CP-6, создана 3D-визуализация обучения (Mycelial Cortex) и интеграция с FastAPI и PostgreSQL."
    ):
        g.bullet(task)

    g.p(
        "Собственный инженерный вклад автора выходит за рамки применения стандартных весов и включает: "
        "кросс-доразметку Partial Labels и CCTV-дистилляцию данных; ночную аугментационную схему Night+Blur; "
        "2-стадийную мозаику автомобилей; контекстный фильтр фар и голов пешеходов; 8D трекер Kalman+DIoU с окном "
        "Lookahead=8 и двухуровневый сторожевой контур Fail-Closed."
    )


def _add_chapter_1(g: GostDoc, m: dict[str, Any]):
    g.h1("1. АНАЛИЗ ПРЕДМЕТНОЙ ОБЛАСТИ И ТЕХНОЛОГИЧЕСКИЙ СТЕК", approx_page=7)

    ds = m["dataset_stats"]
    g.h2("1.1. Правовые требования и специфика видеопотоков CCTV", approx_page=7)
    g.p(
        f"Федеральный закон № 152-ФЗ [1] и ГОСТ Р 50577-2018 [3] относят изображения лиц и госномера к сведениям, "
        f"позволяющим идентифицировать субъекта [13]. Система должна обеспечивать темп не ниже 25 FPS на Full HD, "
        f"отсутствие межкадровых проблесков и полную блокировку сырого кадра при сбое (Fail-Closed). Статистика "
        f"базового датасета ({ds['total_images']} кадров, {ds['total_boxes']} объектов) подтверждает сложность CCTV: "
        f"медианная площадь лица составляет {ds['scale_stats']['face_median_area_pct']:.3f}% кадра (79,5% лиц меньше 1%), "
        f"госномера — {ds['scale_stats']['plate_median_area_pct']:.3f}%, причём ночью добавляются шумы ISO и блики фар."
    )

    g.h2("1.2. Сравнительный анализ существующих аналогов", approx_page=8)
    g.p("Сравнение промышленных и открытых систем анонимизации видео представлено в таблице 1.1.")
    g.table(
        "Таблица 1.1 — Сравнительный анализ систем анонимизации видеопотока",
        ["Решение", "Классы ПДн", "Развёртывание", "Стабилизация", "Fail-Closed", "Ограничения"],
        [
            ["AXIS Live Privacy Shield", "Люди / силуэт", "Edge (камеры AXIS)", "Сглаживание", "Нет", "Привязка к вендору, нет РФ-номеров"],
            ["Milestone / Genetec", "Статические зоны", "VMS-сервер", "Зависит от плагина", "Частично", "Дорогие лицензии, закрытый код"],
            ["Brighter AI (SaaS)", "Лица, номера", "Облако", "Офлайн", "Нет", "Передача сырого видео в облако (риск 152-ФЗ)"],
            ["Deface / OpenCV YuNet", "Только лица", "Локально", "Покадрово", "Нет", "Нет номеров, проблески, слабый Recall ночью"],
            ["Разрабатываемая система", "Лица + номера", "Локально GPU / ONNX", "8D Kalman + Lookahead=8", "Строгий (0% утечек)", "Стойкость ночью + интеграция с РПИ и WebWorkspace"],
        ],
        col_widths_cm=[3.2, 2.2, 2.5, 2.8, 2.3, 3.5],
        font_pt=10,
    )

    g.h2("1.3. Итоговый выбор инструментов и технологий", approx_page=8)
    g.p(
        "Для решения поставленных задач в конце этапа анализа выбран модульный стек технологий с локальным "
        "исполнением на GPU NVIDIA RTX 4070 (12 ГБ VRAM) и поддержкой CPU ONNX (таблица 1.2)."
    )
    g.table(
        "Таблица 1.2 — Обоснованный технологический стек программного комплекса",
        ["Уровень", "Выбранные технологии", "Роль в системе"],
        [
            ["Языки программирования", "Python 3.11, TypeScript / JavaScript", "CV-конвейер, обучение, REST/WS-сервер, веб-клиент"],
            ["ML и компьютерное зрение", "PyTorch 2.8+cu128, Ultralytics YOLO26s/n [18], OpenCV 5.0 [8], ONNX Runtime 1.32, Albumentations", "Обучение (AMP FP16), 2-Stage Mosaic, HSV-фильтры, Kalman+DIoU, CPU-экспорт"],
            ["Сервер и клиент (UI)", "FastAPI, Uvicorn, WebSocket [12; 14; 15], React + Vite + Tailwind + Express (WebWorkspace)", "Потоковая выдача на <canvas>, Split-View «До / После», смена политик"],
            ["База данных и аудит", "PostgreSQL 16 [16; 17]", "Хранение 3 проектных таблиц (политики, источники, аудит Fail-Closed)"],
            ["Данные и визуализация", "pii_dataset_v2 (4 327 кадров, 11 334 бокса), Mycelial Cortex (:8095)", "Teacher–Student дистилляция, 3D-граф эволюции обучения"],
        ],
        col_widths_cm=[3.4, 6.2, 6.9],
        font_pt=10,
    )


def _add_chapter_2(g: GostDoc, m: dict[str, Any]):
    g.h1("2. ПРОЕКТИРОВАНИЕ АРХИТЕКТУРЫ, АЛГОРИТМОВ И БАЗЫ ДАННЫХ", approx_page=9)

    g.h2("2.1. Модульная архитектура и собственный инженерный вклад", approx_page=9)
    g.p(
        "Ядро системы AnonymizationPipeline (рисунок 2.1) объединяет захват видео (RTSP/HLS/YouTube Live/MP4), "
        "нейросетевой детектор YOLO26s-PII v2 (DFL-free архитектура нового поколения без этапа NMS [18]), "
        "контекстный и трекинговый слои стабилизации, фильтры маскирования (blur/pixelate/fill, strength=1..10) "
        "и двухуровневый защитный отказ FailClosedGuard [13]."
    )
    g.figure(
        PLOTS_DIR / "05_system_architecture.png",
        "Рисунок 2.1 — Модульная архитектура системы анонимизации ПДн и интеграции с веб-АРМ и БД",
        width_cm=14.5,
    )
    g.p("Собственные алгоритмические решения, обеспечивающие точность и непрерывность на CCTV-потоках:")
    g.bullet(
        "2-Stage Vehicle Mosaic Zoom (predict_vehicle_mosaic): до 9 крупнейших автомобилей с COCO-гейта "
        "упаковываются в единую сетку 3×3 (640×640 px) и прогоняются за один проход GPU для додетекции "
        "удалённых госномеров с последующим слиянием через class-aware NMS (iou=0,38)."
    )
    g.bullet(
        "SceneContextGate + HSV-фильтр фар + Person-Head Fallback (src/pipeline/context.py): проверка номеров "
        "внутри нижней 72% области авто, отсечение красных стоп-сигналов (доля ≥ 25%) и пересвеченных LED-фар "
        "(≥ 48%), а также страховочное размытие верхних 24% бокса пешехода при скрытии лица капюшоном."
    )
    g.bullet(
        "8D Kalman+DIoU и Lookahead=8 (src/tracking/): 8-мерный фильтр Калмана [4; 6] (позиция, размер, скорости "
        "с затуханием vel_damp=0,94/0,80), венгерская ассоциация по DIoU с блокировкой класса, якорение номера "
        "к бамперу (_PlateAnchor) и кольцевой буфер K=8 кадров (~267 мс) с двунаправленной интерполяцией и 0 призраков."
    )
    g.bullet(
        "Задел под ВКР (мониторинг БПЛА): интерфейс BaseDetector и ActionRouter (ActionType.ALERT_HIGHLIGHT) "
        "позволяют подключить изолированные веса детектора дронов без смешивания доменов. В таблице 2.1 сведена "
        "ответственность основных модулей проекта."
    )

    g.table(
        "Таблица 2.1 — Структура ключевых программных модулей проекта",
        ["Модуль", "Ключевые классы и функции", "Назначение"],
        [
            ["src/detectors/yolo_pii.py", "YoloPiiDetector, predict_vehicle_mosaic", "Инференс YOLO26s/n (.pt/.onnx), 2-Stage 3×3 мозаика"],
            ["src/pipeline/context.py", "SceneContextGate, _PlateAnchor", "COCO-гейт, HSV-фильтр фар, Person-Head Fallback"],
            ["src/tracking/tracker.py", "AntiFlickerTracker, _KalmanBox", "8D Калман, ByteTrack+DIoU, class lock"],
            ["src/tracking/lookahead.py", "LookaheadTemporalBuffer (K=8)", "Отсечение 1–2-кадрового шума, интерполяция, zero-lag"],
            ["src/anonymizer/filters.py", "apply_blur, pixelate, fill", "Адаптивное размытие (0,16–1,30 мс), мозаика, заливка"],
            ["src/pipeline/fail_closed.py", "FailClosedGuard, placeholder", "Блокировка сырых кадров при сбое/таймауте > 500 мс"],
            ["src/server/stream_api.py", "FastAPI, /ws/stream/{id}", "Поток WebSocket/MJPEG (:8091), смена политик, RpiIngestClient"],
            ["src/viz/pointcloud_studio/", "Mycelial Cortex (:8095)", "3D-визуализация динамики обучения 3 этапов"],
        ],
        col_widths_cm=[4.2, 5.2, 7.1],
        font_pt=10,
    )

    g.h2("2.2. Структура базы данных проекта (3 ключевые таблицы)", approx_page=11)
    g.p(
        "Для хранения настроек обезличивания, реестра видеопотоков и журнала инцидентов в PostgreSQL 16 [16; 17] "
        "спроектирована компактная реляционная модель (3НФ), включающая три основные проектные таблицы "
        "(без вспомогательных системных таблиц авторизации и сессий): privacy_policies (политики маскирования), "
        "video_sources (подключённые камеры и потоки) и anonymization_audit_logs (журнал срабатываний и Fail-Closed). "
        "Схема их полей приведена в таблице 2.2."
    )

    # Таблица 2.2 разбивается чисто на 2 страницы с «Продолжение таблицы 2.2» по образцу КНИТУ!
    g.table(
        "Таблица 2.2 — Структура ключевых таблиц базы данных системы (PostgreSQL 16)",
        ["Таблица / Поле", "Тип данных", "Ограничения", "Назначение поля"],
        [
            ["privacy_policies.policy_id", "SERIAL", "PRIMARY KEY", "Уникальный идентификатор политики"],
            ["privacy_policies.name", "TEXT", "NOT NULL, UNIQUE", "Название профиля (например, «Строгий 152-ФЗ»)"],
            ["privacy_policies.method", "TEXT", "CHECK ('blur'|'pixelate'|'fill')", "Алгоритм маскирования областей ПДн"],
            ["privacy_policies.strength", "INT", "CHECK (1..10), DEFAULT 5", "Интенсивность фильтра маскирования"],
            ["privacy_policies.target_classes", "JSONB", "NOT NULL", "Набор целевых классов (face, license_plate)"],
            ["video_sources.source_id", "SERIAL", "PRIMARY KEY", "Уникальный идентификатор видеоисточника"],
            ["video_sources.name", "TEXT", "NOT NULL, UNIQUE", "Отображаемое имя камеры или стрима"],
            ["video_sources.source_type", "TEXT", "CHECK ('rtsp'|'hls'|'youtube'|'file')", "Протокол / тип источника видеопотока"],
            ["video_sources.policy_id", "INT", "FK → privacy_policies(policy_id)", "Привязанная активная политика анонимизации"],
            ["video_sources.anonymization_status", "TEXT", "CHECK ('active'|'failed')", "Состояние защитного контура Fail-Closed"],
        ],
        col_widths_cm=[4.8, 2.7, 4.3, 4.7],
        font_pt=10,
    )

    g.table(
        "Продолжение таблицы 2.2",
        ["Таблица / Поле", "Тип данных", "Ограничения", "Назначение поля"],
        [
            ["anonymization_audit_logs.log_id", "BIGSERIAL", "PRIMARY KEY", "Идентификатор записи аудита"],
            ["anonymization_audit_logs.source_id", "INT", "FK → video_sources(source_id)", "Источник события (камера / поток)"],
            ["anonymization_audit_logs.event_type", "TEXT", "NOT NULL", "Тип события (object_anonymized, fail_closed_tripped)"],
            ["anonymization_audit_logs.objects_count", "INT", "CHECK (objects_count >= 0)", "Количество обезличенных объектов в интервале"],
            ["anonymization_audit_logs.avg_latency_ms", "NUMERIC(8,2)", "CHECK (avg_latency_ms >= 0)", "Средняя задержка обработки кадра, мс"],
            ["anonymization_audit_logs.fail_closed_reason", "TEXT", "NULLABLE", "Причина блокировки (таймаут > 500 мс / сбой)"],
            ["anonymization_audit_logs.created_at", "TIMESTAMPTZ", "DEFAULT now()", "Временная метка фиксации события по 152-ФЗ"],
        ],
        col_widths_cm=[4.8, 2.7, 4.3, 4.7],
        font_pt=10,
        page_break_before_caption=True,
    )
    g.p(
        "При переходе поля anonymization_status в значение 'failed' серверный триггер БД автоматически "
        "создаёт инцидент в anonymization_audit_logs и запрещает отдачу видео клиенту (режим заглушки)."
    )


def _add_chapter_3(g: GostDoc, m: dict[str, Any]):
    g.h1("3. ПОДГОТОВКА ДАННЫХ И ТРЁХЭТАПНОЕ ОБУЧЕНИЕ МОДЕЛЕЙ", approx_page=13)

    ds = m["dataset_stats"]
    bs = m["build_summary"]
    dist = m["distill_summary"]
    dst = dist["distill_stats"]
    v2c = dist["final_v2_counts"]
    cp2 = m["cp2"]
    s2 = m["stage2"]
    s3 = m["stage3"]

    g.h2("3.1. Базовый датасет pii_dataset и CCTV-дистилляция pii_dataset_v2", approx_page=13)
    pl = bs["pseudo_labeling"]
    g.p(
        f"На первом этапе (CP-1, seed={bs['seed']}) объединены WIDER FACE ({bs['sources']['wider_face']['selected_images']} "
        f"кадров), российские госномера ({bs['sources']['russian_plates']['selected_images']}) и Keremberke Plates "
        f"({bs['sources']['keremberke_plates']['selected_images']}): итого {ds['total_images']} изображений и "
        f"{ds['total_boxes']} боксов ({ds['total_faces']} лиц, {ds['total_plates']} номеров, {ds['validation_errors']} "
        f"ошибок). Проблема Partial Labels решена кросс-доразметкой YuNet (+{pl['faces_added_to_plates']} лиц) и "
        f"YOLOE-26m-seg (+{pl['plates_added_to_faces']} номеров)."
    )
    g.p(
        f"Для преодоления доменного разрыва уличных камер реализована Teacher–Student дистилляция "
        f"({dist['duration_sec']:.1f} с на RTX 4070): ансамбль учителей (YOLO26n-Head + YOLO11n-Face + "
        f"YOLO26s-PII v1; COCO vehicle → YOLOv9-s-608 ANPR с HSV-фильтром фар) разметил уличные сцены "
        f"({dst['teacher_faces_total']} лиц и {dst['teacher_plates_total']} номеров), добавив "
        f"{dst['train_veh_crops_pos']} позитивных и {dst['train_veh_crops_neg']} hard-negative кропов фар. "
        f"Обучающая выборка pii_dataset_v2 выросла с {dist['base_counts']['train']} до {v2c['train']} кадров "
        f"(таблица 3.1, рисунок 3.1), а тестовая выборка ({v2c['test']} кадров) оставлена неизменной."
    )
    g.table(
        "Таблица 3.1 — Состав датасетов pii_dataset (v1) и pii_dataset_v2 (Teacher–Student CCTV)",
        ["Выборка (сплит)", "pii_dataset (v1)", "pii_dataset_v2 (Distill)", "Состав / Прирост"],
        [
            ["Обучающая (train)", str(dist["base_counts"]["train"]), str(v2c["train"]), f"+{dst['train_full_images']} CCTV + {dst['train_veh_crops_pos']} pos + {dst['train_veh_crops_neg']} hard-neg"],
            ["Валидационная (val)", str(dist["base_counts"]["val"]), str(v2c["val"]), f"+{dst['val_full_images']} реальных CCTV-кадров"],
            ["Тестовая (test)", str(dist["base_counts"]["test"]), str(v2c["test"]), "Неизменный эталон честного сравнения (406 кадров)"],
        ],
        col_widths_cm=[3.8, 3.0, 3.5, 6.2],
        font_pt=10,
    )
    g.figure(
        BENCH_DIR / "dataset" / "01_split_distribution.png",
        "Рисунок 3.1 — Распределение базового датасета pii_dataset по сплитам, источникам и классам",
        width_cm=13.5,
    )

    g.h2("3.2. Трёхэтапная эволюция обучения и 3D-визуализация", approx_page=15)
    g.p(
        "Обучение выполнено на GPU NVIDIA RTX 4070 в режиме AMP FP16 (cos_lr=True, seed=42) в три этапа "
        "(таблица 3.2). Сравнение сходимости Stage 1 (YOLO26n-PII против YOLOv8n-PII) показано на рисунке 3.2 [9; 10]."
    )
    g.table(
        "Таблица 3.2 — Параметры и длительность трёх этапов обучения моделей",
        ["Этап / Модель", "Датасет", "imgsz / batch", "Эпох", "Аугментации", "Время / Вес"],
        [
            ["Этап 1: YOLO26n-PII", "v1 (3049)", "640 / 16", "50", "Базовые YOLO (HSV, Mosaic)", f"{cp2['yolo26n_pii']['train_duration_min']:.2f} мин / {cp2['yolo26n_pii']['weights_size_mb']:.2f} МБ"],
            ["Бейзлайн: YOLOv8n-PII", "v1 (3049)", "640 / 16", "50", "Идентично YOLO26n-PII", f"{cp2['yolov8n_pii']['train_duration_min']:.2f} мин / {cp2['yolov8n_pii']['weights_size_mb']:.2f} МБ"],
            ["Этап 2: YOLO26s-PII v1", "v1 (3049)", "960 / 8", str(s2["epochs"]), "MotionBlur(5..17), Night -55%, ISO", f"{s2['train_duration_min']:.2f} мин / {s2['weights_size_mb']:.2f} МБ"],
            ["Этап 3: YOLO26s-PII v2", "v2 (4327)", "960 / 8", str(s3["epochs"]), "CCTV Distill + MotionBlur(3..15), Night -50%", f"{s3['train_duration_min']:.2f} мин / {s3['weights_size_mb']:.2f} МБ"],
        ],
        col_widths_cm=[3.5, 2.0, 2.2, 1.3, 4.7, 2.8],
        font_pt=9,
    )
    g.figure(
        BENCH_DIR / "training" / "plots" / "01_training_curves_comparison.png",
        "Рисунок 3.2 — Динамика потерь и валидационной mAP за 50 эпох (YOLO26n-PII против YOLOv8n-PII)",
        width_cm=13.8,
    )
    g.p(
        "Для наглядного контроля переноса обучения создана 3D-студия Mycelial Cortex (:8095) на реальной "
        "телеметрии всех 115 эпох (рисунок 3.3): от неизменной серой базы COCO прорастают новые ветви face "
        "(пурпурный) и license_plate (бирюзовый), синхронизированные со сходимостью mAP@50."
    )
    g.figure(
        PLOTS_DIR / "03_3d_evolution_snapshot.png",
        "Рисунок 3.3 — 3D-визуализация эволюции весов нейросети Mycelial Cortex",
        width_cm=13.5,
    )


def _add_chapter_4(g: GostDoc, m: dict[str, Any]):
    g.h1("4. ЭКСПЕРИМЕНТАЛЬНОЕ ИССЛЕДОВАНИЕ И ВЕРИФИКАЦИЯ СИСТЕМЫ", approx_page=17)

    cp3 = m["cp3"]
    acc = cp3["accuracy_three_way"]
    onnx = m["onnx"]
    s2 = m["stage2"]
    s3 = m["stage3"]
    cp6 = m["cp6"]
    l720 = cp3["latency"]["720p"]
    l1080 = cp3["latency"]["1080p"]

    g.h2("4.1. Трёхсторонний бенчмарк качества и скорости (CP-3, ONNX)", approx_page=17)
    g.p(
        f"На отложенной выборке test (406 кадров) проведено сравнение YOLO26n-PII, YOLOv8n-PII и Zero-Shot "
        f"YOLOE-26m-seg (таблица 4.1, рисунок 4.1). Дообучение даёт +44,89 п.п. mAP@50 над Zero-Shot при весе в "
        f"12,3 раза меньше (5,44 против 67,18 МБ). YOLO26n-PII превосходит YOLOv8n-PII по F1 (+0,0110) и Recall "
        f"(+0,0160) при снижении вычислительной стоимости с 8,6 до 5,9 GFLOPs и 0% путаницы классов. При экспорте "
        f"в ONNX [11] паритет IoU с PyTorch составил {onnx['yolo26n_pii_best']['mean_box_iou_parity']:.4f}, а "
        f"скорость на CPU 1080p — {l1080['yolo26n_onnx_cpu']['fps']:.1f} FPS против {l1080['yolov8n_onnx_cpu']['fps']:.1f} "
        f"FPS у YOLOv8n-PII (таблица 4.2)."
    )
    g.table(
        "Таблица 4.1 — Трёхсторонний бенчмарк точности на отложенной выборке test (406 кадров)",
        ["Модель", "Вес, МБ", "mAP@50", "mAP@50-95", "Precision", "Recall", "F1", "mAP@50 (face / plate)"],
        [
            ["YOLO26n-PII", f"{acc['yolo26n_pii']['weights_size_mb']:.2f}",
             f"{acc['yolo26n_pii']['test_overall']['map50']:.4f}", f"{acc['yolo26n_pii']['test_overall']['map50_95']:.4f}",
             f"{acc['yolo26n_pii']['test_overall']['precision']:.4f}", f"{acc['yolo26n_pii']['test_overall']['recall']:.4f}",
             f"{acc['yolo26n_pii']['test_overall']['f1']:.4f}",
             f"{acc['yolo26n_pii']['test_per_class']['face']['map50']:.4f} / {acc['yolo26n_pii']['test_per_class']['license_plate']['map50']:.4f}"],
            ["YOLOv8n-PII", f"{acc['yolov8n_pii']['weights_size_mb']:.2f}",
             f"{acc['yolov8n_pii']['test_overall']['map50']:.4f}", f"{acc['yolov8n_pii']['test_overall']['map50_95']:.4f}",
             f"{acc['yolov8n_pii']['test_overall']['precision']:.4f}", f"{acc['yolov8n_pii']['test_overall']['recall']:.4f}",
             f"{acc['yolov8n_pii']['test_overall']['f1']:.4f}",
             f"{acc['yolov8n_pii']['test_per_class']['face']['map50']:.4f} / {acc['yolov8n_pii']['test_per_class']['license_plate']['map50']:.4f}"],
            ["YOLOE-26m-seg (Zero-Shot)", f"{acc['yoloe_26m_seg']['weights_size_mb']:.2f}",
             f"{acc['yoloe_26m_seg']['test_overall']['map50']:.4f}", f"{acc['yoloe_26m_seg']['test_overall']['map50_95']:.4f}",
             f"{acc['yoloe_26m_seg']['test_overall']['precision']:.4f}", f"{acc['yoloe_26m_seg']['test_overall']['recall']:.4f}",
             f"{acc['yoloe_26m_seg']['test_overall']['f1']:.4f}",
             f"{acc['yoloe_26m_seg']['test_per_class']['face']['map50']:.4f} / {acc['yoloe_26m_seg']['test_per_class']['license_plate']['map50']:.4f}"],
        ],
        col_widths_cm=[3.5, 1.5, 1.6, 1.8, 1.7, 1.6, 1.5, 3.3],
        font_pt=9,
    )
    g.figure(
        PLOTS_DIR / "01_three_way_accuracy_comparison.png",
        "Рисунок 4.1 — Трёхсторонний бенчмарк точности (mAP@50, Precision, Recall, F1) на test",
        width_cm=13.8,
    )
    g.table(
        "Таблица 4.2 — Производительность инференса по бэкендам (720p и Full HD 1080p)",
        ["Конфигурация", "720p (мс / FPS)", "1080p E2E (мс)", "1080p p95 (мс)", "1080p FPS", "VRAM"],
        [
            ["YOLO26n-PII (GPU FP16)", f"{l720['yolo26n_gpu_fp16']['total_e2e_ms']:.2f} / {l720['yolo26n_gpu_fp16']['fps']:.1f}",
             f"{l1080['yolo26n_gpu_fp16']['total_e2e_ms']:.2f}", f"{l1080['yolo26n_gpu_fp16']['p95_e2e_ms']:.2f}",
             f"{l1080['yolo26n_gpu_fp16']['fps']:.1f}", f"{l1080['yolo26n_gpu_fp16']['peak_vram_mb']:.1f} МБ"],
            ["YOLO26n-PII (ONNX CPU)", f"{l720['yolo26n_onnx_cpu']['total_e2e_ms']:.2f} / {l720['yolo26n_onnx_cpu']['fps']:.1f}",
             f"{l1080['yolo26n_onnx_cpu']['total_e2e_ms']:.2f}", f"{l1080['yolo26n_onnx_cpu']['p95_e2e_ms']:.2f}",
             f"{l1080['yolo26n_onnx_cpu']['fps']:.1f}", "CPU"],
            ["YOLOv8n-PII (GPU FP16)", f"{l720['yolov8n_gpu_fp16']['total_e2e_ms']:.2f} / {l720['yolov8n_gpu_fp16']['fps']:.1f}",
             f"{l1080['yolov8n_gpu_fp16']['total_e2e_ms']:.2f}", f"{l1080['yolov8n_gpu_fp16']['p95_e2e_ms']:.2f}",
             f"{l1080['yolov8n_gpu_fp16']['fps']:.1f}", f"{l1080['yolov8n_gpu_fp16']['peak_vram_mb']:.1f} МБ"],
            ["YOLOv8n-PII (ONNX CPU)", f"{l720['yolov8n_onnx_cpu']['total_e2e_ms']:.2f} / {l720['yolov8n_onnx_cpu']['fps']:.1f}",
             f"{l1080['yolov8n_onnx_cpu']['total_e2e_ms']:.2f}", f"{l1080['yolov8n_onnx_cpu']['p95_e2e_ms']:.2f}",
             f"{l1080['yolov8n_onnx_cpu']['fps']:.1f}", "CPU"],
            ["YOLOE-26m-seg (GPU FP16)", f"{l720['yoloe_gpu_fp16']['total_e2e_ms']:.2f} / {l720['yoloe_gpu_fp16']['fps']:.1f}",
             f"{l1080['yoloe_gpu_fp16']['total_e2e_ms']:.2f}", f"{l1080['yoloe_gpu_fp16']['p95_e2e_ms']:.2f}",
             f"{l1080['yoloe_gpu_fp16']['fps']:.1f}", f"{l1080['yoloe_gpu_fp16']['peak_vram_mb']:.1f} МБ"],
        ],
        col_widths_cm=[4.5, 2.9, 2.3, 2.3, 2.2, 2.3],
        font_pt=9,
    )

    g.h2("4.2. Эволюция ночной устойчивости (Night+Blur Stress Test)", approx_page=19)
    ns1 = NIGHT_STRESS_VERIFIED["stage1_yolo26n_640"]
    ns2 = NIGHT_STRESS_VERIFIED["stage2_yolo26s_v1_960"]
    ns3 = s3["night_blur_test_960"]["overall"]
    g.p(
        f"На стресс-тесте «Ночь + Motion Blur» (406 деградированных кадров) Stage 1 провалился до mAP@50 = "
        f"{ns1['map50']:.4f} (Recall = {ns1['recall']:.4f}). Переход на YOLO26s @ 960 с ночными аугментациями "
        f"поднял ночную mAP@50 на +26,63 п.п. до {ns2['map50']:.4f}, а дистилляция Stage 3 (YOLO26s-PII v2) "
        f"сохранила паритет (Clean mAP@50 = {s3['clean_test_960']['overall']['map50']:.4f}, Night+Blur = "
        f"{ns3['map50']:.4f}) при скорости {s3['speed_960_1080p']['fps']:.1f} FPS (960) и "
        f"{s3['speed_1280_1080p']['fps']:.1f} FPS (1280), устранив ложные засветки фар (таблица 4.3, рисунок 4.2)."
    )
    g.table(
        "Таблица 4.3 — Эволюция 3 этапов моделей на Clean Test и стресс-тесте «Ночь + Motion Blur»",
        ["Этап / Режим", "Clean mAP@50", "Clean F1", "Night+Blur mAP@50", "Night Recall", "1080p FPS"],
        [
            ["Этап 1: YOLO26n-PII (640)", f"{m['cp2']['yolo26n_pii']['test_overall']['map50']:.4f}", f"{m['cp2']['yolo26n_pii']['test_overall']['f1']:.4f}",
             f"{ns1['map50']:.4f}", f"{ns1['recall']:.4f}", f"{l1080['yolo26n_gpu_fp16']['fps']:.1f}"],
            ["Этап 2: YOLO26s-PII v1 (960)", f"{s2['test_960']['overall']['map50']:.4f}", f"{s2['test_960']['overall']['f1']:.4f}",
             f"{ns2['map50']:.4f}", f"{ns2['recall']:.4f}", f"{s2['test_960']['speed_1080p_fp16']['fps']:.1f}"],
            ["Этап 3: YOLO26s-PII v2 (960)", f"{s3['clean_test_960']['overall']['map50']:.4f}", f"{s3['clean_test_960']['overall']['f1']:.4f}",
             f"{ns3['map50']:.4f}", f"{ns3['recall']:.4f}", f"{s3['speed_960_1080p']['fps']:.1f}"],
        ],
        col_widths_cm=[4.5, 2.3, 2.1, 2.8, 2.4, 2.4],
        font_pt=9,
    )
    g.figure(
        PLOTS_DIR / "04_three_stage_evolution.png",
        "Рисунок 4.2 — Эволюция 3 этапов обучения: Clean Test, стресс-тест «Ночь + Motion Blur» и FPS",
        width_cm=14.2,
    )

    g.h2("4.3. Стойкость маскирования, анти-мерцание и Fail-Closed (CP-6)", approx_page=20)
    exp1 = cp6["experiment_1_privacy_utility"]
    exp2 = cp6["experiment_2_antiflicker"]
    exp3 = cp6["experiment_3_fail_closed"]
    b5 = exp1["results"]["blur"][2]
    px8 = exp1["results"]["pixelate"][3]
    fl5 = exp1["results"]["fill"][2]
    g.p(
        f"Серия экспериментов CP-6 подтвердила соответствие 152-ФЗ (таблица 4.4, рисунок 4.3): "
        f"повторный проход детектора по обезличенным кадрам (105 объектов) показал скрытие "
        f"{b5['concealment_rate_pct']:.2f}% для blur (strength=5, {b5['avg_filter_ms']:.3f} мс) и "
        f"{fl5['concealment_rate_pct']:.2f}% для fill ({fl5['avg_filter_ms']:.3f} мс), а для pixelate "
        f"при strength=8 — {px8['concealment_rate_pct']:.2f}% ({px8['avg_filter_ms']:.3f} мс). Трекер Anti-Flicker "
        f"(hold=5) при 20% пропусках снизил утечки в 51,7 раза — с {exp2['detection_only']['leakage_rate_pct']:.2f}% "
        f"до {exp2['bytetrack_hold_5']['leakage_rate_pct']:.2f}% (непрерывность "
        f"{exp2['bytetrack_hold_5']['mask_continuity_pct']:.2f}%), а FailClosedGuard в 200 аварийных испытаниях "
        f"показал 0,0% утечки сырых кадров при реакции 2,94–21,91 мс."
    )
    g.table(
        "Таблица 4.4 — Сводные результаты экспериментов надёжности и защиты (CP-6)",
        ["Эксперимент / Сценарий", "Ключевой показатель", "Задержка / Накладные"],
        [
            ["Эксперимент 1: blur (s=5) / fill (s=5)", f"{b5['concealment_rate_pct']:.2f}% / {fl5['concealment_rate_pct']:.2f}% скрытия", f"{b5['avg_filter_ms']:.3f} / {fl5['avg_filter_ms']:.3f} мс"],
            ["Эксперимент 1: pixelate (s=8)", f"{px8['concealment_rate_pct']:.2f}% скрытия (105 объектов)", f"{px8['avg_filter_ms']:.3f} мс"],
            ["Эксперимент 2: без трекера → hold=5", f"Утечка {exp2['detection_only']['leakage_rate_pct']:.2f}% → {exp2['bytetrack_hold_5']['leakage_rate_pct']:.2f}% (99,61% непрер.)", f"+{exp2['bytetrack_hold_5']['tracking_overhead_ms']:.3f} мс/кадр"],
            ["Эксперимент 3: Fail-Closed (4×50 тестов)", "0 из 200 утечек сырых кадров (0,0%)", f"{exp3['corrupted_empty_frame']['avg_reaction_ms']:.2f}–{exp3['latency_timeout']['avg_reaction_ms']:.2f} мс (ср.)"],
        ],
        col_widths_cm=[5.6, 6.7, 4.2],
        font_pt=9.5,
    )
    g.figure(
        PLOTS_DIR / "05_cp6_reliability.png",
        "Рисунок 4.3 — Результаты CP-6: подавление мерцания (слева) и реакция Fail-Closed при 0,0% утечки (справа)",
        width_cm=14.0,
    )

    g.h2("4.4. Визуальная верификация работы в режиме «До / После»", approx_page=21)
    g.p(
        "На рисунках 4.4–4.6 приведены верифицированные кадры работы финального конвейера "
        "(YOLO26s-PII v2 + 2-Stage Vehicle Mosaic + Person-Head Fallback + Lookahead=8) в режиме "
        "Split-View «До / После» на 4K-дорожном трафике, офисном CCTV-коридоре и парковке."
    )
    for sp_path, sp_cap in (
        (PLOTS_DIR / "demo_split_traffic.png",
         "Рисунок 4.4 — Split-View «До / После» на 4K-дорожном трафике (2-Stage Vehicle Mosaic)"),
        (PLOTS_DIR / "demo_split_people.png",
         "Рисунок 4.5 — Split-View «До / После» в офисном коридоре CCTV (маскирование лиц и голов)"),
        (PLOTS_DIR / "demo_split_parking.png",
         "Рисунок 4.6 — Split-View «До / После» на парковке (маскирование госномеров и лиц)"),
    ):
        if sp_path.exists():
            g.figure(sp_path, sp_cap, width_cm=13.8)


def _add_conclusion_refs_appendix(g: GostDoc):
    g.h1("ЗАКЛЮЧЕНИЕ", center=True, approx_page=23)
    g.p(
        "В ходе выполнения курсовой работы спроектирована, обучена и испытана система автоматической "
        "анонимизации персональных данных в видеопотоках реального времени на базе архитектуры YOLO26. "
        "Все поставленные задачи выполнены в полном объёме:"
    )
    for item in (
        "сформирован датасет pii_dataset (4 065 кадров, 10 638 боксов) и расширен до pii_dataset_v2 "
        "(4 327 train / 706 val) методом Teacher–Student CCTV-дистилляции при неизменном тесте (406 кадров);",
        "выполнено трёхэтапное обучение (Clean mAP@50 = 0,9271 / 0,9397 / 0,9266, ночная устойчивость "
        "выросла на +26,63 п.п. до 0,6725 / 0,6704 при скорости 92,4–104,1 FPS на RTX 4070 и 47,9 FPS на ONNX CPU);",
        "доказано превосходство YOLO26n-PII над YOLOv8n-PII (+0,0110 F1, 5,9 против 8,6 GFLOPs) и над "
        "Zero-Shot YOLOE-26m-seg (+44,89 п.п. mAP@50);",
        "реализованы собственные алгоритмы стабилизации и защиты (2-Stage Vehicle Mosaic, SceneContextGate, "
        "Person-Head Fallback, 8D Kalman+DIoU, Lookahead=8, FailClosedGuard), обеспечившие 95,24% скрытия, "
        "99,61% непрерывности масок и 0,0% утечек сырых кадров;",
        "разработана 3-табличная схема БД (PostgreSQL 16), интеграция с FastAPI и PostgreSQL, 3D-студия "
        "Mycelial Cortex и задел архитектуры для ВКР по мониторингу БПЛА."
    ):
        g.bullet(item)

    # СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ (строго реальные учебники из ЭБС «Лань» e.lanbook.com + НПА/документация)
    g.h1("СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ", center=True, approx_page=24)
    refs = [
        "Российская Федерация. Законы. О персональных данных : Федеральный закон № 152-ФЗ : принят Государственной Думой 8 июля 2006 года (действующая редакция). — Текст : электронный // Официальный интернет-портал правовой информации. — URL: http://pravo.gov.ru/ (дата обращения: 10.12.2026).",
        "ГОСТ 7.32-2017. Система стандартов по информации, библиотечному и издательскому делу. Отчёт о научно-исследовательской работе. Структура и правила оформления. — Москва : Стандартинформ, 2018. — 28 с.",
        "ГОСТ Р 50577-2018. Знаки государственные регистрационные транспортных средств. Типы и основные размеры. Технические требования. — Москва : Стандартинформ, 2018. — 54 с.",
        "Клетте, Р. Компьютерное зрение. Теория и алгоритмы : учебник / Р. Клетте ; пер. с англ. А. А. Слинкина. — Москва : ДМК Пресс, 2019. — ISBN 978-5-97060-702-2. — Текст : электронный // Лань : электронно-библиотечная система. — URL: https://e.lanbook.com/book/131691 (дата обращения: 10.12.2026).",
        "Ненашев, В. А. Компьютерное зрение. Анализ, обработка и моделирование : учебное пособие / В. А. Ненашев. — Санкт-Петербург : ГУАП, 2022. — ISBN 978-5-8088-1806-4. — Текст : электронный // Лань : электронно-библиотечная система. — URL: https://e.lanbook.com/book/341057 (дата обращения: 10.12.2026).",
        "Золкин, А. Л. Методы идентификации и отслеживания объектов в системах дополненной реальности и компьютерного зрения : учебное пособие для вузов / А. Л. Золкин. — Санкт-Петербург : Лань, 2025. — ISBN 978-5-507-53151-6. — Текст : электронный // Лань : электронно-библиотечная система. — URL: https://e.lanbook.com/book/505478 (дата обращения: 10.12.2026).",
        "Сацюк, А. В. Компьютерное зрение и нейронные сети. Практика : учебное пособие / А. В. Сацюк. — Москва : Инфра-Инженерия, 2025. — 364 с. — ISBN 978-5-9729-2706-7. — (ЭБС «Лань»). — Текст : электронный.",
        "Матвеев, А. И. Цифровая обработка изображений в OpenCV. Практикум : учебное пособие для вузов / А. И. Матвеев. — Санкт-Петербург : Лань, 2023. — ISBN 978-5-507-46249-0. — Текст : электронный // Лань : электронно-библиотечная система. — URL: https://e.lanbook.com/book/303413 (дата обращения: 10.12.2026).",
        "Гафаров, Ф. М. Нейронные сети в PyTorch : учебное пособие / Ф. М. Гафаров, А. Ф. Гилемзянов. — Казань : КФУ, 2024. — Текст : электронный // Лань : электронно-библиотечная система. — URL: https://e.lanbook.com/book/419827 (дата обращения: 10.12.2026).",
        "Коротеев, М. В. Практикум по машинному обучению на Python : учебное пособие : в 2 ч. — Ч. 1 / М. В. Коротеев, В. А. Одинцова, Е. С. Плешакова. — 2023. — Текст : электронный // Лань : электронно-библиотечная система. — URL: https://e.lanbook.com/book/431102 (дата обращения: 10.12.2026).",
        "Коротеев, М. В. Практикум по машинному обучению на Python : учебное пособие : в 2 ч. — Ч. 2 / М. В. Коротеев, В. А. Одинцова, Е. С. Плешакова. — 2024. — Текст : электронный // Лань : электронно-библиотечная система. — URL: https://e.lanbook.com/book/431105 (дата обращения: 10.12.2026).",
        "Баланов, А. Н. Бэкенд-разработка веб-приложений: архитектура, проектирование и управление проектами : учебное пособие / А. Н. Баланов. — Санкт-Петербург : Лань, 2024. — (ЭБС «Лань»). — Текст : электронный.",
        "Петренко, В. И. Защита персональных данных в информационных системах. Практикум / В. И. Петренко, И. В. Мандрица. — 2-е изд., стер. — Санкт-Петербург : Лань, 2022. — (ЭБС «Лань»). — Текст : электронный.",
        "Фаулер, М. Asyncio и конкурентное программирование на Python / М. Фаулер. — Москва : ДМК Пресс, 2023. — (ЭБС «Лань»). — Текст : электронный.",
        "Винокуров, И. В. Разработка веб-приложений с использованием фреймворка Flask / И. В. Винокуров. — Санкт-Петербург : Лань, 2025. — (ЭБС «Лань»). — Текст : электронный.",
        "Мамедли, Р. Э. Системы управления базами данных : учебник для вузов / Р. Э. Мамедли. — Санкт-Петербург : Лань, 2024. — 228 с. — ISBN 978-5-507-48729-5. — (ЭБС «Лань»). — Текст : электронный.",
        "Романова, И. П. Базы данных: работа с PostgreSQL / И. П. Романова, П. С. Романов. — Москва : МУИВ, 2023. — 193 с. — ISBN 978-5-9580-0705-9. — (ЭБС «Лань»). — Текст : электронный.",
        "Ultralytics YOLO26: Next-Generation DFL-Free Real-Time Object Detection Architecture : техническая документация [Электронный ресурс]. — URL: https://docs.ultralytics.com/models/yolo26/ (дата обращения: 10.12.2026).",
    ]
    for idx, ref in enumerate(refs, 1):
        g.p(f"{idx}. {ref}", indent=True, size=13, line_spacing=1.25, space_after=3)

    # ПРИЛОЖЕНИЕ А (QR-код удалён из пояснительной записки — хранится только в отдельном Лист_QR_Git_Репозиторий.docx)
    g.h1("ПРИЛОЖЕНИЕ А. ИНСТРУКЦИЯ ПО ЛОКАЛЬНОМУ ЗАПУСКУ СТЕНДА", center=True, approx_page=27)
    g.p(
        "Ниже приведены команды воспроизводимого запуска CV-сервера, обработки видео в режиме Split-View, "
        "3D-студии обучения и автоматических тестов на Windows / PowerShell:"
    )
    g.code_block([
        "cd C:\\AI\\ML\\Coursework",
        "# 1. Запуск FastAPI-сервера анонимизации (:8091) и проверка Fail-Closed:",
        ".venv\\Scripts\\python.exe -m src.main serve --port 8091",
        "# 2. Обработка видеофайла в режиме Split-View (До / После):",
        ".venv\\Scripts\\python.exe -m src.main process --source data/demo/real_cctv_people.mp4 --output output/demo_out.mp4 --method blur --strength 6 --compare",
        "# 3. Запуск 3D-студии Mycelial Cortex (:8095):",
        "python -m http.server 8095 --directory src/viz/pointcloud_studio --bind 127.0.0.1",
        "# 4. Проверка тестов и пересборка отчёта:",
        ".venv\\Scripts\\pytest.exe tests/test_cv_pipeline.py -v",
        "node --test tests/training_timelapse.test.mjs",
        ".venv\\Scripts\\python.exe scripts/build_coursework_docx.py",
    ])


def _insert_intro_into_rpi_slot(g: GostDoc):
    """Вставляет компактные абзацы ВВЕДЕНИЯ строго между заголовком ВВЕДЕНИЕ и разрывом страницы З А Д А Н И Е."""
    paras_text = [
        "Актуальность темы. Расширение систем городского, дорожного и объектового видеонаблюдения (CCTV) "
        "приводит к массовой фиксации биометрических персональных данных (изображений лиц) и государственных "
        "регистрационных знаков транспортных средств (ПДн). Согласно ст. 11 и ст. 19 Федерального закона "
        "№ 152-ФЗ «О персональных данных» [1], передача и отображение необработанного видеопотока требуют "
        "автоматического обезличивания в реальном времени до записи в архив или вывода на экран оператора [13].",
        "Типовые предобученные детекторы оказываются несостоятельными в реальных CCTV-сценах по трём причинам: "
        "большинство лиц занимает менее 1% площади кадра, ночью возникает смаз движения (motion blur) и засветка "
        "фарами, а покадровая детекция создаёт опасные «проблески» неразмытых объектов и не гарантирует защиту "
        "при сбое модели. Таким образом, недостаточно просто запустить готовую модель YOLO — требуется "
        "комплексный инженерный конвейер стабилизации, дообучения и защитного отказа.",
        "Целью курсового проекта является проектирование, обучение и исследование системы автоматической "
        "нейросетевой анонимизации персональных данных в видеопотоке реального времени с межкадровой "
        "стабилизацией, механизмом Fail-Closed и интеграцией с веб-интерфейсом и БД.",
        "Для достижения поставленной цели решены следующие задачи:",
        "• проведён анализ предметной области, требований 152-ФЗ и аналогов, выбран стек технологий;",
        "• сформирован датасет pii_dataset (4 065 кадров) и расширен до pii_dataset_v2 (4 327 обучающих кадров) методом Teacher–Student CCTV-дистилляции;",
        "• реализовано трёхэтапное обучение (YOLO26n-PII → YOLO26s-PII v1 Night+Blur → YOLO26s-PII v2 Distill) и сравнение с YOLOv8n-PII и YOLOE-26m-seg;",
        "• разработано ядро стабилизации и защиты (2-Stage Vehicle Mosaic, SceneContextGate + HSV-фильтр фар, Person-Head Fallback, 8D Kalman+DIoU, Lookahead=8, FailClosedGuard) и спроектирована 3-табличная схема БД в PostgreSQL 16;",
        "• проведены эксперименты CP-3 и CP-6, создана 3D-визуализация обучения (Mycelial Cortex) и интеграция с FastAPI и PostgreSQL.",
        "Собственный инженерный вклад автора выходит за рамки применения стандартных весов и включает: "
        "кросс-доразметку Partial Labels и CCTV-дистилляцию данных; ночную аугментационную схему Night+Blur; "
        "2-стадийную мозаику автомобилей; контекстный фильтр фар и голов пешеходов; 8D трекер Kalman+DIoU с окном "
        "Lookahead=8 и двухуровневый сторожевой контур Fail-Closed.",
    ]
    anchor = g._intro_anchor_p
    for txt in paras_text:
        is_bullet = txt.startswith("• ")
        p_xml = parse_xml(
            f'<w:p {nsdecls("w")}>'
            f'<w:pPr>'
            f'<w:spacing w:line="360" w:lineRule="auto" w:before="0" w:after="0"/>'
            f'<w:ind w:firstLine="709"/>'
            f'<w:jc w:val="both"/>'
            f'</w:pPr>'
            f'<w:r>'
            f'<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"/>'
            f'<w:color w:val="000000"/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr>'
            f'<w:t xml:space="preserve"></w:t>'
            f'</w:r>'
            f'</w:p>'
        )
        p_xml.find(qn("w:r")).find(qn("w:t")).text = txt
        anchor.addnext(p_xml)
        anchor = p_xml


def build_coursework_docx(m: dict[str, Any], out_path: Path) -> GostDoc:
    g = GostDoc()
    _insert_intro_into_rpi_slot(g)

    _add_chapter_1(g, m)
    _add_chapter_2(g, m)
    _add_chapter_3(g, m)
    _add_chapter_4(g, m)
    _add_conclusion_refs_appendix(g)

    g.populate_rpi_toc_sdt()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    g.doc.save(str(out_path))
    print(f"[DOCX OK] {out_path} ({out_path.stat().st_size} bytes, {len(g.figures_embedded)} figures)")
    return g


def build_qr_sheet_docx(repo_url: str, dropbox_url: str, qr_path: Path, out_path: Path) -> Path:
    """Создаёт отдельный 1-страничный печатный лист A4 с крупным QR-кодом и таблицей ссылок для защиты."""
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.left_margin = Mm(25)
    sec.right_margin = Mm(15)
    sec.top_margin = Mm(18)
    sec.bottom_margin = Mm(18)

    def add_line(text: str, *, size=13, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.CENTER, sp_b=0, sp_a=3, color=(0, 0, 0)):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.first_line_indent = Mm(0)
        p.paragraph_format.line_spacing = 1.2
        p.paragraph_format.space_before = Pt(sp_b)
        p.paragraph_format.space_after = Pt(sp_a)
        r = p.add_run(text)
        _set_run_font(r, size_pt=size, bold=bold, italic=italic, color_rgb=color)
        return p

    add_line("ФГБОУ ВО «КАЗАНСКИЙ НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ ТЕХНОЛОГИЧЕСКИЙ УНИВЕРСИТЕТ»", size=11, bold=True, sp_a=1)
    add_line("Кафедра интеллектуальных систем и управления информационными ресурсами (ИСУИР)", size=11, sp_a=10, color=(51, 65, 85))

    add_line("ЛИСТ ДОСТУПА К ИСХОДНОМУ КОДУ И МАТЕРИАЛАМ ПРОЕКТА", size=15, bold=True, sp_b=4, sp_a=4, color=(15, 23, 42))
    add_line("Курсовая работа по дисциплине «Машинное обучение»", size=13, italic=True, sp_a=6)
    add_line(
        "Тема: «Разработка системы автоматической анонимизации персональных данных "
        "в видеопотоке с использованием методов компьютерного зрения»",
        size=13, bold=True, sp_a=10,
    )
    add_line("Выполнил: студент гр. 831-71 Абдуллин Р.И.   |   Руководитель: доцент каф. ИСУИР Ахметшин Д.А.   |   Казань, 2026 г.",
             size=11, sp_a=12, color=(30, 41, 59))

    p_qr = doc.add_paragraph()
    p_qr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_qr.paragraph_format.first_line_indent = Mm(0)
    p_qr.paragraph_format.space_before = Pt(4)
    p_qr.paragraph_format.space_after = Pt(4)
    p_qr.add_run().add_picture(str(qr_path), width=Mm(86))

    add_line("Наведите камеру смартфона для перехода к Git-репозиторию проекта", size=10.5, italic=True, sp_a=12, color=(71, 85, 105))

    tbl = doc.add_table(rows=5, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl, color="475569", sz="6")

    dropbox_display = dropbox_url if dropbox_url else "_______________________________________________________________"
    rows_data = [
        ("Git-репозиторий\n(исходный код)", repo_url),
        ("Облачный архив\n(Dropbox / отчёт и видео)", dropbox_display),
        ("Состав репозитория", "src/ (CV-конвейер YOLO26s-PII v2, FastAPI :8091, 3D-студия :8095), scripts/ (датасет, обучение, бенчмарки), benchmarks/, tests/, docs/"),
        ("Ключевые метрики", "Clean mAP@50 = 0,927–0,940 | Night+Blur = 0,670 (+26,6 п.п.) | 92–104 FPS (GPU) / 47,9 FPS (ONNX CPU) | Анти-мерцание 99,61% | Fail-Closed 0,0% утечек"),
        ("Перегенерация листа", "python scripts/build_coursework_docx.py --repo-url <URL> --dropbox-url <URL>"),
    ]
    for ri, (k, v) in enumerate(rows_data):
        row = tbl.rows[ri]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Mm(52)
        c1.width = Mm(118)
        _set_cell_shading(c0, "F1F5F9")
        _set_cell_margins(c0, 75, 75, 110, 110)
        _set_cell_margins(c1, 75, 75, 110, 110)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.first_line_indent = Mm(0)
        p0.paragraph_format.line_spacing = 1.15
        p0.paragraph_format.space_after = Pt(0)
        _set_run_font(p0.add_run(k), size_pt=10.5, bold=True)

        p1 = c1.paragraphs[0]
        p1.paragraph_format.first_line_indent = Mm(0)
        p1.paragraph_format.line_spacing = 1.15
        p1.paragraph_format.space_after = Pt(0)
        _set_run_font(
            p1.add_run(v),
            name="Consolas" if ri in (0, 4) else "Times New Roman",
            size_pt=9.5 if ri in (0, 4) else 10.5,
            bold=(ri == 0),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"[QR SHEET OK] {out_path} ({out_path.stat().st_size} bytes)")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Сборка Пояснительной записки (CP-7) и отдельного листа QR-кода.")
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL, help="URL Git-репозитория для отдельного листа QR-кода")
    parser.add_argument("--dropbox-url", default=DEFAULT_DROPBOX_URL, help="URL облачного архива (Dropbox) с отчётом и видео")
    parser.add_argument("--only-assets", action="store_true", help="Сгенерировать только графики и QR-код без DOCX")
    args = parser.parse_args()

    metrics = load_metrics()
    assets = generate_all_assets(metrics, args.repo_url)
    if args.only_assets:
        return 0

    build_coursework_docx(
        metrics,
        out_path=DOCS_DIR / "Курсовая_МО_Анонимизация_ПДн.docx",
    )
    build_qr_sheet_docx(
        repo_url=args.repo_url,
        dropbox_url=args.dropbox_url,
        qr_path=assets["qr"],
        out_path=DOCS_DIR / "Лист_QR_Git_Репозиторий.docx",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
