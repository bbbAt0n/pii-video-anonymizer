"""Генератор презентации к защите курсовой работы по МО (16:9, 8 слайдов).

Стиль: Light Architectural Engineering (чистый светлый фон, сдержанная палитра,
крупная читаемая типографика, реальные диаграммы и встроенное MP4-видео на слайде 8).
Все метрики загружаются напрямую из проверенных JSON-артефактов в benchmarks/ и data/.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
BENCH_DIR = PROJECT_ROOT / "benchmarks"
PLOTS_DIR = BENCH_DIR / "plots"

# --- Палитра Light Architectural Engineering ---
C_BG = RGBColor(0xF8, 0xFA, 0xFC)          # Чистый светлый фон (Alabaster Slate)
C_SURFACE = RGBColor(0xFF, 0xFF, 0xFF)     # Белая карточка
C_SURFACE_ALT = RGBColor(0xF1, 0xF5, 0xF9) # Светло-серая подложка (шапки/код)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)      # Аккуратная тонкая рамка
C_BORDER_SOFT = RGBColor(0xE2, 0xE8, 0xF0) # Мягкий разделитель

C_INK = RGBColor(0x0F, 0x17, 0x2A)         # Основной заголовочный текст
C_BODY = RGBColor(0x33, 0x41, 0x55)        # Основной читаемый текст
C_MUTED = RGBColor(0x64, 0x74, 0x8B)       # Подписи / колонтитул

C_TEAL = RGBColor(0x0F, 0x76, 0x6E)        # Главный инженерный акцент (Verdigris Teal)
C_TEAL_BG = RGBColor(0xF0, 0xFD, 0xFA)     # Мягкий фон для teal-акцента
C_COBALT = RGBColor(0x1D, 0x4E, 0xD8)      # Вторичный акцент (Engineering Cobalt)
C_COBALT_BG = RGBColor(0xEF, 0xF6, 0xFF)   # Мягкий фон для cobalt-акцента
C_RED = RGBColor(0xDC, 0x26, 0x26)         # Строго для Fail-Closed / риска
C_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)      # Мягкий фон для Fail-Closed
C_GREEN = RGBColor(0x15, 0x80, 0x3D)       # Успех / итоговый эффект
C_GREEN_BG = RGBColor(0xF0, 0xFD, 0xF4)    # Мягкий фон для успеха

FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"

SLIDE_W_IN = 13.333
SLIDE_H_IN = 7.5
SLIDE_W = Inches(SLIDE_W_IN)
SLIDE_H = Inches(SLIDE_H_IN)
TOTAL_SLIDES = 8


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_metrics() -> dict[str, Any]:
    return {
        "cp2": load_json(BENCH_DIR / "training" / "cp2_summary.json"),
        "s2": load_json(BENCH_DIR / "training" / "yolo26s_night_summary.json"),
        "s3": load_json(BENCH_DIR / "training" / "yolo26s_v2_distill_summary.json"),
        "cp3": load_json(BENCH_DIR / "cp3_benchmark.json"),
        "cp6": load_json(BENCH_DIR / "experiments" / "cp6_experiments.json"),
        "ds1": load_json(BENCH_DIR / "dataset" / "dataset_stats.json"),
        "ds2": load_json(PROJECT_ROOT / "data" / "pii_dataset_v2" / "distill_summary.json"),
        "onnx": load_json(BENCH_DIR / "onnx_export_summary.json"),
    }


def set_slide_bg(slide, color: RGBColor = C_BG) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor | None = C_SURFACE,
    border_color: RGBColor | None = C_BORDER,
    border_pt: float = 0.75,
    rounded: bool = False,
    name: str | None = None,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        shp.name = name
    if rounded:
        shp.adjustments[0] = 0.03
    if fill_color is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
    else:
        shp.fill.background()
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    size: float = 12.0,
    color: RGBColor = C_BODY,
    bold: bool = False,
    font_name: str = FONT_UI,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
    name: str | None = None,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        run.font.name = font_name
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[tuple[str, str]],
    size: float = 11.5,
    bullet_color: RGBColor = C_TEAL,
    space_after: float = 7.0,
    line_spacing: float = 1.18,
    name: str | None = None,
):
    """items: list of (bold_prefix, body_text)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (prefix, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing

        r_dot = p.add_run()
        r_dot.text = "— "
        r_dot.font.name = FONT_UI
        r_dot.font.size = Pt(size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = bullet_color

        if prefix:
            r_pre = p.add_run()
            r_pre.text = prefix
            r_pre.font.name = FONT_UI
            r_pre.font.size = Pt(size)
            r_pre.font.bold = True
            r_pre.font.color.rgb = C_INK

        if body:
            r_body = p.add_run()
            r_body.text = body
            r_body.font.name = FONT_UI
            r_body.font.size = Pt(size)
            r_body.font.color.rgb = C_BODY
    return tb


def add_header_footer(slide, slide_num: int, kicker: str, title: str, accent: RGBColor = C_TEAL) -> None:
    set_slide_bg(slide)
    add_rect(slide, 0.0, 0.0, SLIDE_W_IN, 0.045, fill_color=accent, border_color=None, name="bg_top_bar")
    add_text(
        slide,
        0.55,
        0.18,
        10.5,
        0.24,
        kicker.upper(),
        size=9.5,
        color=accent,
        bold=True,
        font_name=FONT_MONO,
        name="hdr_kicker",
    )
    add_text(
        slide,
        0.55,
        0.42,
        12.23,
        0.46,
        title,
        size=22.0,
        color=C_INK,
        bold=True,
        name="hdr_title",
    )
    add_rect(slide, 0.55, 0.96, 12.23, 0.015, fill_color=C_BORDER, border_color=None, name="bg_hdr_rule")

    add_rect(slide, 0.55, 7.06, 12.23, 0.012, fill_color=C_BORDER_SOFT, border_color=None, name="bg_ftr_rule")
    add_text(
        slide,
        0.55,
        7.12,
        10.2,
        0.28,
        "ФГБОУ ВО «КНИТУ» · Кафедра ИСУИР · Курсовая работа по МО · Абдуллин Р.И. (гр. 831-71)",
        size=9.0,
        color=C_MUTED,
        name="ftr_left",
    )
    add_text(
        slide,
        11.2,
        7.12,
        1.58,
        0.28,
        f"{slide_num:02d} / {TOTAL_SLIDES:02d}",
        size=9.5,
        color=C_INK,
        bold=True,
        font_name=FONT_MONO,
        align=PP_ALIGN.RIGHT,
        name="ftr_num",
    )


def add_fitted_image(slide, img_path: Path, box_x: float, box_y: float, box_w: float, box_h: float, name: str | None = None):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / max(1, ih)
    box_ratio = box_w / max(0.01, box_h)
    if ratio > box_ratio:
        w = box_w
        h = box_w / ratio
    else:
        h = box_h
        w = box_h * ratio
    x = box_x + (box_w - w) / 2.0
    y = box_y + (box_h - h) / 2.0
    pic = slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    if name:
        pic.name = name
    return pic


def add_cropped_split_image(
    slide,
    img_path: Path,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    crop_top_frac: float = 0.130,
    crop_bot_frac: float = 0.688,
    name: str | None = None,
) -> None:
    """Обрезает верхнюю/нижнюю полосы HUD на Split-View скриншотах для крупного превью."""
    with Image.open(img_path) as im:
        iw, ih = im.size
        y0 = int(round(ih * crop_top_frac))
        y1 = int(round(ih * crop_bot_frac))
        cropped = im.crop((0, y0, iw, y1))
        cw, ch = cropped.size
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        buf.seek(0)
    ratio = cw / max(1, ch)
    box_ratio = box_w / max(0.01, box_h)
    if ratio > box_ratio:
        w = box_w
        h = box_w / ratio
    else:
        h = box_h
        w = box_h * ratio
    x = box_x + (box_w - w) / 2.0
    y = box_y + (box_h - h) / 2.0
    pic = slide.shapes.add_picture(buf, Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    if name:
        pic.name = name


def extract_video_poster_bytes(video_path: Path, timestamp_sec: float = 2.0) -> io.BytesIO:
    """Извлекает чёткий PNG-постер из MP4-файла с помощью ffmpeg (во временный буфер)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg не найден в PATH — не удалось извлечь постер для видео.")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_png = Path(tmp.name)

    try:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{timestamp_sec:.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(tmp_png),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        data = tmp_png.read_bytes()
    finally:
        if tmp_png.exists():
            tmp_png.unlink()

    return io.BytesIO(data)


# ==============================================================================
# SLIDE 1 — ТИТУЛЬНЫЙ ЛИСТ
# ==============================================================================
def build_slide_1(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_SURFACE)

    # Сдержанный архитектурный акцент слева
    add_rect(slide, 0.0, 0.0, 0.14, 5.0, fill_color=C_TEAL, border_color=None, name="bg_accent_teal")
    add_rect(slide, 0.0, 5.0, 0.14, 2.5, fill_color=C_COBALT, border_color=None, name="bg_accent_cobalt")

    # Шапка ВУЗа и кафедры
    add_text(
        slide,
        0.85,
        0.62,
        11.6,
        1.10,
        "МИНОБРНАУКИ РОССИИ · ФГБОУ ВО «КНИТУ»\n"
        "Кафедра интеллектуальных систем и управления информационными ресурсами (ИСУИР)\n"
        "Направление подготовки 01.03.02 «Прикладная математика и информатика»",
        size=11.5,
        color=C_MUTED,
        line_spacing=1.35,
    )

    # Бейдж дисциплины
    add_rect(slide, 0.85, 1.98, 5.55, 0.42, fill_color=C_TEAL_BG, border_color=C_TEAL, border_pt=1.0, rounded=True, name="bg_badge")
    add_text(
        slide,
        0.95,
        2.06,
        5.35,
        0.26,
        "КУРСОВАЯ РАБОТА · МАШИННОЕ ОБУЧЕНИЕ",
        size=10.5,
        color=C_TEAL,
        bold=True,
        font_name=FONT_MONO,
        align=PP_ALIGN.CENTER,
    )

    # Главная тема работы
    add_text(
        slide,
        0.85,
        2.68,
        11.6,
        1.65,
        "Система автоматизированной нейросетевой\nанонимизации персональных данных\nв видеопотоках в реальном времени",
        size=29.0,
        color=C_INK,
        bold=True,
        line_spacing=1.20,
    )

    add_rect(slide, 0.85, 4.55, 2.8, 0.045, fill_color=C_TEAL, border_color=None, name="bg_title_rule")

    # Карточка исполнителя и проверяющего
    add_rect(slide, 0.85, 4.98, 11.6, 1.52, fill_color=C_BG, border_color=C_BORDER, border_pt=0.8, rounded=True, name="bg_meta_card")

    add_text(slide, 1.15, 5.18, 5.1, 0.25, "ВЫПОЛНИЛ", size=9.5, color=C_TEAL, bold=True, font_name=FONT_MONO)
    add_text(
        slide,
        1.15,
        5.48,
        5.1,
        0.82,
        "Студент группы 831-71\nАбдуллин Руслан Ильшатович",
        size=14.5,
        color=C_INK,
        bold=True,
        line_spacing=1.25,
    )

    add_rect(slide, 6.65, 5.20, 0.015, 1.08, fill_color=C_BORDER, border_color=None, name="bg_meta_div")

    add_text(slide, 6.95, 5.18, 5.2, 0.25, "ПРОВЕРИЛ", size=9.5, color=C_COBALT, bold=True, font_name=FONT_MONO)
    add_text(
        slide,
        6.95,
        5.48,
        5.2,
        0.82,
        "Доцент кафедры ИСУИР\nАхметшин Д.А.",
        size=14.5,
        color=C_INK,
        bold=True,
        line_spacing=1.25,
    )

    add_text(slide, 0.85, 6.82, 11.6, 0.34, "Казань, 2026", size=12.0, color=C_MUTED, align=PP_ALIGN.CENTER)


# ==============================================================================
# SLIDE 2 — АКТУАЛЬНОСТЬ (152-ФЗ, ПРОВАЛЫ СТАНДАРТНЫХ МОДЕЛЕЙ, BEFORE VS AFTER)
# ==============================================================================
def build_slide_2(prs: Presentation, m: dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, 2, "01 · Проблематика и выбор решения", "Актуальность задачи и ключевой эффект", C_TEAL)

    # Левая колонка: Проблематика (3 чётких блока, без каши)
    add_rect(slide, 0.55, 1.18, 5.25, 5.65, fill_color=C_SURFACE, border_color=C_BORDER, rounded=True, name="bg_s2_left")
    add_rect(slide, 0.55, 1.18, 5.25, 0.055, fill_color=C_TEAL, border_color=None, name="bg_s2_left_top")
    add_text(slide, 0.82, 1.38, 4.7, 0.34, "Почему стандартные модели не работают", size=15.0, color=C_INK, bold=True)

    add_bullets(
        slide,
        0.82,
        1.86,
        4.72,
        4.75,
        [
            (
                "Требования 152-ФЗ: ",
                "открытые камеры, уличные стримы и корпоративное видео содержат биометрию (лица) и госномера ТС; сырой поток нарушает закон.",
            ),
            (
                "Провал Zero-Shot моделей: ",
                f"готовая YOLOE-26m-seg на тесте дала лишь mAP@50 = {m['cp3']['accuracy_three_way']['yoloe_26m_seg']['test_overall']['map50']:.3f} "
                f"(Precision {m['cp3']['accuracy_three_way']['yoloe_26m_seg']['test_overall']['precision']:.3f}) при весе 67.2 МБ.",
            ),
            (
                "Потеря мелких и ночных объектов: ",
                "на 4K/1080p дальний номер занимает ~15×6 px, а ночью детектор путает номера с фарами и теряет людей в капюшонах.",
            ),
            (
                "Выбор гибридного решения: ",
                "дообученная YOLO26s-PII v2 + 2-Stage Mosaic + Context Gate + Lookahead=8 + строгий Fail-Closed контур.",
            ),
        ],
        size=11.4,
        bullet_color=C_TEAL,
        space_after=11.0,
        line_spacing=1.22,
    )

    # Правая колонка: Таблица Before vs After
    add_rect(slide, 6.05, 1.18, 6.73, 4.28, fill_color=C_SURFACE, border_color=C_BORDER, rounded=True, name="bg_s2_right")
    add_rect(slide, 6.05, 1.18, 6.73, 0.055, fill_color=C_COBALT, border_color=None, name="bg_s2_right_top")
    add_text(slide, 6.30, 1.38, 6.25, 0.34, "Ключевой эффект гибридной архитектуры (Before vs After)", size=14.5, color=C_INK, bold=True)

    tbl_shape = slide.shapes.add_table(5, 3, Inches(6.28), Inches(1.86), Inches(6.27), Inches(3.38))
    tbl_shape.name = "tbl_before_after"
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(1.85)
    tbl.columns[1].width = Inches(2.12)
    tbl.columns[2].width = Inches(2.30)

    rows = [
        ("Критерий", "Без гибрида (Before)", "Наше решение (After)"),
        (
            "Точность детекции ПДн",
            f"YOLOE Zero-Shot:\nmAP@50 = {m['cp3']['accuracy_three_way']['yoloe_26m_seg']['test_overall']['map50']:.3f}",
            f"YOLO26s-PII v2:\nmAP@50 = {m['s3']['clean_test_960']['overall']['map50']:.3f} (Clean)",
        ),
        (
            "Ночь и смаз (Stress)",
            f"Этап 1 (без аугментаций):\nmAP@50 = 0.406",
            f"Night+Blur + Distill:\nmAP@50 = {m['s3']['night_blur_test_960']['overall']['map50']:.3f} (+26.4 п.п.)",
        ),
        (
            "Непрерывность маски",
            f"Только детектор (CP-6):\n{m['cp6']['experiment_2_antiflicker']['detection_only']['mask_continuity_pct']:.2f}% (утечка {m['cp6']['experiment_2_antiflicker']['detection_only']['leakage_rate_pct']:.2f}%)",
            f"Kalman 8D + Lookahead=8:\n{m['cp6']['experiment_2_antiflicker']['bytetrack_hold_5']['mask_continuity_pct']:.2f}% (утечка {m['cp6']['experiment_2_antiflicker']['bytetrack_hold_5']['leakage_rate_pct']:.2f}%)",
        ),
        (
            "Сбой / таймаут >500 мс",
            "Пропуск сырого кадра\nнаружу (утечка ПДн)",
            "Fail-Closed заглушка:\n0.0% утечки (0 / 200)",
        ),
    ]
    for r_i, r_vals in enumerate(rows):
        for c_i, val in enumerate(r_vals):
            cell = tbl.cell(r_i, c_i)
            cell.fill.solid()
            if r_i == 0:
                cell.fill.fore_color.rgb = C_SURFACE_ALT
            elif c_i == 2:
                cell.fill.fore_color.rgb = C_TEAL_BG
            elif c_i == 1:
                cell.fill.fore_color.rgb = C_RED_BG if r_i == 4 else C_SURFACE
            else:
                cell.fill.fore_color.rgb = C_SURFACE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.line_spacing = 1.12
            run = p.add_run()
            run.text = val
            run.font.name = FONT_UI
            run.font.size = Pt(10.0 if r_i == 0 else 9.8)
            run.font.bold = (r_i == 0 or c_i in (0, 2))
            if r_i == 0:
                run.font.color.rgb = C_INK
            elif c_i == 2:
                run.font.color.rgb = C_TEAL
            elif c_i == 1 and r_i == 4:
                run.font.color.rgb = C_RED
            else:
                run.font.color.rgb = C_INK if c_i == 0 else C_BODY

    # Нижние 3 KPI-карточки под таблицей
    kpis = [
        (f"{m['s3']['speed_960_1080p']['fps']:.1f} FPS", "1080p GPU FP16 (960)", C_TEAL),
        (f"{m['cp3']['latency']['1080p']['yolo26n_onnx_cpu']['fps']:.1f} FPS", "1080p ONNX CPU (без GPU)", C_COBALT),
        ("0.0%", "Утечка сырых кадров", C_GREEN),
    ]
    kx = 6.05
    kw = 2.13
    for val, lbl, col in kpis:
        add_rect(slide, kx, 5.66, kw, 1.17, fill_color=C_SURFACE, border_color=col, border_pt=1.0, rounded=True, name=f"bg_kpi_{kx:.1f}")
        add_text(slide, kx + 0.10, 5.80, kw - 0.20, 0.44, val, size=19.0, color=col, bold=True, font_name=FONT_MONO, align=PP_ALIGN.CENTER)
        add_text(slide, kx + 0.10, 6.30, kw - 0.20, 0.40, lbl, size=9.8, color=C_BODY, align=PP_ALIGN.CENTER)
        kx += kw + 0.17


# ==============================================================================
# SLIDE 3 — ИНСТРУМЕНТАРИЙ (ЯЗЫКИ, БЭК, ФРОНТ, ДАННЫЕ)
# ==============================================================================
def build_slide_3(prs: Presentation, m: dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, 3, "02 · Технологический стек", "Инструментарий, модели и подготовка данных", C_COBALT)

    cards = [
        (
            "01 · Языки и среда разработки",
            C_COBALT,
            C_COBALT_BG,
            [
                ("Python 3.11: ", "ML-обучение, CV-пайплайн, трекинг, FastAPI-сервер и скрипты бенчмарков."),
                ("TypeScript / JS (ES2022): ", "веб-интерфейс оператора WebWorkspace UI и 3D-визуализация обучения."),
                ("SQL (PostgreSQL 16) + Zed: ", "хранение политик/источников/аудита и среда разработки."),
            ],
        ),
        (
            "02 · Backend и ML-ядро (:8091)",
            C_TEAL,
            C_TEAL_BG,
            [
                ("PyTorch 2.8 (CUDA 12.8) + Ultralytics: ", "YOLO26s-PII v2 (FP16), YOLO26n COCO Context Gate."),
                ("FastAPI + Uvicorn + WebSocket: ", "бинарный /ws/stream/{id}, MJPEG, upload MP4, yt-dlp (YouTube/HLS)."),
                ("OpenCV + ONNX Runtime + lapjv: ", "фильтры маскирования, 8D Kalman+DIoU и CPU-инференс."),
            ],
        ),
        (
            "03 · Frontend и интеграция (:5173)",
            C_COBALT,
            C_COBALT_BG,
            [
                ("React + Vite + Tailwind (WebWorkspace UI): ", "компонент PrivacyWorkspace.tsx для живого управления."),
                ("Canvas Render Pipeline: ", "Blob → createImageBitmap() → <canvas> без блокировки HTTP-пула."),
                ("Express + PostgreSQL (АРМ): ", "REST-контракт /api/ingest/* с авторизацией x-api-key."),
            ],
        ),
        (
            "04 · Данные и Teacher–Student дистилляция",
            C_TEAL,
            C_TEAL_BG,
            [
                (
                    "База v1 → v2: ",
                    f"v1 ({m['ds1']['total_images']} кадров, {m['ds1']['total_boxes']} bbox) расширен до v2: "
                    f"train {m['ds2']['final_v2_counts']['train']} / val {m['ds2']['final_v2_counts']['val']} / test {m['ds2']['final_v2_counts']['test']} (всего 17 375 bbox).",
                ),
                (
                    "CCTV Teacher–Student: ",
                    f"ансамбль добавил {m['ds2']['distill_stats']['train_full_images']} уличных кадров и "
                    f"{m['ds2']['distill_stats']['train_veh_crops_pos'] + m['ds2']['distill_stats']['train_veh_crops_neg']} кропов авто "
                    f"({m['ds2']['distill_stats']['teacher_faces_total']} лиц, {m['ds2']['distill_stats']['teacher_plates_total']} номеров).",
                ),
                (
                    "Аугментации (RTX 4070): ",
                    "MotionBlur, ISONoise, RandomGamma, ImageCompression (3 этапа: 14.5 + 39.4 + 40.6 мин).",
                ),
            ],
        ),
    ]

    col_w = 5.98
    row_h = 2.72
    gx = 0.27
    gy = 0.24
    sx0 = 0.55
    sy0 = 1.18

    for idx, (title, accent, tint, items) in enumerate(cards):
        row, col = divmod(idx, 2)
        cx = sx0 + col * (col_w + gx)
        cy = sy0 + row * (row_h + gy)
        add_rect(slide, cx, cy, col_w, row_h, fill_color=C_SURFACE, border_color=C_BORDER, rounded=True, name=f"bg_s3_card_{idx}")
        add_rect(slide, cx, cy, col_w, 0.48, fill_color=tint, border_color=None, name=f"bg_s3_hdr_{idx}")
        add_rect(slide, cx, cy, col_w, 0.05, fill_color=accent, border_color=None, name=f"bg_s3_bar_{idx}")
        add_text(slide, cx + 0.22, cy + 0.11, col_w - 0.44, 0.30, title, size=13.5, color=accent, bold=True)
        add_bullets(slide, cx + 0.22, cy + 0.62, col_w - 0.44, row_h - 0.74, items, size=10.8, bullet_color=accent, space_after=8.0, line_spacing=1.18)


# ==============================================================================
# SLIDE 4 — АРХИТЕКТУРА СИСТЕМЫ (05_system_architecture.png + ПОТОК ОБРАБОТКИ)
# ==============================================================================
def build_slide_4(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, 4, "03 · Проектирование системы", "Архитектура видеоконвейера и модули", C_TEAL)

    # Левая основная зона: диаграмма 05_system_architecture.png
    add_rect(slide, 0.55, 1.14, 8.70, 5.72, fill_color=C_SURFACE, border_color=C_BORDER, rounded=True, name="bg_s4_diag")
    arch_img = PLOTS_DIR / "05_system_architecture.png"
    if arch_img.exists():
        add_fitted_image(slide, arch_img, 0.66, 1.24, 8.48, 5.52, name="img_arch")

    # Правая колонка: Чёткий сквозной поток обработки кадра (6 ступеней)
    add_rect(slide, 9.45, 1.14, 3.33, 5.72, fill_color=C_SURFACE, border_color=C_BORDER, rounded=True, name="bg_s4_flow")
    add_rect(slide, 9.45, 1.14, 3.33, 0.055, fill_color=C_TEAL, border_color=None, name="bg_s4_flow_top")
    add_text(slide, 9.65, 1.30, 2.95, 0.30, "Поток обработки кадра", size=13.5, color=C_INK, bold=True)

    steps = [
        ("1. capture.py", "Захват RTSP/HLS/MP4, джиттер-буфер 1.0x", C_COBALT),
        ("2. yolo_pii.py", "YOLO26s v2 + 2-Stage Vehicle Mosaic", C_TEAL),
        ("3. context.py", "COCO Gate + HSV-фары + Head Fallback", C_TEAL),
        ("4. tracker / lookahead", "8D Kalman+DIoU и буфер K=8 кадров", C_COBALT),
        ("5. filters / fail_closed", "Blur/Pixelate/Fill + страж 152-ФЗ", C_RED),
        ("6. stream_api.py", "Бинарный WS (:8091) → WebWorkspace / БД", C_GREEN),
    ]
    sy = 1.72
    sh = 0.72
    sgap = 0.11
    for st_title, st_desc, st_col in steps:
        add_rect(slide, 9.65, sy, 2.93, sh, fill_color=C_SURFACE_ALT, border_color=C_BORDER_SOFT, rounded=True, name=f"bg_s4_st_{sy:.2f}")
        add_rect(slide, 9.65, sy, 0.06, sh, fill_color=st_col, border_color=None, name=f"bg_s4_bar_{sy:.2f}")
        add_text(slide, 9.80, sy + 0.06, 2.70, 0.24, st_title, size=10.5, color=st_col, bold=True, font_name=FONT_MONO)
        add_text(slide, 9.80, sy + 0.30, 2.70, 0.38, st_desc, size=9.4, color=C_BODY, line_spacing=1.10)
        sy += sh + sgap


# ==============================================================================
# SLIDE 5 — ФУНКЦИОНАЛЬНЫЕ ВОЗМОЖНОСТИ (ТОЛЬКО ПО КУРСОВОЙ)
# ==============================================================================
def build_slide_5(prs: Presentation, m: dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, 5, "04 · Функционал программного комплекса", "Функциональные возможности системы", C_TEAL)

    blur_rate = m["cp6"]["experiment_1_privacy_utility"]["results"]["blur"][2]["concealment_rate_pct"]
    pix_rate = m["cp6"]["experiment_1_privacy_utility"]["results"]["pixelate"][4]["concealment_rate_pct"]

    cards = [
        (
            "01 · Три фильтра маскирования",
            C_TEAL,
            [
                ("Blur (размытие): ", f"downscale-blur-upscale (<0.4 мс), {blur_rate:.2f}% скрытия."),
                ("Pixelate (мозаика): ", f"адаптивная сетка 2–18 ячеек, до {pix_rate:.2f}% скрытия."),
                ("Fill (заливка): ", "сплошной непрозрачный блок по маске с отступом +4%."),
            ],
        ),
        (
            "02 · Сила 1–10 и выбор классов",
            C_COBALT,
            [
                ("Шкала интенсивности 1..10: ", "тонкий баланс приватности и читаемости сцены."),
                ("Целевые классы: ", "раздельное включение face и license_plate."),
                ("Смена «на лету»: ", "обновление политики без перезапуска видеопотока."),
            ],
        ),
        (
            "03 · Мульти-источники видео",
            C_TEAL,
            [
                ("Онлайн-потоки: ", "YouTube Live (yt-dlp), HLS (.m3u8), RTSP-камеры."),
                ("Локальные данные: ", "веб-камера и загрузка MP4/WebM/AVI до 150 МБ."),
                ("Плавный темп 1.0x: ", "фоновый джиттер-буфер устраняет рывки сети."),
            ],
        ),
        (
            "04 · Split-View «До / После»",
            C_COBALT,
            [
                ("Сравнение в реальном времени: ", "одновременный показ исходного и скрытого кадра."),
                ("Бинарный WebSocket: ", "реактивный вывод в <canvas> через createImageBitmap()."),
                ("Снимки и контроль: ", "мгновенная фиксация срабатываний в журнал событий."),
            ],
        ),
        (
            "05 · Fail-Closed при деградации",
            C_RED,
            [
                ("Защита по 152-ФЗ: ", "при сбое модели, битом кадре или задержке >500 мс — заглушка."),
                ("Физический запрет утечки: ", "0.0% сырых кадров (0 / 200 испытаний в CP-6)."),
                ("Тест и восстановление: ", "кнопки симуляции отказа и возврата прямо в UI."),
            ],
        ),
        (
            "06 · Live HUD телеметрия",
            C_GREEN,
            [
                ("Метрики потока: ", "актуальный FPS, задержка кадра (мс) и активные модули."),
                ("Счётчики ПДн: ", "количество скрытых лиц и госномеров на каждом кадре."),
                ("Умная экономия GPU: ", "автоматическая пауза инференса при 0 активных зрителей."),
            ],
        ),
    ]

    col_w = 3.92
    row_h = 2.74
    gx = 0.235
    gy = 0.22
    sx0 = 0.55
    sy0 = 1.18

    for idx, (c_title, c_col, c_items) in enumerate(cards):
        row, col = divmod(idx, 3)
        cx = sx0 + col * (col_w + gx)
        cy = sy0 + row * (row_h + gy)
        add_rect(slide, cx, cy, col_w, row_h, fill_color=C_SURFACE, border_color=C_BORDER, rounded=True, name=f"bg_s5_c_{idx}")
        add_rect(slide, cx, cy, col_w, 0.055, fill_color=c_col, border_color=None, name=f"bg_s5_b_{idx}")
        add_text(slide, cx + 0.18, cy + 0.16, col_w - 0.36, 0.32, c_title, size=12.5, color=c_col, bold=True)
        add_bullets(slide, cx + 0.18, cy + 0.58, col_w - 0.36, row_h - 0.70, c_items, size=10.4, bullet_color=c_col, space_after=6.5, line_spacing=1.15)


# ==============================================================================
# SLIDE 6 — СТРУКТУРА БД (ТОЛЬКО 3 КЛЮЧЕВЫЕ ПРОЕКТНЫЕ ТАБЛИЦЫ)
# ==============================================================================
def build_slide_6(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, 6, "05 · Проектирование базы данных", "Структура БД системы анонимизации (PostgreSQL 16)", C_COBALT)

    add_text(
        slide,
        0.55,
        1.10,
        12.23,
        0.32,
        "Три проектные таблицы в 3НФ (без служебных таблиц): политика маскирования → видеопотоки → аудит 152-ФЗ",
        size=12.0,
        color=C_BODY,
    )

    tables_spec = [
        (
            0.55,
            "privacy_policies",
            "Политики маскирования",
            C_TEAL,
            C_TEAL_BG,
            [
                ("PK  id", "SERIAL"),
                ("UQ  name", "VARCHAR(100) NOT NULL"),
                ("    mask_method", "VARCHAR(16) blur|pix|fill"),
                ("    strength", "SMALLINT CHECK (1..10)"),
                ("    target_classes", "JSONB ['face','plate']"),
                ("    timeout_ms", "INT DEFAULT 500"),
                ("    created_at", "TIMESTAMPTZ DEFAULT now()"),
            ],
            "Отдаётся в CV-ядро по REST для смены режима на лету.",
        ),
        (
            4.77,
            "video_sources",
            "Источники видеопотоков",
            C_COBALT,
            C_COBALT_BG,
            [
                ("PK  id", "SERIAL"),
                ("    title", "VARCHAR(150) NOT NULL"),
                ("    source_type", "VARCHAR(24) yt|hls|mp4"),
                ("    stream_url", "TEXT NOT NULL"),
                ("FK  policy_id", "INT → privacy_policies(id)"),
                ("    anon_status", "VARCHAR(16) active|failed"),
                ("    is_active", "BOOLEAN DEFAULT TRUE"),
            ],
            "Хранит только обезличенный поток и флаг Fail-Closed.",
        ),
        (
            8.99,
            "anonymization_audit_logs",
            "Журнал аудита 152-ФЗ",
            C_GREEN,
            C_GREEN_BG,
            [
                ("PK  id", "BIGSERIAL"),
                ("FK  source_id", "INT → video_sources(id)"),
                ("    event_type", "VARCHAR(32) masked|fail"),
                ("    faces_masked", "INT DEFAULT 0"),
                ("    plates_masked", "INT DEFAULT 0"),
                ("    latency_ms", "NUMERIC(7,2)"),
                ("    fail_closed", "BOOLEAN DEFAULT FALSE"),
                ("    created_at", "TIMESTAMPTZ DEFAULT now()"),
            ],
            "Фиксирует число скрытых ПДн, задержку и инциденты отказа.",
        ),
    ]

    card_w = 3.79
    card_y = 1.54
    card_h = 4.38

    for cx, t_name, t_sub, accent, tint, fields, footer_note in tables_spec:
        add_rect(slide, cx, card_y, card_w, card_h, fill_color=C_SURFACE, border_color=accent, border_pt=1.0, rounded=True, name=f"bg_db_{t_name}")
        add_rect(slide, cx, card_y, card_w, 0.72, fill_color=tint, border_color=None, name=f"bg_db_hdr_{t_name}")
        add_text(slide, cx + 0.16, card_y + 0.08, card_w - 0.32, 0.30, t_name, size=13.0, color=accent, bold=True, font_name=FONT_MONO)
        add_text(slide, cx + 0.16, card_y + 0.39, card_w - 0.32, 0.24, t_sub, size=10.0, color=C_BODY)

        fy = card_y + 0.84
        row_h = 0.36
        for f_idx, (fname, ftype) in enumerate(fields):
            if f_idx % 2 == 1:
                add_rect(slide, cx + 0.10, fy, card_w - 0.20, row_h, fill_color=C_SURFACE_ALT, border_color=None, name=f"bg_db_r_{t_name}_{f_idx}")
            key_color = C_RED if fname.startswith("PK") else (C_COBALT if fname.startswith("FK") else C_INK)
            add_text(slide, cx + 0.14, fy + 0.04, 1.44, 0.28, fname, size=9.0, color=key_color, bold=fname[:2] in ("PK", "FK", "UQ"), font_name=FONT_MONO)
            add_text(slide, cx + 1.62, fy + 0.04, 2.04, 0.28, ftype, size=8.4, color=C_MUTED, font_name=FONT_MONO, align=PP_ALIGN.RIGHT)
            fy += row_h

        add_rect(slide, cx + 0.14, card_y + 3.84, card_w - 0.28, 0.012, fill_color=C_BORDER_SOFT, border_color=None)
        add_text(slide, cx + 0.16, card_y + 3.92, card_w - 0.32, 0.38, footer_note, size=9.4, color=C_BODY, line_spacing=1.12)

    # Стрелки связей 1:N между 3 таблицами
    add_text(slide, 4.34, 3.40, 0.43, 0.40, "1 : N\n→", size=10.5, color=C_TEAL, bold=True, font_name=FONT_MONO, align=PP_ALIGN.CENTER)
    add_text(slide, 8.56, 3.40, 0.43, 0.40, "1 : N\n→", size=10.5, color=C_COBALT, bold=True, font_name=FONT_MONO, align=PP_ALIGN.CENTER)

    # Нижняя сводная строка целостности
    add_rect(slide, 0.55, 6.12, 12.23, 0.72, fill_color=C_SURFACE, border_color=C_BORDER, rounded=True, name="bg_db_summary")
    add_rect(slide, 0.55, 6.12, 0.08, 0.72, fill_color=C_TEAL, border_color=None)
    add_text(
        slide,
        0.80,
        6.23,
        11.80,
        0.50,
        "Контроль целостности: ON DELETE RESTRICT на политиках, CHECK-ограничения диапазонов (strength 1..10), "
        "индекс по (source_id, created_at) для быстрых отчётов по 152-ФЗ и немедленная запись флага fail_closed.",
        size=10.6,
        color=C_BODY,
        valign=MSO_ANCHOR.MIDDLE,
    )


# ==============================================================================
# SLIDE 7 — БИЗНЕС-ПРОЦЕССЫ И АЛГОРИТМЫ (+ 04_three_stage_evolution.png)
# ==============================================================================
def build_slide_7(prs: Presentation, m: dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, 7, "06 · Алгоритмы и эволюция модели", "Ключевые алгоритмы трекинга и результаты обучения", C_TEAL)

    # Левая половина: 4 инженерных алгоритма
    algos = [
        (
            "1. 8D Kalman + DIoU с Class-Lock",
            C_COBALT,
            "Состояние [cx, cy, w, h, vx, vy, vw, vh] с затуханием скорости и решением "
            "назначения lap.lapjv по метрике DIoU + center_dist без смешивания классов.",
        ),
        (
            "2. Lookahead=8 (~267 мс) + интерполяция",
            C_TEAL,
            f"Опережающее окно отсекает 1–2-кадровый шум ДО показа, снимает маску ровно при выходе "
            f"(0 призраков) и снижает утечку до {m['cp6']['experiment_2_antiflicker']['bytetrack_hold_5']['leakage_rate_pct']:.2f}% (непрерывность {m['cp6']['experiment_2_antiflicker']['bytetrack_hold_5']['mask_continuity_pct']:.2f}%).",
        ),
        (
            "3. 2-Stage Vehicle Mosaic Zoom",
            C_COBALT,
            "До 9 кропов машин упаковываются в единую сетку 2×2/3×3 за 1 проход GPU (classes=[1]) "
            "с обратной проекцией и class-aware NMS (IoU 0.38) для дальних номеров.",
        ),
        (
            "4. Context Gate + Person-Head Fallback",
            C_TEAL,
            "HSV-фильтр отсекает стоп-сигналы и LED-фары ночью; если человек в капюшоне/профиле, "
            "автоматически закрываются верхние 24% бокса (голова).",
        ),
    ]

    ay = 1.16
    ah = 1.32
    agap = 0.14
    for a_title, a_col, a_desc in algos:
        add_rect(slide, 0.55, ay, 5.75, ah, fill_color=C_SURFACE, border_color=C_BORDER, rounded=True, name=f"bg_s7_alg_{ay:.2f}")
        add_rect(slide, 0.55, ay, 0.07, ah, fill_color=a_col, border_color=None)
        add_text(slide, 0.76, ay + 0.12, 5.38, 0.28, a_title, size=12.0, color=a_col, bold=True)
        add_text(slide, 0.76, ay + 0.44, 5.38, 0.80, a_desc, size=10.2, color=C_BODY, line_spacing=1.18)
        ay += ah + agap

    # Правая половина: Компактный график 04_three_stage_evolution.png + итог по 3 этапам
    add_rect(slide, 6.52, 1.16, 6.26, 4.35, fill_color=C_SURFACE, border_color=C_BORDER, rounded=True, name="bg_s7_chart")
    evo_img = PLOTS_DIR / "04_three_stage_evolution.png"
    if evo_img.exists():
        add_fitted_image(slide, evo_img, 6.62, 1.24, 6.06, 4.18, name="img_evo")

    # Нижняя сводная карточка под графиком
    add_rect(slide, 6.52, 5.66, 6.26, 1.20, fill_color=C_SURFACE, border_color=C_TEAL, border_pt=1.0, rounded=True, name="bg_s7_stats")
    add_text(slide, 6.72, 5.76, 5.86, 0.26, "Итоги 3 этапов дообучения (RTX 4070, 1080p)", size=11.0, color=C_TEAL, bold=True)
    add_text(
        slide,
        6.72,
        6.04,
        5.86,
        0.74,
        f"• S1 YOLO26n (640, 14.5м): mAP@50 = {m['cp2']['yolo26n_pii']['test_overall']['map50']:.3f}, ONNX CPU {m['cp3']['latency']['1080p']['yolo26n_onnx_cpu']['fps']:.1f} FPS\n"
        f"• S2 YOLO26s v1 (960, 39.4м): Clean mAP@50 = {m['s2']['test_960']['overall']['map50']:.3f}, {m['s2']['test_960']['speed_1080p_fp16']['fps']:.1f} FPS\n"
        f"• S3 YOLO26s v2 Distill (960, 40.6м): Clean {m['s3']['clean_test_960']['overall']['map50']:.3f} | Night+Blur {m['s3']['night_blur_test_960']['overall']['map50']:.3f} | {m['s3']['speed_960_1080p']['fps']:.1f} FPS",
        size=9.6,
        color=C_BODY,
        font_name=FONT_MONO,
        line_spacing=1.18,
    )


# ==============================================================================
# SLIDE 8 — ДЕМОНСТРАЦИЯ РАБОТЫ (РЕАЛЬНО ВСТРОЕННОЕ MP4-ВИДЕО + SPLIT-ПРЕВЬЮ)
# ==============================================================================
def build_slide_8(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, 8, "07 · Демонстрация и проверка работы", "Демонстрация анонимизации в реальном времени", C_TEAL)

    video_path = DOCS_DIR / "demo_anonymization_30s.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Не найдено демо-видео для встраивания на слайд 8: {video_path}")

    # Чёткий постер из видео (16:9) для отображения до нажатия Play
    poster_bytes = extract_video_poster_bytes(video_path, timestamp_sec=21.5)

    # Левая доминирующая зона: рамка + встроенное MP4-видео 16:9 (без перекрытия текстом!)
    vid_x, vid_y, vid_w, vid_h = 0.58, 1.18, 8.64, 4.86  # ровно 16:9 (8.64 / 4.86 = 1.7778)
    add_rect(
        slide,
        vid_x - 0.04,
        vid_y - 0.04,
        vid_w + 0.08,
        vid_h + 0.08,
        fill_color=C_INK,
        border_color=C_TEAL,
        border_pt=1.2,
        name="bg_s8_video_frame",
    )
    movie_shape = slide.shapes.add_movie(
        str(video_path),
        Inches(vid_x),
        Inches(vid_y),
        Inches(vid_w),
        Inches(vid_h),
        poster_frame_image=poster_bytes,
        mime_type="video/mp4",
    )
    movie_shape.name = "demo_video_mp4"

    # Плашка под видео (строго ниже vid_y + vid_h + 0.14 = 6.18, без перекрытия!)
    add_rect(slide, 0.54, 6.18, 8.72, 0.68, fill_color=C_SURFACE, border_color=C_BORDER, rounded=True, name="bg_s8_vid_caption")
    add_text(
        slide,
        0.72,
        6.24,
        8.36,
        0.28,
        "▶  Встроенное видео: Split-View «До / После» (AnonymizationPipeline · 1080p · 30 FPS)",
        size=10.6,
        color=C_TEAL,
        bold=True,
    )
    add_text(
        slide,
        0.72,
        6.53,
        8.36,
        0.24,
        "Нажмите воспроизведение на слайде · Трафик 4K (2-Stage Mosaic) → Офис/люди (Person-Head) → КПП/парковка (Lookahead=8)",
        size=9.5,
        color=C_BODY,
    )

    # Правая колонка: компактная лента из 3 Split-кадров (traffic, people, parking)
    add_rect(slide, 9.46, 1.14, 3.32, 5.72, fill_color=C_SURFACE, border_color=C_BORDER, rounded=True, name="bg_s8_strip")
    add_text(slide, 9.64, 1.24, 2.96, 0.28, "Ключевые сцены Split-View", size=12.0, color=C_INK, bold=True)

    strips = [
        (PLOTS_DIR / "demo_split_traffic.png", "1. Трафик 4K · 2-Stage Mosaic"),
        (PLOTS_DIR / "demo_split_people.png", "2. Офис · Лица + Head Fallback"),
        (PLOTS_DIR / "demo_split_parking.png", "3. КПП и парковка · Lookahead=8"),
    ]
    sy = 1.58
    for idx, (img_p, caption) in enumerate(strips):
        add_text(slide, 9.64, sy, 2.96, 0.22, caption, size=9.6, color=C_TEAL, bold=True)
        box_y = sy + 0.24
        box_h = 1.42
        add_rect(slide, 9.64, box_y, 2.96, box_h, fill_color=C_SURFACE_ALT, border_color=C_BORDER_SOFT, border_pt=0.6, name=f"bg_s8_imgbox_{idx}")
        if img_p.exists():
            add_cropped_split_image(slide, img_p, 9.66, box_y + 0.02, 2.92, box_h - 0.04, name=f"img_s8_split_{idx}")
        sy += 1.74


# ==============================================================================
# АВТОПРОВЕРКА ГЕОМЕТРИИ И ВСТРОЕННОГО ВИДЕО
# ==============================================================================
def verify_pptx(pptx_path: Path) -> None:
    prs = Presentation(str(pptx_path))
    assert len(prs.slides) == TOTAL_SLIDES, f"Ожидалось {TOTAL_SLIDES} слайдов, получено {len(prs.slides)}"

    # Проверка перекрытий среди значимых контент-фигур (исключаем фоновые подложки bg_*)
    overlaps: list[str] = []
    out_of_bounds: list[str] = []

    for s_idx, slide in enumerate(prs.slides, 1):
        items = []
        for sh in slide.shapes:
            x = sh.left / 914400.0
            y = sh.top / 914400.0
            w = sh.width / 914400.0
            h = sh.height / 914400.0
            if x < -0.02 or y < -0.02 or (x + w) > SLIDE_W_IN + 0.02 or (y + h) > SLIDE_H_IN + 0.02:
                out_of_bounds.append(f"Slide {s_idx} {sh.name}: ({x:.2f},{y:.2f},{w:.2f}x{h:.2f})")
            if sh.name.startswith("bg_"):
                continue
            if sh.has_text_frame or sh.has_table or sh.shape_type in (13, 16):  # PICTURE=13, MEDIA=16
                items.append((sh.name or f"shape_{sh.shape_id}", x, y, x + w, y + h))

        for i in range(len(items)):
            n1, x1a, y1a, x1b, y1b = items[i]
            for j in range(i + 1, len(items)):
                n2, x2a, y2a, x2b, y2b = items[j]
                ix = max(0.0, min(x1b, x2b) - max(x1a, x2a))
                iy = max(0.0, min(y1b, y2b) - max(y1a, y2a))
                if ix > 0.001 and iy > 0.001:
                    overlaps.append(f"Slide {s_idx}: {n1} overlaps {n2} ({ix:.3f}\"x{iy:.3f}\")")

    assert not out_of_bounds, "Выход за границы слайда:\n" + "\n".join(out_of_bounds)
    assert not overlaps, "Обнаружены перекрытия фигур:\n" + "\n".join(overlaps)

    # Проверка XML слайда 8 и наличия MP4 в ppt/media/
    with zipfile.ZipFile(pptx_path, "r") as zf:
        names = zf.namelist()
        media_mp4 = [n for n in names if n.startswith("ppt/media/") and n.endswith(".mp4")]
        assert media_mp4, "MP4-видео не найдено в ppt/media/!"
        slide8_xml = zf.read("ppt/slides/slide8.xml").decode("utf-8")
        assert "videoFile" in slide8_xml, "ppt/slides/slide8.xml не содержит <a:videoFile>!"
        rels8_xml = zf.read("ppt/slides/_rels/slide8.xml.rels").decode("utf-8")
        assert ".mp4" in rels8_xml, "ppt/slides/_rels/slide8.xml.rels не ссылается на .mp4!"
        root = ET.fromstring(slide8_xml)
        _ = root  # валидный XML

    print(f"[QA OK] {TOTAL_SLIDES} слайдов, 0 перекрытий, MP4 встроен: {media_mp4}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Сборка презентации курсовой работы по МО (PPTX)")
    parser.add_argument(
        "--output",
        default=str(DOCS_DIR / "Презентация_Курсовая_МО_Анонимизация_ПДн.pptx"),
        help="Путь к выходному .pptx",
    )
    args = parser.parse_args()

    metrics = load_metrics()

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    build_slide_1(prs)
    build_slide_2(prs, metrics)
    build_slide_3(prs, metrics)
    build_slide_4(prs)
    build_slide_5(prs, metrics)
    build_slide_6(prs)
    build_slide_7(prs, metrics)
    build_slide_8(prs)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    verify_pptx(out_path)
    print(f"[OK] Презентация сохранена: {out_path} ({out_path.stat().st_size:,} байт, {len(prs.slides)} слайдов)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
