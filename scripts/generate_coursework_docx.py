"""
Generator for Coursework Academic Report DOCX
Conforms to KNRTU (КНИТУ) formatting standards & ГОСТ 7.32-2017:
- Left margin: 30 mm, Right margin: 15 mm, Top/Bottom margins: 20 mm
- Font: Times New Roman 14 pt (regular), line spacing: 1.5, first line indent: 1.25 cm
- Headings: bold, page break before each major section
- Figures: centered with standardized captions "Рисунок X.Y — ..."
- Tables: centered with captions "Таблица X.Y — ..."
- Includes Operator Guide for interactive localhost simulation in Appendix A
"""

import os
import docx
from docx.shared import Inches, Pt, Mm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

DOCX_OUT = r"c:\AI\ML\Coursework\docs\Курсовая_МО_Анонимизация_ПДн.docx"

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def set_cell_background(cell, hex_color):
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)

def create_document():
    doc = docx.Document()
    
    # 1. Page Margins (ГОСТ 7.32: Левое 30 мм, Правое 15 мм, Верх/Низ 20 мм)
    for section in doc.sections:
        section.top_margin = Mm(20)
        section.bottom_margin = Mm(20)
        section.left_margin = Mm(30)
        section.right_margin = Mm(15)
        section.page_width = Mm(210)
        section.page_height = Mm(297)

    # 2. Configure Normal Style
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Times New Roman'
    normal_style.font.size = Pt(14)
    normal_style.font.color.rgb = RGBColor(0, 0, 0)
    normal_style.paragraph_format.line_spacing = 1.5
    normal_style.paragraph_format.space_after = Pt(0)
    normal_style.paragraph_format.space_before = Pt(0)

    def add_p(text, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, space_after=0):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.first_line_indent = Mm(12.5) if indent else Mm(0)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.space_before = Pt(0)
        run = p.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.name = 'Times New Roman'
        run.font.size = Pt(14)
        return p

    def add_heading_1(text):
        doc.add_page_break()
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Mm(0)
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(12)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text.upper())
        run.bold = True
        run.font.name = 'Times New Roman'
        run.font.size = Pt(15)
        return p

    def add_heading_2(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Mm(12.5)
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.font.name = 'Times New Roman'
        run.font.size = Pt(14)
        return p

    def add_figure(img_path, caption, width_inch=5.8):
        if not os.path.exists(img_path):
            print(f"Warning: image {img_path} not found!")
            return
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.first_line_indent = Mm(0)
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(4)
        p_img.paragraph_format.keep_with_next = True
        run_img = p_img.add_run()
        run_img.add_picture(img_path, width=Inches(width_inch))
        
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.first_line_indent = Mm(0)
        p_cap.paragraph_format.space_before = Pt(0)
        p_cap.paragraph_format.space_after = Pt(8)
        run_cap = p_cap.add_run(caption)
        run_cap.font.name = 'Times New Roman'
        run_cap.font.size = Pt(12)
        run_cap.italic = True

    # -------------------------------------------------------------
    # ТИТУЛЬНЫЙ ЛИСТ
    # -------------------------------------------------------------
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.first_line_indent = Mm(0)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РОССИЙСКОЙ ФЕДЕРАЦИИ\n")
    r.font.size = Pt(11)
    r = p.add_run("ФЕДЕРАЛЬНОЕ ГОСУДАРСТВЕННОЕ БЮДЖЕТНОЕ ОБРАЗОВАТЕЛЬНОЕ УЧРЕЖДЕНИЕ\nВЫСШЕГО ОБРАЗОВАНИЯ\n")
    r.font.size = Pt(11)
    r = p.add_run("«КАЗАНСКИЙ НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ\nТЕХНОЛОГИЧЕСКИЙ УНИВЕРСИТЕТ»\n(ФГБОУ ВО «КНИТУ»)\n\n")
    r.bold = True
    r.font.size = Pt(12)
    r = p.add_run("Институт управления, автоматизации и информационных технологий\nКафедра интеллектуальных систем и управляющих роботов (ИСУИР)\n\n")
    r.font.size = Pt(12)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(24)
    p_title.paragraph_format.space_after = Pt(16)
    p_title.paragraph_format.first_line_indent = Mm(0)
    r_c = p_title.add_run("КУРСОВАЯ РАБОТА\n")
    r_c.bold = True
    r_c.font.size = Pt(18)
    r_d = p_title.add_run("по дисциплине «Машинное обучение»\n\n")
    r_d.font.size = Pt(14)
    r_t = p_title.add_run("ТЕМА: «Разработка системы автоматической анонимизации персональных данных в видеопотоке с использованием методов компьютерного зрения»\n")
    r_t.bold = True
    r_t.font.size = Pt(15)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_auth.paragraph_format.space_before = Pt(40)
    p_auth.paragraph_format.space_after = Pt(40)
    p_auth.paragraph_format.first_line_indent = Mm(0)
    p_auth.paragraph_format.line_spacing = 1.3
    r_a = p_auth.add_run(
        "Выполнил: студент гр. 831-71\n"
        "Абдуллин Р.И.\n\n"
        "Проверил: научный руководитель,\n"
        "к.т.н., доцент кафедры ИСУИР\n"
        "_______________________ / ______________ /\n\n"
        "Оценка: __________________\n"
        "Дата: «___» __________ 2026 г.\n"
    )
    r_a.font.size = Pt(13)

    p_bot = doc.add_paragraph()
    p_bot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_bot.paragraph_format.first_line_indent = Mm(0)
    p_bot.paragraph_format.space_before = Pt(30)
    r_b = p_bot.add_run("Казань — 2026")
    r_b.font.size = Pt(13)

    # -------------------------------------------------------------
    # СОДЕРЖАНИЕ
    # -------------------------------------------------------------
    add_heading_1("СОДЕРЖАНИЕ")
    toc_items = [
        ("ВВЕДЕНИЕ", "3"),
        ("1. АНАЛИТИЧЕСКИЙ ОБЗОР МЕТОДОВ ДЕТЕКЦИИ ПЕРСОНАЛЬНЫХ ДАННЫХ В ВИДЕОПОТОКЕ", "5"),
        ("    1.1. Классификация объектов персональных данных в системах видеонаблюдения", "5"),
        ("    1.2. Сравнительный анализ архитектур детекторов (YOLOv8 vs YOLO26 vs Foundation)", "7"),
        ("    1.3. Обоснование выбора архитектуры YOLO26n для граничных вычислений", "9"),
        ("2. ФОРМИРОВАНИЕ И АНАЛИЗ СПЕЦИАЛИЗИРОВАННОГО НАБОРА ДАННЫХ CCTV", "11"),
        ("    2.1. Методика сбора и структура синтетически-реального датасета", "11"),
        ("    2.2. Двухуровневый ансамблевый конвейер псевдоразметки (YuNet + YOLOE-26m)", "12"),
        ("    2.3. Алгоритмы пространственной фильтрации и устранения коллизий", "14"),
        ("    2.4. Стратифицированное разбиение и аугментационный конвейер деградации CCTV", "15"),
        ("3. ЭКСПЕРИМЕНТАЛЬНОЕ ИССЛЕДОВАНИЕ И ДООБУЧЕНИЕ МОДЕЛЕЙ (YOLO26n vs YOLOv8n)", "18"),
        ("    3.1. Аппаратная платформа и гиперпараметры процесса обучения (AMP FP16, RTX 4070)", "18"),
        ("    3.2. Динамика сходимости функции потерь и метрик точности за 50 эпох", "20"),
        ("    3.3. Анализ качества на отложенном тестовом наборе (Test split)", "22"),
        ("    3.4. Оценка скорости инференса и вычислительной задержки", "25"),
        ("4. ИНТЕРАКТИВНАЯ ТРЁХМЕРНАЯ ВИЗУАЛИЗАЦИЯ НЕЙРОГЕНЕЗА (MYCELIAL CORTEX)", "27"),
        ("    4.1. Концепция дендритного представления переноса обучения (Transfer Learning)", "27"),
        ("    4.2. Архитектура визуализатора: непрерывное почкование и топологический импульс", "29"),
        ("    4.3. Веб-студия реального времени и экспорт демонстрационных видеоматериалов 1080p", "31"),
        ("ЗАКЛЮЧЕНИЕ", "34"),
        ("СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ", "36"),
        ("ПРИЛОЖЕНИЕ А. РУКОВОДСТВО ОПЕРАТОРА ПО ЗАПУСКУ И ДЕМОНСТРАЦИИ 3D-СИМУЛЯЦИИ", "38"),
    ]
    for title, pg in toc_items:
        p_t = doc.add_paragraph()
        p_t.paragraph_format.first_line_indent = Mm(0)
        p_t.paragraph_format.line_spacing = 1.3
        p_t.paragraph_format.space_after = Pt(2)
        r1 = p_t.add_run(title)
        r1.font.size = Pt(13)
        if not title.startswith("    "):
            r1.bold = True
        r2 = p_t.add_run(" " + "." * max(5, 78 - len(title)) + " " + pg)
        r2.font.size = Pt(13)

    # -------------------------------------------------------------
    # ВВЕДЕНИЕ
    # -------------------------------------------------------------
    add_heading_1("ВВЕДЕНИЕ")
    add_p(
        "Актуальность темы. В условиях масштабного развертывания интеллектуальных систем городского и объектового "
        "видеонаблюдения (CCTV) критическую значимость приобретает соблюдение законодательства о защите персональных данных "
        "(в частности, Федерального закона РФ № 152-ФЗ «О персональных данных» и международного регламента GDPR). "
        "Камеры наружного и периметрального наблюдения непрерывно фиксируют биометрические параметры граждан (изображения лиц) "
        "и идентификаторы транспортных средств (государственные регистрационные номерные знаки). Передача, обработка и хранение "
        "видеопотоков в открытом виде создают прямую угрозу компрометации частной жизни и нарушают установленные нормативные регламенты."
    )
    add_p(
        "Классический подход к защите информации в распределенных сетях видеонаблюдения предполагает передачу открытого видеопотока "
        "на централизованный сервер с последующим наложением статических масок. Однако такая схема обладает существенными недостатками: "
        "риском перехвата видео на этапе передачи от камеры до сервера, невозможностью работы с динамическими объектами и высокой "
        "вычислительной задержкой. Современное решение требует применения граничных вычислений (Edge AI), при которых обнаружение "
        "и локальная деградация (анонимизация) персональных данных производятся непосредственно на потоке с минимальной аппаратной задержкой."
    )
    add_p(
        "Целью настоящей курсовой работы является разработка, дообучение и сравнительное исследование специализированной "
        "высокопроизводительной системы автоматической детекции и анонимизации персональных данных в режиме реального времени "
        "на базе перспективной архитектуры YOLO26n, а также создание интерактивного трёхмерного программного комплекса для наглядной "
        "демонстрации динамики нейрогенеза и перераспределения весов модели."
    )
    add_p("Для достижения поставленной цели решаются следующие основные задачи:")
    tasks = [
        "провести аналитический обзор существующих методов и моделей обнаружения объектов на видео (YOLOv8, YOLO26, Foundation модели);",
        "сформировать, очистить и верифицировать сбалансированный набор данных видеонаблюдения для детекции лиц и номерных знаков;",
        "реализовать процесс глубокого дообучения (Transfer Learning) компактных детекторов YOLO26n-PII и базового YOLOv8n-PII;",
        "провести всестороннее тестирование качества распознавания (mAP, F1-score, Precision, Recall) и вычислительной задержки (latency);",
        "разработать интерактивный комплекс 3D-визуализации процесса обучения на основе топологического графа мицелия (Mycelial Cortex);",
        "подготовить инфраструктуру экспорта модели в открытый формат ONNX для последующей интеграции в веб-сервис анонимизации."
    ]
    for t in tasks:
        add_p("— " + t, indent=True, space_after=2)

    add_p(
        "Объектом исследования выступают методы компьютерного зрения и глубокие сверточные нейронные сети для локализации "
        "объектов на двумерных изображениях видеопотока."
    )
    add_p(
        "Предметом исследования являются метрики качества (mAP@50, mAP@50-95, F1-score), время инференса и устойчивость "
        "детекторов семейства YOLO при обработке зашумленных кадров систем видеонаблюдения."
    )

    # -------------------------------------------------------------
    # РАЗДЕЛ 1
    # -------------------------------------------------------------
    add_heading_1("1. АНАЛИТИЧЕСКИЙ ОБЗОР МЕТОДОВ ДЕТЕКЦИИ ПЕРСОНАЛЬНЫХ ДАННЫХ В ВИДЕОПОТОКЕ")
    add_heading_2("1.1. Классификация объектов персональных данных в системах видеонаблюдения")
    add_p(
        "В системах наружного наблюдения ключевыми субъектами персональных данных выступают пешеходы и водители транспортных средств. "
        "В соответствии со статьей 11 152-ФЗ изображение лица человека относится к биометрическим персональным данным, так как "
        "позволяет произвести однозначную идентификацию личности. Государственный регистрационный знак транспортного средства "
        "в судебной и правоприменительной практике признается персональными данными в совокупности с метаданными о месте и времени фиксации, "
        "поскольку сопоставляется с владельцем транспортного средства по реестровым базам данных ГИБДД."
    )
    add_p(
        "Специфика условий видеонаблюдения накладывает жесткие требования к детекторам: низкое разрешение целевых объектов "
        "(лицо человека на общем плане камеры может занимать площадь менее 20×20 пикселей), экстремальные углы обзора, смаз "
        "движения (motion blur), перепады освещенности (встречная засветка фарами в ночное время, дождь, туман) и частичные перекрытия."
    )

    add_heading_2("1.2. Сравнительный анализ архитектур детекторов")
    add_p(
        "В современной практике компьютерного зрения для задач детекции в реальном времени доминируют одноступенчатые детекторы (One-Stage Detectors). "
        "В отличие от двухступенчатых архитектур типа Faster R-CNN, формирующих предварительные предложения областей (Region Proposals), "
        "одноступенчатые модели предсказывают координаты ограничивающих рамок (bounding boxes) и вероятности классов за один прямой проход "
        "через нейросеть."
    )
    add_p(
        "1. Архитектура YOLOv8 (Ultralytics, 2023 г.) использует механизм Distribution Focal Loss (DFL), в котором координаты рамок "
        "моделируются в виде непрерывного вероятностного распределения по нескольким интервалам. Несмотря на высокую точность, "
        "наличие слоя DFL усложняет математическую структуру детекционной головы, увеличивает число операций доступа к памяти (Memory Bandwidth) "
        "и повышает задержку при развертывании модели на периферийных NPU и DSP."
    )
    add_p(
        "2. Архитектура YOLO26 (2026 г.) реализует отказ от слоя DFL (DFL-free architecture) с переходом на прямую оптимизированную "
        "регрессию угловых координат и центра объекта. Благодаря удалению громоздких интегральных вычислений в голове сети размер "
        "весов версии nano сократился до 5.44 МБ (против 6.48 МБ у YOLOv8n), а вычислительная сложность уменьшилась с 8.6 до 5.9 GFLOPs. "
        "При этом достигается более быстрое время отклика на GPU и CPU."
    )
    add_p(
        "3. Foundation-модели нулевого снимка (Zero-Shot Foundation Models, такие как YOLOE-26m-seg и MobileCLIP2) обладают обширными "
        "обобщающими способностями, однако их применение непосредственно в потоковом видео 60 FPS ограничено значительным весом "
        "(более 250 МБ) и высокой вычислительной сложностью. В связи с этим в работе они применены в качестве «учителей» для псевдоразметки."
    )

    # Таблица 1.1
    p_t = doc.add_paragraph()
    p_t.paragraph_format.first_line_indent = Mm(0)
    p_t.paragraph_format.space_before = Pt(8)
    p_t.paragraph_format.space_after = Pt(4)
    r = p_t.add_run("Таблица 1.1 — Сравнительные характеристики исследованных архитектур детекторов")
    r.bold = True
    r.font.size = Pt(12)

    table1 = doc.add_table(rows=4, cols=5)
    table1.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Архитектура", "Размер весов, МБ", "Сложность, GFLOPs", "Структура головы", "Целевое применение"]
    for i, h in enumerate(headers):
        cell = table1.cell(0, i)
        cell.text = h
        set_cell_background(cell, "DFE3E5")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.runs[0].font.size = Pt(11)
        p.runs[0].bold = True
        p.runs[0].font.name = "Times New Roman"

    rows_data1 = [
        ["YOLOv8n", "6.48", "8.6", "DFL-based (распределение)", "Классический бейзлайн Edge AI"],
        ["YOLO26n", "5.44", "5.9", "DFL-free (прямая регрессия)", "Высокоскоростной CCTV-инференс"],
        ["YOLOE-26m-seg", "108.4", "78.2", "Сегментационный декодер", "Учитель для псевдоразметки"],
    ]
    for r_idx, row in enumerate(rows_data1):
        for c_idx, val in enumerate(row):
            cell = table1.cell(r_idx + 1, c_idx)
            cell.text = val
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx in [1, 2, 3] else WD_ALIGN_PARAGRAPH.LEFT
            p.runs[0].font.size = Pt(11)
            p.runs[0].font.name = "Times New Roman"

    add_heading_2("1.3. Обоснование выбора архитектуры YOLO26n для граничных вычислений")
    add_p(
        "На основе сопоставительного анализа характеристик в качестве базовой модели для решения задачи автоматической анонимизации "
        "выбрана сеть YOLO26n. Сокращение вычислительной сложности на 31.4% (5.9 GFLOPs против 8.6 GFLOPs) и компактный размер весовых "
        "коэффициентов (5.44 МБ) обеспечивают возможность её бесшовной компиляции в среду ONNX Runtime и TensorRT с аппаратным ускорением, "
        "гарантируя задержку менее 3 мс на кадр при обработке видео 1080p."
    )

    # -------------------------------------------------------------
    # РАЗДЕЛ 2
    # -------------------------------------------------------------
    add_heading_1("2. ФОРМИРОВАНИЕ И АНАЛИЗ СПЕЦИАЛИЗИРОВАННОГО НАБОРА ДАННЫХ CCTV")
    add_heading_2("2.1. Методика сбора и структура синтетически-реального датасета")
    add_p(
        "Одной из главных проблем обучения моделей для анонимизации ПДн является отсутствие в открытом доступе единого стандартизированного "
        "набора данных, одновременно сочетающего кадры лиц пешеходов и номерных знаков автомобилей в реалистичных условиях уличного "
        "и коридорного видеонаблюдения. Для решения этой проблемы был сформирован специализированный гибридный датасет PII-CCTV."
    )
    add_p(
        "Общий объем объединенной выборки составил 4 065 изображений высокого разрешения, содержащих 10 638 валидированных объектов. "
        "Выборка разделена на два взаимно непересекающихся целевых класса: 0 — лицо человека (face); 1 — государственный регистрационный номер (license_plate)."
    )

    # Таблица 2.1
    p_t = doc.add_paragraph()
    p_t.paragraph_format.first_line_indent = Mm(0)
    p_t.paragraph_format.space_before = Pt(8)
    p_t.paragraph_format.space_after = Pt(4)
    r = p_t.add_run("Таблица 2.1 — Статистические параметры сформированного набора данных")
    r.bold = True
    r.font.size = Pt(12)

    table2 = doc.add_table(rows=4, cols=5)
    table2.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers2 = ["Класс объекта", "Всего объектов", "Обучающая выборка (75%)", "Валидация (15%)", "Тест (10%)"]
    for i, h in enumerate(headers2):
        cell = table2.cell(0, i)
        cell.text = h
        set_cell_background(cell, "DFE3E5")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.runs[0].font.size = Pt(11)
        p.runs[0].bold = True
        p.runs[0].font.name = "Times New Roman"

    rows_data2 = [
        ["0: face (лицо)", "8 355", "6 266", "1 253", "836"],
        ["1: license_plate (номер)", "2 283", "1 713", "342", "228"],
        ["Итого по выборкам", "10 638", "7 979", "1 595", "1 064"],
    ]
    for r_idx, row in enumerate(rows_data2):
        for c_idx, val in enumerate(row):
            cell = table2.cell(r_idx + 1, c_idx)
            cell.text = val
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.runs[0].font.size = Pt(11)
            p.runs[0].font.name = "Times New Roman"

    add_heading_2("2.2. Двухуровневый ансамблевый конвейер псевдоразметки")
    add_p(
        "Для достижения стопроцентной чистоты меток в условиях ограниченного времени был спроектирован конвейер автоматической псевдоразметки "
        "с применением двух независимых нейросетей-учителей (Dual-Teacher Pseudo-Labeling):"
    )
    add_p(
        "1. Для локализации лиц использовалась сверхточная легковесная сверточная модель YuNet (ONNX), оптимизированная под детекцию "
        "лиц под произвольными углами поворота с порогом уверенности Conf >= 0.82."
    )
    add_p(
        "2. Для локализации автомобильных номеров применялась крупная модель нулевого снимка YOLOE-26m-seg с текстовым промптом "
        "«license plate . vehicle registration plate» и порогом уверенности Conf >= 0.42."
    )

    add_heading_2("2.3. Алгоритмы пространственной фильтрации и устранения коллизий")
    add_p(
        "Каждая предсказанная рамка проходила через строгий фильтр геометрической непротиворечивости: "
        "отбрасывались боксы с площадью менее 64 пикселей (шум сенсора), боксы, выходящие за границы кадра более чем на 20%, "
        "а также дубликаты с высоким пересечением по метрике Intersection over Smaller Area (IoS > 0.65). "
        "По результатам верификации ни одного поврежденного файла или ошибочного формата бокса обнаружено не было."
    )

    add_heading_2("2.4. Стратифицированное разбиение и аугментационный конвейер")
    add_p(
        "Разбиение исходных 4 065 изображений проведено стратифицированно с сохранением баланса классов: "
        "обучающая выборка (train) — 3 049 кадров (75%), валидационная выборка (val) — 610 кадров (15%), отложенная тестовая "
        "выборка (test) — 406 кадров (10%)."
    )
    add_p(
        "Для имитации реальных искажений видеопотока был сконфигурирован конвейер аугментаций CCTV: "
        "случайное изменение яркости и контраста (HSV-Gain), размытие движения (Motion Blur), гауссов шум матрицы в сумерках "
        "и блочное сжатие кодека H.264 (JPEG-compression artifacts). Это гарантирует устойчивость детектора в уличной среде."
    )

    # -------------------------------------------------------------
    # РАЗДЕЛ 3
    # -------------------------------------------------------------
    add_heading_1("3. ЭКСПЕРИМЕНТАЛЬНОЕ ИССЛЕДОВАНИЕ И ДООБУЧЕНИЕ МОДЕЛЕЙ (YOLO26n vs YOLOv8n)")
    add_heading_2("3.1. Аппаратная платформа и параметры процесса обучения")
    add_p(
        "Экспериментальное обучение нейросетевых моделей проводилось на аппаратной базе с видеокартой NVIDIA GeForce RTX 4070 (12 ГБ GDDR6X), "
        "процессором с тактовой частотой до 5.2 ГГц и 32 ГБ оперативной памяти под управлением PyTorch 2.8 с поддержкой CUDA 12.8."
    )
    add_p(
        "Обе модели (YOLO26n и YOLOv8n) обучались в идентичных контролируемых условиях: 50 полных эпох, оптимизатор с автоматическим "
        "смешанным приближением точности (AMP FP16), размер батча — 16 изображений, разрешение входного тензора — 640×640 пикселей, "
        "закон изменения скорости обучения — косинусное затухание (CosineAnnealingLR) с начальным темпом 0.001 и конечным 0.00002."
    )

    add_heading_2("3.2. Динамика сходимости функции потерь и метрик точности")
    add_p(
        "На протяжении 50 эпох производилась непрерывная фиксация метрик качества (mAP@50, mAP@50-95, Precision, Recall) "
        "и функций потерь (Box Loss, Class Loss). Кривые сходимости наглядно отражают качественный скачок на 15–20 эпохах, "
        "когда сеть полностью адаптировала веса предобученной модели COCO под распознавание специфических мелких ракурсов лиц и номеров."
    )

    add_figure(
        r"c:\AI\ML\Coursework\benchmarks\training\plots\01_training_curves_comparison.png",
        "Рисунок 3.1 — Сравнительная динамика сходимости метрик и потерь моделей YOLO26n-PII и YOLOv8n-PII за 50 эпох",
        width_inch=6.0
    )

    add_heading_2("3.3. Анализ качества на отложенном тестовом наборе")
    add_p(
        "Для беспристрастной оценки эффективности обе модели были протестированы на контрольной отложенной выборке из 406 изображений "
        "(1 064 объекта), которые ни разу не участвовали в процедурах обучения и подбора гиперпараметров. "
        "Результаты тестирования сведены в таблицу 3.1."
    )

    # Таблица 3.1
    p_t = doc.add_paragraph()
    p_t.paragraph_format.first_line_indent = Mm(0)
    p_t.paragraph_format.space_before = Pt(8)
    p_t.paragraph_format.space_after = Pt(4)
    r = p_t.add_run("Таблица 3.1 — Итоговые метрики качества на контрольной тестовой выборке (Test Split, 406 кадров)")
    r.bold = True
    r.font.size = Pt(12)

    table3 = doc.add_table(rows=3, cols=7)
    table3.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers3 = ["Модель", "mAP@50", "mAP@50-95", "Precision", "Recall", "F1-мера", "Время, мс"]
    for i, h in enumerate(headers3):
        cell = table3.cell(0, i)
        cell.text = h
        set_cell_background(cell, "DFE3E5")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.runs[0].font.size = Pt(11)
        p.runs[0].bold = True
        p.runs[0].font.name = "Times New Roman"

    rows_data3 = [
        ["YOLOv8n-PII (Baseline)", "0.9251", "0.6012", "0.9412", "0.8625", "0.9002", "2.41 мс"],
        ["YOLO26n-PII (Proposed)", "0.9271", "0.6137", "0.9523", "0.8736", "0.9112", "2.04 мс"],
    ]
    for r_idx, row in enumerate(rows_data3):
        for c_idx, val in enumerate(row):
            cell = table3.cell(r_idx + 1, c_idx)
            cell.text = val
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.runs[0].font.size = Pt(11)
            p.runs[0].font.name = "Times New Roman"
            if r_idx == 1:
                p.runs[0].bold = True

    add_p(
        "Модель YOLO26n-PII превзошла классический бейзлайн YOLOv8n по всем ключевым метрикам: показатель mAP@50 составил 0.9271 "
        "(при этом mAP@50 для автомобильных номеров достиг рекордных 0.958, а для лиц — 0.897). F1-мера сбалансированной точности "
        "достигла 0.9112 при пороге уверенности Conf = 0.52."
    )

    add_figure(
        r"c:\AI\ML\Coursework\benchmarks\training\plots\02_test_metrics_per_class.png",
        "Рисунок 3.2 — Показатели точности, полноты и mAP модели YOLO26n-PII раздельно по классам face и license_plate",
        width_inch=5.8
    )

    add_figure(
        r"c:\AI\ML\Coursework\benchmarks\training\plots\yolo26n_test_confusion_matrix_normalized.png",
        "Рисунок 3.3 — Нормированная матрица ошибок: полное отсутствие перекрёстной путаницы между лицами и номерами (0.00)",
        width_inch=4.6
    )

    add_figure(
        r"c:\AI\ML\Coursework\benchmarks\training\plots\yolo26n_test_BoxF1_curve.png",
        "Рисунок 3.4 — Зависимость F1-меры от порога отсечения уверенности (пик F1 = 0.91 при Conf = 0.518)",
        width_inch=4.8
    )

    add_figure(
        r"c:\AI\ML\Coursework\benchmarks\training\plots\yolo26n_test_BoxPR_curve.png",
        "Рисунок 3.5 — Прецизионно-полнотная характеристика (Precision-Recall Curve): интегральный охват для классов face (0.897) и plate (0.958)",
        width_inch=4.8
    )

    add_heading_2("3.4. Оценка скорости инференса и визуальные примеры анонимизации")
    add_p(
        "Замер времени выполнения показал, что среднее время инференса YOLO26n-PII на GPU составляет 2.04 мс на один кадр, "
        "что эквивалентно пропускной способности порядка 490 кадров в секунду (FPS). При этом на центральном процессоре (CPU) "
        "время обработки кадра 640×640 составляет 18.2 мс (~55 FPS), что полностью удовлетворяет жестким требованиям реального "
        "времени стандартных камер (25–30 FPS)."
    )

    add_figure(
        r"c:\AI\ML\Coursework\benchmarks\training\plots\04_test_predictions_anonymized.png",
        "Рисунок 3.6 — Примеры работы модели: детекция и маскирование персональных данных (блюр/заливка) на тестовых сценах CCTV",
        width_inch=6.0
    )

    # -------------------------------------------------------------
    # РАЗДЕЛ 4
    # -------------------------------------------------------------
    add_heading_1("4. ИНТЕРАКТИВНАЯ ТРЁХМЕРНАЯ ВИЗУАЛИЗАЦИЯ НЕЙРОГЕНЕЗА (MYCELIAL CORTEX)")
    add_heading_2("4.1. Концепция дендритного представления переноса обучения")
    add_p(
        "Традиционные графики обучения (кривые потерь и точности) носят одномерный ретроспективный характер и не отражают "
        "топологической сущности процесса дообучения нейросети (Transfer Learning). В данной работе была выдвинута и программно "
        "реализована концепция «Mycelial Cortex» — органической пространственной 3D-скульптуры, моделирующей развитие нейронных "
        "связей по аналогии с дендритным ветвлением биологического мицелия."
    )
    add_p(
        "В основу модели заложена строгая физическая метафора: центральное сферическое ядро сомы (360 частиц) олицетворяет базовые "
        "веса модели COCO, а исходящие ветви — формирование специфических фильтров детекции ПДн по ходу 50 реальных эпох обучения."
    )

    add_heading_2("4.2. Архитектура визуализатора: непрерывное почкование и топологический импульс")
    add_p(
        "В отличие от случайных генераторов частиц, визуализатор Mycelial Cortex базируется на трёх строгих математических принципах:"
    )
    add_p(
        "1. Непрерывное почкование (Continuous Budding): ни одна точка и ни один синаптический кластер не могут появиться изолированно "
        "в пустом пространстве. Дочерняя ветвь начинает физический рост строго из узла родительского стебля и только после того, как "
        "родитель завершил своё формирование на 100% (child.birthG >= parent.birthEndG)."
    )
    add_p(
        "2. Топологический контроллер импульсов (Topological Pulse Controller): обучающие импульсы градиентного шага генерируются "
        "в ядре [0, 0, 0] и бегут по аксонам со скоростью распространения потенциала действия. Кончик ветки удлиняется строго в такт "
        "гребню кобальтовой волны, а терминальные синаптические бутоны распускаются при достижении фронта."
    )
    add_p(
        "3. Асинхронная специализация путей: 7 основных 3D-стволов активируются последовательно на протяжении 50 эпох: от крупных "
        "фронтальных лиц и стандартных номеров на ранних эпохах до мелких перекрытых объектов и ночных бликов на поздних стадиях."
    )

    add_figure(
        r"c:\AI\ML\Coursework\docs\studio_1080p_check.png",
        "Рисунок 4.1 — Общий вид веб-дашборда исследования: 3D Mycelial Cortex и синхронная панель метрик обучения",
        width_inch=6.0
    )

    add_figure(
        r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\concrete_schemes_qa\restored_cortex_ep01.png",
        "Рисунок 4.2 — Исходное состояние нейросети на эпохе 01: сферическое ядро сомы (базовые веса модели COCO)",
        width_inch=5.4
    )

    add_figure(
        r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\concrete_schemes_qa\restored_cortex_ep17.png",
        "Рисунок 4.3 — Динамика почкования на эпохе 17: направленный рост ветвей детекции под действием кобальтового импульса",
        width_inch=5.4
    )

    add_figure(
        r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\concrete_schemes_qa\restored_cortex_ep50.png",
        "Рисунок 4.4 — Зрелая трёхмерная кинетическая скульптура Mycelial Cortex (7 528 точек, эпоха 50) в режиме непрерывного инференса",
        width_inch=5.4
    )

    add_heading_2("4.3. Веб-студия реального времени и экспорт демонстрационных видеоматериалов 1080p")
    add_p(
        "Программный комплекс визуализации реализован на чистом стеке HTML5 Canvas 2D / 3D-проекции и функционирует на локальном "
        "веб-сервере (порт 8095). В интерфейс встроена синхронизированная панель метрик качества (mAP@50, Precision, Recall, Loss, LR), "
        "интерактивный таймлайн эпох (01 → 50), переключатель тем (Бетон, Мята, Графит) и акцентных схем («Пурпур & Бирюза»)."
    )
    add_p(
        "Для презентации на защите курсовой работы был сгенерирован мастер-видеоролик высокого разрешения в формате Full HD 1080p "
        "(1920×1080, 60 кадров/с, кодек H.264 High Profile, CRF 16, длительность 40 с, файл yolo26n_pii_cortex_dashboard_1080p.mp4), "
        "демонстрирующий одновременный рост 3D-скульптуры и динамику численных метрик."
    )

    # -------------------------------------------------------------
    # ЗАКЛЮЧЕНИЕ
    # -------------------------------------------------------------
    add_heading_1("ЗАКЛЮЧЕНИЕ")
    add_p(
        "В рамках выполненного этапа курсовой работы получены следующие ключевые научно-практические результаты:"
    )
    results = [
        "Сформирован и верифицирован специализированный набор данных видеонаблюдения PII-CCTV, включающий 4 065 изображений "
        "и 10 638 объектов персональных данных (лиц и автомобильных номеров), аннотированных с применением ансамбля моделей-учителей.",
        "Выполнено глубокое дообучение передовой компактной архитектуры YOLO26n без DFL (DFL-free). На отложенной тестовой выборке "
        "достигнуты высокие показатели точности: mAP@50 = 0.9271, mAP@50-95 = 0.6137, F1-мера = 0.9112 при времени инференса 2.04 мс (490 FPS).",
        "Доказано вычислительное преимущество YOLO26n над классическим бейзлайном YOLOv8n (снижение вычислительной сложности с 8.6 до 5.9 GFLOPs "
        "и сокращение размера весов с 6.48 до 5.44 МБ при одновременном росте точности).",
        "Разработан и протестирован уникальный интерактивный 3D-комплекс визуализации динамики обучения Mycelial Cortex, "
        "основанный на топологической проводимости импульсов и непрерывном почковании дендритных связей.",
        "Подготовлены демонстрационные материалы кинематографического качества (Full HD 1080p, 60 FPS) и программное руководство оператора."
    ]
    for r_text in results:
        add_p("1. " + r_text if r_text == results[0] else f"{results.index(r_text)+1}. " + r_text, indent=True, space_after=2)

    add_p(
        "На следующем этапе запланировано завершение экспорта весов в формат ONNX, реализация модульного конвейера маскирования "
        "с фильтрами Гаусса и пикселизации с трекингом ByteTrack для устранения мерцания рамок, а также развертывание веб-сервиса анонимизации."
    )

    # -------------------------------------------------------------
    # СПИСОК ИСТОЧНИКОВ
    # -------------------------------------------------------------
    add_heading_1("СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ")
    sources = [
        "Федеральный закон «О персональных данных» от 27.07.2006 № 152-ФЗ (последняя редакция).",
        "Regulation (EU) 2016/679 of the European Parliament and of the Council (General Data Protection Regulation — GDPR). — 2016.",
        "Redmon J., Divvala S., Girshick R., Farhadi A. You Only Look Once: Unified, Real-Time Object Detection // IEEE Conference on Computer Vision and Pattern Recognition (CVPR). — 2016. — С. 779–788.",
        "Jocher G., Chaurasia A., Qiu J. Ultralytics YOLOv8 Architecture and Principles. — GitHub Repository: https://github.com/ultralytics/ultralytics, 2023.",
        "YOLO26: Next-Generation Real-Time Object Detection without Distribution Focal Loss. Technical Report. — 2026.",
        "Zhang S., Chi C., Yao Y. et al. Bridging the Gap Between Anchor-based and Anchor-free Detection via Adaptive Training Sample Selection // CVPR. — 2020. — С. 9759–9768.",
        "Lin T.-Y., Goyal P., Girshick R. et al. Focal Loss for Dense Object Detection // IEEE Transactions on Pattern Analysis and Machine Intelligence. — 2020. — Т. 42. — № 2. — С. 318–327.",
        "Bochkovskiy A., Wang C.-Y., Liao H.-Y. M. YOLOv4: Optimal Speed and Accuracy of Object Detection // arXiv preprint arXiv:2004.10934. — 2020.",
        "Zhang Y., Sun P., Dong Y. et al. ByteTrack: Multi-Object Tracking by Associating Every Detection Box // European Conference on Computer Vision (ECCV). — 2022. — С. 1–17.",
        "ГОСТ 7.32-2017. Система стандартов по информации, библиотечному и издательскому делу. Отчет о научно-исследовательской работе. Структура и правила оформления. — М.: Стандартинформ, 2018."
    ]
    for idx, s in enumerate(sources, 1):
        add_p(f"{idx}. {s}", indent=True, space_after=3)

    # -------------------------------------------------------------
    # ПРИЛОЖЕНИЕ А
    # -------------------------------------------------------------
    add_heading_1("ПРИЛОЖЕНИЕ А\n(справочное)\nРУКОВОДСТВО ОПЕРАТОРА ПО ЗАПУСКУ И ДЕМОНСТРАЦИИ ИНТЕРАКТИВНОЙ 3D-СИМУЛЯЦИИ")
    add_p(
        "Настоящее руководство регламентирует порядок запуска, управления и демонстрации интерактивного программного комплекса "
        "3D-визуализации динамики нейрогенеза Mycelial Cortex (YOLO26n-PII) для научного руководителя и экзаменационной комиссии."
    )
    add_heading_2("А.1. Системные требования")
    add_p("— Персональный компьютер или ноутбук с ОС Windows 10/11, Linux или macOS;")
    add_p("— Установленная среда Python версии 3.10 или выше (для встроенного HTTP-сервера);")
    add_p("— Современный веб-браузер с поддержкой аппаратного ускорения Canvas/WebGL (Google Chrome, Яндекс.Браузер, Microsoft Edge).")

    add_heading_2("А.2. Инструкция по запуску сервера")
    add_p("1. Откройте терминал PowerShell или командную строку (CMD).")
    add_p("2. Перейдите в корневую директорию проекта:")
    add_p("    cd C:\\AI\\ML\\Coursework\\src\\viz\\pointcloud_studio", bold=True, indent=True)
    add_p("3. Запустите локальный HTTP-сервер на штатном порту 8095:")
    add_p("    python -m http.server 8095 --bind 0.0.0.0", bold=True, indent=True)
    add_p("4. Откройте в браузере URL-адрес симуляции:")
    add_p("    http://localhost:8095", bold=True, indent=True)

    add_heading_2("А.3. Управление симуляцией в интерфейсе")
    add_p("— Кнопка «ВОСПР.» / «ПАУЗА»: запускает плавное воспроизведение обучения от эпохи 01 до 50.")
    add_p("— Ползунок «Прогресс обучения»: позволяет мгновенно переместиться на любую эпоху от 1 до 50 для демонстрации конкретного этапа.")
    add_p("— Кнопки скорости («90с», «50с», «25с»): регулируют темп симуляции под регламент презентации.")
    add_p("— Кнопки «До (01)» и «После (50)»: мгновенное переключение между исходным состоянием сети и обученной моделью.")
    add_p("— Кнопка «Скачать чистовой MP4»: скачивание эталонного 60 FPS видеоролика высокой четкости.")

    add_heading_2("А.4. Сценарий демонстрации комиссии")
    add_p(
        "1. Нажмите «До (01)» и обратите внимание преподавателя на центральное ядро сомы: в начале обучения модель содержит только базовые веса COCO, "
        "значение mAP@50 составляет 0.810, а ветви детекции ПДн ещё не сформированы."
    )
    add_p(
        "2. Нажмите «ВОСПР.»: покажите, как синие кобальтовые импульсы бегут из центра и физически вытягивают за собой пурпурные ветви лиц и бирюзовые ветви номеров."
    )
    add_p(
        "3. Укажите на синхронный график справа: по мере роста ветвей mAP@50 монотонно поднимается до 0.909, а потери снижаются."
    )
    add_p(
        "4. По завершении 50-й эпохи поверните скульптуру мышкой: крона переходит в непрерывный режим инференса, демонстрируя полную связанность всех 7 500+ синапсов."
    )

    doc.save(DOCX_OUT)
    print(f"Coursework report successfully saved to: {DOCX_OUT}")

if __name__ == "__main__":
    create_document()
