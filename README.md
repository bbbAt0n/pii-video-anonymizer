# Система автоматической анонимизации персональных данных в видеопотоке (МО)

**Курсовая работа по дисциплине «Машинное обучение»**  
**ФГБОУ ВО «КНИТУ»**, кафедра ИСУИР · гр. 831-71 · Абдуллин Р.И.

Модуль компьютерного зрения для автоматического обезличивания персональных данных (`face`, `license_plate`) в реальном времени в соответствии с требованиями 152-ФЗ и принципом защитного отказа (*Fail-Closed*).  
Интегрируется с АРМ оператора видеонаблюдения (курсовая работа по РПИ) через защищённый Ingest API (`/api/ingest/*`).

## Архитектура проекта

```text
Coursework/
├── src/
│   ├── config.py          # Настройки сервиса (pydantic-settings)
│   ├── detectors/         # Интерфейс BaseDetector, YOLO26n-PII, YOLOE-26m-seg
│   ├── tracking/          # ByteTrack + Anti-Flicker буфер
│   ├── anonymizer/        # Фильтры маскирования (blur, pixelate, fill)
│   ├── pipeline/          # Видеозахват, маршрутизация действий, Fail-Closed Guard
│   ├── integration/       # Асинхронный клиент к Ingest API (РПИ)
│   └── server/            # Локальный MJPEG-стример и раздача обезличенных снимков
├── scripts/               # Подготовка данных, обучение, экспорт, бенчмарки
├── data/                  # Объединённый датасет YOLO (face + license_plate)
├── weights/               # Веса моделей (.pt / .onnx)
├── benchmarks/            # Таблицы и графики экспериментов
├── docs/                  # Пояснительная записка и схемы
├── tests/                 # Модульные тесты (pytest)
└── ROADMAP.md             # Актуальный план и статус чекпоинтов
```

## Быстрая настройка окружения

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch==2.8.0 torchvision==0.23.0 --no-deps --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
.\.venv\Scripts\python.exe scripts\check_env.py
```

## Запуск CV-системы (сервис + автономная обработка)

### 1. Запуск сервиса потоковой анонимизации и интеграции с АРМ (РПИ)

При запущенном Backend РПИ (`http://127.0.0.1:4000`) и PostgreSQL:

```powershell
.\.venv\Scripts\python.exe -m src.main serve --port 8090
```

- **Диагностический веб-монитор MJPEG:** `http://localhost:8090`
- **Потоки камер:** `http://localhost:8090/stream/1`, `http://localhost:8090/stream/2`
- **Симуляция Fail-Closed:** `POST http://localhost:8090/debug/simulate-failure/1` (восстановление: `/debug/recover/1`)
- Если АРМ РПИ не запущен, передайте `--standalone`.

### 2. Автономная обработка видеофайла с режимом «До / После»

```powershell
.\.venv\Scripts\python.exe -m src.main process --input data\demo\cam1_entrance_kpp.mp4 --output output\cam1_before_after_demo.mp4 --method blur --strength 7 --compare
```

### 3. Экспорт ONNX, бенчмарки (CP-3), эксперименты (CP-6) и тесты

```powershell
.\.venv\Scripts\python.exe scripts\export_model.py
.\.venv\Scripts\python.exe scripts\benchmark.py
.\.venv\Scripts\python.exe scripts\run_experiments.py
.\.venv\Scripts\pytest.exe tests\test_cv_pipeline.py -v
node --test tests\training_timelapse.test.mjs
```

## Таймлапс обучения YOLO26n-PII

Из корня `Coursework` запустите локальный сервер.

```powershell
python -m http.server --bind 127.0.0.1 8000
```

Откройте [студию](http://127.0.0.1:8000/src/viz/pointcloud_studio/). Здесь можно выбрать
эпоху и темп. «Чистый кадр» открывает воспроизведение без панели управления.
Для полноэкранного захвата откройте этот режим при разрешении 1920×1080.
«Записать WebM» сохраняет весь кадр с первой эпохи в загрузки браузера.
Держите вкладку открытой, пока идёт запись.

Для экспорта MP4 установите FFmpeg с кодеком `libx264` и добавьте его в `PATH`.
Команды для первого запуска и экспорта:

```powershell
python -m pip install playwright
python -m playwright install chromium
python scripts/render_training_timelapse.py
```

Скрипт создаёт `docs/yolo26n_pii_training_timelapse.mp4` (1920×1080, 60 кадров/с,
30 секунд). Параметры `--speed` и `--output` меняют темп и путь к видео.
Экспорт работает с сохранёнными результатами и запускает свой
локальный сервер.

Показатели валидации берутся из `benchmarks/training/yolo26n_pii_results.csv`.
F1 вычисляется из Precision и Recall. На финальном кадре также показан mAP@50
на отложенной тестовой выборке из `benchmarks/training/cp2_summary.json`.
Трёхмерное облако иллюстрирует ход обучения по эпохам.
